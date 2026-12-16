use crate::model::{
    estimate_tokens, normalize_text, same_record_context, FastMap, Record, SpanEngine,
};
use crate::temporal::annotate_relative_dates;
use serde::Serialize;

const TIGHT_DIALOGUE_DIRECT_BODY_TOKENS: usize = 22;
const TIGHT_DIALOGUE_COHERENT_MIN_BUDGET: usize = 240;

#[derive(Clone, Copy, Debug)]
pub struct SpanAnchor {
    pub record_index: usize,
    pub normalized_start: usize,
    pub normalized_end: usize,
    pub score: f64,
    pub bridge: bool,
    pub adds_query_bytes: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct ExtractedSpan {
    #[serde(skip)]
    pub record_index: usize,
    pub record_id: String,
    pub source: String,
    pub session_id: Option<String>,
    pub timestamp_epoch: Option<i64>,
    pub timestamp_label: Option<String>,
    pub line_start: usize,
    pub line_end: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub score: f64,
    pub bridge: bool,
    pub text: String,
}

/// Text exactly as `compose_rendered` renders one span body. The extracted
/// span itself remains byte-verbatim; temporal grounding is a presentation
/// layer for dialogue contexts large enough to carry coherent evidence.
pub(crate) fn rendered_span_text<'a>(
    span: &'a ExtractedSpan,
    budget_tokens: usize,
) -> std::borrow::Cow<'a, str> {
    if span.session_id.is_some() && budget_tokens >= TIGHT_DIALOGUE_COHERENT_MIN_BUDGET {
        let annotated = annotate_relative_dates(&span.text, span.timestamp_label.as_deref());
        if annotated == span.text {
            std::borrow::Cow::Borrowed(span.text.as_str())
        } else {
            std::borrow::Cow::Owned(annotated)
        }
    } else {
        std::borrow::Cow::Borrowed(span.text.as_str())
    }
}

/// Exact rendered body-token cost, including any deterministic temporal
/// annotations that `compose_rendered` will insert. Selection and widening use
/// this rather than the raw verbatim span cost so wide-budget packing agrees
/// byte-for-byte with the final rendered context.
pub(crate) fn rendered_span_text_tokens(span: &ExtractedSpan, budget_tokens: usize) -> usize {
    estimate_tokens(&rendered_span_text(span, budget_tokens))
}

fn line_index_at(record: &Record, byte: usize) -> usize {
    record.line_number_at(byte).saturating_sub(1)
}

fn line_bounds(record: &Record, line: usize) -> (usize, usize) {
    let start = record
        .line_starts
        .get(line)
        .copied()
        .unwrap_or(record.text.len());
    let end = record
        .line_starts
        .get(line + 1)
        .copied()
        .unwrap_or(record.text.len());
    (start, end)
}

fn line_densities(engine: &SpanEngine, record: &Record) -> std::sync::Arc<Vec<f64>> {
    let version = engine.model_version();
    let mut cache = record
        .line_density_cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let stale = cache
        .as_ref()
        .is_none_or(|(cached_version, _)| *cached_version != version);
    if stale {
        let densities = (0..record.line_starts.len())
            .map(|line| {
                let (start, end) = line_bounds(record, line);
                let text = &record.text[start..end];
                if text.trim().is_empty() {
                    return 0.0;
                }
                let normalized = normalize_text(text);
                let bits = engine.model.bits_for_normalized(&normalized.text);
                let sum: f32 = bits.iter().sum();
                f64::from(sum) / text.len().max(1) as f64
            })
            .collect();
        *cache = Some((version, std::sync::Arc::new(densities)));
    }
    std::sync::Arc::clone(&cache.as_ref().expect("line density cache initialized").1)
}

fn char_floor(text: &str, mut byte: usize) -> usize {
    byte = byte.min(text.len());
    while byte > 0 && !text.is_char_boundary(byte) {
        byte -= 1;
    }
    byte
}

fn char_ceil(text: &str, mut byte: usize) -> usize {
    byte = byte.min(text.len());
    while byte < text.len() && !text.is_char_boundary(byte) {
        byte += 1;
    }
    byte
}

fn trim_range(text: &str, mut start: usize, mut end: usize) -> (usize, usize) {
    while start < end {
        let Some(c) = text[start..end].chars().next() else {
            break;
        };
        if !c.is_whitespace() {
            break;
        }
        start += c.len_utf8();
    }
    while end > start {
        let Some(c) = text[start..end].chars().next_back() else {
            break;
        };
        if !c.is_whitespace() {
            break;
        }
        end -= c.len_utf8();
    }
    (start, end)
}

pub(crate) fn matched_local_window_range(
    record: &Record,
    focus_start: usize,
    focus_end: usize,
) -> (usize, usize) {
    let text = record.normalized.as_str();
    if text.is_empty() {
        return (0, 0);
    }
    const WINDOW_CONTEXT_BYTES: usize = 96;
    let (mut start, mut end) = if text.len() <= 2 * WINDOW_CONTEXT_BYTES {
        (0, text.len())
    } else {
        let focus_start = focus_start.min(text.len());
        let focus_end = focus_end.min(text.len()).max(focus_start);
        let center = (focus_start + focus_end) / 2;
        let mut start = center.saturating_sub(WINDOW_CONTEXT_BYTES);
        let mut end = (center + WINDOW_CONTEXT_BYTES).min(text.len());
        if end == text.len() {
            start = end.saturating_sub(2 * WINDOW_CONTEXT_BYTES);
        } else if start == 0 {
            end = (2 * WINDOW_CONTEXT_BYTES).min(text.len());
        }
        (start, end)
    };
    start = char_floor(text, start);
    end = char_ceil(text, end);
    trim_range(text, start, end)
}

fn character_bigrams(text: &str) -> FastMap<(char, char), usize> {
    let mut out = FastMap::default();
    let mut previous: Option<char> = None;
    for c in text.chars() {
        if let Some(left) = previous {
            *out.entry((left, c)).or_insert(0) += 1;
        }
        previous = Some(c);
    }
    out
}

// Hash collisions can only increase the multiset intersection. Reject a
// pair cheaply when even that upper bound falls short of the exact cutoff.
fn may_share_bigrams(a: &str, b: &str, threshold: f64) -> bool {
    fn histogram(text: &str) -> ([usize; 128], usize) {
        let mut bins = [0; 128];
        let mut total = 0;
        let mut chars = text.chars();
        if let Some(mut prev) = chars.next() {
            for next in chars {
                bins[(prev as usize * 31 + next as usize) & 127] += 1;
                total += 1;
                prev = next;
            }
        }
        (bins, total)
    }
    let (left, n) = histogram(a);
    let (right, m) = histogram(b);
    let upper: usize = left.iter().zip(right.iter()).map(|(x, y)| x.min(y)).sum();
    upper as f64 >= threshold * n.min(m) as f64
}

pub(crate) fn character_bigram_overlap(a: &str, b: &str) -> f64 {
    if a == b {
        return 1.0;
    }
    let left = character_bigrams(a);
    let right = character_bigrams(b);
    let left_total: usize = left.values().sum();
    let right_total: usize = right.values().sum();
    if left_total == 0 || right_total == 0 {
        return 0.0;
    }
    let intersection: usize = left
        .iter()
        .map(|(key, count)| (*count).min(right.get(key).copied().unwrap_or(0)))
        .sum();
    intersection as f64 / left_total.min(right_total) as f64
}

fn first_difference_byte(a: &str, b: &str) -> Option<usize> {
    for ((left_index, left), (_, right)) in a.char_indices().zip(b.char_indices()) {
        if left != right {
            return Some(left_index);
        }
    }
    (a.len() != b.len()).then_some(a.len().min(b.len()))
}

pub(crate) fn near_duplicate_window_texts(
    left_record: &Record,
    left_focus: (usize, usize),
    left: &str,
    right_record: &Record,
    right_focus: (usize, usize),
    right: &str,
) -> bool {
    if !same_record_context(left_record, right_record) || left.is_empty() || right.is_empty() {
        return false;
    }
    if left == right {
        return true;
    }
    if let Some(first_difference) =
        first_difference_byte(&left_record.normalized, &right_record.normalized)
    {
        let focus_end = left_focus.1.min(right_focus.1);
        if first_difference >= focus_end {
            return false;
        }
    }
    const THRESHOLD: f64 = 0.85;
    may_share_bigrams(left, right, THRESHOLD) && character_bigram_overlap(left, right) >= THRESHOLD
}

pub(crate) fn near_duplicate_focus_windows(
    left_record: &Record,
    left_focus: (usize, usize),
    right_record: &Record,
    right_focus: (usize, usize),
) -> bool {
    let left_range = matched_local_window_range(left_record, left_focus.0, left_focus.1);
    let right_range = matched_local_window_range(right_record, right_focus.0, right_focus.1);
    near_duplicate_window_texts(
        left_record,
        left_focus,
        &left_record.normalized[left_range.0..left_range.1],
        right_record,
        right_focus,
        &right_record.normalized[right_range.0..right_range.1],
    )
}

fn atom_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | '\'')
}

fn atom_range_containing_cut(text: &str, position: usize) -> Option<(usize, usize)> {
    if position == 0 || position >= text.len() {
        return None;
    }
    let mut run_start: Option<usize> = None;
    for (index, c) in text
        .char_indices()
        .chain(std::iter::once((text.len(), ' ')))
    {
        let atom = index < text.len() && atom_char(c);
        if atom && run_start.is_none() {
            run_start = Some(index);
        }
        if let Some(start) = run_start {
            if !atom {
                if start < position && position < index {
                    return Some((start, index));
                }
                run_start = None;
            }
        }
    }
    None
}

fn snap_window_boundaries(
    record: &Record,
    mut start: usize,
    mut end: usize,
    focus_start: usize,
    focus_end: usize,
    token_budget: usize,
) -> (usize, usize) {
    let text = record.text.as_str();
    start = char_floor(text, start);
    end = char_ceil(text, end).min(text.len());
    if start >= end {
        return (start, start);
    }
    let focus_start = char_floor(text, focus_start).clamp(start, end);
    let focus_end = char_ceil(text, focus_end).clamp(focus_start, end);
    if let Some((run_start, run_end)) = atom_range_containing_cut(text, start) {
        if run_end <= focus_start && run_end < end {
            start = run_end;
        } else if record.estimate_text_tokens(run_start, end) <= token_budget {
            start = run_start;
        } else if start < focus_start {
            start = focus_start;
        }
    }
    if let Some((run_start, run_end)) = atom_range_containing_cut(text, end) {
        if record.estimate_text_tokens(start, run_end) <= token_budget {
            end = run_end;
        } else if run_start >= focus_end && run_start > start {
            end = run_start;
        } else if end > focus_end {
            end = focus_end;
        }
    }
    (start, end)
}

fn trim_centered_window_to_budget(
    record: &Record,
    mut best_start: usize,
    mut best_end: usize,
    focus_start: usize,
    focus_end: usize,
    token_budget: usize,
) -> (usize, usize) {
    let text = record.text.as_str();
    best_start = char_floor(text, best_start);
    best_end = char_ceil(text, best_end);
    if best_start >= best_end {
        return (best_start, best_start);
    }
    let focus_start = char_floor(text, focus_start).clamp(best_start, best_end);
    let focus_end = char_ceil(text, focus_end).clamp(focus_start, best_end);
    while best_end > best_start && record.estimate_text_tokens(best_start, best_end) > token_budget
    {
        if best_end <= best_start + 1 {
            return (best_start, best_start);
        }
        let excess = record.estimate_text_tokens(best_start, best_end) - token_budget;
        let trim = (excess * 2).max(1);
        let left_slack = focus_start.saturating_sub(best_start);
        let right_slack = best_end.saturating_sub(focus_end);
        if left_slack == 0 && right_slack == 0 {
            let center = (focus_start + focus_end) / 2;
            let left_width = center.saturating_sub(best_start);
            let right_width = best_end.saturating_sub(center);
            if left_width >= right_width {
                best_start = char_ceil(text, best_start.saturating_add(trim).min(best_end - 1));
            } else {
                best_end = char_floor(text, best_end.saturating_sub(trim).max(best_start + 1));
            }
        } else if left_slack >= right_slack {
            let amount = trim.min(left_slack).max(1);
            best_start = char_ceil(text, (best_start + amount).min(focus_start));
        } else {
            let amount = trim.min(right_slack).max(1);
            best_end = char_floor(text, best_end.saturating_sub(amount).max(focus_end));
        }
        if best_start >= best_end {
            return (best_start, best_start);
        }
    }
    if record.estimate_text_tokens(best_start, best_end) > token_budget {
        (best_start, best_start)
    } else {
        (best_start, best_end)
    }
}

/// End byte of a compact leading attribution prefix such as a speaker label.
/// The test uses only character classes and the first colon before the focus;
/// it carries no language vocabulary or date/parser rules.
fn leading_attribution_end(text: &str, start: usize, focus_start: usize) -> Option<usize> {
    if focus_start <= start {
        return None;
    }
    let scan_end = focus_start.min(start.saturating_add(96));
    let mut colon = None;
    for (offset, c) in text.get(start..scan_end)?.char_indices() {
        if c == '\n' || matches!(c, '.' | '!' | '?' | '。' | '！' | '？') {
            return None;
        }
        if c == ':' {
            colon = Some(start + offset + c.len_utf8());
            break;
        }
    }
    let colon = colon?;
    let prefix = text.get(start..colon.saturating_sub(1))?;
    let length = prefix.chars().count();
    if (1..=48).contains(&length) && prefix.chars().any(char::is_alphanumeric) {
        Some(colon)
    } else {
        None
    }
}

fn window_surprisal_bits(engine: &SpanEngine, text: &str) -> f64 {
    let normalized = normalize_text(text);
    engine
        .model
        .bits_for_normalized(&normalized.text)
        .into_iter()
        .map(f64::from)
        .sum()
}

fn coherent_clause_window(
    engine: &SpanEngine,
    record: &Record,
    start: usize,
    end: usize,
    focus_start: usize,
    focus_end: usize,
    token_budget: usize,
) -> Option<(usize, usize)> {
    let text = record.text.as_str();
    let mut edges = vec![start];
    for (relative, c) in text[start..end].char_indices() {
        let index = start + relative;
        if c == '\n'
            || matches!(
                c,
                '.' | '!' | '?' | '。' | '！' | '？' | ',' | ';' | '，' | '、' | '；' | '—' | '–'
            )
        {
            let edge = (index + c.len_utf8()).min(end);
            if edge > *edges.last().unwrap() {
                edges.push(edge);
            }
        }
    }
    if edges.last().copied() != Some(end) {
        edges.push(end);
    }
    let mut focus_edge = 0;
    for (index, pair) in edges.windows(2).enumerate() {
        if focus_start >= pair[0] && focus_start < pair[1] {
            focus_edge = index;
            break;
        }
    }
    let focus_right_edge = edges
        .iter()
        .enumerate()
        .skip(focus_edge + 1)
        .find_map(|(index, edge)| (*edge >= focus_end).then_some(index))
        .unwrap_or(edges.len() - 1);
    if focus_right_edge >= edges.len()
        || record.estimate_text_tokens(edges[focus_edge], edges[focus_right_edge]) > token_budget
    {
        return None;
    }

    let mut starts: Vec<usize> = edges
        .iter()
        .copied()
        .filter(|edge| *edge <= focus_start)
        .collect();
    for (relative, c) in text[start..focus_start].char_indices() {
        if c.is_whitespace() {
            starts.push(start + relative + c.len_utf8());
        }
    }
    let mut focus_word_start = focus_start;
    while focus_word_start > start {
        let Some(previous) = text[..focus_word_start].chars().next_back() else {
            break;
        };
        if previous.is_whitespace() {
            break;
        }
        focus_word_start -= previous.len_utf8();
    }
    starts.push(focus_word_start);
    starts.sort_unstable();
    starts.dedup();

    let mut best: Option<(f64, usize, usize, usize)> = None;
    for &candidate_start in starts.iter().rev() {
        if candidate_start > focus_start {
            continue;
        }
        if record.estimate_text_tokens(candidate_start, edges[focus_right_edge]) > token_budget {
            break;
        }
        for &candidate_end in edges.iter().skip(focus_right_edge) {
            if candidate_end < focus_end {
                continue;
            }
            let cost = record.estimate_text_tokens(candidate_start, candidate_end);
            if cost > token_budget {
                break;
            }
            let Some(window) = text.get(candidate_start..candidate_end) else {
                continue;
            };
            let bits = window_surprisal_bits(engine, window);
            let better = best.is_none_or(|(best_bits, best_end, _, best_cost)| {
                bits > best_bits + 1e-6
                    || ((bits - best_bits).abs() <= 1e-6
                        && (candidate_end > best_end || cost < best_cost))
            });
            if better {
                best = Some((bits, candidate_end, candidate_start, cost));
            }
        }
    }
    best.and_then(|(_, candidate_end, candidate_start, _)| {
        (candidate_start < candidate_end).then_some((candidate_start, candidate_end))
    })
}

fn bounded_sentence_window(
    engine: &SpanEngine,
    record: &Record,
    start: usize,
    end: usize,
    focus_start: usize,
    focus_end: usize,
    token_budget: usize,
) -> (usize, usize) {
    let text = record.text.as_str();
    let start = char_floor(text, start);
    let end = char_ceil(text, end).min(text.len());
    if start >= end {
        return (start, start);
    }
    let focus_start = char_floor(text, focus_start).clamp(start, end);
    let focus_end = char_ceil(text, focus_end).clamp(focus_start, end);
    if record.estimate_text_tokens(start, end) <= token_budget {
        return (start, end);
    }
    let mut edges = vec![start];
    for (relative, c) in text[start..end].char_indices() {
        let index = start + relative;
        if c == '\n' || matches!(c, '.' | '!' | '?' | '。' | '！' | '？') {
            let edge = (index + c.len_utf8()).min(end);
            if edge > *edges.last().unwrap() {
                edges.push(edge);
            }
        }
    }
    if edges.last().copied() != Some(end) {
        edges.push(end);
    }
    let mut edge_index = 0;
    for (index, pair) in edges.windows(2).enumerate() {
        if focus_start >= pair[0] && focus_start < pair[1] {
            edge_index = index;
            break;
        }
    }
    let mut left = edge_index;
    let mut right = edge_index + 1;
    while right < edges.len() || left > 0 {
        let current_start = edges[left];
        let mut grew = false;
        if right + 1 < edges.len() {
            let candidate = edges[right + 1];
            if record.estimate_text_tokens(current_start, candidate) <= token_budget {
                right += 1;
                grew = true;
            }
        }
        if !grew && left > 0 {
            let candidate = edges[left - 1];
            if record.estimate_text_tokens(candidate, edges[right]) <= token_budget {
                left -= 1;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    let mut best_start = edges[left];
    let mut best_end = edges[right];
    if best_start >= best_end || record.estimate_text_tokens(best_start, best_end) > token_budget {
        if let Some((clause_start, clause_end)) = coherent_clause_window(
            engine,
            record,
            start,
            end,
            focus_start,
            focus_end,
            token_budget,
        ) {
            best_start = clause_start;
            best_end = clause_end;
        } else {
            let match_width = focus_end.saturating_sub(focus_start).max(1);
            let width_bytes = token_budget.saturating_mul(4).max(match_width + 2);
            let center = (focus_start + focus_end) / 2;
            let mut raw_start = center.saturating_sub(width_bytes / 2);
            let mut raw_end = (raw_start + width_bytes).min(text.len());
            raw_start = raw_end.saturating_sub(width_bytes);
            if raw_start > focus_start {
                raw_end = (raw_end + (raw_start - focus_start)).min(text.len());
                raw_start = focus_start;
            }
            if raw_end < focus_end {
                let shift = focus_end - raw_end;
                raw_start = raw_start.saturating_sub(shift);
                raw_end = focus_end;
            }
            best_start = char_floor(text, raw_start.max(start));
            best_end = char_ceil(text, raw_end.min(end));
        }
        if best_start > focus_start || best_end < focus_end {
            best_start = focus_start;
            best_end = focus_end;
        }
        let fitted = trim_centered_window_to_budget(
            record,
            best_start,
            best_end,
            focus_start,
            focus_end,
            token_budget,
        );
        let snapped = snap_window_boundaries(
            record,
            fitted.0,
            fitted.1,
            focus_start,
            focus_end,
            token_budget,
        );
        best_start = snapped.0;
        best_end = snapped.1;
        if best_start < best_end && record.estimate_text_tokens(best_start, best_end) > token_budget
        {
            let refitted = trim_centered_window_to_budget(
                record,
                best_start,
                best_end,
                focus_start,
                focus_end,
                token_budget,
            );
            best_start = refitted.0;
            best_end = refitted.1;
        }
    }
    if record.session_id.is_some()
        && best_start > start
        && leading_attribution_end(text, start, focus_start).is_some()
    {
        let evidence_end = edges
            .iter()
            .copied()
            .find(|edge| *edge >= focus_end)
            .unwrap_or(best_end)
            .max(focus_end)
            .min(best_end);
        if record.estimate_text_tokens(start, evidence_end) <= token_budget {
            best_start = start;
            best_end = evidence_end;
        } else if record.estimate_text_tokens(start, best_end) <= token_budget {
            best_start = start;
        }
    }
    (best_start, best_end.max(best_start))
}

fn extract_one(
    engine: &SpanEngine,
    anchor: SpanAnchor,
    token_budget: usize,
) -> Option<ExtractedSpan> {
    let record = engine.record(anchor.record_index)?;
    if token_budget == 0 || record.text.is_empty() {
        return None;
    }
    let (original_start, original_end) = record
        .normalized_to_original(anchor.normalized_start, anchor.normalized_end)
        .unwrap_or((
            anchor.normalized_start.min(record.text.len()),
            anchor.normalized_end.min(record.text.len()),
        ));
    let original_start = char_floor(&record.text, original_start);
    let original_end = char_ceil(&record.text, original_end)
        .min(record.text.len())
        .max(original_start);
    let start_line = line_index_at(record, original_start);
    let end_line = line_index_at(record, original_end.saturating_sub(1).max(original_start));
    let mut left = start_line;
    let mut right = end_line;
    let densities = line_densities(engine, record);
    let density_at = |line: usize| densities.get(line).copied().unwrap_or(0.0);

    loop {
        let mut best: Option<(usize, bool, f64)> = None;
        if left > 0 {
            best = Some((left - 1, true, density_at(left - 1)));
        }
        if right + 1 < record.line_starts.len() {
            let density = density_at(right + 1);
            let replace = best.is_none_or(|(_, _, best_density)| density > best_density);
            if replace {
                best = Some((right + 1, false, density));
            }
        }
        let Some((line, before, _)) = best else { break };
        let (candidate_left, candidate_right) = if before { (line, right) } else { (left, line) };
        let (byte_start, _) = line_bounds(record, candidate_left);
        let (_, byte_end) = line_bounds(record, candidate_right);
        if record.estimate_text_tokens(byte_start, byte_end) > token_budget {
            break;
        }
        left = candidate_left;
        right = candidate_right;
    }

    let (mut byte_start, mut byte_end) =
        (line_bounds(record, left).0, line_bounds(record, right).1);
    if record.estimate_text_tokens(byte_start, byte_end) > token_budget {
        let outer_start = byte_start;
        let outer_end = byte_end;
        let fitted = bounded_sentence_window(
            engine,
            record,
            outer_start,
            outer_end,
            original_start,
            original_end,
            token_budget,
        );
        byte_start = fitted.0;
        byte_end = fitted.1;
    }
    byte_start = char_floor(&record.text, byte_start);
    byte_end = char_ceil(&record.text, byte_end).min(record.text.len());
    if byte_start >= byte_end {
        return None;
    }
    let text = record.text[byte_start..byte_end].trim().to_owned();
    if text.is_empty() || !record.text.contains(&text) {
        return None;
    }
    let trimmed_offset = record.text[byte_start..byte_end].find(&text).unwrap_or(0);
    byte_start += trimmed_offset;
    byte_end = byte_start + text.len();
    Some(ExtractedSpan {
        record_index: anchor.record_index,
        record_id: record.id.clone(),
        source: record.source.clone(),
        session_id: record.session_id.clone(),
        timestamp_epoch: record.timestamp_epoch,
        timestamp_label: record.timestamp_label.clone(),
        line_start: record.line_number_at(byte_start),
        line_end: record.line_number_at(byte_end.saturating_sub(1).max(byte_start)),
        byte_start,
        byte_end,
        score: anchor.score,
        bridge: anchor.bridge,
        text,
    })
}

type RenderGroupKey = (String, Option<String>);
type ChosenSpan = (SpanAnchor, ExtractedSpan, usize, usize);

fn exact_marginal_fixed_overhead(
    record: Option<&Record>,
    group_key: &RenderGroupKey,
    record_index: usize,
    header_overhead: usize,
    chosen: &[ChosenSpan],
    budget_tokens: usize,
) -> i128 {
    let item_overhead = record
        .map(|record| render_item_overhead_for_record(record, budget_tokens))
        .unwrap_or_else(|| render_item_overhead(budget_tokens));
    let group_already_selected = chosen.iter().any(|(_, span, _, _)| {
        span.source == group_key.0 && span.session_id.as_deref() == group_key.1.as_deref()
    });
    let gap_marker_delta = if budget_tokens > 800 && record.is_some_and(|r| r.session_id.is_some())
    {
        session_gap_marker_delta(
            chosen.iter().filter_map(|(_, span, _, _)| {
                (span.source == group_key.0 && span.session_id.as_deref() == group_key.1.as_deref())
                    .then_some(span.record_index)
            }),
            record_index,
        )
    } else {
        0
    };
    marginal_fixed_render_overhead(
        header_overhead,
        group_already_selected,
        !chosen.is_empty(),
        item_overhead,
        gap_marker_delta,
        budget_tokens,
    )
}

fn anchor_group_key(engine: &SpanEngine, anchor: &SpanAnchor) -> RenderGroupKey {
    engine
        .record(anchor.record_index)
        .map(|record| (record.source.clone(), record.session_id.clone()))
        .unwrap_or_default()
}

/// Token ceiling for the variable tag/date body of one compact group header.
///
/// A full `[source | timestamp_label]` banner costs ~30 tokens on dialogue
/// corpora whose `source` is `corpus/session_id`; at `budget_tokens <= 800`
/// that header eats more than every span body it introduces. The compact form
/// keeps a deterministic short tag (plus a date only when it fits) under this
/// ceiling while the span record still carries the full `source`, `session_id`,
/// `timestamp_label`, and `line_start..line_end` bounds. Fixed bracket/newline
/// framing is still included in exact render packing.
pub const COMPACT_HEADER_TOKEN_CAP: usize = 8;

pub fn compact_header_enabled(budget_tokens: usize) -> bool {
    budget_tokens <= 800
}

fn ascii_alnum_runs(text: &str) -> Vec<&str> {
    let mut runs = Vec::new();
    let mut start: Option<usize> = None;
    for (index, c) in text.char_indices() {
        if c.is_ascii_alphanumeric() {
            if start.is_none() {
                start = Some(index);
            }
        } else if let Some(begin) = start.take() {
            runs.push(&text[begin..index]);
        }
    }
    if let Some(begin) = start {
        runs.push(&text[begin..]);
    }
    runs
}

fn last_path_segment(text: &str) -> &str {
    text.rsplit(['/', '\\'])
        .map(str::trim)
        .find(|segment| !segment.is_empty())
        .unwrap_or_else(|| text.trim())
}

fn digit_runs(text: &str) -> Vec<&str> {
    let mut runs = Vec::new();
    let mut start: Option<usize> = None;
    for (index, c) in text.char_indices() {
        if c.is_ascii_digit() {
            if start.is_none() {
                start = Some(index);
            }
        } else if let Some(begin) = start.take() {
            runs.push(&text[begin..index]);
        }
    }
    if let Some(begin) = start {
        runs.push(&text[begin..]);
    }
    runs
}

/// Short deterministic group tag: the trailing path segment of `source` (the
/// same string the render groups on), falling back to `session_id`. Recognizable
/// basenames are preferred in full; only overlong or token-expensive names fall
/// back to progressively shorter alphanumeric prefixes and then initials.
pub(crate) fn compact_group_tag(source: &str, session_id: Option<&str>) -> String {
    let raw = match last_path_segment(source) {
        segment if !segment.is_empty() => segment,
        _ => session_id.map(str::trim).unwrap_or_default(),
    };
    let segment = last_path_segment(raw);
    if segment.is_empty() {
        return String::from("?");
    }
    let runs = ascii_alnum_runs(segment);
    let mut candidates: Vec<String> = Vec::new();
    candidates.push(segment.chars().take(14).collect());
    if let Some(run) = runs.first() {
        for width in [14usize, 12, 10, 8, 6, 4, 2] {
            let candidate: String = run.chars().take(width).collect();
            if !candidate.is_empty() && !candidates.iter().any(|old| old == &candidate) {
                candidates.push(candidate);
            }
        }
    }
    if runs.len() >= 2 {
        candidates.push(
            runs.iter()
                .take(4)
                .filter_map(|run| run.chars().next())
                .collect(),
        );
    }
    candidates.push(segment.chars().next().map(String::from).unwrap_or_default());
    let mut tag = String::from("?");
    for candidate in candidates {
        if candidate.is_empty() {
            continue;
        }
        tag = candidate;
        if estimate_tokens(&tag) <= COMPACT_HEADER_TOKEN_CAP {
            return tag;
        }
    }
    while estimate_tokens(&tag) > COMPACT_HEADER_TOKEN_CAP && tag.chars().count() > 1 {
        let keep = tag.chars().count() - 1;
        tag = tag.chars().take(keep).collect();
    }
    tag
}

/// Candidate compact date spellings for a free-form `timestamp_label`, most
/// informative first. Pure character-class extraction of the digits already in
/// the label: no calendar table, no locale vocabulary.
fn compact_date_candidates(label: &str) -> Vec<String> {
    let runs = digit_runs(label);
    if runs.is_empty() {
        return Vec::new();
    }
    let mut candidates = Vec::new();
    if runs.len() >= 3 && runs[0].len() == 4 && runs[1].len() == 2 && runs[2].len() == 2 {
        candidates.push(format!("{}{}", runs[1], runs[2]));
    }
    if let Some(last) = runs.last() {
        candidates.push((*last).to_owned());
    }
    candidates
}

/// The exact header line rendered before a group's first span. `compose_rendered`
/// and `render_header_overhead` both call this so packing cost and output stay
/// in lockstep.
pub fn render_group_header(
    source: &str,
    session_id: Option<&str>,
    label: Option<&str>,
    compact: bool,
) -> String {
    if !compact {
        let mut header = String::from("[");
        let label_source = session_id
            .filter(|session| last_path_segment(source) == *session)
            .unwrap_or(source);
        header.push_str(label_source);
        if let Some(label) = label {
            header.push_str(" | ");
            header.push_str(label);
        }
        header.push_str("]\n");
        return header;
    }
    let tag = compact_group_tag(source, session_id);
    let date = label.and_then(|label| {
        compact_date_candidates(label)
            .into_iter()
            .find(|date| estimate_tokens(&format!("{tag} {date}")) <= COMPACT_HEADER_TOKEN_CAP)
    });
    match date {
        Some(date) => format!("[{tag} {date}]\n"),
        None => format!("[{tag}]\n"),
    }
}

/// A unique timestamp already identifies a dialogue group whose source path
/// ends in its session ID. The span retains its full source and session ID.
pub(crate) fn render_evidence_header(
    source: &str,
    session_id: Option<&str>,
    label: Option<&str>,
    compact: bool,
    label_counts: &FastMap<&str, usize>,
) -> String {
    if !compact && session_id.is_some_and(|id| last_path_segment(source) == id) {
        if let Some(label) = label.filter(|label| label_counts.get(label) == Some(&1)) {
            return format!("[{label}]\n");
        }
    }
    render_group_header(source, session_id, label, compact)
}

pub(crate) fn count_group_labels<'a>(
    labels: impl Iterator<Item = &'a Option<String>>,
) -> FastMap<&'a str, usize> {
    let mut counts = FastMap::default();
    for label in labels.filter_map(Option::as_deref) {
        *counts.entry(label).or_default() += 1;
    }
    counts
}

fn render_header_overhead(
    group_key: &RenderGroupKey,
    label: Option<&str>,
    budget_tokens: usize,
    label_counts: &FastMap<&str, usize>,
) -> usize {
    let header = render_evidence_header(
        &group_key.0,
        group_key.1.as_deref(),
        label,
        compact_header_enabled(budget_tokens),
        label_counts,
    );
    estimate_tokens(&header).max(1)
}

fn render_item_overhead(budget_tokens: usize) -> usize {
    if budget_tokens <= 800 {
        2
    } else {
        8
    }
}

fn render_item_overhead_for_record(record: &Record, budget_tokens: usize) -> usize {
    if record.session_id.is_some() {
        1
    } else {
        render_item_overhead(budget_tokens)
    }
}

fn contiguous_edge_has_gap(left: usize, right: usize) -> bool {
    right > left + 1
}

/// Change in the number of `...` lines after inserting one record into a
/// session group's chronological render order. Filling a gap can make this
/// negative; the exact signed delta is part of the marginal packing cost.
fn session_gap_marker_delta(
    existing_indices: impl IntoIterator<Item = usize>,
    new_index: usize,
) -> isize {
    let mut before: Option<usize> = None;
    let mut after: Option<usize> = None;
    for index in existing_indices {
        if index < new_index {
            before = Some(before.map_or(index, |old| old.max(index)));
        } else if index > new_index {
            after = Some(after.map_or(index, |old| old.min(index)));
        }
    }
    let mut delta = 0isize;
    if let Some(left) = before {
        delta += isize::from(contiguous_edge_has_gap(left, new_index));
    }
    if let Some(right) = after {
        delta += isize::from(contiguous_edge_has_gap(new_index, right));
    }
    if let (Some(left), Some(right)) = (before, after) {
        delta -= isize::from(contiguous_edge_has_gap(left, right));
    }
    delta
}

fn episode_group_cap(budget_tokens: usize) -> usize {
    if budget_tokens <= 3600 {
        8
    } else {
        12
    }
}

fn selected_dialogue_group_count(chosen: &[ChosenSpan]) -> usize {
    let mut groups = std::collections::BTreeSet::new();
    for (_, span, _, _) in chosen {
        if span.session_id.is_some() {
            groups.insert((span.source.as_str(), span.session_id.as_deref()));
        }
    }
    groups.len()
}

/// Exact fixed render cost of adding a contiguous episode batch. Because the
/// final rendered order inside one session is chronological, gap-marker cost
/// is the difference between the gap counts before and after the batch union;
/// filling a hole therefore has a negative information cost exactly as it
/// removes a `...` line.
fn marginal_fixed_render_overhead(
    header_overhead: usize,
    group_already_selected: bool,
    any_group_selected: bool,
    item_overhead: usize,
    gap_marker_delta: isize,
    budget_tokens: usize,
) -> i128 {
    let mut cost = item_overhead as i128;
    if !group_already_selected {
        cost += header_overhead as i128;
        if budget_tokens > 800 && any_group_selected {
            cost += 1;
        }
    }
    if budget_tokens > 800 {
        cost += gap_marker_delta as i128 * estimate_tokens("...\n") as i128;
    }
    cost
}

fn deduct_signed_cost(remaining: &mut usize, cost: i128) {
    *remaining = (*remaining as i128 - cost).clamp(0, usize::MAX as i128) as usize;
}

/// Split ascending, deduplicated record indices into maximal contiguous runs.
fn contiguous_blocks(indices: &[usize]) -> Vec<(usize, usize)> {
    let mut blocks = Vec::new();
    if indices.is_empty() {
        return blocks;
    }
    let mut start = 0;
    for position in 1..=indices.len() {
        if position == indices.len() || indices[position] - indices[position - 1] > 1 {
            blocks.push((indices[start], indices[position - 1]));
            start = position;
        }
    }
    blocks
}

/// Contiguous episode packing for large budgets: after the greedy loop has
/// picked its evidence, dialogue sessions that contributed several turns
/// should render as gap-free episodes instead of isolated turns separated by
/// `...` markers. Pass A closes small intra-session gaps by inserting the
/// complete missing turns; Pass B deepens the strongest episodes with one
/// adjacent wing turn at a time. Every insertion is priced with the exact
/// marginal header/item/gap-marker accounting the greedy loop uses, so the
/// rendered output stays within `budget_tokens`.
struct EpisodePacker<'a> {
    engine: &'a SpanEngine,
    budget_tokens: usize,
    filler_budget: usize,
    chosen: &'a mut Vec<ChosenSpan>,
    group_tokens: &'a mut FastMap<RenderGroupKey, f64>,
    remaining: &'a mut usize,
}

impl EpisodePacker<'_> {
    fn session_groups(&self) -> Vec<(RenderGroupKey, Vec<usize>)> {
        let mut groups: Vec<(RenderGroupKey, Vec<usize>)> = Vec::new();
        for (_, span, _, _) in self.chosen.iter() {
            if span.session_id.is_none() {
                continue;
            }
            let key = (span.source.clone(), span.session_id.clone());
            match groups
                .iter_mut()
                .find(|(group_key, _)| group_key.0 == key.0 && group_key.1 == key.1)
            {
                Some((_, indices)) => indices.push(span.record_index),
                None => groups.push((key, vec![span.record_index])),
            }
        }
        for (_, indices) in &mut groups {
            indices.sort_unstable();
            indices.dedup();
        }
        groups
    }

    fn group_anchor_score(&self, key: &RenderGroupKey) -> f64 {
        self.chosen
            .iter()
            .filter(|(_, span, _, _)| {
                span.source == key.0 && span.session_id.as_deref() == key.1.as_deref()
            })
            .map(|(anchor, _, _, _)| anchor.score)
            .fold(0.0f64, f64::max)
    }

    /// Insert one complete session turn, priced with the exact marginal render
    /// accounting. Returns false when the record does not exist, belongs to a
    /// different session, is already chosen, or exceeds the residual budget.
    /// Short turns render completely; a long turn contributes its budgeted
    /// leading episode window rather than blocking episode continuity.
    fn insert_complete_record(
        &mut self,
        record_index: usize,
        score: f64,
        group: &RenderGroupKey,
    ) -> bool {
        let Some(record) = self.engine.record(record_index) else {
            return false;
        };
        if record.session_id.is_none()
            || record.source != group.0
            || record.session_id.as_deref() != group.1.as_deref()
        {
            return false;
        }
        let whole_tokens = record.estimate_text_tokens(0, record.text.len());
        if whole_tokens == 0 {
            return false;
        }
        if self
            .chosen
            .iter()
            .any(|(_, span, _, _)| span.record_index == record_index)
        {
            return false;
        }
        let anchor = SpanAnchor {
            record_index,
            normalized_start: 0,
            normalized_end: record.normalized.len(),
            score,
            bridge: false,
            adds_query_bytes: false,
        };
        let Some(span) = extract_one(self.engine, anchor, self.filler_budget) else {
            return false;
        };
        let group_key = (record.source.clone(), record.session_id.clone());
        let fixed = exact_marginal_fixed_overhead(
            Some(record),
            &group_key,
            record_index,
            0,
            self.chosen,
            self.budget_tokens,
        );
        let text_tokens = rendered_span_text_tokens(&span, self.budget_tokens);
        let cost = fixed + text_tokens as i128;
        if cost > *self.remaining as i128 {
            return false;
        }
        deduct_signed_cost(self.remaining, cost);
        *self.group_tokens.entry(group_key).or_insert(0.0) += text_tokens as f64;
        self.chosen
            .push((anchor, span, self.filler_budget, text_tokens));
        true
    }

    /// Pass A: bridge selected turns of one session that sit two to three
    /// records apart by inserting every missing turn as a complete record,
    /// turning `turn 10 ... turn 12` into a seamless `[10, 11, 12]` episode.
    /// A gap is only eligible when every intervening record exists in the same
    /// session. Long bridge turns contribute their bounded leading window;
    /// because fills are inserted in ascending order they can never create a
    /// new gap marker.
    fn close_session_gaps(&mut self) {
        loop {
            if *self.remaining <= 20 {
                break;
            }
            let groups = self.session_groups();
            let mut filled = false;
            'gaps: for (key, indices) in &groups {
                for pair in indices.windows(2) {
                    let (left, right) = (pair[0], pair[1]);
                    let gap = right - left;
                    if gap <= 1 || gap > 3 {
                        continue;
                    }
                    let missing: Vec<usize> = (left + 1..right).collect();
                    let eligible = missing.iter().all(|&record_index| {
                        self.engine.record(record_index).is_some_and(|record| {
                            record.session_id.is_some()
                                && record.source == key.0
                                && record.session_id.as_deref() == key.1.as_deref()
                        })
                    });
                    if !eligible {
                        continue;
                    }
                    let score = self.group_anchor_score(key);
                    for record_index in missing {
                        if !self.insert_complete_record(record_index, score, key) {
                            break;
                        }
                        filled = true;
                    }
                    if filled {
                        break 'gaps;
                    }
                }
            }
            if !filled {
                break;
            }
        }
    }

    /// Pass B: deepen the highest-scoring episodes by extending the boundary
    /// of each contiguous block with one adjacent same-session turn, right
    /// wing first, while the residual budget allows it.
    fn deepen_top_episodes(&mut self) {
        loop {
            if *self.remaining <= 40 {
                break;
            }
            let mut groups: Vec<(RenderGroupKey, Vec<usize>, f64)> = self
                .session_groups()
                .into_iter()
                .map(|(key, indices)| {
                    let score = self.group_anchor_score(&key);
                    (key, indices, score)
                })
                .collect();
            groups.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            let mut grew = false;
            for (key, indices, score) in &groups {
                for (min_index, max_index) in contiguous_blocks(indices) {
                    if *self.remaining <= 40 {
                        break;
                    }
                    // Beyond seven turns, only grow right to include a reply.
                    let length = max_index - min_index + 1;
                    let right = max_index + 1;
                    let left = min_index.saturating_sub(1);
                    let candidates = [right, left];
                    let candidates = if length < 7 {
                        &candidates[..]
                    } else if length < 9
                        && self
                            .engine
                            .record(max_index)
                            .is_some_and(|record| record.text.contains('?'))
                    {
                        &candidates[..1]
                    } else {
                        continue;
                    };
                    for &candidate in candidates {
                        if self.insert_complete_record(candidate, *score, key) {
                            grew = true;
                            break;
                        }
                    }
                }
            }
            if !grew {
                break;
            }
        }
    }
}

/// Preserve greedy priority across chronological sorting and final trimming.
/// Dense dialogue has at most one excerpt per record.
#[derive(Default)]
pub(crate) struct DialoguePlan {
    anchors: Vec<SpanAnchor>,
}

impl DialoguePlan {
    pub(crate) fn is_empty(&self) -> bool {
        self.anchors.is_empty()
    }
    pub(crate) fn apply(
        &self,
        engine: &SpanEngine,
        spans: &mut [ExtractedSpan],
        budget: usize,
        slack: usize,
    ) {
        if self.anchors.is_empty() || spans.len() < 2 {
            return;
        }
        let positions: FastMap<_, _> = spans
            .iter()
            .enumerate()
            .map(|(i, span)| (span.record_index, i))
            .collect();
        let mut ranked: Vec<_> = self
            .anchors
            .iter()
            .filter_map(|a| {
                let i = *positions.get(&a.record_index)?;
                Some((*a, i, rendered_span_text_tokens(&spans[i], budget)))
            })
            .collect();
        let protected = ranked.len().div_ceil(3);
        let (leaders, tail) = ranked.split_at_mut(protected);
        let mut saved = slack;
        let mut donors = Vec::new();
        for &(anchor, i, cost) in tail.iter().rev() {
            if saved >= budget / 4 {
                break;
            }
            if cost <= 5 || anchor.adds_query_bytes {
                continue;
            }
            // Snapping to word boundaries can undershoot the minimum.
            // Retry with a wider window before giving up on this turn.
            for limit in [6, 8] {
                let Some(shorter) = extract_one(engine, anchor, limit) else {
                    continue;
                };
                let reduced = rendered_span_text_tokens(&shorter, budget);
                if (5..cost).contains(&reduced) {
                    saved += cost - reduced;
                    donors.push((i, cost - reduced, shorter));
                    break;
                }
            }
        }
        // Use spare capacity and saved body tokens. Headers, separators, verdicts and
        // state diffs remain unchanged, including when the context was full.
        leaders.sort_by(|a, b| {
            b.0.score
                .total_cmp(&a.0.score)
                .then(a.0.record_index.cmp(&b.0.record_index))
        });
        for &(anchor, i, cost) in leaders.iter() {
            if saved < 4 {
                break;
            }
            let limit = (cost + saved).min(48);
            if limit <= cost {
                continue;
            }
            let Some(wider) = extract_one(engine, anchor, limit) else {
                continue;
            };
            let new_cost = rendered_span_text_tokens(&wider, budget);
            if new_cost > cost && new_cost - cost <= saved {
                spans[i] = wider;
                saved -= new_cost - cost;
            }
        }
        // Leave unneeded donors intact, preferring higher-ranked turns.
        for (i, delta, shorter) in donors.into_iter().rev() {
            if saved >= delta {
                saved -= delta;
            } else {
                spans[i] = shorter;
            }
        }
    }
}

pub fn extract_spans(
    engine: &SpanEngine,
    anchors: &[SpanAnchor],
    budget_tokens: usize,
) -> Vec<ExtractedSpan> {
    let mut plan = DialoguePlan::default();
    let mut spans =
        extract_spans_with_budgets(engine, anchors, budget_tokens, budget_tokens, &mut plan);
    plan.apply(engine, &mut spans, budget_tokens, 0);
    spans
}

pub(crate) fn extract_spans_with_budgets(
    engine: &SpanEngine,
    anchors: &[SpanAnchor],
    budget_tokens: usize,
    spend_tokens: usize,
    plan: &mut DialoguePlan,
) -> Vec<ExtractedSpan> {
    if budget_tokens == 0 || anchors.is_empty() {
        return Vec::new();
    }

    // Keep the strongest focus for each record. Several direct, bridge, and
    // neighborhood anchors can point at the same turn/file; their evidence is
    // unioned here rather than spending budget on duplicate excerpts. Two foci
    // of one long record stay separate when their windows cannot overlap.
    //
    // Records whose normalized text is byte-identical are one piece of
    // evidence, not several: pick the highest-scoring twin (earliest record on
    // a tie) before focus merging so duplicated log lines cannot crowd out
    // distinct evidence whatever order the anchors arrive in.
    let mut representative: FastMap<&str, (f64, usize, bool)> = FastMap::default();
    for anchor in anchors {
        if anchor.score <= 0.0 {
            continue;
        }
        let Some(record) = engine.record(anchor.record_index) else {
            continue;
        };
        let entry = representative.entry(record.normalized.as_str()).or_insert((
            anchor.score,
            anchor.record_index,
            anchor.adds_query_bytes,
        ));
        entry.2 |= anchor.adds_query_bytes;
        if anchor.score > entry.0 || (anchor.score == entry.0 && anchor.record_index < entry.1) {
            entry.0 = anchor.score;
            entry.1 = anchor.record_index;
        }
    }
    let mut unique: Vec<SpanAnchor> = Vec::new();
    for anchor in anchors {
        if anchor.score <= 0.0 {
            continue;
        }
        let Some(record) = engine.record(anchor.record_index) else {
            continue;
        };
        let Some((_, representative_index, representative_adds)) =
            representative.get(record.normalized.as_str())
        else {
            continue;
        };
        if *representative_index != anchor.record_index {
            continue;
        }
        let mut effective_anchor = *anchor;
        effective_anchor.adds_query_bytes |= *representative_adds;
        let anchor = &effective_anchor;
        let any_focus = anchor.normalized_start == 0 && anchor.normalized_end <= 1;
        let dialogue_turn = record.session_id.is_some();
        let existing = unique.iter().position(|old| {
            old.record_index == anchor.record_index
                && (dialogue_turn
                    || any_focus
                    || (old.normalized_start == 0 && old.normalized_end <= 1)
                    || (old.normalized_start < anchor.normalized_end
                        && anchor.normalized_start < old.normalized_end))
        });
        if let Some(position) = existing {
            let old = &mut unique[position];
            let old_any_focus = old.normalized_start == 0 && old.normalized_end <= 1;
            let merged_adds_query_bytes = old.adds_query_bytes || anchor.adds_query_bytes;
            let direct_replaces_bridge = !anchor.bridge && old.bridge;
            let bridge_over_direct = anchor.bridge && !old.bridge;
            let focus_replaces_empty = old_any_focus && !any_focus;
            let merged_score = old.score.max(anchor.score);
            if direct_replaces_bridge
                || focus_replaces_empty
                || (!bridge_over_direct
                    && (anchor.score > old.score
                        || (anchor.score == old.score
                            && anchor.normalized_start < old.normalized_start)))
            {
                *old = *anchor;
            }
            old.score = merged_score;
            old.adds_query_bytes = merged_adds_query_bytes;
        } else {
            unique.push(*anchor);
        }
    }
    if unique.is_empty() {
        return Vec::new();
    }

    let mut duplicate_order: Vec<usize> = (0..unique.len()).collect();
    duplicate_order.sort_by(|&a, &b| {
        unique[b]
            .score
            .total_cmp(&unique[a].score)
            .then(unique[a].record_index.cmp(&unique[b].record_index))
    });
    let mut suppressed = vec![false; unique.len()];
    let mut kept: Vec<usize> = Vec::new();
    for index in duplicate_order {
        let anchor = unique[index];
        let mut duplicate = false;
        if !anchor.adds_query_bytes {
            if let Some(record) = engine.record(anchor.record_index) {
                let anchor_focus = if anchor.normalized_start == 0 && anchor.normalized_end <= 1 {
                    (0, record.normalized.len())
                } else {
                    (anchor.normalized_start, anchor.normalized_end)
                };
                for &other_index in &kept {
                    let other = unique[other_index];
                    let Some(other_record) = engine.record(other.record_index) else {
                        continue;
                    };
                    if !same_record_context(record, other_record) {
                        continue;
                    }
                    let other_focus = if other.normalized_start == 0 && other.normalized_end <= 1 {
                        (0, other_record.normalized.len())
                    } else {
                        (other.normalized_start, other.normalized_end)
                    };
                    if near_duplicate_focus_windows(record, anchor_focus, other_record, other_focus)
                    {
                        duplicate = true;
                        break;
                    }
                }
            }
        }
        if duplicate {
            suppressed[index] = true;
        } else {
            kept.push(index);
        }
    }
    if suppressed.iter().any(|suppressed| *suppressed) {
        unique = unique
            .into_iter()
            .enumerate()
            .filter_map(|(index, anchor)| (!suppressed[index]).then_some(anchor))
            .collect();
    }
    if unique.is_empty() {
        return Vec::new();
    }

    let mut anchor_record_indices: Vec<usize> =
        unique.iter().map(|anchor| anchor.record_index).collect();
    anchor_record_indices.sort_unstable();
    anchor_record_indices.dedup();
    let mut anchor_record_lengths: Vec<usize> = anchor_record_indices
        .iter()
        .filter_map(|&record_index| engine.record(record_index))
        .map(|record| record.text.len())
        .collect();
    anchor_record_lengths.sort_unstable();
    let median_anchor_record_len = anchor_record_lengths
        .get(anchor_record_lengths.len() / 2)
        .copied()
        .unwrap_or(0);
    let long_file_corpus = median_anchor_record_len > 2000;
    let long_file_tight = budget_tokens <= 800 && long_file_corpus;
    let dense_anchors = unique.len() >= 24;
    let compact_body = if budget_tokens <= 800 {
        if long_file_tight {
            (budget_tokens / 10).clamp(24, 55)
        } else if dense_anchors {
            14
        } else {
            18
        }
    } else if dense_anchors {
        32
    } else {
        96
    };
    let expanded_body = if budget_tokens <= 800 {
        if long_file_tight {
            55
        } else if dense_anchors {
            32
        } else {
            42
        }
    } else if dense_anchors {
        64
    } else {
        256
    };
    let many_anchors = unique.len() >= 12;
    let tight_direct_body = std::env::var("SPANMDL_TUNE_TIGHT_DIRECT_BODY")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(if budget_tokens >= TIGHT_DIALOGUE_COHERENT_MIN_BUDGET {
            if dense_anchors && budget_tokens <= 800 {
                12
            } else {
                TIGHT_DIALOGUE_DIRECT_BODY_TOKENS
            }
        } else {
            compact_body
        });
    let body_costs: Vec<usize> = unique
        .iter()
        .map(|anchor| {
            let nonascii_copy = engine
                .record(anchor.record_index)
                .and_then(|record| {
                    record
                        .normalized
                        .get(anchor.normalized_start..anchor.normalized_end)
                })
                .is_some_and(|text| !text.is_ascii());
            let record = engine.record(anchor.record_index);
            let record_len = record.map_or(0, |record| record.text.len());
            let exact_focus = !(anchor.normalized_start == 0 && anchor.normalized_end <= 1);
            let focus_len = anchor
                .normalized_end
                .saturating_sub(anchor.normalized_start);
            let informative_focus = exact_focus && (focus_len >= 4 || nonascii_copy);
            let tight_direct_dialogue = budget_tokens <= 800
                && !anchor.bridge
                && informative_focus
                && record.is_some_and(|record| record.session_id.is_some());
            let long_dialogue_turn = budget_tokens <= 800 && many_anchors && record_len > 256;
            let long_record = record_len > 512;
            let nominal_body = if tight_direct_dialogue {
                tight_direct_body
            } else if budget_tokens <= 800 && nonascii_copy {
                24
            } else if long_file_tight {
                compact_body
            } else if long_dialogue_turn {
                8
            } else if budget_tokens <= 800 && long_record {
                12
            } else {
                compact_body
            };
            let whole_record_tokens =
                record.map(|record| record.estimate_text_tokens(0, record.text.len()));
            if tight_direct_dialogue {
                whole_record_tokens
                    .filter(|tokens| *tokens <= tight_direct_body)
                    .unwrap_or(tight_direct_body)
                    .max(1)
            } else if budget_tokens > 800
                && whole_record_tokens.is_some_and(|tokens| tokens <= expanded_body)
            {
                whole_record_tokens.unwrap_or(0).max(1)
            } else if let Some(whole_tokens) = whole_record_tokens {
                nominal_body.min(whole_tokens).max(1)
            } else {
                nominal_body
            }
        })
        .collect();
    let gamma = 0.45;
    let mut remaining = spend_tokens.min(budget_tokens);
    let mut used = vec![false; unique.len()];
    let mut chosen: Vec<(SpanAnchor, ExtractedSpan, usize, usize)> = Vec::new();
    let group_keys: Vec<RenderGroupKey> = unique
        .iter()
        .map(|anchor| anchor_group_key(engine, anchor))
        .collect();
    // A rendered header carries a timestamp only when every span of the group
    // agrees on one; resolving that here keeps the packing cost of each group
    // equal to the header `compose_rendered` will actually print.
    let mut group_labels: FastMap<RenderGroupKey, Option<String>> = FastMap::default();
    for (index, key) in group_keys.iter().enumerate() {
        let label = engine
            .record(unique[index].record_index)
            .and_then(|record| record.timestamp_label.clone());
        match group_labels.get_mut(key) {
            Some(entry) => {
                if entry.as_ref() != label.as_ref() {
                    *entry = None;
                }
            }
            None => {
                group_labels.insert(key.clone(), label);
            }
        }
    }
    let label_counts = count_group_labels(group_labels.values());
    let group_header_overheads: Vec<usize> = group_keys
        .iter()
        .map(|key| {
            render_header_overhead(
                key,
                group_labels.get(key).and_then(|label| label.as_deref()),
                budget_tokens,
                &label_counts,
            )
        })
        .collect();
    let mut group_tokens: FastMap<RenderGroupKey, f64> = FastMap::default();
    let mut direct_contexts: std::collections::HashSet<(Option<String>, String)> =
        std::collections::HashSet::new();
    for anchor in unique.iter().filter(|anchor| !anchor.bridge) {
        if let Some(record) = engine.record(anchor.record_index) {
            direct_contexts.insert((record.session_id.clone(), record.source.clone()));
        }
    }
    let corroborated_bridge_posterior = std::env::var("SPANMDL_TUNE_CORROBORATED_POSTERIOR")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.60);
    let independent_bridge_posterior = std::env::var("SPANMDL_TUNE_INDEPENDENT_POSTERIOR")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.20);
    let posterior_scales: Vec<f64> = unique
        .iter()
        .map(|anchor| {
            if budget_tokens <= 800
                || !anchor.bridge
                || engine
                    .record(anchor.record_index)
                    .is_none_or(|record| record.session_id.is_none())
            {
                1.0
            } else {
                let context_corroborated =
                    engine.record(anchor.record_index).is_some_and(|record| {
                        direct_contexts
                            .contains(&(record.session_id.clone(), record.source.clone()))
                    });
                if context_corroborated {
                    corroborated_bridge_posterior
                } else {
                    independent_bridge_posterior
                }
            }
        })
        .collect();

    let tune_f64 = |name: &str, default: f64| {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .unwrap_or(default)
    };
    let gamma = tune_f64("SPANMDL_TUNE_GAMMA", gamma);
    let high_group_share = tune_f64("SPANMDL_TUNE_GROUP_SHARE", 0.5);
    let group_power = tune_f64("SPANMDL_TUNE_GROUP_POWER", 1.35);
    let direct_boost = tune_f64("SPANMDL_TUNE_DIRECT_BOOST", 1.0);
    let bridge_scale = tune_f64("SPANMDL_TUNE_BRIDGE_SCALE", 1.0);
    let focus_boost = tune_f64("SPANMDL_TUNE_FOCUS_BOOST", 1.0);
    let adds_boost = tune_f64("SPANMDL_TUNE_ADDS_BOOST", 1.0);
    let episode_boost = tune_f64(
        "SPANMDL_TUNE_EPISODE_BOOST",
        if budget_tokens > 800 { 1.35 } else { 1.0 },
    );
    let adjacent_boost = tune_f64(
        "SPANMDL_TUNE_ADJACENT_BOOST",
        if budget_tokens > 800 { 1.45 } else { 1.0 },
    );
    // Evidence comes first. At dialogue scale, the greedy pass spends most of
    // the budget on the highest-information anchors using the original
    // single-evidence knapsack; a bounded reserve is then reserved for turning
    // those anchors into seamless local episodes. This avoids the failure mode
    // of episode-first packing, where five contextual turns around one noisy
    // anchor crowd out independent evidence in another session.
    let max_dialogue_groups = std::env::var("SPANMDL_TUNE_MAX_GROUPS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or_else(|| episode_group_cap(budget_tokens));
    let episode_mode = budget_tokens > 800
        && unique.iter().any(|anchor| {
            engine
                .record(anchor.record_index)
                .is_some_and(|record| record.session_id.is_some())
        });
    let strongest_score = unique
        .iter()
        .map(|anchor| anchor.score)
        .fold(0.0f64, f64::max);
    let tight_dialogue = (TIGHT_DIALOGUE_COHERENT_MIN_BUDGET..=800).contains(&budget_tokens)
        && dense_anchors
        && group_keys.iter().all(|key| key.1.is_some());
    let episode_reserve_tokens = if episode_mode {
        let fraction = tune_f64("SPANMDL_TUNE_EPISODE_RESERVE", 0.10).clamp(0.0, 0.40);
        ((spend_tokens.min(budget_tokens)) as f64 * fraction) as usize
    } else {
        0
    };
    loop {
        if episode_reserve_tokens > 0 && remaining <= episode_reserve_tokens {
            break;
        }
        // The set of selected groups cannot change during this scan.
        let at_group_cap = budget_tokens > 800
            && group_tokens.keys().filter(|key| key.1.is_some()).count() >= max_dialogue_groups;
        let mut best: Option<(usize, f64)> = None;
        for (index, anchor) in unique.iter().enumerate() {
            if used[index] {
                continue;
            }
            let past_group_cap = at_group_cap
                && group_keys[index].1.is_some()
                && !group_tokens.contains_key(&group_keys[index]);
            let breadth_exempt = anchor.score >= 0.30 * strongest_score
                || (!anchor.bridge && anchor.adds_query_bytes);
            if past_group_cap && !breadth_exempt {
                continue;
            }
            let fixed_cost = exact_marginal_fixed_overhead(
                engine.record(anchor.record_index),
                &group_keys[index],
                anchor.record_index,
                group_header_overheads[index],
                &chosen,
                budget_tokens,
            );
            let cost = fixed_cost + body_costs[index] as i128;
            if cost <= 0 || cost > remaining as i128 {
                continue;
            }
            let cost = cost as usize;
            let source_tokens = group_tokens.get(&group_keys[index]).copied().unwrap_or(0.0);
            let group_share = if budget_tokens > 800 && group_keys[index].1.is_some() {
                high_group_share
            } else {
                0.22
            };
            let saturation_scale = (group_share * budget_tokens as f64).max(90.0);
            let saturation = 1.0 / (1.0 + (source_tokens / saturation_scale).powf(group_power));
            let class_scale = if anchor.bridge {
                bridge_scale
            } else {
                direct_boost
            };
            let exact_focus = !(anchor.normalized_start == 0 && anchor.normalized_end <= 1);
            let focus_scale = if exact_focus { focus_boost } else { 1.0 };
            let adds_scale = if anchor.adds_query_bytes {
                adds_boost
            } else {
                1.0
            };
            let group_already_selected = group_tokens.contains_key(&group_keys[index]);
            let episode_scale = if group_already_selected {
                episode_boost
            } else {
                1.0
            };
            let adjacent_scale = if adjacent_boost != 1.0
                && engine.record(anchor.record_index).is_some_and(|record| {
                    chosen.iter().any(|(chosen_anchor, _, _, _)| {
                        anchor.record_index != chosen_anchor.record_index
                            && anchor.record_index.abs_diff(chosen_anchor.record_index) <= 2
                            && engine.record(chosen_anchor.record_index).is_some_and(
                                |chosen_record| same_record_context(record, chosen_record),
                            )
                    })
                }) {
                adjacent_boost
            } else {
                1.0
            };
            let priority = anchor.score
                * posterior_scales[index]
                * saturation
                * class_scale
                * focus_scale
                * adds_scale
                * episode_scale
                * adjacent_scale
                / (cost as f64).powf(gamma);
            let replace = best.is_none_or(|(best_index, best_priority)| {
                priority > best_priority
                    || (priority == best_priority
                        && unique[best_index].record_index > anchor.record_index)
            });
            if replace {
                best = Some((index, priority));
            }
        }
        let Some((index, _)) = best else { break };
        used[index] = true;
        let anchor = unique[index];
        let fixed = exact_marginal_fixed_overhead(
            engine.record(anchor.record_index),
            &group_keys[index],
            anchor.record_index,
            group_header_overheads[index],
            &chosen,
            budget_tokens,
        );
        let available = remaining as i128 - fixed;
        if available <= 0 {
            continue;
        }
        let allocation = body_costs[index].min(usize::try_from(available).unwrap_or(usize::MAX));
        let Some(span) = extract_one(engine, anchor, allocation) else {
            continue;
        };
        if chosen.iter().any(|(_, existing, _, _)| {
            existing.record_index == span.record_index
                && span.byte_start < existing.byte_end
                && existing.byte_start < span.byte_end
        }) {
            continue;
        }
        let text_tokens = rendered_span_text_tokens(&span, budget_tokens);
        let cost = text_tokens as i128 + fixed;
        if cost >= 0 && cost <= remaining as i128 {
            deduct_signed_cost(&mut remaining, cost);
            *group_tokens.entry(group_keys[index].clone()).or_insert(0.0) += text_tokens as f64;
            chosen.push((anchor, span, allocation, text_tokens));
        }
        if budget_tokens <= 800 && remaining <= render_item_overhead(budget_tokens) + 5 {
            break;
        }
    }

    if std::env::var_os("SPANMDL_DEBUG_EXTRACT").is_some() {
        println!(
            "greedy chosen={} remaining={} dialogue_groups={}",
            chosen.len(),
            remaining,
            selected_dialogue_group_count(&chosen)
        );
        for (position, (anchor, span, _, text_tokens)) in chosen.iter().enumerate() {
            println!(
                "pick {position} id={} score={:.3} tokens={} bridge={} adds={} focus={}..{}",
                engine
                    .record(span.record_index)
                    .map(|record| record.id.as_str())
                    .unwrap_or("?"),
                anchor.score,
                text_tokens,
                anchor.bridge,
                anchor.adds_query_bytes,
                anchor.normalized_start,
                anchor.normalized_end
            );
        }
    }

    // Contiguous episode packing (large budgets only): close intra-session
    // gaps and deepen the strongest episodes before per-span widening runs.
    // Both passes spend only residual budget that widening would otherwise
    // spread across already-selected windows.
    if budget_tokens > 800 {
        let mut packer = EpisodePacker {
            engine,
            budget_tokens,
            filler_budget: expanded_body,
            chosen: &mut chosen,
            group_tokens: &mut group_tokens,
            remaining: &mut remaining,
        };
        packer.close_session_gaps();
        packer.deepen_top_episodes();
    }

    // Spend leftover budget where the greedy compression order says it is most
    // valuable: widen already-selected contiguous line/sentence windows. This
    // uses the residual budget instead of imposing an artificial span-count cap.
    let tight_budget = budget_tokens <= 800;
    let tight_widened_cap = if long_file_tight { expanded_body } else { 24 };
    for pass in 0..2 {
        if tight_budget && remaining < 8 {
            break;
        }
        let mut grew = false;
        let order: Vec<usize> = {
            let mut order: Vec<_> = (0..chosen.len()).collect();
            order.sort_by(|&a, &b| {
                chosen[b]
                    .1
                    .score
                    .total_cmp(&chosen[a].1.score)
                    .then(chosen[a].1.record_index.cmp(&chosen[b].1.record_index))
            });
            order
        };
        for position in order {
            let minimum_remaining = 8;
            if remaining < minimum_remaining {
                break;
            }
            let (anchor, allocation, old_text_tokens) = {
                let entry = &chosen[position];
                (entry.0, entry.2, entry.3)
            };
            let widened_cap = if tight_budget
                && engine
                    .record(anchor.record_index)
                    .is_some_and(|record| record.session_id.is_some())
            {
                expanded_body
            } else if tight_budget {
                tight_widened_cap
            } else if budget_tokens > 800
                && engine
                    .record(anchor.record_index)
                    .is_some_and(|record| record.session_id.is_some())
            {
                engine
                    .record(anchor.record_index)
                    .map(|record| record.estimate_text_tokens(0, record.text.len()).max(1))
                    .unwrap_or(expanded_body)
            } else {
                expanded_body
            };
            if allocation >= widened_cap {
                continue;
            }
            let fixed = engine
                .record(anchor.record_index)
                .map(|record| render_item_overhead_for_record(record, budget_tokens))
                .unwrap_or_else(|| render_item_overhead(budget_tokens));
            let target = widened_cap.min(allocation.saturating_add(remaining / (2 - pass)));
            if target <= allocation {
                continue;
            }
            if let Some(new_span) = extract_one(engine, anchor, target) {
                let new_text_tokens = rendered_span_text_tokens(&new_span, budget_tokens);
                let old_cost = old_text_tokens + fixed;
                let new_cost = new_text_tokens + fixed;
                if new_cost > old_cost && new_cost - old_cost <= remaining {
                    remaining -= new_cost - old_cost;
                    chosen[position] = (anchor, new_span, target, new_text_tokens);
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }

    if tight_dialogue {
        plan.anchors = chosen.iter().map(|entry| entry.0).collect();
    }
    let mut spans: Vec<_> = chosen.into_iter().map(|(_, span, _, _)| span).collect();
    sort_spans_for_render(&mut spans);
    spans
}

fn extracted_group_key(span: &ExtractedSpan) -> (String, Option<String>) {
    (span.source.clone(), span.session_id.clone())
}

/// Order spans exactly as they will be rendered: groups appear in the stream
/// order of their first selected record, and spans inside each group remain in
/// ascending stream order. Retrieval scores decide *what* is selected, never
/// the chronology of evidence once selected.
pub fn sort_spans_for_render(spans: &mut [ExtractedSpan]) {
    let mut group_order: std::collections::BTreeMap<(String, Option<String>), usize> =
        std::collections::BTreeMap::new();
    for span in spans.iter() {
        let key = extracted_group_key(span);
        group_order
            .entry(key)
            .and_modify(|order| *order = (*order).min(span.record_index))
            .or_insert(span.record_index);
    }
    spans.sort_by(|a, b| {
        let key_a = extracted_group_key(a);
        let key_b = extracted_group_key(b);
        if key_a != key_b {
            let group_a = group_order.get(&key_a).copied().unwrap_or(usize::MAX);
            let group_b = group_order.get(&key_b).copied().unwrap_or(usize::MAX);
            return group_a.cmp(&group_b).then_with(|| key_a.cmp(&key_b));
        }
        a.record_index
            .cmp(&b.record_index)
            .then(a.byte_start.cmp(&b.byte_start))
            .then(a.byte_end.cmp(&b.byte_end))
            .then(a.record_id.cmp(&b.record_id))
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::RecordInput;

    #[test]
    fn bigram_filter_keeps_exact_matches_at_the_cutoff_and_hash_collisions() {
        let left = "abcdefghijklmnopqrstu";
        let right = "abcdefghijklmnopqrXYZ";
        assert_eq!(character_bigram_overlap(left, right), 0.85);
        assert!(may_share_bigrams(left, right, 0.85));
        assert!(!may_share_bigrams("aaaa", "bbbb", 0.85));
        // Adding 128 to each scalar preserves its bucket but not the bigram.
        let collision = "áááá";
        assert!(may_share_bigrams("aaaa", collision, 0.85));
        assert_eq!(character_bigram_overlap("aaaa", collision), 0.0);
        for text in ["会話の記録です。", "🦀🦀🦀abc", "abaababababab", "éé"] {
            for (end, _) in text.char_indices().skip(2) {
                assert!(may_share_bigrams(&text[..end], text, 0.85));
            }
        }
    }

    #[test]
    fn dense_dialogue_widens_leading_evidence_without_losing_turns() {
        let mut engine = SpanEngine::new();
        let mut anchors = Vec::new();
        for index in 0..48 {
            let session = format!("s{index}");
            engine.append_record(RecordInput {
                id: format!("t{index}"),
                source: format!("conversation/{session}"),
                session_id: Some(session),
                timestamp_epoch: None,
                timestamp_label: None,
                text: format!("user: The shipment will arrive at the station on Friday near platform seven, gate {index}."),
            });
            let start = engine.records[index].normalized.find("shipment").unwrap();
            anchors.push(SpanAnchor {
                record_index: index,
                normalized_start: start,
                normalized_end: start + "shipment".len(),
                score: 100.0 - index as f64,
                bridge: false,
                adds_query_bytes: index == 0,
            });
        }
        let spans = extract_spans(&engine, &anchors, 500);
        let first = &spans[0];
        assert!(first.text.contains("Friday"), "{}", first.text);
        assert!(spans.len() >= 24);
        let mut cost = 0;
        for span in &spans {
            let record = &engine.records[span.record_index];
            assert_eq!(span.text, record.text[span.byte_start..span.byte_end]);
            assert!(span.text.contains("shipment"));
            cost += estimate_tokens(&render_group_header(
                &span.source,
                span.session_id.as_deref(),
                None,
                true,
            ));
            cost += rendered_span_text_tokens(span, 500) + 1;
        }
        assert!(cost <= 500, "spent {cost}");
        let mut plan = DialoguePlan::default();
        let mut original = extract_spans_with_budgets(&engine, &anchors, 500, 500, &mut plan);
        let ids =
            |items: &[ExtractedSpan]| items.iter().map(|s| s.record_index).collect::<Vec<_>>();
        assert_eq!(ids(&spans), ids(&original));
        assert!(first.text.len() > original[0].text.len());

        // With every turn protected, only measured render slack can fund growth.
        let mut protected = DialoguePlan {
            anchors: plan.anchors.clone(),
        };
        for anchor in &mut protected.anchors {
            anchor.adds_query_bytes = true;
        }
        let mut funded = original.clone();
        protected.apply(&engine, &mut funded, 500, 0);
        assert_eq!(funded[0].text, original[0].text);
        protected.apply(&engine, &mut funded, 500, 24);
        assert_eq!(ids(&funded), ids(&original));
        assert!(funded[0].text.contains("Friday"));
        let mut spent = 0;
        for (before, after) in original.iter().zip(&funded) {
            let old = rendered_span_text_tokens(before, 500);
            let new = rendered_span_text_tokens(after, 500);
            assert!(new >= old);
            spent += new - old;
        }
        assert!((1..=24).contains(&spent));

        // Simulate a verdict or state diff displacing several excerpts.
        // Reallocation must work on surviving IDs, not stale vector indices.
        original.retain(|span| span.record_index % 3 != 0);
        let retained = ids(&original);
        let body_cost = |items: &[ExtractedSpan]| {
            items
                .iter()
                .map(|s| rendered_span_text_tokens(s, 500))
                .sum::<usize>()
        };
        let initial = body_cost(&original);
        plan.apply(&engine, &mut original, 500, 0);
        assert_eq!(ids(&original), retained);
        assert!(body_cost(&original) <= initial);
        assert!(original[0].text.contains("Friday"));
    }

    #[test]
    fn maximum_budget_selects_and_packs_session_evidence() {
        let mut engine = SpanEngine::new();
        let turns = [
            "alpha rareneedlezero ordinary context",
            "middle bridge turn without the query terms",
            "omega rareneedletwo ordinary context",
        ];
        for (index, text) in turns.iter().enumerate() {
            engine.append_record(RecordInput {
                id: format!("turn{index}"),
                source: "memory/S-max".into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some("S-max".into()),
                text: (*text).into(),
            });
        }
        let focus = |record_index: usize, needle: &str| {
            let position = engine.records[record_index]
                .normalized
                .find(needle)
                .unwrap();
            SpanAnchor {
                record_index,
                normalized_start: position,
                normalized_end: position + needle.len(),
                score: 2.0,
                bridge: false,
                adds_query_bytes: true,
            }
        };
        let spans = extract_spans(
            &engine,
            &[focus(0, "rareneedlezero"), focus(2, "rareneedletwo")],
            usize::MAX,
        );
        assert!(
            spans
                .iter()
                .any(|span| span.text.contains("rareneedlezero")),
            "maximum budget dropped the first evidence span: {spans:?}"
        );
        assert!(
            spans.iter().any(|span| span.text.contains("rareneedletwo")),
            "maximum budget dropped the second evidence span: {spans:?}"
        );
        let mut indices: Vec<usize> = spans.iter().map(|span| span.record_index).collect();
        indices.sort_unstable();
        indices.dedup();
        assert_eq!(
            indices,
            vec![0, 1, 2],
            "maximum budget did not pack the session gap"
        );
    }

    #[test]
    fn line_densities_recompute_after_model_changes() {
        let mut engine = SpanEngine::new();
        engine.append_record(RecordInput {
            id: "target".into(),
            source: "s".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: "zzzzzzzzzz\nfocus Zebraxylophone\naaaaaaaaaa".into(),
        });
        let before = line_densities(&engine, &engine.records[0]).as_ref().clone();
        engine.append_record(RecordInput {
            id: "filler".into(),
            source: "s".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: "zzzzzzzzzz zzzzzzzzzz zzzzzzzzzz zzzzzzzzzz".into(),
        });
        let after = line_densities(&engine, &engine.records[0]);
        assert_ne!(before, *after);
    }

    #[test]
    fn a_timestamp_can_replace_a_session_tag_only_when_unique() {
        let label = Some("2024-03-02 17:19".to_owned());
        let unique = count_group_labels([&label].into_iter());
        let shared = count_group_labels([&label, &label].into_iter());
        assert_eq!(
            render_evidence_header("memory/S1", Some("S1"), label.as_deref(), false, &unique),
            "[2024-03-02 17:19]\n"
        );
        assert_eq!(
            render_evidence_header("memory/S1", Some("S1"), label.as_deref(), false, &shared),
            "[S1 | 2024-03-02 17:19]\n"
        );
    }

    #[test]
    fn compact_group_tags_preserve_recognizable_basenames() {
        for (source, session, expected) in [
            ("src/packer.rs", None, "packer.rs"),
            ("src/mdl.rs", None, "mdl.rs"),
            ("memory/S1", Some("S1"), "S1"),
            ("memory/s12", Some("s12"), "s12"),
            ("docs/README.ja.md", None, "README.ja.md"),
        ] {
            let tag = compact_group_tag(source, session);
            assert_eq!(tag, expected, "unexpected tag for {source}");
            assert!(
                estimate_tokens(&tag) <= COMPACT_HEADER_TOKEN_CAP,
                "tag {tag:?} exceeds compact header cap"
            );
        }
        assert_ne!(compact_group_tag("docs/README.ja.md", None), "Rjm");
    }

    #[test]
    fn tight_budget_window_prefers_token_clean_boundaries() {
        let mut engine = SpanEngine::new();
        let text = "alpha beta gamma delta serial QX-9317 omega epsilon zeta";
        engine.append_record(RecordInput {
            id: "r".into(),
            source: "s".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: text.into(),
        });
        let pos = engine.records[0].normalized.find("qx-9317").unwrap();
        let span = extract_one(
            &engine,
            SpanAnchor {
                record_index: 0,
                normalized_start: pos,
                normalized_end: pos + "qx-9317".len(),
                score: 1.0,
                bridge: false,
                adds_query_bytes: true,
            },
            12,
        )
        .unwrap();
        let start_prev = text[..span.byte_start].chars().last();
        let end_next = text[span.byte_end..].chars().next();
        let start_clean = span.byte_start == 0
            || start_prev.is_some_and(|c| c.is_whitespace() || c.is_ascii_punctuation());
        let end_clean = span.byte_end == text.len()
            || end_next.is_none()
            || end_next.is_some_and(|c| c.is_whitespace() || c.is_ascii_punctuation());
        assert!(start_clean, "mid-word start in {:?}", span.text);
        assert!(end_clean, "mid-word end in {:?}", span.text);
        assert!(estimate_tokens(&span.text) <= 12);
        assert!(text.contains(&span.text));
    }

    #[test]
    fn session_gap_filling_bridges_turns_into_contiguous_episode() {
        let mut engine = SpanEngine::new();
        let turns = [
            "Alice: morning, anything new on the planning front?",
            "Alice: the comet launch is scheduled for may 5th",
            "Bob: great, I will send the comet launch invites",
            "Alice: remember to book the comet launch venue too",
            "Alice: on another note, my holiday photos are ready",
        ];
        for (index, text) in turns.iter().enumerate() {
            engine.append_record(RecordInput {
                id: format!("turn{index}"),
                source: "corpus/S3".into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some("S3".into()),
                text: (*text).into(),
            });
        }
        let budget = 3250;
        let focus = |record_index: usize| {
            let needle = "comet launch";
            let position = engine.records[record_index]
                .normalized
                .find(needle)
                .unwrap();
            SpanAnchor {
                record_index,
                normalized_start: position,
                normalized_end: position + needle.len(),
                score: 1.0,
                bridge: false,
                adds_query_bytes: true,
            }
        };
        let spans = extract_spans(&engine, &[focus(1), focus(3)], budget);

        let mut session_indices: Vec<usize> = spans
            .iter()
            .filter(|span| span.session_id.as_deref() == Some("S3"))
            .map(|span| span.record_index)
            .collect();
        session_indices.sort_unstable();
        session_indices.dedup();
        // The unanchored middle turn is bridged in and both adjacent wing
        // turns deepen the episode, so the session renders as one block.
        assert_eq!(session_indices, vec![0, 1, 2, 3, 4]);
        let bridged = spans
            .iter()
            .find(|span| span.record_index == 2)
            .expect("gap-filled turn missing");
        assert_eq!(bridged.text, turns[2]);

        // `compose_rendered` emits `...` exactly when consecutive spans of a
        // session sit more than one record apart: no such pair may remain.
        for pair in session_indices.windows(2) {
            assert_eq!(pair[1] - pair[0], 1, "a gap marker would be rendered");
        }

        // The rendered episode (header plus one line per turn) must stay
        // within the requested budget.
        let no_label: Option<String> = None;
        let header = render_evidence_header(
            "corpus/S3",
            Some("S3"),
            None,
            false,
            &count_group_labels([&no_label].into_iter()),
        );
        let mut rendered = header;
        for index in session_indices {
            let span = spans
                .iter()
                .find(|span| span.record_index == index)
                .expect("selected span");
            rendered.push_str(&span.text);
            rendered.push('\n');
        }
        assert!(!rendered.contains("..."));
        assert!(estimate_tokens(&rendered) <= budget);
    }

    #[test]
    fn near_duplicate_log_windows_with_distinct_timestamps_are_suppressed() {
        let mut engine = SpanEngine::new();
        let texts = [
            "[2024-01-01 10:00] error NX-4411: flux capacitor calibration failed",
            "[2024-02-03 12:00] error NX-4411: flux capacitor calibration failed",
        ];
        for (index, text) in texts.iter().enumerate() {
            engine.append_record(RecordInput {
                id: format!("dup{index}"),
                source: "memory/logs".into(),
                timestamp_epoch: Some(index as i64),
                timestamp_label: None,
                session_id: Some("logs".into()),
                text: (*text).into(),
            });
        }
        let anchors: Vec<_> = (0..texts.len())
            .map(|record_index| {
                let pos = engine.records[record_index]
                    .normalized
                    .find("error nx-4411")
                    .unwrap();
                SpanAnchor {
                    record_index,
                    normalized_start: pos,
                    normalized_end: pos + "error nx-4411".len(),
                    score: 10.0 - record_index as f64,
                    bridge: false,
                    adds_query_bytes: false,
                }
            })
            .collect();
        let spans = extract_spans(&engine, &anchors, 300);
        let duplicates = spans
            .iter()
            .filter(|span| span.text.contains("flux capacitor calibration failed"))
            .count();
        assert!(
            duplicates <= 1,
            "near-duplicate timestamped logs were not suppressed: {spans:?}"
        );
    }

    #[test]
    fn near_duplicate_suppression_preserves_prefix_fork_state_values() {
        let mut engine = SpanEngine::new();
        let texts = [
            "service_port = 8080\nworker_count = 4",
            "service_port = 9090\nworker_count = 4",
        ];
        for (index, text) in texts.iter().enumerate() {
            engine.append_record(RecordInput {
                id: format!("cfg{index}"),
                source: "memory/config".into(),
                timestamp_epoch: Some(index as i64 + 1),
                timestamp_label: None,
                session_id: Some(format!("cfg{index}")),
                text: (*text).into(),
            });
        }
        let anchors: Vec<_> = (0..texts.len())
            .map(|record_index| {
                let pos = engine.records[record_index]
                    .normalized
                    .find("service_port")
                    .unwrap();
                SpanAnchor {
                    record_index,
                    normalized_start: pos,
                    normalized_end: pos + "service_port".len(),
                    score: 10.0 - record_index as f64,
                    bridge: false,
                    adds_query_bytes: false,
                }
            })
            .collect();
        let spans = extract_spans(&engine, &anchors, 300);
        for needle in ["8080", "9090"] {
            assert!(
                spans.iter().any(|span| span.text.contains(needle)),
                "state value {needle} was incorrectly suppressed: {spans:?}"
            );
        }
    }

    #[test]
    fn extraction_is_verbatim_and_bounded() {
        let mut engine = SpanEngine::new();
        engine.append_record(RecordInput {
            id: "r".into(),
            source: "s".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: "hello world. rare Zebraxylophone token. goodbye.".into(),
        });
        let pos = engine.records[0].normalized.find("zebraxylophone").unwrap();
        let spans = extract_spans(
            &engine,
            &[SpanAnchor {
                record_index: 0,
                normalized_start: pos,
                normalized_end: pos + "zebraxylophone".len(),
                score: 1.0,
                bridge: false,
                adds_query_bytes: true,
            }],
            60,
        );
        assert_eq!(spans.len(), 1);
        assert!(engine.records[0].text.contains(&spans[0].text));
        assert!(estimate_tokens(&spans[0].text) <= 120);
    }

    #[test]
    fn single_long_sentence_is_strictly_trimmed_to_tight_budget() {
        let before = (0..40)
            .map(|index| format!("filler{index:02}"))
            .collect::<Vec<_>>()
            .join(" ");
        let after = (40..80)
            .map(|index| format!("filler{index:02}"))
            .collect::<Vec<_>>()
            .join(" ");
        let text = format!("{before} qxneedle {after}");
        let mut engine = SpanEngine::new();
        engine.append_record(RecordInput {
            id: "long-sentence".into(),
            source: "s".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: text.clone(),
        });
        let pos = engine.records[0].normalized.find("qxneedle").unwrap();
        let span = extract_one(
            &engine,
            SpanAnchor {
                record_index: 0,
                normalized_start: pos,
                normalized_end: pos + "qxneedle".len(),
                score: 1.0,
                bridge: false,
                adds_query_bytes: true,
            },
            10,
        )
        .expect("long sentence should still yield a tight focus span");
        assert!(
            estimate_tokens(&span.text) <= 10,
            "span exceeded budget: tokens={} text={:?}",
            estimate_tokens(&span.text),
            span.text
        );
        assert!(text.contains(&span.text), "span was not verbatim");
        assert!(
            span.text.contains("qxneedle"),
            "span lost its match focus: {:?}",
            span.text
        );
        assert!(
            span.byte_start == 0
                || text[..span.byte_start]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_whitespace),
            "span starts inside a word at {}: {:?}",
            span.byte_start,
            span.text
        );
        assert!(
            span.byte_end == text.len()
                || text[span.byte_end..]
                    .chars()
                    .next()
                    .is_some_and(char::is_whitespace),
            "span ends inside a word at {}: {:?}",
            span.byte_end,
            span.text
        );
    }

    #[test]
    fn multi_source_dialogue_tight_budget_keeps_turns_coherent() {
        let mut engine = SpanEngine::new();
        let mut anchors = Vec::new();
        for session in 0..12usize {
            let text = format!(
                "short dialogue turn with ordinary context and needleevidence{session:02} inside"
            );
            engine.append_record(RecordInput {
                id: format!("turn{session}"),
                source: format!("dialogue/S{session}"),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some(format!("S{session}")),
                text,
            });
            let needle = format!("needleevidence{session:02}");
            let pos = engine.records[session].normalized.find(&needle).unwrap();
            anchors.push(SpanAnchor {
                record_index: session,
                normalized_start: pos,
                normalized_end: pos + needle.len(),
                score: 10.0 - session as f64 * 0.1,
                bridge: false,
                adds_query_bytes: true,
            });
        }
        let spans = extract_spans(&engine, &anchors, 500);
        assert!(
            spans.len() >= 10,
            "dialogue spans were treated like wide codebase files: {spans:?}"
        );
        for span in &spans {
            assert_eq!(
                span.text, engine.records[span.record_index].text,
                "short dialogue turn was fragmented: {:?}",
                span.text
            );
        }
    }

    #[test]
    fn multi_file_tight_budget_keeps_file_spans_crisp() {
        let mut engine = SpanEngine::new();
        let mut anchors = Vec::new();
        for file in 0..5usize {
            let padding = (0..180)
                .map(|index| format!("plain{index:02}"))
                .collect::<Vec<_>>()
                .join(" ");
            let text = format!("{padding} needlefile{file} {padding}");
            engine.append_record(RecordInput {
                id: format!("file{file}"),
                source: format!("src/file{file}.rs"),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: None,
                text,
            });
            let normalized = format!("needlefile{file}");
            let pos = engine.records[file].normalized.find(&normalized).unwrap();
            anchors.push(SpanAnchor {
                record_index: file,
                normalized_start: pos,
                normalized_end: pos + normalized.len(),
                score: 10.0 - file as f64,
                bridge: false,
                adds_query_bytes: true,
            });
        }
        let spans = extract_spans(&engine, &anchors, 500);
        assert!(
            spans.len() >= 4,
            "multi-file query did not inspect enough distinct files: {spans:?}"
        );
        for span in &spans {
            assert!(
                estimate_tokens(&span.text) <= 55,
                "multi-file span exceeded crisp cap: tokens={} text={:?}",
                estimate_tokens(&span.text),
                span.text
            );
            assert!(engine.records[span.record_index].text.contains(&span.text));
        }
    }

    #[test]
    fn utf8_multibyte_focus_boundaries_never_panic() {
        for token_budget in [10, 500] {
            let mut engine = SpanEngine::new();
            let text =
                "プロジェクト設定の更新手順を説明します。詳細な手順はここに記録されています。";
            engine.append_record(RecordInput {
                id: format!("ja-{token_budget}"),
                source: "docs/ja".into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: None,
                text: text.into(),
            });
            let anchor = SpanAnchor {
                record_index: 0,
                normalized_start: 0,
                normalized_end: 1,
                score: 1.0,
                bridge: false,
                adds_query_bytes: true,
            };
            let span = extract_one(&engine, anchor, token_budget)
                .expect("multibyte focus should produce a span");
            assert!(text.is_char_boundary(span.byte_start));
            assert!(text.is_char_boundary(span.byte_end));
            assert!(span.text.starts_with('プ'));
            assert!(text.contains(&span.text));

            let spans = extract_spans(&engine, &[anchor], token_budget);
            if token_budget == 500 {
                assert!(!spans.is_empty());
            }
            for span in spans {
                assert!(text.is_char_boundary(span.byte_start));
                assert!(text.is_char_boundary(span.byte_end));
                assert!(text.contains(&span.text));
            }
        }
    }

    #[test]
    fn standard_budget_extracts_complete_dialogue_turns_in_chronological_order() {
        let mut engine = SpanEngine::new();
        let mut anchors = Vec::new();
        let mut expected_texts = Vec::new();
        for step in 0..3usize {
            for (session, speaker) in [("S1", "Alice"), ("S2", "Sam")] {
                let record_index = engine.records.len();
                let needle = format!("turnneedle{record_index}");
                let text = format!(
                    "{speaker}: the {needle} fact is explained in a complete sentence with enough surrounding context to read naturally."
                );
                assert!(
                    estimate_tokens(&text) <= 120,
                    "test turn exceeds the intended size: {text:?}"
                );
                engine.append_record(RecordInput {
                    id: format!("{session}:{}", step + 1),
                    source: format!("memory/{session}"),
                    timestamp_epoch: Some(record_index as i64),
                    timestamp_label: None,
                    session_id: Some(session.into()),
                    text: text.clone(),
                });
                expected_texts.push(text);
                let normalized_needle = needle.to_lowercase();
                let pos = engine.records[record_index]
                    .normalized
                    .find(&normalized_needle)
                    .unwrap();
                anchors.push(SpanAnchor {
                    record_index,
                    normalized_start: pos,
                    normalized_end: pos + normalized_needle.len(),
                    score: 20.0 - record_index as f64,
                    bridge: false,
                    adds_query_bytes: true,
                });
            }
        }

        let spans = extract_spans(&engine, &anchors, 2500);
        assert_eq!(
            spans.len(),
            expected_texts.len(),
            "missing turns: {spans:?}"
        );
        for span in &spans {
            let record = &engine.records[span.record_index];
            assert_eq!(
                (span.byte_start, span.byte_end),
                (0, record.text.len()),
                "turn was shredded: {:?} from {:?}",
                span.text,
                record.text
            );
            assert_eq!(span.text, expected_texts[span.record_index]);
            assert!(
                span.text.starts_with("Alice:") || span.text.starts_with("Sam:"),
                "speaker prefix missing: {:?}",
                span.text
            );
        }
        let order: Vec<_> = spans.iter().map(|span| span.record_index).collect();
        assert_eq!(
            order,
            vec![0, 2, 4, 1, 3, 5],
            "groups or within-group turns are not in stream order: {order:?}"
        );
    }

    #[test]
    fn render_order_is_chronological_not_score_ordered() {
        fn span(
            record_index: usize,
            session: &str,
            byte_start: usize,
            score: f64,
        ) -> ExtractedSpan {
            ExtractedSpan {
                record_id: format!("{session}:{record_index}"),
                source: format!("memory/{session}"),
                session_id: Some(session.into()),
                timestamp_epoch: None,
                timestamp_label: None,
                record_index,
                line_start: 1,
                line_end: 1,
                byte_start,
                byte_end: byte_start + 4,
                text: "text".into(),
                score,
                bridge: false,
            }
        }
        let mut spans = vec![
            span(8, "S2", 30, 100.0),
            span(1, "S1", 40, 1.0),
            span(3, "S1", 10, 90.0),
            span(2, "S1", 20, 50.0),
        ];
        sort_spans_for_render(&mut spans);
        let order: Vec<_> = spans
            .iter()
            .map(|span| (span.session_id.as_deref().unwrap(), span.record_index))
            .collect();
        assert_eq!(
            order,
            vec![("S1", 1), ("S1", 2), ("S1", 3), ("S2", 8)],
            "render order is not grouped chronology: {order:?}"
        );
    }

    #[test]
    fn dialogue_turn_is_not_split_into_duplicate_spans() {
        let text = format!(
            "Alice: qxalpha opens the turn. {} qxomega closes it.",
            "plain filler context ".repeat(24)
        );
        let mut engine = SpanEngine::new();
        engine.append_record(RecordInput {
            id: "turn-1".into(),
            source: "memory/S1".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: Some("S1".into()),
            text: text.clone(),
        });
        let first = engine.records[0].normalized.find("qxalpha").unwrap();
        let second = engine.records[0].normalized.find("qxomega").unwrap();
        let spans = extract_spans(
            &engine,
            &[
                SpanAnchor {
                    record_index: 0,
                    normalized_start: first,
                    normalized_end: first + "qxalpha".len(),
                    score: 5.0,
                    bridge: false,
                    adds_query_bytes: true,
                },
                SpanAnchor {
                    record_index: 0,
                    normalized_start: second,
                    normalized_end: second + "qxomega".len(),
                    score: 4.0,
                    bridge: false,
                    adds_query_bytes: false,
                },
            ],
            500,
        );
        assert_eq!(
            spans.len(),
            1,
            "one dialogue turn consumed multiple render slots: {spans:?}"
        );
    }

    #[test]
    fn large_budget_dialogue_anchor_expands_to_one_contiguous_episode() {
        let mut engine = SpanEngine::new();
        for turn in 0..6usize {
            engine.append_record(RecordInput {
                id: format!("S1:{turn}"),
                source: "memory/S1".into(),
                timestamp_epoch: Some(turn as i64),
                timestamp_label: None,
                session_id: Some("S1".into()),
                text: format!(
                    "Alice: turn {turn} carries ordinary dialogue context and a little detail."
                ),
            });
        }
        let pos = engine.records[2].normalized.find("turn 2").unwrap();
        let anchor = SpanAnchor {
            record_index: 2,
            normalized_start: pos,
            normalized_end: pos + "turn 2".len(),
            score: 10.0,
            bridge: false,
            adds_query_bytes: true,
        };
        let spans = extract_spans(&engine, &[anchor], 1200);
        let mut indices: Vec<usize> = spans.iter().map(|span| span.record_index).collect();
        indices.sort_unstable();
        assert!(
            indices.len() >= 3,
            "top dialogue anchor did not expand into a local episode: {indices:?}"
        );
        assert!(indices.contains(&2), "episode lost its anchor: {indices:?}");
        let width = indices.last().unwrap() - indices[0] + 1;
        assert_eq!(
            width,
            indices.len(),
            "episode is not contiguous: {indices:?}"
        );

        let tight = extract_spans(&engine, &[anchor], 500);
        assert_eq!(
            tight.len(),
            1,
            "tight budgets must not pay episode-expansion cost: {tight:?}"
        );
    }

    #[test]
    fn boundary_questions_extend_an_episode_through_the_reply() {
        for (questions, expected_len) in [(6..6, 7), (6..7, 8), (6..12, 9)] {
            let mut engine = SpanEngine::new();
            for turn in 0..12 {
                let ending = if questions.contains(&turn) {
                    "? That might make a difference."
                } else {
                    "."
                };
                engine.append_record(RecordInput {
                    id: format!("S1:{turn}"),
                    source: "memory/S1".into(),
                    timestamp_epoch: None,
                    timestamp_label: None,
                    session_id: Some("S1".into()),
                    text: format!("Dialogue turn {turn}{ending}"),
                });
            }
            let anchor = SpanAnchor {
                record_index: 0,
                normalized_start: 0,
                normalized_end: 1,
                score: 10.0,
                bridge: false,
                adds_query_bytes: true,
            };
            let mut indices: Vec<_> = extract_spans(&engine, &[anchor], 1200)
                .iter()
                .map(|span| span.record_index)
                .collect();
            indices.sort_unstable();
            assert_eq!(indices, (0..expected_len).collect::<Vec<_>>());
        }
    }

    #[test]
    fn large_budget_dialogue_bridges_one_and_two_turn_gaps() {
        let mut engine = SpanEngine::new();
        for turn in 0..6usize {
            engine.append_record(RecordInput {
                id: format!("S1:{turn}"),
                source: "memory/S1".into(),
                timestamp_epoch: Some(turn as i64),
                timestamp_label: None,
                session_id: Some("S1".into()),
                text: format!(
                    "Alice: turn {turn} carries ordinary dialogue context and a little detail."
                ),
            });
        }
        let anchors = [1usize, 4]
            .into_iter()
            .map(|record_index| {
                let needle = format!("turn {record_index}");
                let pos = engine.records[record_index]
                    .normalized
                    .find(&needle)
                    .unwrap();
                SpanAnchor {
                    record_index,
                    normalized_start: pos,
                    normalized_end: pos + needle.len(),
                    score: 10.0,
                    bridge: false,
                    adds_query_bytes: true,
                }
            })
            .collect::<Vec<_>>();
        let spans = extract_spans(&engine, &anchors, 1200);
        let indices: Vec<usize> = spans.iter().map(|span| span.record_index).collect();
        for missing in 1..=4usize {
            assert!(
                indices.contains(&missing),
                "bridge turn {missing} missing from contiguous episode: {indices:?}"
            );
        }
    }

    #[test]
    fn large_budget_dialogue_query_evidence_can_exceed_session_cap() {
        let mut engine = SpanEngine::new();
        let mut anchors = Vec::new();
        for session in 0..12usize {
            let record_index = engine.records.len();
            let text = format!("Alice: compact turn needle{session} evidence.");
            engine.append_record(RecordInput {
                id: format!("S{session}:0"),
                source: format!("memory/S{session}"),
                timestamp_epoch: Some(session as i64),
                timestamp_label: None,
                session_id: Some(format!("S{session}")),
                text,
            });
            let needle = format!("needle{session}");
            let pos = engine.records[record_index]
                .normalized
                .find(&needle)
                .unwrap();
            anchors.push(SpanAnchor {
                record_index,
                normalized_start: pos,
                normalized_end: pos + needle.len(),
                score: if session == 0 { 10.0 } else { 1.0 },
                bridge: false,
                adds_query_bytes: true,
            });
        }
        let spans = extract_spans(&engine, &anchors, 3000);
        let sessions: std::collections::BTreeSet<_> = spans
            .iter()
            .filter_map(|span| span.session_id.as_deref())
            .collect();
        assert!(
            sessions.len() > 8,
            "query-bearing multi-hop evidence remained capped at eight sessions: {sessions:?}"
        );
    }

    #[test]
    fn tight_dialogue_window_prefers_informative_completion_after_focus() {
        let text = concat!(
            "user: I need to update records before the end of the week. ",
            "By the way, I just recently changed my login name, ",
            "and my old name was zxqsmith, but now it's winterfield."
        );
        let mut engine = SpanEngine::new();
        engine.append_record(RecordInput {
            id: "turn".into(),
            source: "memory/S1".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: Some("S1".into()),
            text: text.into(),
        });
        let pos = engine.records[0].normalized.find("login name").unwrap();
        let spans = extract_spans(
            &engine,
            &[SpanAnchor {
                record_index: 0,
                normalized_start: pos,
                normalized_end: pos + "login name".len(),
                score: 5.0,
                bridge: false,
                adds_query_bytes: true,
            }],
            500,
        );
        assert_eq!(spans.len(), 1, "expected one merged turn span: {spans:?}");
        assert!(
            spans[0].text.contains("login name"),
            "window lost its focus: {:?}",
            spans[0].text
        );
        assert!(
            spans[0].text.contains("zxqsmith"),
            "window did not extend to the informative clause completion: {:?}",
            spans[0].text
        );
        assert!(text.contains(&spans[0].text));
    }

    #[test]
    fn tight_dialogue_window_preserves_unicode_focus_boundaries() {
        let text = "ユーザー: 私はログイン名を変えました、旧名は花子です、今は違います。";
        let mut engine = SpanEngine::new();
        engine.append_record(RecordInput {
            id: "turn".into(),
            source: "memory/S1".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: Some("S1".into()),
            text: text.into(),
        });
        let pos = engine.records[0].normalized.find("ログイン名").unwrap();
        let spans = extract_spans(
            &engine,
            &[SpanAnchor {
                record_index: 0,
                normalized_start: pos,
                normalized_end: pos + "ログイン名".len(),
                score: 5.0,
                bridge: false,
                adds_query_bytes: true,
            }],
            500,
        );
        assert_eq!(spans.len(), 1, "expected one unicode turn span: {spans:?}");
        assert!(spans[0].text.contains("ログイン名"));
        assert!(text.contains(&spans[0].text));
    }

    #[test]
    fn direct_dialogue_anchor_survives_bridge_merge() {
        for reverse in [false, true] {
            let text = "Alice: qxintro starts a long turn with ordinary filler context, while qxanswer carries the specific fact at the end.";
            let mut engine = SpanEngine::new();
            engine.append_record(RecordInput {
                id: "turn".into(),
                source: "memory/S1".into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some("S1".into()),
                text: text.into(),
            });
            let intro = engine.records[0].normalized.find("qxintro").unwrap();
            let answer = engine.records[0].normalized.find("qxanswer").unwrap();
            let mut anchors = vec![
                SpanAnchor {
                    record_index: 0,
                    normalized_start: intro,
                    normalized_end: intro + "qxintro".len(),
                    score: 100.0,
                    bridge: true,
                    adds_query_bytes: false,
                },
                SpanAnchor {
                    record_index: 0,
                    normalized_start: answer,
                    normalized_end: answer + "qxanswer".len(),
                    score: 1.0,
                    bridge: false,
                    adds_query_bytes: true,
                },
            ];
            if reverse {
                anchors.reverse();
            }
            let spans = extract_spans(&engine, &anchors, 500);
            assert_eq!(spans.len(), 1, "turn produced duplicate spans: {spans:?}");
            assert!(
                spans[0].text.contains("qxanswer"),
                "bridge focus overwrote direct evidence (reverse={reverse}): {:?}",
                spans[0].text
            );
        }
    }

    #[test]
    fn tight_dialogue_rendering_grounds_relative_dates_when_budget_allows() {
        let span = ExtractedSpan {
            record_index: 0,
            record_id: "S1:1".into(),
            source: "memory/S1".into(),
            session_id: Some("S1".into()),
            timestamp_epoch: None,
            timestamp_label: Some("1:56 pm on 8 May, 2023".into()),
            line_start: 1,
            line_end: 1,
            byte_start: 0,
            byte_end: 23,
            text: "I went there yesterday.".into(),
            score: 1.0,
            bridge: false,
        };
        assert!(rendered_span_text(&span, 500).contains("[7 May 2023]"));
        assert!(!rendered_span_text(&span, 60).contains("[7 May 2023]"));
    }

    #[test]
    fn attribution_prefix_survives_when_sentence_window_has_budget() {
        let text = concat!(
            "Alice: the opening notes explain the surrounding context clearly. ",
            "The qxneedle fact is here. ",
            "Then a long trailing discussion adds plain filler words beyond the available window."
        );
        let mut engine = SpanEngine::new();
        engine.append_record(RecordInput {
            id: "turn".into(),
            source: "memory/S1".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: Some("S1".into()),
            text: text.into(),
        });
        let pos = engine.records[0].normalized.find("qxneedle").unwrap();
        let span = extract_one(
            &engine,
            SpanAnchor {
                record_index: 0,
                normalized_start: pos,
                normalized_end: pos + "qxneedle".len(),
                score: 5.0,
                bridge: false,
                adds_query_bytes: true,
            },
            34,
        )
        .expect("attributed turn should produce a span");
        assert!(
            span.text.starts_with("Alice:"),
            "speaker attribution was dropped: {:?}",
            span.text
        );
        assert!(span.text.contains("qxneedle"));
        assert!(text.contains(&span.text));
    }

    #[test]
    fn twenty_four_short_conversations_retain_all_answers_at_budget_800() {
        let mut engine = SpanEngine::new();
        let mut anchors = Vec::new();
        for i in 0..24 {
            let text = format!(
                "Alice: Office {i}? Bob: Office {i} is on floor {}.",
                100 + i
            );
            let record_index = engine.append_record(RecordInput {
                id: format!("conv-{i}"),
                source: format!("memory/S{i}"),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some(format!("S{i}")),
                text,
            });
            let pos = engine.records[record_index]
                .normalized
                .find("office")
                .unwrap();
            anchors.push(SpanAnchor {
                record_index,
                normalized_start: pos,
                normalized_end: pos + "office".len(),
                score: 5.0,
                bridge: false,
                adds_query_bytes: true,
            });
        }
        let spans = extract_spans(&engine, &anchors, 800);
        assert_eq!(
            spans.len(),
            24,
            "expected all 24 conversations to be retained"
        );
        for i in 0..24 {
            let expected = format!("floor {}", 100 + i);
            assert!(
                spans.iter().any(|span| span.text.contains(&expected)),
                "missing answer {expected:?} in extracted spans"
            );
        }
    }

    #[test]
    fn short_single_document_not_excluded_at_budget_92() {
        let mut engine = SpanEngine::new();
        let record_index = engine.append_record(RecordInput {
            id: "doc-0".into(),
            source: "notes/zebra.md".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: "Zebraxylophone".into(),
        });
        let pos = engine.records[record_index]
            .normalized
            .find("zebraxylophone")
            .unwrap();
        let anchors = vec![SpanAnchor {
            record_index,
            normalized_start: pos,
            normalized_end: pos + "zebraxylophone".len(),
            score: 5.0,
            bridge: false,
            adds_query_bytes: true,
        }];
        let spans = extract_spans(&engine, &anchors, 92);
        assert_eq!(spans.len(), 1, "expected short document to be retained");
        assert!(spans[0].text.contains("Zebraxylophone"));
    }
}
