use crate::model::{
    estimate_tokens, normalize_text, same_record_context, FastMap, Record, SpanEngine,
};
use serde::Serialize;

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
    character_bigram_overlap(left, right) >= 0.85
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

fn bounded_sentence_window(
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
        header.push_str(source);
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

fn render_header_overhead(
    group_key: &RenderGroupKey,
    label: Option<&str>,
    budget_tokens: usize,
) -> usize {
    let header = render_group_header(
        &group_key.0,
        group_key.1.as_deref(),
        label,
        compact_header_enabled(budget_tokens),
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

fn fixed_render_overhead(
    header_overhead: usize,
    group_already_selected: bool,
    budget_tokens: usize,
) -> usize {
    render_item_overhead(budget_tokens)
        + if group_already_selected {
            0
        } else {
            header_overhead
        }
}

pub fn extract_spans(
    engine: &SpanEngine,
    anchors: &[SpanAnchor],
    budget_tokens: usize,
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
        let existing = unique.iter().position(|old| {
            old.record_index == anchor.record_index
                && (any_focus
                    || (old.normalized_start == 0 && old.normalized_end <= 1)
                    || (old.normalized_start < anchor.normalized_end
                        && anchor.normalized_start < old.normalized_end))
        });
        if let Some(position) = existing {
            let old = &mut unique[position];
            let old_any_focus = old.normalized_start == 0 && old.normalized_end <= 1;
            let merged_adds_query_bytes = old.adds_query_bytes || anchor.adds_query_bytes;
            if anchor.score > old.score
                || (anchor.score == old.score && anchor.normalized_start < old.normalized_start)
                || (old_any_focus && !any_focus)
            {
                *old = *anchor;
            }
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
    let compact_body = if budget_tokens <= 800 {
        if long_file_tight {
            (budget_tokens / 10).clamp(24, 55)
        } else {
            10
        }
    } else {
        96
    };
    let expanded_body = if budget_tokens <= 800 {
        if long_file_tight {
            55
        } else {
            40
        }
    } else {
        256
    };
    let many_anchors = unique.len() >= 12;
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
            let record_len = engine
                .record(anchor.record_index)
                .map(|record| record.text.len())
                .unwrap_or(0);
            let long_dialogue_turn = budget_tokens <= 800 && many_anchors && record_len > 256;
            let long_record = record_len > 512;
            if budget_tokens <= 800 && nonascii_copy {
                24
            } else if long_file_tight {
                compact_body
            } else if long_dialogue_turn {
                8
            } else if budget_tokens <= 800 && long_record {
                12
            } else {
                compact_body
            }
        })
        .collect();
    let gamma = 0.45f64;
    let mut remaining = budget_tokens;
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
    let group_header_overheads: Vec<usize> = group_keys
        .iter()
        .map(|key| {
            render_header_overhead(
                key,
                group_labels.get(key).and_then(|label| label.as_deref()),
                budget_tokens,
            )
        })
        .collect();
    let mut group_tokens: FastMap<RenderGroupKey, f64> = FastMap::default();

    loop {
        let mut best: Option<(usize, f64)> = None;
        for (index, anchor) in unique.iter().enumerate() {
            if used[index] {
                continue;
            }
            let cost = fixed_render_overhead(
                group_header_overheads[index],
                group_tokens.contains_key(&group_keys[index]),
                budget_tokens,
            ) + body_costs[index];
            if cost > remaining {
                continue;
            }
            let source_tokens = group_tokens.get(&group_keys[index]).copied().unwrap_or(0.0);
            let saturation_scale = (0.22 * budget_tokens as f64).max(90.0);
            let saturation = 1.0 / (1.0 + (source_tokens / saturation_scale).powf(1.35));
            let priority = anchor.score * saturation / (cost as f64).powf(gamma);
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
        let fixed = fixed_render_overhead(
            group_header_overheads[index],
            group_tokens.contains_key(&group_keys[index]),
            budget_tokens,
        );
        if remaining <= fixed + 3 {
            break;
        }
        let allocation = body_costs[index].min(remaining - fixed);
        if allocation < 4 {
            break;
        }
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
        let text_tokens = estimate_tokens(&span.text);
        let cost = text_tokens + fixed;
        if cost <= remaining {
            remaining -= cost;
            *group_tokens.entry(group_keys[index].clone()).or_insert(0.0) += text_tokens as f64;
            chosen.push((anchor, span, allocation, text_tokens));
        }
        if remaining <= render_item_overhead(budget_tokens) + 5 {
            break;
        }
    }

    // Spend leftover budget where the greedy compression order says it is most
    // valuable: widen already-selected contiguous line/sentence windows. This
    // uses the residual budget instead of imposing an artificial span-count cap.
    let tight_budget = budget_tokens <= 800;
    let tight_widened_cap = if long_file_tight { expanded_body } else { 14 };
    for pass in 0..2 {
        if tight_budget && remaining < 40 {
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
            let minimum_remaining = if tight_budget { 40 } else { 8 };
            if remaining < minimum_remaining {
                break;
            }
            let (anchor, allocation, old_text_tokens) = {
                let entry = &chosen[position];
                (entry.0, entry.2, entry.3)
            };
            let widened_cap = if tight_budget {
                tight_widened_cap
            } else {
                expanded_body
            };
            if allocation >= widened_cap {
                continue;
            }
            let fixed = render_item_overhead(budget_tokens);
            let target = widened_cap.min(allocation + remaining / (2 - pass));
            if target <= allocation {
                continue;
            }
            if let Some(new_span) = extract_one(engine, anchor, target) {
                let new_text_tokens = estimate_tokens(&new_span.text);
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

    let mut spans: Vec<_> = chosen.into_iter().map(|(_, span, _, _)| span).collect();
    sort_spans_for_render(&mut spans);
    spans
}

fn extracted_group_key(span: &ExtractedSpan) -> (String, Option<String>) {
    (span.source.clone(), span.session_id.clone())
}

/// Order spans exactly as they will be rendered: strongest session/source
/// groups first, with every same-group span contiguous inside that group.
pub fn sort_spans_for_render(spans: &mut [ExtractedSpan]) {
    let mut group_scores: std::collections::BTreeMap<(String, Option<String>), f64> =
        std::collections::BTreeMap::new();
    for span in spans.iter() {
        let key = extracted_group_key(span);
        group_scores
            .entry(key)
            .and_modify(|score| *score = score.max(span.score))
            .or_insert(span.score);
    }
    spans.sort_by(|a, b| {
        let key_a = extracted_group_key(a);
        let key_b = extracted_group_key(b);
        if key_a != key_b {
            let group_a = group_scores.get(&key_a).copied().unwrap_or(0.0);
            let group_b = group_scores.get(&key_b).copied().unwrap_or(0.0);
            return group_b.total_cmp(&group_a).then_with(|| key_a.cmp(&key_b));
        }
        b.score
            .total_cmp(&a.score)
            .then(a.record_id.cmp(&b.record_id))
            .then(a.byte_start.cmp(&b.byte_start))
            .then(a.byte_end.cmp(&b.byte_end))
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::RecordInput;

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
    fn multi_source_dialogue_tight_budget_keeps_spans_dense() {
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
            assert!(
                estimate_tokens(&span.text) <= 14,
                "dialogue span exceeded tight widened cap: tokens={} text={:?}",
                estimate_tokens(&span.text),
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
}
