use crate::model::{estimate_tokens, normalize_text, Record, SpanEngine};
use serde::Serialize;

#[derive(Clone, Copy, Debug)]
pub struct SpanAnchor {
    pub record_index: usize,
    pub normalized_start: usize,
    pub normalized_end: usize,
    pub score: f64,
    pub bridge: bool,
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

fn line_density(engine: &SpanEngine, record: &Record, line: usize) -> f64 {
    let (start, end) = line_bounds(record, line);
    let text = &record.text[start..end];
    if text.trim().is_empty() {
        return 0.0;
    }
    let normalized = normalize_text(text);
    let bits = engine.model.bits_for_normalized(&normalized.text);
    let sum: f32 = bits.iter().sum();
    f64::from(sum) / text.len().max(1) as f64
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

fn bounded_sentence_window(
    text: &str,
    start: usize,
    end: usize,
    focus: usize,
    token_budget: usize,
) -> (usize, usize) {
    if estimate_tokens(&text[start..end]) <= token_budget {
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
        if focus >= pair[0] && focus < pair[1] {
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
            if estimate_tokens(&text[current_start..candidate]) <= token_budget {
                right += 1;
                grew = true;
            }
        }
        if !grew && left > 0 {
            let candidate = edges[left - 1];
            if estimate_tokens(&text[candidate..edges[right]]) <= token_budget {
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
    if best_start >= best_end || estimate_tokens(&text[best_start..best_end]) > token_budget {
        let width_bytes = token_budget.saturating_mul(4).max(24);
        let mut raw_start = focus.saturating_sub(width_bytes / 2);
        let raw_end = (raw_start + width_bytes).min(text.len());
        raw_start = raw_end.saturating_sub(width_bytes);
        best_start = char_floor(text, raw_start.max(start));
        best_end = char_ceil(text, raw_end.min(end));
        while best_end > best_start + 1
            && estimate_tokens(&text[best_start..best_end]) > token_budget
        {
            let excess = estimate_tokens(&text[best_start..best_end]) - token_budget;
            let trim = (excess * 4).max(1);
            if focus - best_start > best_end - focus {
                best_start = char_ceil(text, (best_start + trim).min(focus));
            } else {
                best_end = char_floor(text, best_end.saturating_sub(trim).max(focus + 1));
            }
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
    let focus = original_start.min(record.text.len());
    let start_line = line_index_at(record, original_start);
    let end_line = line_index_at(record, original_end.saturating_sub(1).max(original_start));
    let mut left = start_line;
    let mut right = end_line;

    loop {
        let mut best: Option<(usize, bool, f64)> = None;
        if left > 0 {
            best = Some((left - 1, true, line_density(engine, record, left - 1)));
        }
        if right + 1 < record.line_starts.len() {
            let density = line_density(engine, record, right + 1);
            let replace = best.is_none_or(|(_, _, best_density)| density > best_density);
            if replace {
                best = Some((right + 1, false, density));
            }
        }
        let Some((line, before, _)) = best else { break };
        let (candidate_left, candidate_right) = if before { (line, right) } else { (left, line) };
        let (byte_start, _) = line_bounds(record, candidate_left);
        let (_, byte_end) = line_bounds(record, candidate_right);
        if estimate_tokens(&record.text[byte_start..byte_end]) > token_budget {
            break;
        }
        left = candidate_left;
        right = candidate_right;
    }

    let (mut byte_start, mut byte_end) =
        (line_bounds(record, left).0, line_bounds(record, right).1);
    if estimate_tokens(&record.text[byte_start..byte_end]) > token_budget {
        let outer_start = byte_start;
        let outer_end = byte_end;
        let fitted =
            bounded_sentence_window(&record.text, outer_start, outer_end, focus, token_budget);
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

pub fn extract_spans(
    engine: &SpanEngine,
    anchors: &[SpanAnchor],
    budget_tokens: usize,
) -> Vec<ExtractedSpan> {
    let mut usable = budget_tokens.saturating_mul(82) / 100;
    let mut spans = Vec::new();
    let cap = if budget_tokens <= 800 { 120 } else { 420 };
    let total = anchors.len().max(1);
    for (index, anchor) in anchors.iter().copied().take(12).enumerate() {
        let remaining_slots = (total - index).max(1);
        let allocation = (usable / remaining_slots).min(cap).max(24);
        if let Some(span) = extract_one(engine, anchor, allocation) {
            let cost = estimate_tokens(&span.text) + 14;
            if cost <= usable || spans.is_empty() {
                usable = usable.saturating_sub(cost);
                spans.push(span);
            }
        }
    }

    spans.sort_by(|a, b| {
        a.record_id
            .cmp(&b.record_id)
            .then(a.byte_start.cmp(&b.byte_start))
            .then(b.score.total_cmp(&a.score))
    });
    let mut merged: Vec<ExtractedSpan> = Vec::new();
    for span in spans {
        if let Some(last) = merged.last_mut() {
            if last.record_index == span.record_index && span.byte_start <= last.byte_end {
                if span.byte_end > last.byte_end {
                    last.byte_end = span.byte_end;
                    let record = &engine.records[last.record_index];
                    last.text = record.text[last.byte_start..last.byte_end]
                        .trim()
                        .to_owned();
                    last.line_end = record.line_number_at(last.byte_end.saturating_sub(1));
                    last.score += span.score;
                    last.bridge |= span.bridge;
                }
                continue;
            }
        }
        merged.push(span);
    }
    merged.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(a.record_id.cmp(&b.record_id))
            .then(a.byte_start.cmp(&b.byte_start))
    });
    merged.truncate(10);
    merged
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::RecordInput;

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
            }],
            60,
        );
        assert_eq!(spans.len(), 1);
        assert!(engine.records[0].text.contains(&spans[0].text));
        assert!(estimate_tokens(&spans[0].text) <= 120);
    }
}
