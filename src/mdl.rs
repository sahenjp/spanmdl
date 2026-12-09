use crate::abstain::{evaluate_abstention, AbstentionReport};
use crate::fork::{detect_state_diffs, StateDiff};
use crate::model::{estimate_tokens, normalize_text, seed_key, FastMap, SpanEngine};
use crate::span::{extract_spans, ExtractedSpan, SpanAnchor};
use serde::Serialize;
use std::collections::HashSet;

const ALPHA: f64 = 0.18;
const MAX_QUERY_SEEDS: usize = 24;
const POSTING_LIMIT: usize = 2048;

#[derive(Clone, Debug)]
pub(crate) struct QueryAnalysis {
    pub normalized: String,
    pub byte_bits: Vec<f32>,
    pub prefix_bits: Vec<f64>,
}

impl QueryAnalysis {
    pub fn new(engine: &SpanEngine, query: &str) -> Self {
        let normalized = normalize_text(query).text;
        let char_bits = engine.model.bits_for_normalized(&normalized);
        let mut byte_bits = vec![0.0f32; normalized.len() + 1];
        let mut cursor = 0usize;
        for (bit, c) in char_bits.iter().copied().zip(normalized.chars()) {
            let width = c.len_utf8();
            let share = bit / width as f32;
            for bit in byte_bits.iter_mut().skip(cursor).take(width) {
                *bit = share;
            }
            cursor += width;
        }
        let mut prefix_bits = vec![0.0; normalized.len() + 1];
        for byte in 0..normalized.len() {
            prefix_bits[byte + 1] = prefix_bits[byte] + f64::from(byte_bits[byte]);
        }
        Self {
            normalized,
            byte_bits,
            prefix_bits,
        }
    }

    fn bits(&self, start: usize, end: usize) -> f64 {
        self.prefix_bits[end.min(self.prefix_bits.len() - 1)]
            - self.prefix_bits[start.min(self.prefix_bits.len() - 1)]
    }
}

#[derive(Clone, Debug)]
struct SeedWindow {
    start: usize,
    end: usize,
    key: u64,
    score: f64,
}

fn seed_windows(analysis: &QueryAnalysis) -> Vec<SeedWindow> {
    let chars: Vec<(usize, char)> = analysis.normalized.char_indices().collect();
    let mut windows = Vec::new();
    let bit_at =
        |byte: usize| -> f64 { f64::from(analysis.byte_bits.get(byte).copied().unwrap_or(0.0)) };
    for pair in chars.windows(2) {
        if pair.iter().any(|&(_, c)| c as u32 > 0x7f) {
            let start = pair[0].0;
            let end = pair[1].0 + pair[1].1.len_utf8();
            let score = (start..end).map(bit_at).sum::<f64>() / 2.0;
            windows.push(SeedWindow {
                start,
                end,
                key: seed_key(2, &[pair[0].1, pair[1].1]),
                score,
            });
        }
    }
    for triple in chars.windows(3) {
        if triple
            .iter()
            .all(|&(_, c)| c.is_ascii() && !c.is_ascii_whitespace())
        {
            let start = triple[0].0;
            let end = triple[2].0 + triple[2].1.len_utf8();
            let score = (start..end).map(bit_at).sum::<f64>() / 3.0;
            windows.push(SeedWindow {
                start,
                end,
                key: seed_key(3, &[triple[0].1, triple[1].1, triple[2].1]),
                score,
            });
        }
    }
    windows.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(a.start.cmp(&b.start))
            .then(a.end.cmp(&b.end))
    });
    windows
}

fn select_query_seeds(analysis: &QueryAnalysis) -> Vec<SeedWindow> {
    let windows = seed_windows(analysis);
    let mut covered = vec![false; analysis.normalized.len() + 1];
    let mut selected = Vec::new();
    for window in windows {
        if selected.len() >= MAX_QUERY_SEEDS {
            break;
        }
        let uncovered = (window.start..window.end)
            .filter(|&byte| !covered[byte])
            .count();
        if uncovered == 0 && !selected.is_empty() {
            continue;
        }
        for covered_byte in covered.iter_mut().take(window.end).skip(window.start) {
            *covered_byte = true;
        }
        selected.push(window);
    }
    selected
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct MatchedRange {
    pub query_start: usize,
    pub query_end: usize,
    pub record_start: usize,
    pub record_end: usize,
    pub copy_cost_per_byte: f64,
    pub weight: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct Candidate {
    pub record_index: usize,
    pub matches: Vec<MatchedRange>,
    pub static_gain: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct SelectedAnchor {
    pub record_index: usize,
    pub matches: Vec<MatchedRange>,
    pub gain: f64,
    pub bridge: bool,
}

fn next_char(text: &str, position: usize) -> Option<(char, usize)> {
    let c = text.get(position..)?.chars().next()?;
    Some((c, c.len_utf8()))
}

fn previous_char(text: &str, position: usize) -> Option<(char, usize)> {
    if position == 0 || position > text.len() {
        return None;
    }
    let bytes = text.as_bytes();
    let mut start = position - 1;
    while start > 0 && bytes[start] & 0xc0 == 0x80 {
        start -= 1;
    }
    let c = text.get(start..position)?.chars().next()?;
    Some((c, start))
}

fn extend_match(
    query: &str,
    record: &str,
    mut query_start: usize,
    mut query_end: usize,
    mut record_start: usize,
    seed_length: usize,
) -> Option<(usize, usize, usize, usize)> {
    let mut record_end = record_start.checked_add(seed_length)?;
    if query.get(query_start..query_end)? != record.get(record_start..record_end)? {
        return None;
    }
    while let Some((qc, qwidth)) = next_char(query, query_end) {
        let Some((rc, rwidth)) = next_char(record, record_end) else {
            break;
        };
        if qc != rc {
            break;
        }
        query_end += qwidth;
        record_end += rwidth;
    }
    while let Some((qc, qprev)) = previous_char(query, query_start) {
        let Some((rc, rprev)) = previous_char(record, record_start) else {
            break;
        };
        if qc != rc {
            break;
        }
        query_start = qprev;
        record_start = rprev;
    }
    Some((query_start, query_end, record_start, record_end))
}

fn static_gain(analysis: &QueryAnalysis, matches: &[MatchedRange]) -> f64 {
    if matches.is_empty() {
        return 0.0;
    }
    let mut covered = vec![false; analysis.normalized.len() + 1];
    let mut copy_total = 0.0;
    for item in matches {
        for covered_byte in covered
            .iter_mut()
            .take(item.query_end)
            .skip(item.query_start)
        {
            *covered_byte = true;
        }
        copy_total += item.copy_cost_per_byte * (item.query_end - item.query_start) as f64;
    }
    let bits: f64 = (0..analysis.normalized.len())
        .filter(|&byte| covered[byte])
        .map(|byte| f64::from(analysis.byte_bits[byte]))
        .sum();
    bits - copy_total
}

pub(crate) fn retrieve_candidates(engine: &SpanEngine, analysis: &QueryAnalysis) -> Vec<Candidate> {
    type SeedHit = (usize, usize, usize, usize, usize);
    let mut hits_by_record: FastMap<usize, Vec<SeedHit>> = FastMap::default();
    for seed in select_query_seeds(analysis) {
        let (hits, df) = engine.seeds.lookup(seed.key, POSTING_LIMIT);
        let seed_length = seed.end - seed.start;
        for (record_index, record_position) in hits {
            hits_by_record.entry(record_index).or_default().push((
                seed.start,
                seed.end,
                record_position,
                df,
                seed_length,
            ));
        }
    }

    let mut candidates = Vec::new();
    for (record_index, hits) in hits_by_record {
        let Some(record) = engine.record(record_index) else {
            continue;
        };
        let mut matches = Vec::new();
        for (query_start, query_end, record_position, df, seed_length) in hits {
            if let Some((qs, qe, rs, re)) = extend_match(
                &analysis.normalized,
                &record.normalized,
                query_start,
                query_end,
                record_position,
                seed_length,
            ) {
                let byte_length = (qe - qs).max(1) as f64;
                let copy_total = (1.0 + df as f64).log2();
                let copy_cost_per_byte = copy_total / byte_length;
                let weight = analysis.bits(qs, qe) - copy_total;
                matches.push(MatchedRange {
                    query_start: qs,
                    query_end: qe,
                    record_start: rs,
                    record_end: re,
                    copy_cost_per_byte,
                    weight,
                });
            }
        }
        matches.sort_by(|a, b| {
            a.query_start
                .cmp(&b.query_start)
                .then(a.query_end.cmp(&b.query_end))
                .then(a.record_start.cmp(&b.record_start))
        });
        let mut grouped: Vec<MatchedRange> = Vec::new();
        for item in matches {
            if let Some(last) = grouped.last_mut() {
                if last.query_start == item.query_start && last.query_end == item.query_end {
                    if item.weight > last.weight
                        || (item.weight == last.weight
                            && item.copy_cost_per_byte < last.copy_cost_per_byte)
                    {
                        *last = item;
                    }
                    continue;
                }
            }
            grouped.push(item);
        }
        grouped.sort_by(|a, b| {
            b.weight
                .total_cmp(&a.weight)
                .then(a.query_start.cmp(&b.query_start))
                .then(a.record_start.cmp(&b.record_start))
        });
        let mut matches = Vec::new();
        for item in grouped {
            let overlaps_prior = matches.iter().any(|prior: &MatchedRange| {
                item.query_start < prior.query_end && prior.query_start < item.query_end
            });
            if !overlaps_prior {
                matches.push(item);
            }
        }
        matches.truncate(10);
        let gain = static_gain(analysis, &matches);
        if gain > 0.0 {
            candidates.push(Candidate {
                record_index,
                matches,
                static_gain: gain,
            });
        }
    }
    candidates.sort_by(|a, b| {
        b.static_gain
            .total_cmp(&a.static_gain)
            .then(a.record_index.cmp(&b.record_index))
    });
    candidates.truncate(256);
    candidates
}

fn marginal_gain(analysis: &QueryAnalysis, candidate: &Candidate, residual: &[f64]) -> f64 {
    let mut total = 0.0;
    for item in &candidate.matches {
        for residual_bit in residual.iter().take(item.query_end).skip(item.query_start) {
            total += (*residual_bit - item.copy_cost_per_byte).max(0.0);
        }
    }
    let _ = analysis;
    total
}

pub(crate) fn select_anchors(
    engine: &SpanEngine,
    analysis: &QueryAnalysis,
    candidates: &[Candidate],
    max_anchors: usize,
    bridge: bool,
) -> (Vec<SelectedAnchor>, Vec<f64>, Vec<bool>) {
    let mut residual: Vec<f64> = analysis
        .byte_bits
        .iter()
        .map(|bit| f64::from(*bit))
        .collect();
    let mut covered = vec![false; analysis.normalized.len() + 1];
    let mut chosen = vec![false; candidates.len()];
    let mut anchors = Vec::new();
    while anchors.len() < max_anchors {
        let mut best: Option<(usize, f64)> = None;
        for (index, candidate) in candidates.iter().enumerate() {
            if chosen[index] {
                continue;
            }
            let mut gain = marginal_gain(analysis, candidate, &residual);
            if anchors.iter().any(|anchor: &SelectedAnchor| {
                engine
                    .record(anchor.record_index)
                    .zip(engine.record(candidate.record_index))
                    .is_some_and(|(chosen, current)| chosen.normalized == current.normalized)
            }) {
                gain = 0.0;
            }
            let replace = best.is_none_or(|(best_index, best_gain)| {
                gain > best_gain
                    || (gain == best_gain
                        && candidate.record_index < candidates[best_index].record_index)
            });
            if replace {
                best = Some((index, gain));
            }
        }
        let Some((index, gain)) = best else { break };
        if gain <= 0.15 {
            break;
        }
        chosen[index] = true;
        let candidate = &candidates[index];
        for item in &candidate.matches {
            for byte in item.query_start..item.query_end {
                let initial = residual[byte];
                let reduced = ALPHA * initial + (1.0 - ALPHA) * item.copy_cost_per_byte;
                residual[byte] = initial.min(reduced);
                covered[byte] = true;
            }
        }
        anchors.push(SelectedAnchor {
            record_index: candidate.record_index,
            matches: candidate.matches.iter().copied().take(5).collect(),
            gain,
            bridge,
        });
    }
    (anchors, residual, covered)
}

fn char_boundaries(text: &str) -> Vec<usize> {
    text.char_indices()
        .map(|(index, _)| index)
        .chain(std::iter::once(text.len()))
        .collect()
}

fn bridge_strings(
    engine: &SpanEngine,
    analysis: &QueryAnalysis,
    anchors: &[SelectedAnchor],
) -> Vec<String> {
    let mut found = Vec::<(f64, String)>::new();
    for anchor in anchors.iter().filter(|anchor| !anchor.bridge).take(4) {
        let Some(best) = anchor.matches.first() else {
            continue;
        };
        let Some(record) = engine.record(anchor.record_index) else {
            continue;
        };
        let center = (best.record_start + best.record_end) / 2;
        let mut start = center.saturating_sub(180);
        let mut end = (center + 180).min(record.normalized.len());
        while start > 0 && !record.normalized.is_char_boundary(start) {
            start -= 1;
        }
        while end < record.normalized.len() && !record.normalized.is_char_boundary(end) {
            end += 1;
        }
        let neighborhood = &record.normalized[start..end];
        if neighborhood.len() < 8 {
            continue;
        }
        let bits = engine.model.bits_for_normalized(neighborhood);
        let positions = char_boundaries(neighborhood);
        let chars: Vec<char> = neighborhood.chars().collect();
        for width in [5usize, 9, 14, 20] {
            if chars.len() < width {
                continue;
            }
            for first in 0..=chars.len() - width {
                let byte_start = positions[first];
                let byte_end = positions[first + width];
                let text = &neighborhood[byte_start..byte_end];
                let significant = text
                    .chars()
                    .filter(|c| c.is_alphanumeric() || (*c as u32) > 0x7f)
                    .count();
                if significant < width.min(4) || analysis.normalized.contains(text) {
                    continue;
                }
                let whitespace = text.chars().filter(|c| c.is_whitespace()).count();
                if whitespace > 2 {
                    continue;
                }
                let score: f64 = bits[first..first + width]
                    .iter()
                    .map(|bit| f64::from(*bit))
                    .sum::<f64>()
                    / width as f64;
                if score < 2.55 {
                    continue;
                }
                if found
                    .iter()
                    .any(|(_, old)| old.contains(text) || text.contains(old))
                {
                    continue;
                }
                found.push((score, text.to_owned()));
            }
        }
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    found.truncate(4);
    found.into_iter().map(|(_, text)| text).collect()
}

fn best_span_anchors(anchors: &[SelectedAnchor]) -> Vec<SpanAnchor> {
    anchors
        .iter()
        .filter_map(|anchor| {
            let best = anchor.matches.iter().max_by(|a, b| {
                a.weight
                    .total_cmp(&b.weight)
                    .then((a.query_end - a.query_start).cmp(&(b.query_end - b.query_start)))
            })?;
            Some(SpanAnchor {
                record_index: anchor.record_index,
                normalized_start: best.record_start,
                normalized_end: best.record_end,
                score: anchor.gain,
                bridge: anchor.bridge,
            })
        })
        .collect()
}

fn truncate_to_budget(rendered: &mut String, budget: usize) {
    if budget == 0 {
        rendered.clear();
        return;
    }
    while estimate_tokens(rendered) > budget && !rendered.is_empty() {
        let excess = estimate_tokens(rendered) - budget;
        let trim_bytes = (excess * 4).max(1);
        let mut end = rendered.len().saturating_sub(trim_bytes);
        while end > 0 && !rendered.is_char_boundary(end) {
            end -= 1;
        }
        if end == 0 {
            rendered.clear();
        } else {
            rendered.truncate(end);
        }
    }
}

fn compose_rendered(
    spans: &[ExtractedSpan],
    diffs: &[StateDiff],
    report: &AbstentionReport,
) -> String {
    let mut out = String::new();
    for (index, span) in spans.iter().enumerate() {
        out.push_str(&format!(
            "[SPAN {}] {}:{}-{} score={:.2}{}\n{}\n",
            index + 1,
            span.source,
            span.line_start,
            span.line_end,
            span.score,
            if span.bridge { " bridge" } else { "" },
            span.text
        ));
    }
    if !diffs.is_empty() {
        out.push_str("[State Diff]\n");
        for diff in diffs {
            out.push_str(&format!(
                "- earlier {}: {}\n+ later {}: {}\n",
                diff.earlier_source, diff.earlier_text, diff.later_source, diff.later_text
            ));
        }
    }
    out.push_str(&format!(
        "[Verdict] {:?} confidence={:.3} coverage={:.3} rare_coverage={:.3} explained_bits={:.2}/{:.2}\n",
        report.verdict,
        report.confidence,
        report.coverage_ratio,
        report.rare_coverage,
        report.explained_bits,
        report.total_bits
    ));
    if !report.missing_spans.is_empty() {
        out.push_str("[Missing Spans]\n");
        for span in &report.missing_spans {
            out.push_str("- ");
            out.push_str(span);
            out.push('\n');
        }
    }
    out
}

#[derive(Clone, Debug, Serialize)]
pub struct SearchOutput {
    pub query: String,
    pub budget_tokens: usize,
    pub estimated_tokens: usize,
    pub spans: Vec<ExtractedSpan>,
    pub state_diffs: Vec<StateDiff>,
    pub verdict: crate::abstain::Verdict,
    pub confidence: f64,
    pub total_bits: f64,
    pub explained_bits: f64,
    pub coverage_ratio: f64,
    pub rare_coverage: f64,
    pub missing_spans: Vec<String>,
    pub rendered: String,
}

pub fn search(engine: &SpanEngine, query: &str, budget_tokens: usize) -> SearchOutput {
    let analysis = QueryAnalysis::new(engine, query);
    let candidates = retrieve_candidates(engine, &analysis);
    let direct_limit = if budget_tokens <= 800 { 7 } else { 12 };
    let (mut anchors, residual, covered) =
        select_anchors(engine, &analysis, &candidates, direct_limit, false);

    let bridges = bridge_strings(engine, &analysis, &anchors);
    let mut existing: HashSet<usize> = anchors.iter().map(|anchor| anchor.record_index).collect();
    for bridge in bridges.into_iter().take(3) {
        let bridge_analysis = QueryAnalysis::new(engine, &bridge);
        let bridge_candidates = retrieve_candidates(engine, &bridge_analysis);
        let (bridge_anchors, _, _) =
            select_anchors(engine, &bridge_analysis, &bridge_candidates, 4, true);
        for mut anchor in bridge_anchors {
            if existing.insert(anchor.record_index) {
                anchor.gain *= 0.72;
                anchors.push(anchor);
            }
            if anchors.len() >= direct_limit + 4 {
                break;
            }
        }
        if anchors.len() >= direct_limit + 4 {
            break;
        }
    }

    let activated: HashSet<usize> = anchors.iter().map(|anchor| anchor.record_index).collect();
    let state_diffs = detect_state_diffs(engine, query, &activated);
    let initial_total: f64 = analysis
        .byte_bits
        .iter()
        .take(analysis.normalized.len())
        .map(|bit| f64::from(*bit))
        .sum();
    let residual_total: f64 = residual
        .iter()
        .take(analysis.normalized.len())
        .copied()
        .sum();
    let explained_bits = (initial_total - residual_total).max(0.0);
    let report = evaluate_abstention(
        query,
        &analysis.normalized,
        &analysis.byte_bits,
        &covered,
        explained_bits,
    );

    let span_anchors = best_span_anchors(&anchors);
    let spans = extract_spans(engine, &span_anchors, budget_tokens);

    let mut render_spans = spans.clone();
    let mut render_diffs = state_diffs.clone();
    let mut render_report = report.clone();
    let mut rendered = compose_rendered(&render_spans, &render_diffs, &render_report);
    while estimate_tokens(&rendered) > budget_tokens {
        if render_spans.len() > 1 {
            render_spans.pop();
        } else if !render_diffs.is_empty() {
            render_diffs.clear();
        } else if !render_report.missing_spans.is_empty() {
            render_report.missing_spans.clear();
        } else if !render_spans.is_empty() {
            render_spans.clear();
        } else {
            break;
        }
        rendered = compose_rendered(&render_spans, &render_diffs, &render_report);
    }
    truncate_to_budget(&mut rendered, budget_tokens);
    let estimated_tokens = estimate_tokens(&rendered);

    SearchOutput {
        query: query.to_owned(),
        budget_tokens,
        estimated_tokens,
        spans,
        state_diffs,
        verdict: report.verdict,
        confidence: report.confidence,
        total_bits: report.total_bits,
        explained_bits: report.explained_bits,
        coverage_ratio: report.coverage_ratio,
        rare_coverage: report.rare_coverage,
        missing_spans: report.missing_spans,
        rendered,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::RecordInput;

    fn engine_fixture() -> SpanEngine {
        let mut engine = SpanEngine::new();
        engine.append_record(RecordInput {
            id: "r1".into(),
            source: "memory".into(),
            timestamp_epoch: Some(1),
            timestamp_label: None,
            session_id: Some("s".into()),
            text: "Alice keeps her Zebraxylophone serial QX-9317 in the blue box.".into(),
        });
        engine
    }

    #[test]
    fn retrieves_exact_substring_anchor() {
        let engine = engine_fixture();
        let output = search(&engine, "Where is the Zebraxylophone QX-9317?", 500);
        assert!(!output.spans.is_empty());
        assert!(output.rendered.contains("Zebraxylophone"));
        assert!(output.estimated_tokens <= 500);
    }

    #[test]
    fn negative_query_abstains() {
        let engine = engine_fixture();
        let output = search(&engine, "What is the Xylophonezebra ZX-8888?", 500);
        assert_ne!(output.verdict, crate::abstain::Verdict::Grounded);
    }
}
