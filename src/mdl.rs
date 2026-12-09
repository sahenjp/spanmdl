use crate::abstain::{evaluate_abstention, AbstentionReport};
use crate::fork::{detect_state_diffs, StateDiff};
use crate::model::{estimate_tokens, normalize_text, seed_key, FastMap, SpanEngine};
use crate::span::{extract_spans, ExtractedSpan, SpanAnchor};
use serde::Serialize;
use std::collections::HashSet;

const ALPHA: f64 = 0.18;
const MAX_QUERY_SEEDS: usize = 24;
const POSTING_LIMIT: usize = 256;
const LOCAL_WINDOW_BYTES: usize = 2048;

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
    let chars: Vec<(usize, char)> = analysis.normalized.char_indices().collect();
    for token in chars.split(|(_, c)| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))) {
        if token.len() >= 5 {
            for triple in [&token[..3], &token[token.len() - 3..]] {
                let start = triple[0].0;
                let end = triple[2].0 + triple[2].1.len_utf8();
                for covered_byte in covered.iter_mut().take(end).skip(start) {
                    *covered_byte = true;
                }
                selected.push(SeedWindow {
                    start,
                    end,
                    key: seed_key(3, &[triple[0].1, triple[1].1, triple[2].1]),
                    score: 99.0,
                });
            }
        }
    }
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

    while query_start < query_end {
        let Some((qc, qwidth)) = next_char(query, query_start) else {
            break;
        };
        if !qc.is_whitespace() {
            break;
        }
        let Some((_, rwidth)) = next_char(record, record_start) else {
            break;
        };
        query_start += qwidth;
        record_start += rwidth;
    }
    while query_end > query_start {
        let Some((qc, qprev)) = previous_char(query, query_end) else {
            break;
        };
        if !qc.is_whitespace() {
            break;
        }
        let Some((_, rprev)) = previous_char(record, record_end) else {
            break;
        };
        query_end = qprev;
        record_end = rprev;
    }
    (query_start < query_end).then_some((query_start, query_end, record_start, record_end))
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

fn merge_separator_bridged_matches(
    query: &str,
    record: &str,
    matches: &mut Vec<MatchedRange>,
    analysis: &QueryAnalysis,
) {
    if matches.len() < 2 {
        return;
    }
    matches.sort_by(|a, b| {
        a.query_start
            .cmp(&b.query_start)
            .then(a.record_start.cmp(&b.record_start))
    });
    let mut out: Vec<MatchedRange> = Vec::new();
    for item in matches.drain(..) {
        let mut merged = false;
        if let Some(last) = out.last_mut() {
            let query_gap = item.query_start.saturating_sub(last.query_end);
            let record_gap = item.record_start.saturating_sub(last.record_end);
            let ordered =
                item.query_start >= last.query_end && item.record_start >= last.record_end;
            let query_separator = query
                .get(last.query_end..item.query_start)
                .is_some_and(|gap| {
                    gap.chars()
                        .all(|c| c.is_whitespace() || matches!(c, '_' | '-' | '/' | ':'))
                });
            let record_separator =
                record
                    .get(last.record_end..item.record_start)
                    .is_some_and(|gap| {
                        !gap.is_empty() && gap.chars().all(|c| matches!(c, '_' | '-' | '/' | ':'))
                    });
            if ordered
                && query_gap <= 2
                && record_gap <= 3
                && query_separator
                && (record_gap == 0 || record_separator)
            {
                let query_start = last.query_start;
                let query_end = item.query_end;
                let byte_length = (query_end - query_start).max(1) as f64;
                let left_cost =
                    last.copy_cost_per_byte * (last.query_end - last.query_start) as f64;
                let right_cost =
                    item.copy_cost_per_byte * (item.query_end - item.query_start) as f64;
                let copy_total = (left_cost + right_cost) * 0.62;
                last.query_end = query_end;
                last.record_end = item.record_end;
                last.copy_cost_per_byte = copy_total / byte_length;
                last.weight = analysis.bits(query_start, query_end) - copy_total;
                merged = true;
            }
        }
        if !merged {
            out.push(item);
        }
    }
    *matches = out;
}

fn clip_to_uncovered(
    mut item: MatchedRange,
    priors: &[MatchedRange],
    analysis: &QueryAnalysis,
) -> Option<MatchedRange> {
    let mut intervals = vec![(item.query_start, item.query_end)];
    for prior in priors {
        let mut next = Vec::new();
        for (start, end) in intervals {
            let overlap_start = start.max(prior.query_start);
            let overlap_end = end.min(prior.query_end);
            if overlap_start >= overlap_end {
                next.push((start, end));
                continue;
            }
            if start < overlap_start {
                next.push((start, overlap_start));
            }
            if overlap_end < end {
                next.push((overlap_end, end));
            }
        }
        intervals = next;
        if intervals.is_empty() {
            return None;
        }
    }
    if intervals.len() == 1 && intervals[0] == (item.query_start, item.query_end) {
        return Some(item);
    }

    let original_length = (item.query_end - item.query_start).max(1) as f64;
    let copy_total = item.copy_cost_per_byte * original_length;
    let mut best: Option<(usize, usize, f64)> = None;
    for (start, end) in intervals {
        let length = end.saturating_sub(start);
        if length == 0 {
            continue;
        }
        let weight = analysis.bits(start, end) - copy_total;
        let replace = best.is_none_or(|(best_start, best_end, best_weight)| {
            weight > best_weight || (weight == best_weight && end - start > best_end - best_start)
        });
        if replace {
            best = Some((start, end, weight));
        }
    }
    let (start, end, weight) = best?;
    if weight <= 0.0 {
        return None;
    }
    let length = (end - start).max(1) as f64;
    let query_trim_start = start - item.query_start;
    let query_trim_end = item.query_end - end;
    item.query_start = start;
    item.query_end = end;
    item.record_start = item.record_start.checked_add(query_trim_start)?;
    item.record_end = item.record_end.checked_sub(query_trim_end)?;
    item.copy_cost_per_byte = copy_total / length;
    item.weight = weight;
    Some(item)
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
        let window_len = record.normalized.len().clamp(2, LOCAL_WINDOW_BYTES);
        let mut matches = Vec::new();
        let mut seen_diagonals = HashSet::new();
        for (query_start, query_end, record_position, df, seed_length) in hits {
            // All seed hits on one query/record diagonal extend to the same
            // maximal copy. Extend that copy once rather than once per seed.
            if !seen_diagonals.insert(record_position as isize - query_start as isize) {
                continue;
            }
            if let Some((qs, qe, rs, re)) = extend_match(
                &analysis.normalized,
                &record.normalized,
                query_start,
                query_end,
                record_position,
                seed_length,
            ) {
                let byte_length = (qe - qs).max(1) as f64;
                // A compressed copy must pay for both its displacement in the
                // local window and the popularity of the seed that found it.
                // The window term is scaled because a copy token also carries
                // length/flag bits; this makes an isolated three-byte ASCII
                // coincidence approximately bit-neutral while preserving the
                // large positive gain of contiguous symbols and CJK phrases.
                let copy_total = 1.35 * (window_len as f64).log2() + (1.0 + df as f64).log2();
                let copy_cost_per_byte = copy_total / byte_length;
                let weight = analysis.bits(qs, qe) - copy_total;
                if weight <= 0.0 {
                    continue;
                }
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
        let mut matches: Vec<MatchedRange> = Vec::new();
        for item in grouped {
            if let Some(clipped) = clip_to_uncovered(item, &matches, analysis) {
                matches.push(clipped);
            }
        }

        merge_separator_bridged_matches(
            &analysis.normalized,
            &record.normalized,
            &mut matches,
            analysis,
        );

        // Long records are not allowed to aggregate independent coincidences
        // from opposite ends of the file. Evaluate every localized compression
        // window and keep only the strongest contiguous explanation.
        if record.normalized.len() > LOCAL_WINDOW_BYTES && matches.len() > 1 {
            matches.sort_by(|a, b| {
                a.record_start
                    .cmp(&b.record_start)
                    .then(a.record_end.cmp(&b.record_end))
            });
            let mut best_group: Vec<MatchedRange> = Vec::new();
            let mut best_gain = 0.0;
            for start in 0..matches.len() {
                let window_start = matches[start].record_start;
                let mut end = start;
                while end < matches.len()
                    && matches[end].record_start < window_start + LOCAL_WINDOW_BYTES
                {
                    end += 1;
                }
                let group: Vec<_> = matches[start..end].to_vec();
                let gain = static_gain(analysis, &group);
                let contiguous: usize = group
                    .iter()
                    .map(|item| item.query_end - item.query_start)
                    .sum();
                let best_contiguous: usize = best_group
                    .iter()
                    .map(|item| item.query_end - item.query_start)
                    .sum();
                if gain > best_gain
                    || ((gain - best_gain).abs() < 1e-9 && contiguous > best_contiguous)
                {
                    best_gain = gain;
                    best_group = group;
                }
            }
            matches = best_group;
        }
        matches.truncate(12);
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

fn covers_complete_token(normalized: &str, start: usize, end: usize) -> bool {
    let mut token_start: Option<usize> = None;
    for (index, c) in normalized
        .char_indices()
        .chain(std::iter::once((normalized.len(), ' ')))
    {
        let token_char = c.is_alphanumeric() || matches!(c, '_' | '-');
        if token_char && token_start.is_none() {
            token_start = Some(index);
        }
        if let Some(first) = token_start {
            if !token_char {
                if first >= start && index <= end && index - first >= 4 {
                    return true;
                }
                token_start = None;
            }
        }
    }
    false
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
    let candidate_pos: FastMap<usize, usize> = candidates
        .iter()
        .enumerate()
        .map(|(index, candidate)| (candidate.record_index, index))
        .collect();
    let mut neighborhood_gain = vec![0.0; candidates.len()];
    for (index, candidate) in candidates.iter().enumerate() {
        for distance in [1isize, 2] {
            let decay = if distance == 1 { 0.30 } else { 0.16 };
            for direction in [-1isize, 1] {
                if let Some(neighbor_record) =
                    structural_neighbor(engine, candidate.record_index, direction * distance)
                {
                    if let Some(&neighbor) = candidate_pos.get(&neighbor_record) {
                        neighborhood_gain[index] += decay * candidates[neighbor].static_gain;
                    }
                }
            }
        }
    }
    while anchors.len() < max_anchors {
        let mut best: Option<(usize, f64)> = None;
        for (index, candidate) in candidates.iter().enumerate() {
            if chosen[index] {
                continue;
            }
            let mut gain = marginal_gain(analysis, candidate, &residual)
                + 0.60 * candidate.static_gain
                + neighborhood_gain[index];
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
            // A fragment inside a longer identifier does not counterfactually
            // explain that identifier. It still contributes coverage, but it
            // suppresses far less residual uncertainty than a complete token
            // or phrase copy.
            let complete =
                covers_complete_token(&analysis.normalized, item.query_start, item.query_end);
            let retention = if complete { ALPHA } else { 0.68 };
            for byte in item.query_start..item.query_end {
                let initial = residual[byte];
                let reduced = retention * initial + (1.0 - retention) * item.copy_cost_per_byte;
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

fn same_structural_line(a: &crate::model::Record, b: &crate::model::Record) -> bool {
    match (&a.session_id, &b.session_id) {
        (Some(left), Some(right)) => left == right,
        _ => a.source == b.source,
    }
}

fn structural_neighbor(engine: &SpanEngine, record_index: usize, step: isize) -> Option<usize> {
    let neighbor = record_index.checked_add_signed(step)?;
    let current = engine.record(record_index)?;
    let record = engine.record(neighbor)?;
    same_structural_line(current, record).then_some(neighbor)
}

fn push_bridge_string(
    found: &mut Vec<(f64, String)>,
    seen: &mut HashSet<String>,
    query: &str,
    text: &str,
    score: f64,
) {
    if score < 2.35 || query.contains(text) || !seen.insert(text.to_owned()) {
        return;
    }
    found.push((score, text.to_owned()));
}

fn bridge_strings(
    engine: &SpanEngine,
    analysis: &QueryAnalysis,
    anchors: &[SelectedAnchor],
) -> Vec<String> {
    let mut found = Vec::<(f64, String)>::new();
    let mut seen_bridge_strings = HashSet::new();
    let mut scan_positions = Vec::<(usize, usize)>::new();
    for anchor in anchors.iter().filter(|anchor| !anchor.bridge).take(6) {
        let Some(best) = anchor.matches.iter().max_by(|a, b| {
            a.weight
                .total_cmp(&b.weight)
                .then((a.query_end - a.query_start).cmp(&(b.query_end - b.query_start)))
        }) else {
            continue;
        };
        scan_positions.push((
            anchor.record_index,
            (best.record_start + best.record_end) / 2,
        ));
        // A high-gain record diffuses evidence affinity to the adjacent turns
        // in the same one-dimensional session/file ordering. Scanning those
        // neighborhoods finds bridge symbols without dialogue-specific rules.
        for step in [-2isize, -1, 1, 2] {
            if let Some(neighbor) = structural_neighbor(engine, anchor.record_index, step) {
                if let Some(record) = engine.record(neighbor) {
                    scan_positions.push((neighbor, record.normalized.len() / 2));
                }
            }
        }
    }
    scan_positions.sort_unstable();
    scan_positions.dedup();

    for (record_index, center) in scan_positions {
        let Some(record) = engine.record(record_index) else {
            continue;
        };
        let mut start = center.saturating_sub(220);
        let mut end = (center + 220).min(record.normalized.len());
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

        // Maximal alphanumeric connector runs are structural compression
        // atoms. ASCII hops use whole atoms (and adjacent atom pairs) instead
        // of arbitrary character windows, avoiding partial fragments such as
        // "leac" that copy only by coincidence. Long non-ASCII runs still use
        // bounded UTF-8 windows because they have no whitespace token edges.
        let mut tokens: Vec<(usize, usize, f64)> = Vec::new();
        let mut token_start: Option<usize> = None;
        for index in 0..=chars.len() {
            let token_char = index < chars.len() && {
                let c = chars[index];
                c.is_alphanumeric() || matches!(c, '_' | '-' | '\'')
            };
            if token_char && token_start.is_none() {
                token_start = Some(index);
            }
            if token_start.is_some() && (!token_char || index == chars.len()) {
                let first = token_start.take().unwrap();
                let length = index - first;
                let nonascii = chars[first..index].iter().any(|c| !c.is_ascii());
                if length >= if nonascii { 2 } else { 4 } {
                    let total: f64 = bits[first..index].iter().map(|bit| f64::from(*bit)).sum();
                    let mean = total / length as f64;
                    if nonascii && length > 12 {
                        for width in [4usize, 6, 8, 12] {
                            if length < width {
                                continue;
                            }
                            for part in 0..=length - width {
                                let a = first + part;
                                let b = a + width;
                                let byte_start = positions[a];
                                let byte_end = positions[b];
                                let text = &neighborhood[byte_start..byte_end];
                                let part_mean =
                                    bits[a..b].iter().map(|bit| f64::from(*bit)).sum::<f64>()
                                        / width as f64;
                                push_bridge_string(
                                    &mut found,
                                    &mut seen_bridge_strings,
                                    &analysis.normalized,
                                    text,
                                    part_mean,
                                );
                            }
                        }
                    } else {
                        let score = mean + 0.10 * length.min(18) as f64;
                        tokens.push((first, index, score));
                        let byte_start = positions[first];
                        let byte_end = positions[index];
                        push_bridge_string(
                            &mut found,
                            &mut seen_bridge_strings,
                            &analysis.normalized,
                            &neighborhood[byte_start..byte_end],
                            score,
                        );
                    }
                }
            }
        }
        for pair in tokens.windows(2) {
            let (left_start, left_end, left_score) = pair[0];
            let (right_start, right_end, right_score) = pair[1];
            let separator = right_start.saturating_sub(left_end);
            if separator > 4 || right_end - left_start > 30 {
                continue;
            }
            let byte_start = positions[left_start];
            let byte_end = positions[right_end];
            let text = &neighborhood[byte_start..byte_end];
            if text.chars().any(|c| c == '\n') {
                continue;
            }
            push_bridge_string(
                &mut found,
                &mut seen_bridge_strings,
                &analysis.normalized,
                text,
                (left_score + right_score) * 0.5 + 0.25,
            );
        }
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut filtered: Vec<(f64, String)> = Vec::new();
    for item in found {
        if filtered
            .iter()
            .any(|(_, old)| old.contains(&item.1) || item.1.contains(old))
        {
            continue;
        }
        filtered.push(item);
        if filtered.len() >= 8 {
            break;
        }
    }
    filtered.into_iter().map(|(_, text)| text).collect()
}

/// A long record can hold several disjoint evidence islands, and the line
/// window grown around one of them never reaches an island hundreds of bytes
/// away. A distant match therefore gets its own discounted focus. Short
/// records are excluded because widening already reaches everything in them.
const MULTI_FOCUS_MIN_RECORD_BYTES: usize = 1024;
const MULTI_FOCUS_GAP_BYTES: usize = 512;
const MULTI_FOCUS_DISCOUNT: f64 = 0.6;

fn is_any_focus(anchor: &SpanAnchor) -> bool {
    anchor.normalized_start == 0 && anchor.normalized_end <= 1
}

fn best_match(anchor: &SelectedAnchor) -> Option<&MatchedRange> {
    anchor.matches.iter().max_by(|a, b| {
        a.weight
            .total_cmp(&b.weight)
            .then((a.query_end - a.query_start).cmp(&(b.query_end - b.query_start)))
    })
}

fn focus_span_anchors(engine: &SpanEngine, anchors: &[SelectedAnchor]) -> Vec<SpanAnchor> {
    let mut out = Vec::new();
    for anchor in anchors {
        let Some(best) = best_match(anchor) else {
            continue;
        };
        out.push(SpanAnchor {
            record_index: anchor.record_index,
            normalized_start: best.record_start,
            normalized_end: best.record_end,
            score: anchor.gain,
            bridge: anchor.bridge,
        });
        let long_record = engine
            .record(anchor.record_index)
            .is_some_and(|record| record.normalized.len() >= MULTI_FOCUS_MIN_RECORD_BYTES);
        if !long_record {
            continue;
        }
        let mut distant: Option<&MatchedRange> = None;
        for item in &anchor.matches {
            if item.record_start == best.record_start && item.record_end == best.record_end {
                continue;
            }
            let separate = item.record_end + MULTI_FOCUS_GAP_BYTES <= best.record_start
                || best.record_end + MULTI_FOCUS_GAP_BYTES <= item.record_start;
            if !separate {
                continue;
            }
            let replace = distant.is_none_or(|current| item.weight > current.weight);
            if replace {
                distant = Some(item);
            }
        }
        if let Some(distant) = distant {
            out.push(SpanAnchor {
                record_index: anchor.record_index,
                normalized_start: distant.record_start,
                normalized_end: distant.record_end,
                score: anchor.gain * MULTI_FOCUS_DISCOUNT,
                bridge: anchor.bridge,
            });
        }
    }
    out
}

fn diffused_span_anchors(engine: &SpanEngine, anchors: &[SelectedAnchor]) -> Vec<SpanAnchor> {
    fn add(out: &mut Vec<SpanAnchor>, item: SpanAnchor) {
        if let Some(old) = out.iter_mut().find(|old| {
            old.record_index == item.record_index
                && (is_any_focus(old)
                    || is_any_focus(&item)
                    || (old.normalized_start < item.normalized_end
                        && item.normalized_start < old.normalized_end))
        }) {
            // Local evidence pulses superpose. Keeping the nonempty direct
            // focus preserves exact extraction while the summed affinity lets
            // converging neighbors outrank isolated coincidences.
            old.score += item.score;
            let empty_old = old.normalized_end <= old.normalized_start;
            let direct_replaces_bridge = !item.bridge && old.bridge;
            if item.normalized_end > item.normalized_start && (empty_old || direct_replaces_bridge)
            {
                old.normalized_start = item.normalized_start;
                old.normalized_end = item.normalized_end;
                old.bridge = item.bridge;
            }
            old.bridge |= item.bridge;
        } else {
            out.push(item);
        }
    }

    let mut out = Vec::new();
    for item in focus_span_anchors(engine, anchors) {
        add(&mut out, item);
    }
    for anchor in anchors {
        for distance in [1isize, 2] {
            let decay = if distance == 1 { 0.56 } else { 0.32 };
            for direction in [-1isize, 1] {
                let step = direction * distance;
                let Some(neighbor) = structural_neighbor(engine, anchor.record_index, step) else {
                    continue;
                };
                let normalized_end = engine
                    .record(neighbor)
                    .map(|record| record.normalized.len().min(1))
                    .unwrap_or(0);
                add(
                    &mut out,
                    SpanAnchor {
                        record_index: neighbor,
                        normalized_start: 0,
                        normalized_end,
                        score: anchor.gain * decay,
                        bridge: anchor.bridge,
                    },
                );
            }
        }
    }
    out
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

fn fragmented_ascii_tokens(
    engine: &SpanEngine,
    query: &str,
    analysis: &QueryAnalysis,
    candidates: &[Candidate],
) -> Vec<String> {
    let chars: Vec<(usize, usize, char)> = analysis
        .normalized
        .char_indices()
        .map(|(start, c)| (start, start + c.len_utf8(), c))
        .collect();
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for index in 0..=chars.len() {
        let token_char = index < chars.len() && {
            let c = chars[index].2;
            c.is_ascii_alphanumeric() || c == '_' || c == '-'
        };
        if token_char && start.is_none() {
            start = Some(index);
        }
        if start.is_some() && (!token_char || index == chars.len()) {
            let first = start.take().unwrap();
            let length = index - first;
            if length >= 6 {
                let byte_start = chars[first].0;
                let byte_end = chars[index - 1].1;
                let bits_per_byte =
                    analysis.bits(byte_start, byte_end) / (byte_end - byte_start) as f64;
                if bits_per_byte >= 2.65 {
                    let required = (length * 3).div_ceil(5);
                    let mut best = 0usize;
                    for candidate in candidates {
                        let mut intervals: Vec<_> = candidate
                            .matches
                            .iter()
                            .filter_map(|item| {
                                let overlap_start = item.query_start.max(byte_start);
                                let overlap_end = item.query_end.min(byte_end);
                                (overlap_end > overlap_start).then_some((
                                    overlap_start,
                                    overlap_end,
                                    item.record_start,
                                    item.record_end,
                                ))
                            })
                            .collect();
                        intervals.sort_unstable();
                        let mut merged: Vec<(usize, usize, usize, usize)> = Vec::new();
                        for item in intervals {
                            if let Some(last) = merged.last_mut() {
                                let query_connected = item.0 <= last.1;
                                let record_connected = if item.1 <= last.1 {
                                    true
                                } else if item.2 >= last.3 {
                                    engine
                                        .record(candidate.record_index)
                                        .and_then(|record| record.normalized.get(last.3..item.2))
                                        .is_some_and(|gap| {
                                            !gap.is_empty()
                                                && gap.len() <= 3
                                                && gap
                                                    .chars()
                                                    .all(|c| matches!(c, '_' | '-' | '/' | ':'))
                                        })
                                } else {
                                    false
                                };
                                if query_connected && record_connected {
                                    last.1 = last.1.max(item.1);
                                    last.3 = last.3.max(item.3);
                                    continue;
                                }
                            }
                            merged.push(item);
                        }
                        for item in merged {
                            best = best.max(item.1 - item.0);
                        }
                    }
                    if best < required {
                        let piece = if query.len() == analysis.normalized.len() {
                            query
                                .get(byte_start..byte_end)
                                .unwrap_or(&analysis.normalized[byte_start..byte_end])
                        } else {
                            &analysis.normalized[byte_start..byte_end]
                        };
                        let identifier_like = piece.chars().any(|c| {
                            c.is_ascii_uppercase() || c.is_ascii_digit() || matches!(c, '_' | '-')
                        });
                        if identifier_like && !out.iter().any(|old| old == piece) {
                            out.push(piece.to_owned());
                        }
                    }
                }
            }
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
    pub contiguous_coverage: f64,
    pub coverage_islands: usize,
    pub rendered: String,
}

pub fn search(engine: &SpanEngine, query: &str, budget_tokens: usize) -> SearchOutput {
    let analysis = QueryAnalysis::new(engine, query);
    let candidates = retrieve_candidates(engine, &analysis);
    let direct_limit = if budget_tokens <= 800 { 24 } else { 96 };
    let (mut anchors, residual, covered) =
        select_anchors(engine, &analysis, &candidates, direct_limit, false);

    let bridges = bridge_strings(engine, &analysis, &anchors);
    let bridge_analyses: Vec<_> = bridges
        .into_iter()
        .take(3)
        .map(|bridge| QueryAnalysis::new(engine, &bridge))
        .collect();
    // Independent bridge probes are evaluated concurrently but joined in
    // their original order, keeping the resulting ranking deterministic.
    let bridge_results: Vec<_> = std::thread::scope(|scope| {
        let jobs: Vec<_> = bridge_analyses
            .iter()
            .map(|bridge_analysis| {
                scope.spawn(|| {
                    let bridge_candidates = retrieve_candidates(engine, bridge_analysis);
                    select_anchors(engine, bridge_analysis, &bridge_candidates, 6, true).0
                })
            })
            .collect();
        jobs.into_iter()
            .map(|job| job.join().unwrap_or_default())
            .collect()
    });
    let mut existing: HashSet<usize> = anchors.iter().map(|anchor| anchor.record_index).collect();
    for bridge_anchors in bridge_results {
        for mut anchor in bridge_anchors {
            if existing.insert(anchor.record_index) {
                anchor.gain *= 0.72;
                anchors.push(anchor);
            }
            if anchors.len() >= direct_limit + 24 {
                break;
            }
        }
        if anchors.len() >= direct_limit + 24 {
            break;
        }
    }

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
    let forced_missing = fragmented_ascii_tokens(engine, query, &analysis, &candidates);
    let strong_nonascii_copy = candidates.iter().any(|candidate| {
        candidate.matches.iter().any(|item| {
            analysis.normalized[item.query_start..item.query_end]
                .chars()
                .fold((0usize, 0usize), |(best, current), c| {
                    let current = if c.is_alphanumeric() && !c.is_ascii() {
                        current + 1
                    } else {
                        0
                    };
                    (best.max(current), current)
                })
                .0
                >= 4
        })
    });
    let report = evaluate_abstention(
        query,
        &analysis.normalized,
        &analysis.byte_bits,
        &covered,
        explained_bits,
        &forced_missing,
        strong_nonascii_copy,
    );

    let span_anchors = diffused_span_anchors(engine, &anchors);
    let spans = extract_spans(engine, &span_anchors, budget_tokens);
    let activated: HashSet<usize> = spans.iter().map(|span| span.record_index).collect();
    let state_diffs = detect_state_diffs(engine, query, &activated);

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
        contiguous_coverage: report.contiguous_coverage,
        coverage_islands: report.coverage_islands,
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

    #[test]
    fn adjacent_rare_tokens_both_count_as_covered() {
        let mut engine = SpanEngine::new();
        engine.append_record(RecordInput {
            id: "adjacent".into(),
            source: "memory".into(),
            timestamp_epoch: Some(1),
            timestamp_label: None,
            session_id: Some("s".into()),
            text: "Zebraxylophone QX-9317".into(),
        });
        let output = search(&engine, "Zebraxylophone QX-9317", 500);
        assert_eq!(output.verdict, crate::abstain::Verdict::Grounded);
        assert!(
            !output
                .missing_spans
                .iter()
                .any(|span| span.eq_ignore_ascii_case("qx-9317")),
            "QX-9317 was reported missing: {:?}",
            output.missing_spans
        );
    }

    #[test]
    fn alpha_vector_parser_query_is_grounded() {
        let mut engine = SpanEngine::new();
        engine.append_record(RecordInput {
            id: "code".into(),
            source: "synthetic".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: "fn parse_alpha_vector() -> Result<AlphaVector, ParseError>".into(),
        });
        let output = search(&engine, "Which function parses AlphaVector?", 500);
        assert_eq!(output.verdict, crate::abstain::Verdict::Grounded);
    }

    #[test]
    fn answerable_japanese_query_remains_grounded() {
        let mut engine = SpanEngine::new();
        engine.append_record(RecordInput {
            id: "ja".into(),
            source: "synthetic".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: "日本語の README が説明する決定論的な検索エンジンは ChronoResonance です。これは長い対話向けの検索エンジンです。".into(),
        });
        let output = search(
            &engine,
            "日本語の README が説明する決定論的な検索エンジンは？",
            500,
        );
        assert_eq!(output.verdict, crate::abstain::Verdict::Grounded);
    }

    #[test]
    fn interleaved_append_search_matches_batch_after_final_append() {
        let inputs = vec![
            RecordInput {
                id: "target".into(),
                source: "memory".into(),
                timestamp_epoch: Some(1),
                timestamp_label: None,
                session_id: Some("s".into()),
                text: "intro line\nAlice keeps Zebraxylophone QX-9317 here\ncommon closing line"
                    .into(),
            },
            RecordInput {
                id: "filler".into(),
                source: "memory".into(),
                timestamp_epoch: Some(2),
                timestamp_label: None,
                session_id: Some("s".into()),
                text: "common closing line common closing line common closing line".into(),
            },
        ];
        let mut interleaved = SpanEngine::new();
        interleaved.append_record(inputs[0].clone());
        let _ = search(&interleaved, "Where is Zebraxylophone QX-9317?", 500);
        interleaved.append_record(inputs[1].clone());
        let interleaved_output = search(&interleaved, "Where is Zebraxylophone QX-9317?", 500);

        let mut batch = SpanEngine::new();
        batch.append_batch(inputs);
        let batch_output = search(&batch, "Where is Zebraxylophone QX-9317?", 500);

        assert_eq!(interleaved_output.verdict, batch_output.verdict);
        assert_eq!(interleaved_output.rendered, batch_output.rendered);
        assert_eq!(interleaved_output.spans.len(), batch_output.spans.len());
        for (left, right) in interleaved_output.spans.iter().zip(&batch_output.spans) {
            assert_eq!(left.record_id, right.record_id);
            assert_eq!(left.byte_start, right.byte_start);
            assert_eq!(left.byte_end, right.byte_end);
            assert_eq!(left.text, right.text);
            assert_eq!(left.score.to_bits(), right.score.to_bits());
        }
    }
}
