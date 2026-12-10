use crate::abstain::{evaluate_abstention, AbstentionReport};
use crate::fork::{detect_state_diffs, StateDiff};
use crate::model::{
    estimate_tokens, high_surprisal_motifs, normalize_text, same_local_line, same_record_context,
    seed_key, FastMap, SeedLookupScratch, SpanEngine, TIMESTAMP_POSITION_FLAG,
};
use crate::span::{
    compact_group_tag, compact_header_enabled, extract_spans, matched_local_window_range,
    near_duplicate_window_texts, render_group_header, sort_spans_for_render, ExtractedSpan,
    SpanAnchor,
};
use serde::Serialize;
use std::collections::HashSet;

const ALPHA: f64 = 0.18;
const MAX_QUERY_SEEDS: usize = 24;
const MIN_POSTING_LIMIT: usize = 256;
const MAX_POSTING_LIMIT: usize = 2048;
const LARGE_CORPUS_RECORDS: usize = 1500;
const SEED_SKIP_CORPUS_FLOOR: usize = 500;
const RARITY_CORPUS_FLOOR: usize = 48;
const LOCAL_WINDOW_BYTES: usize = 2048;

fn posting_limit(engine: &SpanEngine) -> usize {
    (engine.record_count() / 2).clamp(MIN_POSTING_LIMIT, MAX_POSTING_LIMIT)
}

fn candidate_limit(engine: &SpanEngine) -> usize {
    if engine.record_count() >= LARGE_CORPUS_RECORDS {
        512
    } else {
        256
    }
}

fn rarity_copy_cost(df: usize, record_count: usize) -> f64 {
    if record_count < RARITY_CORPUS_FLOOR {
        return (1.0 + df as f64).log2();
    }
    let df_rate = df as f64 / record_count.max(1) as f64;
    (1.0 + 48.0 * df_rate).log2()
}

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
    pub timestamp: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct Candidate {
    pub record_index: usize,
    pub matches: Vec<MatchedRange>,
    pub static_gain: f64,
    pub associative_gain: f64,
    pub associative_focus: Option<(usize, usize)>,
    pub pair_gain: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct SelectedAnchor {
    pub record_index: usize,
    pub matches: Vec<MatchedRange>,
    pub gain: f64,
    pub bridge: bool,
    pub focus_override: Option<(usize, usize)>,
    pub adds_query_bytes: bool,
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
    if query.as_bytes().get(query_start..query_end)?
        != record.as_bytes().get(record_start..record_end)?
    {
        return None;
    }

    // Bytewise prefix/suffix expansion uses memcmp-style contiguous scans and
    // then backs off partial UTF-8 sequences. That is equivalent to the former
    // char-at-a-time loop because both anchors begin on char boundaries.
    let query_bytes = query.as_bytes();
    let record_bytes = record.as_bytes();
    let mut common = 0usize;
    while query_end + common < query.len()
        && record_end + common < record.len()
        && query_bytes[query_end + common] == record_bytes[record_end + common]
    {
        common += 1;
    }
    let mut extended_query_end = query_end + common;
    let mut extended_record_end = record_end + common;
    while extended_query_end > query_end && !query.is_char_boundary(extended_query_end) {
        extended_query_end -= 1;
        extended_record_end -= 1;
    }
    query_end = extended_query_end;
    record_end = extended_record_end;

    let mut common = 0usize;
    while common < query_start
        && common < record_start
        && query_bytes[query_start - 1 - common] == record_bytes[record_start - 1 - common]
    {
        common += 1;
    }
    let mut extended_query_start = query_start - common;
    let mut extended_record_start = record_start - common;
    while extended_query_start < query_start
        && (!query.is_char_boundary(extended_query_start)
            || !record.is_char_boundary(extended_record_start))
    {
        extended_query_start += 1;
        extended_record_start += 1;
    }
    query_start = extended_query_start;
    record_start = extended_record_start;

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

fn static_gain(
    analysis: &QueryAnalysis,
    matches: &[MatchedRange],
    intervals: &mut Vec<(usize, usize)>,
) -> f64 {
    if matches.is_empty() {
        return 0.0;
    }
    intervals.clear();
    intervals.extend(
        matches
            .iter()
            .map(|item| (item.query_start, item.query_end)),
    );
    intervals.sort_unstable();
    let mut copy_total = 0.0;
    for item in matches {
        copy_total += item.copy_cost_per_byte * (item.query_end - item.query_start) as f64;
    }
    let mut bits = 0.0;
    let mut covered_start: Option<usize> = None;
    let mut covered_end = 0usize;
    for (start, end) in intervals.drain(..) {
        if let Some(merge_start) = covered_start {
            if start <= covered_end {
                covered_end = covered_end.max(end);
                continue;
            }
            bits += analysis.bits(merge_start, covered_end);
        }
        covered_start = Some(start);
        covered_end = end;
    }
    if let Some(start) = covered_start {
        bits += analysis.bits(start, covered_end);
    }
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
            let ordered = item.timestamp == last.timestamp
                && item.query_start >= last.query_end
                && item.record_start >= last.record_end;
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

fn retrieve_direct_candidates(engine: &SpanEngine, analysis: &QueryAnalysis) -> Vec<Candidate> {
    type SeedHit = (usize, usize, usize, usize, usize, bool);
    let mut hits_by_record: FastMap<usize, Vec<SeedHit>> = FastMap::with_capacity_and_hasher(
        engine.record_count().min(candidate_limit(engine)).max(8),
        Default::default(),
    );
    let seeds = select_query_seeds(analysis);
    let mut lookup_scratch = SeedLookupScratch::default();
    let record_count = engine.record_count().max(1);
    let limit = posting_limit(engine);
    let seed_dfs: Vec<usize> = seeds
        .iter()
        .map(|seed| engine.seeds.doc_freq(seed.key))
        .collect();
    let has_rare_seed = engine.record_count() >= SEED_SKIP_CORPUS_FLOOR
        && seed_dfs
            .iter()
            .any(|&df| df > 0 && (df as f64) / (record_count as f64) <= 0.35);
    for (seed, df) in seeds.into_iter().zip(seed_dfs) {
        if df == 0 {
            continue;
        }
        let df_rate = (df as f64) / (record_count as f64);
        if has_rare_seed && df_rate > 0.35 {
            continue;
        }
        let df = engine
            .seeds
            .lookup_into(seed.key, limit, &mut lookup_scratch);
        let seed_length = seed.end - seed.start;
        for &(record_index, raw_position) in lookup_scratch.hits() {
            let timestamp = (raw_position as u32 & TIMESTAMP_POSITION_FLAG) != 0;
            let record_position = raw_position & !(TIMESTAMP_POSITION_FLAG as usize);
            hits_by_record
                .entry(record_index)
                .or_insert_with(|| Vec::with_capacity(4))
                .push((
                    seed.start,
                    seed.end,
                    record_position,
                    df,
                    seed_length,
                    timestamp,
                ));
        }
    }

    let mut candidates = Vec::with_capacity(hits_by_record.len());
    let mut gain_intervals = Vec::new();
    let mut best_by_diagonal: FastMap<(isize, bool), SeedHit> = FastMap::default();
    let mut diagonal_hits: Vec<SeedHit> = Vec::new();
    for (record_index, hits) in hits_by_record {
        let Some(record) = engine.record(record_index) else {
            continue;
        };
        let mut matches = Vec::new();
        best_by_diagonal.clear();
        diagonal_hits.clear();
        for hit in hits {
            let (query_start, _, record_position, df, _, timestamp) = hit;
            let diagonal = (record_position as isize - query_start as isize, timestamp);
            let replace = best_by_diagonal.get(&diagonal).is_none_or(|existing| {
                df < existing.3 || (df == existing.3 && query_start < existing.0)
            });
            if replace {
                best_by_diagonal.insert(diagonal, hit);
            }
        }
        diagonal_hits.extend(best_by_diagonal.values().copied());
        diagonal_hits.sort_by(|a, b| a.0.cmp(&b.0).then(a.2.cmp(&b.2)).then(a.5.cmp(&b.5)));
        for (query_start, query_end, record_position, df, seed_length, timestamp) in
            diagonal_hits.iter().copied()
        {
            let match_text = if timestamp {
                record.normalized_timestamp.as_deref()
            } else {
                Some(record.normalized.as_str())
            };
            let Some(match_text) = match_text else {
                continue;
            };
            let window_len = match_text.len().clamp(2, LOCAL_WINDOW_BYTES);
            // A compressed copy must pay for both its displacement in the
            // local window and the corpus-relative rarity of the seed that
            // found it. The rarity denominator keeps the cost invariant
            // when the same proportional corpus grows from tens to
            // thousands of records. Very small corpora keep the prior raw
            // document-frequency cost before relative frequencies become
            // meaningful, while the scaled window term keeps an
            // isolated three-byte ASCII coincidence approximately
            // bit-neutral and preserves the large positive gain of
            // contiguous symbols and CJK phrases.
            let copy_total = 1.35 * (window_len as f64).log2() + rarity_copy_cost(df, record_count);
            let backward_room = query_start.min(record_position);
            let forward_room = (analysis.normalized.len() - query_end).min(
                match_text
                    .len()
                    .saturating_sub(record_position.saturating_add(seed_length)),
            );
            let max_bits = analysis.bits(
                query_start - backward_room,
                (query_end + forward_room).min(analysis.normalized.len()),
            );
            if max_bits <= copy_total {
                continue;
            }
            if let Some((qs, qe, rs, re)) = extend_match(
                &analysis.normalized,
                match_text,
                query_start,
                query_end,
                record_position,
                seed_length,
            ) {
                let byte_length = (qe - qs).max(1) as f64;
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
                    timestamp,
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
                    if item.weight > last.weight {
                        last.weight = item.weight;
                    }
                    if item.copy_cost_per_byte < last.copy_cost_per_byte {
                        last.copy_cost_per_byte = item.copy_cost_per_byte;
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

        let mut timestamp_matches: Vec<_> = matches
            .iter()
            .copied()
            .filter(|item| item.timestamp)
            .collect();
        let mut text_matches: Vec<_> = matches
            .iter()
            .copied()
            .filter(|item| !item.timestamp)
            .collect();
        merge_separator_bridged_matches(
            &analysis.normalized,
            &record.normalized,
            &mut text_matches,
            analysis,
        );
        if let Some(timestamp) = &record.normalized_timestamp {
            merge_separator_bridged_matches(
                &analysis.normalized,
                timestamp,
                &mut timestamp_matches,
                analysis,
            );
        }
        matches = text_matches;

        // Long records are not allowed to aggregate independent coincidences
        // from opposite ends of the file. Evaluate every localized compression
        // window and keep only the strongest contiguous explanation. Timestamp
        // metadata lives in a separate coordinate space and is reattached only
        // after this text-window calculation.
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
                let gain = static_gain(analysis, &group, &mut gain_intervals);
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
        matches.extend(timestamp_matches);
        matches.truncate(12);
        let gain = static_gain(analysis, &matches, &mut gain_intervals);
        if gain > 0.0 {
            candidates.push(Candidate {
                record_index,
                matches,
                static_gain: gain,
                associative_gain: 0.0,
                associative_focus: None,
                pair_gain: 0.0,
            });
        }
    }
    candidates.sort_by_key(|candidate| candidate.record_index);
    apply_pair_synergy(engine, analysis, &mut candidates);
    candidates.sort_by(|a, b| {
        let score_a = a.static_gain + a.pair_gain;
        let score_b = b.static_gain + b.pair_gain;
        score_b
            .total_cmp(&score_a)
            .then(a.record_index.cmp(&b.record_index))
    });
    candidates
}

fn apply_associative_pulse_list(
    engine: &SpanEngine,
    mut candidates: Vec<Candidate>,
    pulses: Vec<(usize, AssociativePulse)>,
) -> Vec<Candidate> {
    for (record_index, pulse) in pulses {
        if let Some(candidate) = candidates
            .iter_mut()
            .find(|candidate| candidate.record_index == record_index)
        {
            candidate.associative_gain = pulse.gain;
            candidate.associative_focus = Some((pulse.focus_start, pulse.focus_end));
        } else {
            candidates.push(Candidate {
                record_index,
                matches: Vec::new(),
                static_gain: 0.0,
                associative_gain: pulse.gain,
                associative_focus: Some((pulse.focus_start, pulse.focus_end)),
                pair_gain: 0.0,
            });
        }
    }
    candidates.sort_by(|a, b| {
        let score_a = a.static_gain + a.associative_gain + a.pair_gain;
        let score_b = b.static_gain + b.associative_gain + b.pair_gain;
        score_b
            .total_cmp(&score_a)
            .then(a.record_index.cmp(&b.record_index))
    });
    candidates.truncate(candidate_limit(engine));
    candidates
}

fn apply_associative_pulses(
    engine: &SpanEngine,
    analysis: &QueryAnalysis,
    candidates: Vec<Candidate>,
) -> Vec<Candidate> {
    let pulses = associative_pulses(engine, analysis);
    apply_associative_pulse_list(engine, candidates, pulses)
}

pub(crate) fn retrieve_candidates(engine: &SpanEngine, analysis: &QueryAnalysis) -> Vec<Candidate> {
    let direct = retrieve_direct_candidates(engine, analysis);
    apply_associative_pulses(engine, analysis, direct)
}

#[derive(Clone, Copy, Debug, Default)]
struct AssociativePulse {
    gain: f64,
    focus_start: usize,
    focus_end: usize,
    best_mass: f64,
}

/// Project high-surprisal query motifs through the corpus-induced PMI
/// codebook. The resulting pulse is deliberately small and is never converted
/// into direct query coverage; abstention continues to see only exact copies.
fn associative_pulses(
    engine: &SpanEngine,
    analysis: &QueryAnalysis,
) -> Vec<(usize, AssociativePulse)> {
    let direct_query_bits: f64 = analysis
        .byte_bits
        .iter()
        .take(analysis.normalized.len())
        .map(|bit| f64::from(*bit))
        .sum();
    if direct_query_bits <= 0.0 {
        return Vec::new();
    }
    let codebook = engine.ensure_pmi_codebook();
    let query_motifs = high_surprisal_motifs(&engine.model, &analysis.normalized, 8);
    let mut raw: FastMap<usize, AssociativePulse> = FastMap::default();
    for motif in query_motifs {
        if motif.total_bits <= 0.0 {
            continue;
        }
        for &(neighbor_id, pmi) in codebook.neighbors_for(&motif.text) {
            let neighbor = codebook.motif_text(neighbor_id);
            if neighbor.is_empty() || analysis.normalized.contains(neighbor) {
                continue;
            }
            let mass = motif.total_bits * 0.08 * (pmi.min(4.0) / 2.0);
            if mass <= 0.0 {
                continue;
            }
            for &record_index in codebook.postings_for(neighbor) {
                let record_index = record_index as usize;
                let Some(record) = engine.record(record_index) else {
                    continue;
                };
                let Some(focus_start) = record.normalized.find(neighbor) else {
                    continue;
                };
                let focus_end = focus_start + neighbor.len();
                let entry = raw.entry(record_index).or_insert(AssociativePulse {
                    focus_start,
                    focus_end,
                    best_mass: mass,
                    ..AssociativePulse::default()
                });
                entry.gain += mass;
                if mass > entry.best_mass
                    || (mass == entry.best_mass && focus_start < entry.focus_start)
                {
                    entry.best_mass = mass;
                    entry.focus_start = focus_start;
                    entry.focus_end = focus_end;
                }
            }
        }
    }
    let cap = 0.30 * direct_query_bits;
    let mut keys: Vec<_> = raw.keys().copied().collect();
    keys.sort_unstable();
    let total: f64 = keys
        .iter()
        .filter_map(|key| raw.get(key))
        .map(|pulse| pulse.gain)
        .sum();
    if total > cap && total > 0.0 {
        let scale = cap / total;
        for key in keys {
            if let Some(pulse) = raw.get_mut(&key) {
                pulse.gain *= scale;
                pulse.best_mass *= scale;
            }
        }
    }
    let mut out: Vec<_> = raw.into_iter().collect();
    out.sort_by_key(|(record_index, _)| *record_index);
    out
}

fn high_surprisal_byte_mask(analysis: &QueryAnalysis) -> Vec<bool> {
    let len = analysis.normalized.len();
    if len == 0 {
        return Vec::new();
    }
    let bits: Vec<f64> = analysis
        .byte_bits
        .iter()
        .take(len)
        .map(|bit| f64::from(*bit))
        .collect();
    let mean = bits.iter().sum::<f64>() / len as f64;
    let variance = bits
        .iter()
        .map(|bit| (bit - mean) * (bit - mean))
        .sum::<f64>()
        / len as f64;
    let threshold = (mean + 0.35 * variance.sqrt()).max(2.1);
    bits.iter().map(|bit| *bit >= threshold).collect()
}

fn apply_pair_synergy(engine: &SpanEngine, analysis: &QueryAnalysis, candidates: &mut [Candidate]) {
    if candidates.len() < 2 {
        return;
    }
    let high = high_surprisal_byte_mask(analysis);
    if high.is_empty() {
        return;
    }
    let masks: Vec<Vec<bool>> = candidates
        .iter()
        .map(|candidate| {
            let mut covered = vec![false; high.len()];
            for item in &candidate.matches {
                for byte in item.query_start..item.query_end.min(high.len()) {
                    if byte >= item.query_start && high[byte] {
                        covered[byte] = true;
                    }
                }
            }
            covered
        })
        .collect();
    let bit_sums: Vec<f64> = masks
        .iter()
        .map(|mask| {
            mask.iter()
                .enumerate()
                .filter(|(_, covered)| **covered)
                .map(|(byte, _)| f64::from(analysis.byte_bits[byte]))
                .sum()
        })
        .collect();
    let positions: FastMap<usize, usize> = candidates
        .iter()
        .enumerate()
        .map(|(index, candidate)| (candidate.record_index, index))
        .collect();
    let mut additions = vec![0.0; candidates.len()];
    for left in 0..candidates.len() {
        let Some(right_record) = structural_neighbor(engine, candidates[left].record_index, 1)
        else {
            continue;
        };
        let Some(&right) = positions.get(&right_record) else {
            continue;
        };
        let duplicate_records = engine
            .record(candidates[left].record_index)
            .zip(engine.record(right_record))
            .is_some_and(|(left_record, right_record)| {
                left_record.normalized == right_record.normalized
            });
        if duplicate_records {
            continue;
        }
        let mut union_bits = 0.0;
        for byte in 0..high.len() {
            if masks[left][byte] || masks[right][byte] {
                union_bits += f64::from(analysis.byte_bits[byte]);
            }
        }
        let max_bits = bit_sums[left].max(bit_sums[right]);
        if union_bits <= max_bits + 1e-6 {
            continue;
        }
        let synergy = union_bits - max_bits;
        let propagated = 0.45 * synergy;
        additions[left] += propagated;
        additions[right] += propagated;
    }
    for (candidate, addition) in candidates.iter_mut().zip(additions) {
        candidate.pair_gain += addition;
    }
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

fn matched_text_focus(
    matches: &[MatchedRange],
    fallback: Option<(usize, usize)>,
) -> Option<(usize, usize)> {
    matches
        .iter()
        .filter(|item| !item.timestamp)
        .max_by(|a, b| {
            a.weight
                .total_cmp(&b.weight)
                .then((a.query_end - a.query_start).cmp(&(b.query_end - b.query_start)))
        })
        .map(|item| (item.record_start, item.record_end))
        .or(fallback)
}

fn adds_new_query_bytes(candidate: &Candidate, covered: &[bool]) -> bool {
    candidate.matches.iter().any(|item| {
        (item.query_start..item.query_end).any(|byte| !covered.get(byte).copied().unwrap_or(false))
    })
}

fn exact_duplicate_selected(
    engine: &SpanEngine,
    anchors: &[SelectedAnchor],
    record_index: usize,
) -> bool {
    anchors.iter().any(|anchor| {
        engine
            .record(anchor.record_index)
            .zip(engine.record(record_index))
            .is_some_and(|(chosen, current)| chosen.normalized == current.normalized)
    })
}

type WindowCache = FastMap<(usize, usize, usize), (usize, usize)>;

fn cached_matched_window(
    engine: &SpanEngine,
    cache: &mut WindowCache,
    record_index: usize,
    focus: (usize, usize),
) -> Option<(usize, usize)> {
    let key = (record_index, focus.0, focus.1);
    if let Some(window) = cache.get(&key) {
        return Some(*window);
    }
    let record = engine.record(record_index)?;
    let window = matched_local_window_range(record, focus.0, focus.1);
    cache.insert(key, window);
    Some(window)
}

fn near_duplicate_selected(
    engine: &SpanEngine,
    candidate: &Candidate,
    anchors: &[SelectedAnchor],
    covered: &[bool],
    window_cache: &mut WindowCache,
) -> bool {
    if adds_new_query_bytes(candidate, covered) {
        return false;
    }
    let Some(record) = engine.record(candidate.record_index) else {
        return false;
    };
    let has_context_anchor = anchors.iter().any(|anchor| {
        engine
            .record(anchor.record_index)
            .is_some_and(|other| same_record_context(record, other))
    });
    if !has_context_anchor {
        return false;
    }
    let Some(focus) = matched_text_focus(&candidate.matches, candidate.associative_focus) else {
        return false;
    };
    let Some(window) = cached_matched_window(engine, window_cache, candidate.record_index, focus)
    else {
        return false;
    };
    let window_text = &record.normalized[window.0..window.1];
    anchors.iter().any(|anchor| {
        let Some(other) = engine.record(anchor.record_index) else {
            return false;
        };
        if !same_record_context(record, other) {
            return false;
        }
        let Some(other_focus) = matched_text_focus(&anchor.matches, anchor.focus_override) else {
            return false;
        };
        let Some(other_window) =
            cached_matched_window(engine, window_cache, anchor.record_index, other_focus)
        else {
            return false;
        };
        near_duplicate_window_texts(
            record,
            focus,
            window_text,
            other,
            other_focus,
            &other.normalized[other_window.0..other_window.1],
        )
    })
}

fn absorb_candidate_coverage(
    analysis: &QueryAnalysis,
    candidate: &Candidate,
    residual: &mut [f64],
    covered: &mut [bool],
) {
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
}

fn refresh_marginal_gains(
    analysis: &QueryAnalysis,
    candidates: &[Candidate],
    residual: &[f64],
    changed: &[MatchedRange],
    marginal_gains: &mut [f64],
) {
    for (index, candidate) in candidates.iter().enumerate() {
        let overlaps = candidate.matches.iter().any(|item| {
            changed.iter().any(|changed_item| {
                item.query_start < changed_item.query_end
                    && changed_item.query_start < item.query_end
            })
        });
        if overlaps {
            marginal_gains[index] = marginal_gain(analysis, candidate, residual);
        }
    }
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
    let mut marginal_gains: Vec<f64> = candidates
        .iter()
        .map(|candidate| marginal_gain(analysis, candidate, &residual))
        .collect();
    let mut window_cache = WindowCache::default();
    while anchors.len() < max_anchors {
        let mut best: Option<(usize, f64)> = None;
        for (index, candidate) in candidates.iter().enumerate() {
            if chosen[index] {
                continue;
            }
            let gain = marginal_gains[index]
                + 0.60 * candidate.static_gain
                + neighborhood_gain[index]
                + candidate.associative_gain
                + candidate.pair_gain;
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
        if exact_duplicate_selected(engine, &anchors, candidates[index].record_index)
            || near_duplicate_selected(
                engine,
                &candidates[index],
                &anchors,
                &covered,
                &mut window_cache,
            )
        {
            chosen[index] = true;
            continue;
        }
        chosen[index] = true;
        let candidate = &candidates[index];
        let adds_query_bytes = adds_new_query_bytes(candidate, &covered);
        absorb_candidate_coverage(analysis, candidate, &mut residual, &mut covered);
        refresh_marginal_gains(
            analysis,
            candidates,
            &residual,
            &candidate.matches,
            &mut marginal_gains,
        );
        anchors.push(SelectedAnchor {
            record_index: candidate.record_index,
            matches: candidate.matches.iter().copied().take(5).collect(),
            gain,
            bridge,
            focus_override: candidate.associative_focus,
            adds_query_bytes,
        });
    }

    let primary_gain_floor = anchors
        .iter()
        .map(|anchor| anchor.gain)
        .filter(|gain| gain.is_finite() && *gain > 0.0)
        .fold(f64::INFINITY, f64::min);
    while anchors.len() < max_anchors {
        let mut best: Option<(usize, f64)> = None;
        for (index, candidate) in candidates.iter().enumerate() {
            if chosen[index] || (candidate.static_gain <= 0.0 && candidate.associative_gain <= 0.0)
            {
                continue;
            }
            let base_gain = marginal_gains[index]
                + 0.60 * candidate.static_gain
                + neighborhood_gain[index]
                + candidate.associative_gain
                + candidate.pair_gain;
            if base_gain <= 0.0 {
                continue;
            }
            let source_count = anchors
                .iter()
                .filter(|anchor| {
                    engine
                        .record(anchor.record_index)
                        .zip(engine.record(candidate.record_index))
                        .is_some_and(|(selected, current)| selected.source == current.source)
                })
                .count() as f64;
            let source_saturation = 1.0 / (1.0 + source_count).powf(1.35);
            let mut gain = 0.55 * base_gain * source_saturation;
            if primary_gain_floor.is_finite() {
                gain = gain.min(primary_gain_floor * 0.95);
            }
            if gain <= 0.0 {
                continue;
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
        if exact_duplicate_selected(engine, &anchors, candidates[index].record_index)
            || near_duplicate_selected(
                engine,
                &candidates[index],
                &anchors,
                &covered,
                &mut window_cache,
            )
        {
            chosen[index] = true;
            continue;
        }
        chosen[index] = true;
        let candidate = &candidates[index];
        let adds_query_bytes = adds_new_query_bytes(candidate, &covered);
        absorb_candidate_coverage(analysis, candidate, &mut residual, &mut covered);
        refresh_marginal_gains(
            analysis,
            candidates,
            &residual,
            &candidate.matches,
            &mut marginal_gains,
        );
        anchors.push(SelectedAnchor {
            record_index: candidate.record_index,
            matches: candidate.matches.iter().copied().take(5).collect(),
            gain,
            bridge,
            focus_override: candidate.associative_focus,
            adds_query_bytes,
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

fn structural_neighbor(engine: &SpanEngine, record_index: usize, step: isize) -> Option<usize> {
    let neighbor = record_index.checked_add_signed(step)?;
    let current = engine.record(record_index)?;
    let record = engine.record(neighbor)?;
    same_local_line(current, record).then_some(neighbor)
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
        let Some(best) = best_match(anchor) else {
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
    anchor
        .matches
        .iter()
        .filter(|item| !item.timestamp)
        .max_by(|a, b| {
            a.weight
                .total_cmp(&b.weight)
                .then((a.query_end - a.query_start).cmp(&(b.query_end - b.query_start)))
        })
}

fn focus_span_anchors(engine: &SpanEngine, anchors: &[SelectedAnchor]) -> Vec<SpanAnchor> {
    let mut out = Vec::new();
    for anchor in anchors {
        let Some(best) = best_match(anchor) else {
            let timestamp_only = anchor.matches.iter().any(|item| item.timestamp);
            let fallback = anchor.focus_override.or_else(|| {
                timestamp_only.then(|| {
                    (
                        0,
                        engine
                            .record(anchor.record_index)
                            .map(|record| record.normalized.len().min(1))
                            .unwrap_or(0),
                    )
                })
            });
            if let Some((start, end)) = fallback {
                out.push(SpanAnchor {
                    record_index: anchor.record_index,
                    normalized_start: start,
                    normalized_end: end,
                    score: anchor.gain,
                    bridge: anchor.bridge,
                    adds_query_bytes: anchor.adds_query_bytes,
                });
            }
            continue;
        };
        out.push(SpanAnchor {
            record_index: anchor.record_index,
            normalized_start: best.record_start,
            normalized_end: best.record_end,
            score: anchor.gain,
            bridge: anchor.bridge,
            adds_query_bytes: anchor.adds_query_bytes,
        });
        let long_record = engine
            .record(anchor.record_index)
            .is_some_and(|record| record.normalized.len() >= MULTI_FOCUS_MIN_RECORD_BYTES);
        if !long_record {
            continue;
        }
        let mut distant: Option<&MatchedRange> = None;
        for item in anchor.matches.iter().filter(|item| !item.timestamp) {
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
                adds_query_bytes: anchor.adds_query_bytes,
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
            old.adds_query_bytes |= item.adds_query_bytes;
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
                        adds_query_bytes: false,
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

fn weakest_render_span_position(spans: &[ExtractedSpan]) -> Option<usize> {
    spans
        .iter()
        .enumerate()
        .min_by(|(_, left), (_, right)| {
            left.score
                .total_cmp(&right.score)
                .then(right.record_index.cmp(&left.record_index))
        })
        .map(|(position, _)| position)
}

fn render_verdict(report: &AbstentionReport, budget_tokens: usize) -> String {
    if budget_tokens <= 800 {
        format!(
            "[Verdict] {:?} c={:.2} cov={:.2}\n",
            report.verdict, report.confidence, report.coverage_ratio
        )
    } else {
        format!(
            "[Verdict] {:?} c={:.3} cov={:.3} rare={:.3} bits={:.2}/{:.2}\n",
            report.verdict,
            report.confidence,
            report.coverage_ratio,
            report.rare_coverage,
            report.explained_bits,
            report.total_bits
        )
    }
}

fn trim_render_text_to_tokens(text: &str, token_cap: usize) -> String {
    let trimmed = text.trim();
    if estimate_tokens(trimmed) <= token_cap {
        return trimmed.to_owned();
    }
    let mut end = trimmed.len();
    while end > 0 {
        let piece = trimmed[..end].trim_end();
        let tokens = estimate_tokens(piece);
        if tokens <= token_cap {
            return piece.to_owned();
        }
        let trim_bytes = ((tokens - token_cap) * 2).max(1);
        end = piece.len().saturating_sub(trim_bytes);
        while end > 0 && !trimmed.is_char_boundary(end) {
            end -= 1;
        }
    }
    String::new()
}

fn trailing_render_text_to_tokens(text: &str, token_cap: usize) -> String {
    let trimmed = text.trim();
    if estimate_tokens(trimmed) <= token_cap {
        return trimmed.to_owned();
    }
    let positions: Vec<usize> = trimmed
        .char_indices()
        .map(|(index, _)| index)
        .chain(std::iter::once(trimmed.len()))
        .collect();
    for start in positions.into_iter().skip(1) {
        let piece = trimmed[start..].trim_start();
        if estimate_tokens(piece) <= token_cap {
            return piece.to_owned();
        }
    }
    String::new()
}

fn shared_prefix_bytes(left: &str, right: &str) -> usize {
    let mut bytes = 0usize;
    for (left_char, right_char) in left.chars().zip(right.chars()) {
        if left_char != right_char {
            break;
        }
        bytes += left_char.len_utf8();
    }
    bytes
}

fn shared_suffix_bytes(left: &str, right: &str) -> usize {
    let max = left.len().min(right.len());
    let left_bytes = left.as_bytes();
    let right_bytes = right.as_bytes();
    let mut bytes = 0usize;
    while bytes < max && left_bytes[left.len() - 1 - bytes] == right_bytes[right.len() - 1 - bytes]
    {
        bytes += 1;
    }
    while bytes > 0 {
        let left_start = left.len() - bytes;
        let right_start = right.len() - bytes;
        if left.is_char_boundary(left_start) && right.is_char_boundary(right_start) {
            break;
        }
        bytes -= 1;
    }
    bytes
}

fn compact_state_diff_text(text: &str, other: &str, token_cap: usize) -> String {
    let trimmed = text.trim();
    if estimate_tokens(trimmed) <= token_cap {
        return trimmed.to_owned();
    }
    let other = other.trim();
    let prefix = shared_prefix_bytes(trimmed, other);
    let suffix = shared_suffix_bytes(trimmed, other).min(trimmed.len().saturating_sub(prefix));
    let divergence_end = trimmed.len().saturating_sub(suffix).max(prefix);
    let divergence = trimmed.get(prefix..divergence_end).unwrap_or("");
    let divergence_tokens = estimate_tokens(divergence);
    if divergence_tokens >= token_cap {
        return trailing_render_text_to_tokens(divergence, token_cap);
    }
    let before_cap = (token_cap - divergence_tokens) / 2;
    let before = trailing_render_text_to_tokens(&trimmed[..prefix], before_cap);
    let used = divergence_tokens + estimate_tokens(&before);
    let after_cap = token_cap.saturating_sub(used);
    let after = trim_render_text_to_tokens(&trimmed[divergence_end..], after_cap);
    let compacted = format!("{before}{divergence}{after}");
    if estimate_tokens(&compacted) <= token_cap {
        compacted
    } else {
        trim_render_text_to_tokens(&compacted, token_cap)
    }
}

fn compose_rendered(
    spans: &[ExtractedSpan],
    diffs: &[StateDiff],
    report: &AbstentionReport,
    budget_tokens: usize,
) -> String {
    let compact = compact_header_enabled(budget_tokens);
    let mut out = String::new();
    let mut group_labels: std::collections::BTreeMap<(String, Option<String>), Option<String>> =
        std::collections::BTreeMap::new();
    for span in spans {
        let key = (span.source.clone(), span.session_id.clone());
        group_labels
            .entry(key)
            .and_modify(|label| {
                if label.as_ref() != span.timestamp_label.as_ref() {
                    *label = None;
                }
            })
            .or_insert_with(|| span.timestamp_label.clone());
    }
    let mut current_group: Option<(String, Option<String>)> = None;
    for span in spans {
        let group = (span.source.clone(), span.session_id.clone());
        if current_group.as_ref() != Some(&group) {
            out.push_str(&render_group_header(
                &span.source,
                span.session_id.as_deref(),
                group_labels.get(&group).and_then(|label| label.as_deref()),
                compact,
            ));
            current_group = Some(group);
        }
        if compact {
            out.push_str("- ");
        } else {
            out.push_str(&format!("[L{}-{}] ", span.line_start, span.line_end));
        }
        out.push_str(&span.text);
        out.push('\n');
    }
    if !diffs.is_empty() {
        out.push_str("[State Diff]\n");
        let diff_count = if compact {
            diffs.len().min(1)
        } else {
            diffs.len()
        };
        for diff in &diffs[..diff_count] {
            let (earlier_source, later_source, earlier_text, later_text) = if compact {
                (
                    compact_group_tag(&diff.earlier_source, None),
                    compact_group_tag(&diff.later_source, None),
                    compact_state_diff_text(&diff.earlier_text, &diff.later_text, 36),
                    compact_state_diff_text(&diff.later_text, &diff.earlier_text, 36),
                )
            } else {
                (
                    diff.earlier_source.clone(),
                    diff.later_source.clone(),
                    diff.earlier_text.clone(),
                    diff.later_text.clone(),
                )
            };
            out.push_str(&format!(
                "- earlier {earlier_source}: {earlier_text}\n+ later {later_source}: {later_text}\n"
            ));
        }
    }
    out.push_str(&render_verdict(report, budget_tokens));
    if !report.missing_spans.is_empty() {
        out.push_str("[Missing]\n");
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
    // Below this many modelled characters the per-byte surprisal estimate is
    // dominated by estimator variance: every unseen word looks novel, so the
    // lowercase rule would abstain on ordinary vocabulary.
    const MIN_MODELED_CHARS: u64 = 512;
    let trust_lowercase_surprisal = engine.model.total_chars() >= MIN_MODELED_CHARS;
    let chars: Vec<(usize, usize, char)> = analysis
        .normalized
        .char_indices()
        .map(|(start, c)| (start, start + c.len_utf8(), c))
        .collect();
    let indexed_seed_ranges: Vec<(usize, usize, usize)> = select_query_seeds(analysis)
        .into_iter()
        .filter(|seed| engine.seeds.doc_freq(seed.key) > 0)
        .map(|seed| (seed.start, seed.end, seed.end - seed.start))
        .collect();
    let mut out = Vec::new();
    let mut novel_lowercase_candidates: Vec<(String, usize, usize)> = Vec::new();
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
                                    item.timestamp,
                                ))
                            })
                            .collect();
                        intervals.sort_unstable();
                        let mut merged: Vec<(usize, usize, usize, usize, bool)> = Vec::new();
                        for item in intervals {
                            if let Some(last) = merged.last_mut() {
                                let query_connected = item.0 <= last.1;
                                let record_connected = if item.4 != last.4 {
                                    false
                                } else if item.1 <= last.1 {
                                    true
                                } else if item.2 >= last.3 {
                                    engine
                                        .record(candidate.record_index)
                                        .and_then(|record| {
                                            let text = if item.4 {
                                                record.normalized_timestamp.as_deref()
                                            } else {
                                                Some(record.normalized.as_str())
                                            }?;
                                            text.get(last.3..item.2)
                                        })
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
                    if let Some(indexed_best) = indexed_seed_ranges
                        .iter()
                        .filter(|&&(seed_start, seed_end, _)| {
                            seed_start >= byte_start && seed_end <= byte_end
                        })
                        .map(|&(_, _, length)| length)
                        .max()
                    {
                        best = best.max(indexed_best);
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
                        // Novel technical vocabulary is often entirely lowercase
                        // (`hypervisor`, `ontology`). Ordinary verbs can be absent
                        // from terse source text, so long lowercase terms are novel
                        // only when exact-copy evidence leaves at most a two-byte
                        // contiguous overlap. Pure surprisal: no word list involved.
                        let novel_lowercase = trust_lowercase_surprisal
                            && !identifier_like
                            && length >= 8
                            && bits_per_byte >= 3.25
                            && piece.chars().all(|c| c.is_ascii_lowercase());
                        if identifier_like && !out.iter().any(|old| old == piece) {
                            out.push(piece.to_owned());
                        } else if novel_lowercase {
                            novel_lowercase_candidates.push((piece.to_owned(), length, best));
                        }
                    }
                }
            }
        }
    }
    for (piece, _, best) in novel_lowercase_candidates {
        if best <= 2 && !out.iter().any(|old| old == &piece) {
            out.push(piece);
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
    let mut direct_candidates = retrieve_direct_candidates(engine, &analysis);
    direct_candidates.truncate(candidate_limit(engine));
    let direct_limit = if budget_tokens <= 800 { 64 } else { 180 };
    // Abstention is a counterfactual exact-copy measurement. Ranking for
    // rendering may use associative PMI pulses, but the coverage mask and
    // explained-bit total are computed by an independent direct-only pass.
    // The exact-copy pass is therefore always single-owner: when no pulse is
    // present it is also the ranking pass, and when a pulse exists the direct
    // vector is moved into ranking after all exact-copy measurements below.
    let (direct_only_anchors, residual, covered) =
        select_anchors(engine, &analysis, &direct_candidates, direct_limit, false);
    let forced_missing = fragmented_ascii_tokens(engine, query, &analysis, &direct_candidates);
    let strong_nonascii_copy = direct_candidates.iter().any(|candidate| {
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
    let pulses = associative_pulses(engine, &analysis);
    let mut anchors = if pulses.is_empty() {
        direct_only_anchors
    } else {
        let candidates = apply_associative_pulse_list(engine, direct_candidates, pulses);
        select_anchors(engine, &analysis, &candidates, direct_limit, false).0
    };

    let bridges = bridge_strings(engine, &analysis, &anchors);
    let bridge_analyses: Vec<_> = bridges
        .into_iter()
        .take(5)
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
    let report = evaluate_abstention(
        query,
        &analysis.normalized,
        &analysis.byte_bits,
        &covered,
        explained_bits,
        &forced_missing,
        strong_nonascii_copy,
    );

    let verdict_tokens = estimate_tokens(&render_verdict(&report, budget_tokens));
    let reserved_diff_tokens = if budget_tokens <= 800 { 48 } else { 90 };
    let span_budget = budget_tokens.saturating_sub(verdict_tokens + reserved_diff_tokens);
    let span_anchors = diffused_span_anchors(engine, &anchors);
    let spans = extract_spans(engine, &span_anchors, span_budget);
    let activated: HashSet<usize> = spans.iter().map(|span| span.record_index).collect();
    let state_diffs = detect_state_diffs(engine, query, &activated);

    let abstaining = report.verdict == crate::abstain::Verdict::Abstain;
    let mut retained_spans = None;
    let mut render_spans = if abstaining {
        retained_spans = Some(spans);
        Vec::new()
    } else {
        spans
    };
    let mut render_diffs = if abstaining {
        Vec::new()
    } else {
        state_diffs.clone()
    };
    let mut render_report = report.clone();
    sort_spans_for_render(&mut render_spans);
    let mut rendered =
        compose_rendered(&render_spans, &render_diffs, &render_report, budget_tokens);
    while estimate_tokens(&rendered) > budget_tokens {
        if render_spans.len() <= 2 && !render_diffs.is_empty() {
            render_diffs.pop();
        } else if render_spans.len() > 1 {
            let Some(drop_position) = weakest_render_span_position(&render_spans) else {
                break;
            };
            render_spans.remove(drop_position);
        } else if !render_diffs.is_empty() {
            render_diffs.clear();
        } else if !render_report.missing_spans.is_empty() {
            render_report.missing_spans.clear();
        } else if !render_spans.is_empty() {
            render_spans.clear();
        } else {
            break;
        }
        rendered = compose_rendered(&render_spans, &render_diffs, &render_report, budget_tokens);
    }
    truncate_to_budget(&mut rendered, budget_tokens);
    let estimated_tokens = estimate_tokens(&rendered);
    let output_spans = if abstaining {
        retained_spans.unwrap_or_default()
    } else {
        render_spans
    };

    SearchOutput {
        query: query.to_owned(),
        budget_tokens,
        estimated_tokens,
        spans: output_spans,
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
    fn bytewise_extension_preserves_exact_match_coordinates() {
        let extended = extend_match(
            "where does alice live?",
            "alice lives in austin. her badge is ax-17.",
            18,
            21,
            7,
            3,
        );
        assert_eq!(extended, Some((11, 21, 0, 10)));
    }

    fn reference_extend_match(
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

    #[test]
    fn bytewise_extension_matches_char_reference_including_unicode() {
        let cases = [
            (
                "where does alice live?",
                "alice lives in austin. her badge is ax-17.",
                18,
                21,
                7,
            ),
            (
                "zx量子コンパイラ alpha",
                "noise zx量子コンパイラβ evidence",
                5,
                11,
                11,
            ),
            ("emoji 😀compile suffix", "pre 😀compiler suffix", 6, 11, 4),
        ];
        for (query, record, query_start, query_end, record_start) in cases {
            let seed_length = query_end - query_start;
            assert_eq!(
                extend_match(
                    query,
                    record,
                    query_start,
                    query_end,
                    record_start,
                    seed_length
                ),
                reference_extend_match(
                    query,
                    record,
                    query_start,
                    query_end,
                    record_start,
                    seed_length
                ),
                "mismatch for query={query:?} record={record:?}"
            );
        }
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
    fn abstain_rendering_omits_fallback_spans_but_keeps_json_spans() {
        let engine = engine_fixture();
        let output = search(&engine, "What is the Xylophonezebra ZX-8888?", 500);
        assert_eq!(output.verdict, crate::abstain::Verdict::Abstain);
        assert!(!output.spans.is_empty());
        assert!(output
            .spans
            .iter()
            .any(|span| span.text.contains("Zebraxylophone")));
        assert!(!output.rendered.contains("Zebraxylophone"));
        assert!(!output.rendered.contains("blue box"));
        assert!(output.rendered.contains("[Verdict] Abstain"));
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
    fn small_corpus_high_frequency_project_symbol_is_not_seed_skipped() {
        let mut engine = SpanEngine::new();
        for index in 0..40 {
            let text = if index == 0 {
                "packer engine retrieval runtime estimate_tokens counts evidence".to_owned()
            } else if index < 25 {
                format!("packer engine retrieval helper module {index}")
            } else {
                format!("unrelated filler module {index}")
            };
            engine.append_record(RecordInput {
                id: format!("file{index}"),
                source: format!("src/file{index}.rs"),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: None,
                text,
            });
        }

        let query = "packer engine retrieval estimate_tokens";
        let analysis = QueryAnalysis::new(&engine, query);
        let candidates = retrieve_direct_candidates(&engine, &analysis);
        assert!(
            candidates.iter().any(|candidate| candidate
                .matches
                .iter()
                .any(|matched| matched.query_start == 0 && matched.query_end >= 6)),
            "high-frequency project symbol missing from direct candidates: {candidates:?}"
        );

        let output = search(&engine, query, 500);
        assert_eq!(
            output.verdict,
            crate::abstain::Verdict::Grounded,
            "small-corpus project symbol query did not ground: missing={:?} rendered={}",
            output.missing_spans,
            output.rendered
        );
        assert!(
            output.spans.iter().any(|span| span.text.contains("packer")),
            "high-frequency project symbol was not matched directly: {:?}",
            output.spans
        );
        assert!(
            output
                .spans
                .iter()
                .any(|span| span.text.contains("estimate_tokens")),
            "rare symbol was not matched directly: {:?}",
            output.spans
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

    #[test]
    fn timestamp_label_exact_mdl_matching_en_and_ja() {
        let mut english = SpanEngine::new();
        english.append_record(RecordInput {
            id: "en-date".into(),
            source: "memory/en".into(),
            timestamp_epoch: None,
            timestamp_label: Some("8 May 2023".into()),
            session_id: Some("en-session".into()),
            text: "completely unrelated pinecone workshop notes".into(),
        });
        let output = search(&english, "8 May 2023", 500);
        assert!(
            output.spans.iter().any(|span| span.record_id == "en-date"),
            "English timestamp-only evidence was not retrieved: {:?}",
            output.spans
        );
        assert_eq!(output.verdict, crate::abstain::Verdict::Grounded);
        let compact_header =
            render_group_header("memory/en", Some("en-session"), Some("8 May 2023"), true);
        assert!(
            output.rendered.contains(&compact_header),
            "compact group header missing for a timestamp-only hit:\n{}",
            output.rendered
        );
        let roomy = search(&english, "8 May 2023", 2000);
        assert!(
            roomy.rendered.contains("[memory/en | 8 May 2023]"),
            "timestamp label missing from grouped header:\n{}",
            roomy.rendered
        );

        let mut japanese = SpanEngine::new();
        japanese.append_record(RecordInput {
            id: "ja-date".into(),
            source: "memory/ja".into(),
            timestamp_epoch: None,
            timestamp_label: Some("2024年5月".into()),
            session_id: Some("ja-session".into()),
            text: " entirely unrelated orchard notes ".into(),
        });
        let output = search(&japanese, "2024年5月", 500);
        assert!(
            output.spans.iter().any(|span| span.record_id == "ja-date"),
            "Japanese timestamp-only evidence was not retrieved: {:?}",
            output.spans
        );
        assert_eq!(output.verdict, crate::abstain::Verdict::Grounded);

        let mut iso = SpanEngine::new();
        iso.append_record(RecordInput {
            id: "iso-date".into(),
            source: "memory/iso".into(),
            timestamp_epoch: None,
            timestamp_label: Some("2023-05-08".into()),
            session_id: Some("iso-session".into()),
            text: "orthogonal ledger notes without calendar text".into(),
        });
        let output = search(&iso, "2023-05-08", 500);
        assert!(
            output.spans.iter().any(|span| span.record_id == "iso-date"),
            "ISO timestamp-only evidence was not retrieved: {:?}",
            output.spans
        );
        assert_eq!(output.verdict, crate::abstain::Verdict::Grounded);
    }

    #[test]
    fn corpus_pmi_cooccurrence_pulses_are_bounded_and_do_not_ground_unknowns() {
        let mut engine = SpanEngine::new();
        for (id, session, text) in [
            (
                "train-a",
                "train",
                "zebraxylophone lattice harmonics quietly hum",
            ),
            ("train-b", "train", "nebulous quixotic radiator coil"),
            (
                "train-c",
                "train",
                "ordinary workshop clutter fills shelves",
            ),
            ("train-d", "train", "plain packing paper covers boxes"),
            ("train-e", "train", "mundane mugs rest near towels"),
            ("train-f", "train", "simple string ties closed cartons"),
            (
                "target",
                "other",
                "zebraxylophone reappears beside copper wire",
            ),
        ] {
            engine.append_record(RecordInput {
                id: id.into(),
                source: format!("memory/{session}"),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some(session.into()),
                text: text.into(),
            });
        }
        let analysis = QueryAnalysis::new(&engine, "zebraxylophone");
        let candidates = retrieve_candidates(&engine, &analysis);
        let associated = candidates
            .iter()
            .find(|candidate| candidate.record_index == 1)
            .expect("corpus neighbor should become an associative candidate");
        assert!(
            associated.associative_gain > 0.0,
            "missing associative PMI pulse: {associated:?}"
        );
        let direct_query_bits: f64 = analysis
            .byte_bits
            .iter()
            .take(analysis.normalized.len())
            .map(|bit| f64::from(*bit))
            .sum();
        let total_pulse: f64 = candidates
            .iter()
            .map(|candidate| candidate.associative_gain)
            .sum();
        assert!(
            total_pulse <= 0.30 * direct_query_bits + 1e-9,
            "associative pulse mass {total_pulse} exceeded direct bits {direct_query_bits}"
        );

        let unknown = search(&engine, "zxqunseen vortexmantle neverrecordedtoken", 500);
        assert_ne!(unknown.verdict, crate::abstain::Verdict::Grounded);
    }

    #[test]
    fn pmi_recall_never_grounds_quantum_hypervisor_compound() {
        let mut engine = SpanEngine::new();
        for (id, session, text) in [
            (
                "train-a",
                "train",
                "zebraxylophone lattice harmonics quietly hum",
            ),
            ("train-b", "train", "nebulous quixotic radiator coil"),
            (
                "train-c",
                "train",
                "ordinary workshop clutter fills shelves",
            ),
            ("train-d", "train", "plain packing paper covers boxes"),
            ("train-e", "train", "mundane mugs rest near towels"),
            ("train-f", "train", "simple string ties closed cartons"),
            (
                "target",
                "other",
                "zebraxylophone reappears beside copper wire",
            ),
            (
                "frag-a",
                "frag",
                "measurement notes mention ordinary compiler passes",
            ),
            ("frag-b", "frag", "labels classify ordinary compiler passes"),
        ] {
            engine.append_record(RecordInput {
                id: id.into(),
                source: format!("memory/{session}"),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some(session.into()),
                text: text.into(),
            });
        }

        let associative_analysis = QueryAnalysis::new(&engine, "zebraxylophone");
        let associative_candidates = retrieve_candidates(&engine, &associative_analysis);
        assert!(
            associative_candidates
                .iter()
                .any(|candidate| candidate.record_index == 1 && candidate.associative_gain > 0.0),
            "related corpus neighbor did not receive a PMI boost"
        );
        let associative = search(&engine, "zebraxylophone", 500);
        assert!(
            associative
                .spans
                .iter()
                .any(|span| span.record_id == "train-b"),
            "PMI-associated neighbor missing from recall: {:?}",
            associative.spans
        );

        let invented_query = "Explain the quantum hypervisor ontology compiler";
        let invented_analysis = QueryAnalysis::new(&engine, invented_query);
        let invented_candidates = retrieve_candidates(&engine, &invented_analysis);
        assert!(
            invented_candidates
                .iter()
                .any(|candidate| candidate.associative_gain > 0.0),
            "test corpus did not activate a PMI pulse for the compound query"
        );
        let invented = search(&engine, invented_query, 500);
        assert!(
            matches!(
                invented.verdict,
                crate::abstain::Verdict::Abstain | crate::abstain::Verdict::Partial
            ),
            "invented compound was over-grounded: {:?} confidence={} missing={:?}",
            invented.verdict,
            invented.confidence,
            invented.missing_spans
        );
    }

    #[test]
    fn unrecorded_lowercase_technical_terms_are_surfaced_as_missing() {
        let mut engine = SpanEngine::new();
        for (id, text) in [
            (
                "ledger",
                "The bronze ledger records serial NX-4411 beside the blue box.",
            ),
            (
                "workshop",
                "Pinecone workshop notes mention lattice harmonics quietly humming near the shelves.",
            ),
            (
                "orchard",
                "Orchard notes describe ordinary compiler passes and measurement labels over time.",
            ),
            (
                "filler",
                "Ordinary dialogue fills the remaining space with unremarkable observations about \
                 weather, travel plans, grocery lists, weekend routines, performance measurements, \
                 and the small details of everyday conversation that a person would write down without any particular \
                 purpose in mind at all.",
            ),
        ] {
            engine.append_record(RecordInput {
                id: id.into(),
                source: format!("memory/{id}"),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some(id.into()),
                text: text.into(),
            });
        }
        let query = "Where does the bronze ledger record serial NX-4411?";
        let answerable = search(&engine, query, 500);
        assert_eq!(
            answerable.verdict,
            crate::abstain::Verdict::Grounded,
            "recorded evidence lost grounding: {:?}",
            answerable.missing_spans
        );

        for invented_query in [
            "Explain the quantum hypervisor ontology compiler",
            "Explain the quantum hypervisor ontology compiler in this repository",
        ] {
            let invented = search(&engine, invented_query, 500);
            assert_eq!(
                invented.verdict,
                crate::abstain::Verdict::Abstain,
                "unrecorded lowercase terms did not cleanly abstain for {invented_query}: {:?}",
                invented.missing_spans
            );
            for missing in ["hypervisor", "ontology"] {
                assert!(
                    invented.missing_spans.iter().any(|span| span == missing),
                    "novel lowercase term {missing} missing from the abstention report: {:?}",
                    invented.missing_spans
                );
            }
        }
    }

    #[test]
    fn ordinary_lowercase_verb_does_not_force_abstention() {
        let mut engine = SpanEngine::new();
        let filler = "Ordinary engineering notes discuss modules, extraction pipelines, \
                      measurements, maintenance, performance, and implementation details with enough \
                      repeated prose to train the compression model. ";
        engine.append_record(RecordInput {
            id: "filler".into(),
            source: "docs/filler".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: filler.repeat(5),
        });
        engine.append_record(RecordInput {
            id: "packer".into(),
            source: "src/packer.rs".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: "which module micro extraction for the packer\npub mod packer {\n    pub fn micro_extraction() {}\n}\n"
                .into(),
        });
        let query = "Which module performs micro extraction for the packer?";
        let analysis = QueryAnalysis::new(&engine, query);
        let candidates = retrieve_direct_candidates(&engine, &analysis);
        let forced = fragmented_ascii_tokens(&engine, query, &analysis, &candidates);
        assert!(
            !forced.iter().any(|piece| piece == "performs"),
            "ordinary verb was treated as novel technical evidence: {forced:?}"
        );
        let output = search(&engine, query, 500);
        assert_ne!(
            output.verdict,
            crate::abstain::Verdict::Abstain,
            "answerable codebase query abstained: missing={:?} rendered={}",
            output.missing_spans,
            output.rendered
        );
    }

    #[test]
    fn identical_adjacent_episode_pairs_receive_no_synergy() {
        let mut engine = SpanEngine::new();
        for id in ["dup0", "dup1"] {
            engine.append_record(RecordInput {
                id: id.into(),
                source: "memory/logs".into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some("logs".into()),
                text: "error NX-4411: flux capacitor calibration failed".into(),
            });
        }
        let analysis = QueryAnalysis::new(&engine, "Why did error NX-4411 happen?");
        let candidates = retrieve_candidates(&engine, &analysis);
        for candidate in candidates
            .iter()
            .filter(|candidate| candidate.record_index < 2)
        {
            assert!(
                candidate.pair_gain.abs() <= 1e-9,
                "duplicate episode gained pair synergy: {candidate:?}"
            );
        }
    }

    #[test]
    fn pmi_cache_invalidation_preserves_interleaved_batch_equivalence() {
        let rows = [
            (
                "train-a",
                "train",
                "zebraxylophone lattice harmonics quietly hum",
            ),
            ("train-b", "train", "nebulous quixotic radiator coil"),
            (
                "train-c",
                "train",
                "ordinary workshop clutter fills shelves",
            ),
            ("train-d", "train", "plain packing paper covers boxes"),
            ("train-e", "train", "mundane mugs rest near towels"),
            ("train-f", "train", "simple string ties closed cartons"),
            (
                "target",
                "other",
                "zebraxylophone reappears beside copper wire",
            ),
        ];
        let mut batch = SpanEngine::new();
        let mut interleaved = SpanEngine::new();
        for (id, session, text) in rows {
            let input = || RecordInput {
                id: id.into(),
                source: format!("memory/{session}"),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some(session.into()),
                text: text.into(),
            };
            batch.append_record(input());
            interleaved.append_record(input());
            let _ = search(&interleaved, "zebraxylophone", 500);
        }
        let left = search(&batch, "zebraxylophone", 500);
        let right = search(&interleaved, "zebraxylophone", 500);
        assert_eq!(left.verdict, right.verdict);
        assert_eq!(left.confidence.to_bits(), right.confidence.to_bits());
        assert_eq!(left.rendered, right.rendered);
        assert_eq!(
            left.spans
                .iter()
                .map(|span| (&span.record_id, span.byte_start, span.byte_end))
                .collect::<Vec<_>>(),
            right
                .spans
                .iter()
                .map(|span| (&span.record_id, span.byte_start, span.byte_end))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn adjacent_episode_pair_synergy_rewards_complementary_coverage() {
        let mut engine = SpanEngine::new();
        engine.append_record(RecordInput {
            id: "left".into(),
            source: "memory/s".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: Some("s".into()),
            text: "the first half is zebraxylophone".into(),
        });
        engine.append_record(RecordInput {
            id: "right".into(),
            source: "memory/s".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: Some("s".into()),
            text: "the second half is qx-9317".into(),
        });
        let analysis = QueryAnalysis::new(&engine, "zebraxylophone qx-9317");
        let candidates = retrieve_candidates(&engine, &analysis);
        let left = candidates
            .iter()
            .find(|candidate| candidate.record_index == 0)
            .expect("left candidate");
        let right = candidates
            .iter()
            .find(|candidate| candidate.record_index == 1)
            .expect("right candidate");
        assert!(left.pair_gain > 0.0, "left pair synergy missing: {left:?}");
        assert!(
            right.pair_gain > 0.0,
            "right pair synergy missing: {right:?}"
        );
        assert_eq!(left.pair_gain.to_bits(), right.pair_gain.to_bits());
    }

    #[test]
    fn weakest_render_span_uses_score_then_larger_record_index() {
        let mut spans = Vec::new();
        for (record_index, score) in [(7, 9.0), (3, 2.0), (5, 2.0), (1, 12.0)] {
            spans.push(ExtractedSpan {
                record_index,
                record_id: format!("r{record_index}"),
                source: "s".into(),
                session_id: None,
                timestamp_epoch: None,
                timestamp_label: None,
                line_start: 1,
                line_end: 1,
                byte_start: 0,
                byte_end: 1,
                score,
                bridge: false,
                text: "x".into(),
            });
        }
        assert_eq!(weakest_render_span_position(&spans), Some(2));
        spans.remove(2);
        assert_eq!(weakest_render_span_position(&spans), Some(1));
    }

    #[test]
    fn corroboration_fill_uses_positive_low_gain_candidates_after_residual_saturation() {
        let mut engine = SpanEngine::new();
        for (id, source, text) in [
            ("primary", "memory/primary", "zebraxylophone"),
            (
                "corroboration",
                "memory/corroboration",
                "zebraxylophone corroborates the same evidence",
            ),
        ] {
            engine.append_record(RecordInput {
                id: id.into(),
                source: source.into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: None,
                text: text.into(),
            });
        }
        let analysis = QueryAnalysis::new(&engine, "zebraxylophone");
        let query_end = analysis.normalized.len();
        let primary_bits = analysis.bits(0, query_end);
        let candidates = vec![
            Candidate {
                record_index: 0,
                matches: vec![MatchedRange {
                    query_start: 0,
                    query_end,
                    record_start: 0,
                    record_end: query_end,
                    copy_cost_per_byte: 0.1,
                    weight: primary_bits,
                    timestamp: false,
                }],
                static_gain: 8.0,
                associative_gain: 0.0,
                associative_focus: None,
                pair_gain: 0.0,
            },
            Candidate {
                record_index: 1,
                matches: vec![MatchedRange {
                    query_start: 0,
                    query_end,
                    record_start: 0,
                    record_end: query_end,
                    copy_cost_per_byte: 8.0,
                    weight: 0.01,
                    timestamp: false,
                }],
                static_gain: 0.01,
                associative_gain: 0.0,
                associative_focus: None,
                pair_gain: 0.0,
            },
        ];
        let (anchors, _, _) = select_anchors(&engine, &analysis, &candidates, 4, false);
        assert_eq!(
            anchors.len(),
            2,
            "positive-gain corroboration was left unused: {anchors:?}"
        );
        assert_eq!(anchors[0].record_index, 0);
        assert_eq!(anchors[1].record_index, 1);
        assert!(
            anchors[1].gain < 0.01,
            "corroboration must stay below primary evidence gain: {anchors:?}"
        );
    }

    #[test]
    fn duplicate_log_records_are_suppressed_from_rendered_spans() {
        let mut engine = SpanEngine::new();
        for id in ["dup1", "dup2", "dup3"] {
            engine.append_record(RecordInput {
                id: id.into(),
                source: "mem".into(),
                timestamp_epoch: Some(1),
                timestamp_label: Some("t".into()),
                session_id: Some(format!("d{id}")),
                text: "error NX-4411: flux capacitor calibration failed".into(),
            });
        }
        let output = search(&engine, "Why did error NX-4411 happen?", 500);
        let distinct: HashSet<_> = output
            .spans
            .iter()
            .map(|span| span.record_id.as_str())
            .collect();
        assert!(
            distinct.len() <= 2,
            "duplicate logs were not suppressed: {:?}",
            output.spans
        );
    }

    #[test]
    fn compact_grouped_rendering_keeps_spans_aligned_within_tight_budget() {
        let mut engine = SpanEngine::new();
        for index in 0..40 {
            let filler = "routine dialogue preface with enough surrounding words to make a long turn evidence window "
                .repeat(3);
            engine.append_record(RecordInput {
                id: format!("r{index}"),
                source: "memory/S1".into(),
                timestamp_epoch: None,
                timestamp_label: Some(if index % 2 == 0 {
                    "8 May 2023".into()
                } else {
                    "9 May 2023".into()
                }),
                session_id: Some("S1".into()),
                text: format!("{filler} xqzebra{index:02}qvortex {filler}"),
            });
        }
        let query = (0..40)
            .map(|index| format!("xqzebra{index:02}qvortex"))
            .collect::<Vec<_>>()
            .join(" ");
        let output = search(&engine, &query, 500);
        assert!(!output.spans.is_empty());
        assert!(
            !output.rendered.contains("[SPAN "),
            "verbose span headers remain:\n{}",
            output.rendered
        );
        let compact_header = render_group_header("memory/S1", Some("S1"), None, true);
        assert_eq!(
            output.rendered.matches(&compact_header).count(),
            1,
            "same-source spans were not grouped under one header:\n{}",
            output.rendered
        );
        assert!(
            !output.rendered.contains("[memory/S1"),
            "tight-budget output kept the expensive full header:\n{}",
            output.rendered
        );
        assert!(output.estimated_tokens <= 500);
        assert!(
            output.spans.len() >= 35,
            "only {} spans fit in compact output",
            output.spans.len()
        );
        for span in &output.spans {
            assert!(
                output.rendered.contains(&span.text),
                "span omitted or truncated from rendered output: {:?}",
                span
            );
            assert!(engine.records[span.record_index].text.contains(&span.text));
        }

        let wide = search(&engine, &query, 4500);
        assert!(wide.estimated_tokens <= 4500);
        assert_eq!(wide.spans.len(), 40);
        for span in &wide.spans {
            assert!(wide.rendered.contains(&span.text));
            assert!(engine.records[span.record_index].text.contains(&span.text));
        }
    }

    fn scale_corpus(record_count: usize) -> (SpanEngine, usize) {
        let target = record_count / 2 + 1;
        let shared_total = (record_count / 50).max(1);
        let extra_shared = shared_total.saturating_sub(1);
        let non_target_positions = record_count - 1;
        let mut engine = SpanEngine::new();
        for index in 0..record_count {
            let ordinal = if index < target { index } else { index - 1 };
            let extra = extra_shared > 0
                && (ordinal * extra_shared / non_target_positions)
                    != ((ordinal + 1) * extra_shared / non_target_positions);
            let shared = index == target || extra;
            let mut text = format!(
                "ordinary notebook entry {index:04} with mutable routine details and measured context"
            );
            if shared {
                text.push_str(" qzscale");
            }
            text.push_str(" bounded context words remain neutral");
            if index == target {
                text.push_str(" zxneedle");
            }
            text.push_str(" trailing ordinary notebook closure");
            engine.append_record(RecordInput {
                id: format!("scale{index}"),
                source: "memory/scale".into(),
                timestamp_epoch: Some(index as i64),
                timestamp_label: None,
                session_id: Some("scale".into()),
                text,
            });
        }
        (engine, target)
    }

    fn shared_match_weight(
        analysis: &QueryAnalysis,
        candidates: &[Candidate],
        target: usize,
    ) -> Option<f64> {
        let shared_start = analysis.normalized.find("qzscale")?;
        let shared_end = shared_start + "qzscale".len();
        candidates
            .iter()
            .find(|candidate| candidate.record_index == target)?
            .matches
            .iter()
            .filter(|item| !item.timestamp)
            .filter(|item| item.query_start < shared_end && shared_start < item.query_end)
            .map(|item| item.weight)
            .reduce(f64::max)
    }

    #[test]
    fn mdl_copy_cost_and_needle_recall_are_scale_invariant() {
        assert!((rarity_copy_cost(1, 50) - 1.0).abs() < 0.03);
        assert!((rarity_copy_cost(1, 50) - rarity_copy_cost(40, 2000)).abs() < 1e-9);
        let query = "zxneedle qzscale";
        let mut gains = Vec::new();
        for (record_count, expected_posting_limit) in [(50usize, 256usize), (2000, 1000)] {
            let (engine, target) = scale_corpus(record_count);
            assert_eq!(posting_limit(&engine), expected_posting_limit);
            let analysis = QueryAnalysis::new(&engine, query);
            let candidates = retrieve_direct_candidates(&engine, &analysis);
            assert_eq!(
                candidates.first().map(|candidate| candidate.record_index),
                Some(target),
                "needle was not rank 1 at N={record_count}: {:?}",
                candidates.iter().take(4).collect::<Vec<_>>()
            );
            let gain = candidates[0].static_gain;
            assert!(
                gain > 0.0,
                "needle candidate had non-positive gain at N={record_count}"
            );
            let shared_weight = shared_match_weight(&analysis, &candidates, target)
                .unwrap_or_else(|| panic!("shared proportional match missing at N={record_count}"));
            assert!(
                shared_weight > 0.0,
                "shared proportional match had non-positive gain at N={record_count}"
            );
            gains.push(gain);
        }
        let gain_ratio = gains[0].min(gains[1]) / gains[0].max(gains[1]);
        assert!(
            gain_ratio >= 0.50,
            "needle gain changed too much with scale: N50={} N2000={} ratio={gain_ratio}",
            gains[0],
            gains[1]
        );
    }

    #[test]
    fn tight_state_diff_rendering_is_compact() {
        let long_text = format!(
            "deterministic retrieval backend = {}",
            "東京大阪名古屋".repeat(18)
        );
        let diff = StateDiff {
            anchor: "deterministic retrieval backend".into(),
            earlier_record_id: "old".into(),
            later_record_id: "new".into(),
            earlier_source: "src/deeply/nested/configuration/older.rs".into(),
            later_source: "src/deeply/nested/configuration/newer.rs".into(),
            earlier_text: long_text.clone(),
            later_text: long_text.replace('東', "北"),
            score: 10.0,
        };
        let report = AbstentionReport {
            verdict: crate::abstain::Verdict::Grounded,
            confidence: 0.9,
            total_bits: 10.0,
            explained_bits: 9.0,
            coverage_ratio: 0.9,
            rare_coverage: 0.9,
            missing_spans: Vec::new(),
            contiguous_coverage: 0.9,
            coverage_islands: 1,
        };
        let rendered = compose_rendered(&[], &[diff.clone(), diff.clone(), diff], &report, 500);
        assert_eq!(rendered.matches("- earlier").count(), 1);
        assert!(
            estimate_tokens(&rendered) <= 120,
            "compact diff rendering too large: {} tokens\n{rendered}",
            estimate_tokens(&rendered)
        );
        assert!(!rendered.contains("deeply/nested"));
        assert!(rendered.contains("[Verdict]"));
    }

    #[test]
    fn multi_file_codebase_query_keeps_needle_spans_despite_state_diffs() {
        let mut engine = SpanEngine::new();
        let filler = "ordinary implementation detail line\n".repeat(24);
        let later_reuses = (0..36)
            .map(|index| format!("fn reuse_{index}() {{ alphaengine.append_turn(turn); }}"))
            .collect::<Vec<_>>()
            .join("\n");
        let engine_text = format!(
            "pub struct AlphaEngine {{\n    turns: Vec<Turn>,\n}}\n\n{filler}\npub fn append_turn(&mut self, turn: Turn) {{\n    self.turns.push(turn);\n}}\n\n{filler}\n{later_reuses}"
        );
        engine.append_record(RecordInput {
            id: "engine".into(),
            source: "src/engine.rs".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: engine_text,
        });
        for (index, text) in [
            "deterministic retrieval backend = zxqoldvaluewithrarebits qzxvrtnblqpwoeiurtyzmxksjdhfqpla",
            "deterministic retrieval backend = vrtnewvaluewithrarebits vrtqzxnblqwpoerutyzmxklsjdhfpqma",
            "deterministic retrieval cache = nbloldvaluewithrarebits qzxvrtnblqpwoeiurtyzmxksjdhfqplb",
            "deterministic retrieval cache = qzxnewvaluewithrarebits vrtqzxnblqwpoerutyzmxklsjdhfpqmc",
            "deterministic retrieval snapshot = pqmoldvaluewithrarebits qzxvrtnblqpwoeiurtyzmxksjdhfqpld",
            "deterministic retrieval snapshot = xqznewvaluewithrarebits vrtqzxnblqwpoerutyzmxklsjdhfpqme",
        ]
        .iter()
        .enumerate()
        {
            engine.append_record(RecordInput {
                id: format!("fork{index}"),
                source: format!("src/deeply/nested/configuration/file{index}.rs"),
                timestamp_epoch: Some(index as i64 + 1),
                timestamp_label: None,
                session_id: None,
                text: (*text).into(),
            });
        }
        for index in 0..7usize {
            engine.append_record(RecordInput {
                id: format!("file{index}"),
                source: format!("src/file{index}.rs"),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: None,
                text: format!(
                    "ordinary module {index}\nAlphaEngine deterministic retrieval helper {index}"
                ),
            });
        }
        let output = search(
            &engine,
            "AlphaEngine append_turn deterministic retrieval",
            500,
        );
        assert!(
            !output.state_diffs.is_empty(),
            "synthetic fork pressure did not produce a state diff"
        );
        assert_ne!(
            output.verdict,
            crate::abstain::Verdict::Abstain,
            "codebase query unexpectedly abstained: {}",
            output.rendered
        );
        assert!(
            output
                .spans
                .iter()
                .any(|span| span.text.contains("append_turn")),
            "append_turn needle missing from spans: {:?}",
            output
                .spans
                .iter()
                .map(|span| span.text.as_str())
                .collect::<Vec<_>>()
        );
        assert!(
            output.spans.len() >= 6,
            "state diffs crowded out multi-file spans ({} spans): {}",
            output.spans.len(),
            output.rendered
        );
        assert!(output.estimated_tokens <= 500);
        for span in &output.spans {
            assert!(engine.records[span.record_index].text.contains(&span.text));
        }
    }

    #[test]
    fn tight_budget_prefix_fork_diffs_and_duplicate_logs_match_benchmark_suite() {
        let inputs = [
            (
                "en-old",
                1,
                "en1",
                "Alice lives in Austin. Her badge is AX-17.",
            ),
            (
                "en-new",
                2,
                "en2",
                "Alice lives in Seattle. Her badge is AX-17.",
            ),
            (
                "ja-old",
                1,
                "ja1",
                "プロジェクト担当は田中です。連絡先は内線4821です。",
            ),
            (
                "ja-new",
                2,
                "ja2",
                "プロジェクト担当は佐藤です。連絡先は内線4821です。",
            ),
            (
                "cfg-old",
                1,
                "cfg1",
                "service_port = 8080\nworker_count = 4",
            ),
            (
                "cfg-new",
                2,
                "cfg2",
                "service_port = 9090\nworker_count = 4",
            ),
            (
                "dup1",
                1,
                "d1",
                "error NX-4411: flux capacitor calibration failed",
            ),
            (
                "dup2",
                1,
                "d2",
                "error NX-4411: flux capacitor calibration failed",
            ),
            (
                "dup3",
                1,
                "d3",
                "error NX-4411: flux capacitor calibration failed",
            ),
            (
                "bridge-a",
                1,
                "b1",
                "Alice discussed Project Kestrel in the planning meeting.",
            ),
            (
                "bridge-b",
                2,
                "b2",
                "Project Kestrel uses service_port 9341 in production.",
            ),
        ];
        let mut engine = SpanEngine::new();
        for (id, timestamp, session, text) in inputs {
            engine.append_record(RecordInput {
                id: id.into(),
                source: "mem".into(),
                timestamp_epoch: Some(timestamp),
                timestamp_label: Some(format!("t{timestamp}")),
                session_id: Some(session.into()),
                text: text.into(),
            });
        }
        engine.prepare();

        let en = search(&engine, "Where does Alice live now?", 500);
        assert!(!en.state_diffs.is_empty());
        assert!(en.rendered.contains("Austin"), "{}", en.rendered);
        assert!(en.rendered.contains("Seattle"), "{}", en.rendered);

        let ja = search(&engine, "プロジェクト担当は誰ですか？", 500);
        assert!(!ja.state_diffs.is_empty());
        assert!(ja.rendered.contains("田中"), "{}", ja.rendered);
        assert!(ja.rendered.contains("佐藤"), "{}", ja.rendered);

        let cfg = search(&engine, "What is service_port now?", 500);
        assert!(!cfg.state_diffs.is_empty());
        assert!(cfg.rendered.contains("8080"), "{}", cfg.rendered);
        assert!(cfg.rendered.contains("9090"), "{}", cfg.rendered);

        let duplicate = search(&engine, "Why did error NX-4411 happen?", 500);
        let duplicate_sources: HashSet<_> = duplicate
            .spans
            .iter()
            .map(|span| span.record_id.as_str())
            .collect();
        assert!(
            duplicate_sources.len() <= 2,
            "duplicate log suppression failed: {:?}",
            duplicate.spans
        );

        for output in [&en, &ja, &cfg] {
            assert!(output.estimated_tokens <= 500);
            for span in &output.spans {
                assert!(
                    inputs
                        .iter()
                        .any(|(_, _, _, text)| text.contains(&span.text)),
                    "non-verbatim span: {:?}",
                    span
                );
            }
        }
    }

    #[test]
    fn phase_one_near_duplicate_logs_are_suppressed_and_state_forks_survive() {
        let mut logs = SpanEngine::new();
        for (index, text) in [
            "[2024-01-01 10:00] error NX-4411: flux capacitor calibration failed",
            "[2024-02-03 12:00] error NX-4411: flux capacitor calibration failed",
            "[2024-03-05 14:00] error NX-4411: flux capacitor calibration failed",
        ]
        .iter()
        .enumerate()
        {
            logs.append_record(RecordInput {
                id: format!("dup{index}"),
                source: "memory/logs".into(),
                timestamp_epoch: Some(index as i64),
                timestamp_label: None,
                session_id: Some("logs".into()),
                text: (*text).into(),
            });
        }
        let analysis = QueryAnalysis::new(&logs, "Why did error NX-4411 happen?");
        let candidates = retrieve_direct_candidates(&logs, &analysis);
        let (anchors, _, _) = select_anchors(&logs, &analysis, &candidates, 6, false);
        let duplicate_anchors = anchors
            .iter()
            .filter(|anchor| anchor.record_index < 3)
            .count();
        assert!(
            duplicate_anchors <= 1,
            "phase one selected near-duplicate logs: {anchors:?}"
        );

        let mut configs = SpanEngine::new();
        for (index, text) in [
            "service_port = 8080\nworker_count = 4",
            "service_port = 9090\nworker_count = 4",
        ]
        .iter()
        .enumerate()
        {
            configs.append_record(RecordInput {
                id: format!("cfg{index}"),
                source: "memory/config".into(),
                timestamp_epoch: Some(index as i64 + 1),
                timestamp_label: None,
                session_id: Some("config".into()),
                text: (*text).into(),
            });
        }
        let analysis = QueryAnalysis::new(&configs, "What is service_port now?");
        let candidates = retrieve_direct_candidates(&configs, &analysis);
        let (anchors, _, _) = select_anchors(&configs, &analysis, &candidates, 4, false);
        for record_index in [0usize, 1] {
            assert!(
                anchors
                    .iter()
                    .any(|anchor| anchor.record_index == record_index),
                "state fork record {record_index} was incorrectly suppressed: {anchors:?}"
            );
        }
    }
}
