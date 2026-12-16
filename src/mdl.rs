use crate::abstain::{evaluate_abstention, AbstentionReport};
use crate::fork::{detect_state_diffs, StateDiff};
use crate::model::{
    estimate_tokens, high_surprisal_motifs, normalize_text, same_local_line, same_record_context,
    seed_key, FastMap, SeedLookupScratch, SpanEngine, TIMESTAMP_POSITION_FLAG,
};
use crate::span::{
    compact_group_tag, compact_header_enabled, count_group_labels, extract_spans_with_budgets,
    matched_local_window_range, near_duplicate_window_texts, render_evidence_header,
    rendered_span_text, sort_spans_for_render, DialoguePlan, ExtractedSpan, SpanAnchor,
};
use serde::Serialize;
use std::collections::HashSet;

const ALPHA: f64 = 0.18;
const INCOMPLETE_TOKEN_RETENTION: f64 = 0.68;

fn incomplete_evidence_scale() -> f64 {
    static VALUE: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        let retention = tuned_f64(
            "SPANMDL_TUNE_INCOMPLETE_TOKEN_RETENTION",
            INCOMPLETE_TOKEN_RETENTION,
        )
        .clamp(0.0, 0.99);
        (1.0 - retention) / (1.0 - ALPHA)
    })
}
const MAX_QUERY_SEEDS: usize = 48;
const MIN_POSTING_LIMIT: usize = 256;
const MAX_POSTING_LIMIT: usize = 2048;
const LARGE_CORPUS_RECORDS: usize = 1500;
const SEED_SKIP_CORPUS_FLOOR: usize = 500;
const RARITY_CORPUS_FLOOR: usize = 48;
const LOCAL_WINDOW_BYTES: usize = 2048;
const EPISODE_BUDGET: usize = 1500;

fn posting_limit(engine: &SpanEngine) -> usize {
    (engine.record_count() / 2).clamp(MIN_POSTING_LIMIT, MAX_POSTING_LIMIT)
}

fn candidate_limit(engine: &SpanEngine) -> usize {
    if engine.record_count() >= 12000 {
        2048
    } else if engine.record_count() >= 4000 {
        1024
    } else if engine.record_count() >= LARGE_CORPUS_RECORDS {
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

const CHANNEL_CAPACITY_CORPUS_FLOOR: usize = 16;
const DEFAULT_CHANNEL_CAP_SCALE: f64 = 2.5;
const DEFAULT_UBIQUITOUS_DF_RATE: f64 = 0.22;
const BRIDGE_PIVOT_UBIQUITOUS_DF_RATE: f64 = 0.12;

fn tuned_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(default)
}

fn channel_cap_scale() -> f64 {
    static VALUE: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        tuned_f64("SPANMDL_TUNE_CHANNEL_CAP_SCALE", DEFAULT_CHANNEL_CAP_SCALE).max(0.0)
    })
}

fn ubiquitous_df_rate() -> f64 {
    static VALUE: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        tuned_f64(
            "SPANMDL_TUNE_UBIQUITOUS_DF_RATE",
            DEFAULT_UBIQUITOUS_DF_RATE,
        )
        .clamp(0.0, 1.0)
    })
}

/// Shannon self-information of selecting one record containing a seed whose
/// document frequency is `df`. Character surprisal can otherwise assign many
/// bits to a speaker name that occurs in half the corpus even though that
/// observation carries only about one bit of record-selection information.
fn record_channel_capacity(df: usize, record_count: usize) -> f64 {
    if record_count < CHANNEL_CAPACITY_CORPUS_FLOOR {
        return f64::INFINITY;
    }
    let df_rate = df as f64 / record_count.max(1) as f64;
    let info_bits = (-df_rate.log2()).max(0.0);
    channel_cap_scale() * (info_bits - 1.0).max(0.0)
}

fn cap_copy_and_weight(
    analysis: &QueryAnalysis,
    query_start: usize,
    query_end: usize,
    copy_total: f64,
    channel_cap: f64,
) -> (f64, f64) {
    let bits = analysis.bits(query_start, query_end);
    let positive_mdl_bits = bits - copy_total;
    let complete_token = covers_complete_token(&analysis.normalized, query_start, query_end);
    let mut weight = positive_mdl_bits.min(channel_cap);
    if channel_cap.is_finite() && positive_mdl_bits > 0.0 && complete_token {
        let info_bits = (channel_cap / channel_cap_scale().max(1e-6)) + 1.0;
        if info_bits >= 3.5 {
            let rarity_floor = (2.8 * (info_bits - 2.0)).min(channel_cap);
            weight = weight.max(rarity_floor);
        }
    }
    if !complete_token {
        weight *= incomplete_evidence_scale();
    }
    (copy_total, weight)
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
    pub channel_cap: f64,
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
    pub static_gain: f64,
    pub payload_density: f64,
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
    _analysis: &QueryAnalysis,
    matches: &[MatchedRange],
    _intervals: &mut Vec<(usize, usize)>,
) -> f64 {
    matches.iter().map(|item| item.weight).sum()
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
                let channel_cap = last.channel_cap.min(item.channel_cap);
                let (copy_total, weight) =
                    cap_copy_and_weight(analysis, query_start, query_end, copy_total, channel_cap);
                last.query_end = query_end;
                last.record_end = item.record_end;
                last.copy_cost_per_byte = copy_total / byte_length;
                last.weight = weight;
                last.channel_cap = channel_cap;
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
        let weight = (analysis.bits(start, end) - copy_total).min(item.channel_cap);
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

fn contains_exact_needle(haystack: &str, needle: &str, complete_token: bool) -> bool {
    if !complete_token {
        return haystack.contains(needle);
    }
    haystack
        .match_indices(needle)
        .any(|(position, _)| covers_complete_token(haystack, position, position + needle.len()))
}

fn exact_match_document_frequency(
    engine: &SpanEngine,
    seed_key_id: u64,
    needle: &str,
    timestamp: bool,
    complete_token: bool,
    scratch: &mut SeedLookupScratch,
) -> Option<usize> {
    let record_count = engine.record_count();
    if needle.is_empty() || record_count == 0 || record_count > 1024 {
        return None;
    }
    if timestamp {
        let seed_df = engine.seeds.lookup_into(seed_key_id, record_count, scratch);
        if seed_df == 0 || !scratch.scan_complete() {
            return None;
        }
        let mut seen = HashSet::new();
        let mut df = 0usize;
        for &(record_index, _) in scratch.hits() {
            if !seen.insert(record_index) {
                continue;
            }
            let Some(record) = engine.record(record_index) else {
                continue;
            };
            if contains_exact_needle(
                record.normalized_timestamp.as_deref().unwrap_or(""),
                needle,
                complete_token,
            ) {
                df += 1;
            }
        }
        return (df > 0).then_some(df.min(seed_df));
    }
    let df = engine
        .records
        .iter()
        .filter(|record| contains_exact_needle(&record.normalized, needle, complete_token))
        .count();
    (df > 0).then_some(df)
}

type ExactSeedHits = Vec<(usize, usize)>;
type ExactSeedScan = (usize, ExactSeedHits);

fn scan_exact_complete_seed(engine: &SpanEngine, needle: &str) -> ExactSeedScan {
    const POSITIONS_PER_RECORD_PER_FIELD: usize = 4;
    let mut df = 0usize;
    let mut hits = Vec::new();
    for (record_index, record) in engine.records.iter().enumerate() {
        let mut found = false;
        for (position, _) in record
            .normalized
            .match_indices(needle)
            .filter(|&(position, _)| {
                covers_complete_token(&record.normalized, position, position + needle.len())
            })
            .take(POSITIONS_PER_RECORD_PER_FIELD)
        {
            found = true;
            hits.push((record_index, position));
        }
        if let Some(timestamp) = record.normalized_timestamp.as_deref() {
            for (position, _) in timestamp
                .match_indices(needle)
                .filter(|&(position, _)| {
                    covers_complete_token(timestamp, position, position + needle.len())
                })
                .take(POSITIONS_PER_RECORD_PER_FIELD)
            {
                found = true;
                hits.push((record_index, position | TIMESTAMP_POSITION_FLAG as usize));
            }
        }
        df += usize::from(found);
    }
    (df, hits)
}

pub(crate) fn retrieve_direct_candidates(
    engine: &SpanEngine,
    analysis: &QueryAnalysis,
) -> Vec<Candidate> {
    type SeedHit = (usize, usize, usize, usize, usize, bool, u64);
    let mut hits_by_record: FastMap<usize, Vec<SeedHit>> = FastMap::with_capacity_and_hasher(
        engine.record_count().min(candidate_limit(engine)).max(8),
        Default::default(),
    );
    let seeds = select_query_seeds(analysis);
    let mut lookup_scratch = SeedLookupScratch::default();
    let record_count = engine.record_count().max(1);
    let limit = posting_limit(engine);
    let exact_seed_scans: Vec<Option<ExactSeedScan>> = seeds
        .iter()
        .map(|seed| {
            if !covers_complete_token(&analysis.normalized, seed.start, seed.end) {
                return None;
            }
            analysis
                .normalized
                .get(seed.start..seed.end)
                .map(|needle| scan_exact_complete_seed(engine, needle))
        })
        .collect();
    let seed_dfs: Vec<usize> = seeds
        .iter()
        .zip(&exact_seed_scans)
        .map(|(seed, scan)| {
            scan.as_ref()
                .map(|(df, _)| *df)
                .unwrap_or_else(|| engine.seeds.doc_freq(seed.key))
        })
        .collect();
    let has_rare_seed = engine.record_count() >= SEED_SKIP_CORPUS_FLOOR
        && seed_dfs
            .iter()
            .any(|&df| df > 0 && (df as f64) / (record_count as f64) <= 0.35);
    if std::env::var_os("SPANMDL_DEBUG_RETRIEVE").is_some() {
        println!(
            "seeds={:?}",
            seeds
                .iter()
                .zip(&seed_dfs)
                .map(|(seed, df)| (seed.start, seed.end, seed.score, *df))
                .collect::<Vec<_>>()
        );
    }
    for (seed_index, (seed, df)) in seeds.into_iter().zip(seed_dfs).enumerate() {
        if df == 0 {
            continue;
        }
        let df_rate = (df as f64) / (record_count as f64);
        if has_rare_seed && df_rate > 0.35 {
            continue;
        }
        let seed_length = seed.end - seed.start;
        let mut seen = HashSet::new();
        if let Some((_, scanned_hits)) = &exact_seed_scans[seed_index] {
            for &(record_index, raw_position) in scanned_hits {
                if !seen.insert((record_index, raw_position)) {
                    continue;
                }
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
                        seed.key,
                    ));
            }
        }
        if exact_seed_scans[seed_index].is_none() {
            engine
                .seeds
                .lookup_into(seed.key, limit, &mut lookup_scratch);
            for &(record_index, raw_position) in lookup_scratch.hits() {
                if !seen.insert((record_index, raw_position)) {
                    continue;
                }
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
                        seed.key,
                    ));
            }
        }
    }

    let mut candidates = Vec::with_capacity(hits_by_record.len());
    let mut gain_intervals = Vec::new();
    let mut best_by_diagonal: FastMap<(isize, bool), SeedHit> = FastMap::default();
    let mut diagonal_hits: Vec<SeedHit> = Vec::new();
    let mut exact_df_cache: FastMap<(usize, usize, bool), Option<usize>> = FastMap::default();
    let mut exact_df_scratch = SeedLookupScratch::default();
    for (record_index, hits) in hits_by_record {
        let Some(record) = engine.record(record_index) else {
            continue;
        };
        let mut matches = Vec::new();
        best_by_diagonal.clear();
        diagonal_hits.clear();
        for hit in hits {
            let (query_start, _, record_position, df, _, timestamp, _) = hit;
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
        for (query_start, query_end, record_position, df, seed_length, timestamp, seed_key_id) in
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
                let seed_cap = record_channel_capacity(df, record_count);
                let raw_weight = analysis.bits(qs, qe) - copy_total;
                if raw_weight <= 0.0 {
                    continue;
                }
                let exact_df = if !seed_cap.is_finite() {
                    None
                } else {
                    let cache_key = (qs, qe, timestamp);
                    if let Some(cached) = exact_df_cache.get(&cache_key) {
                        *cached
                    } else {
                        let computed = match_text.get(rs..re).and_then(|needle| {
                            exact_match_document_frequency(
                                engine,
                                seed_key_id,
                                needle,
                                timestamp,
                                covers_complete_token(&analysis.normalized, qs, qe),
                                &mut exact_df_scratch,
                            )
                        });
                        exact_df_cache.insert(cache_key, computed);
                        computed
                    }
                };
                let capacity_df = exact_df.unwrap_or(df).max(1);
                let channel_cap = if exact_df.is_some() {
                    record_channel_capacity(capacity_df, record_count)
                } else {
                    seed_cap
                };
                let (copy_total, weight) =
                    cap_copy_and_weight(analysis, qs, qe, copy_total, channel_cap);
                if weight <= 0.0 {
                    if std::env::var_os("SPANMDL_DEBUG_RETRIEVE").is_some() {
                        println!(
                            "drop rec={record_index} q={qs}..{qe} df={df} cap={channel_cap:.3} bits={:.3} copy={copy_total:.3}",
                            analysis.bits(qs, qe)
                        );
                    }
                    continue;
                }
                matches.push(MatchedRange {
                    query_start: qs,
                    query_end: qe,
                    record_start: rs,
                    record_end: re,
                    copy_cost_per_byte: copy_total / byte_length,
                    weight,
                    channel_cap,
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
                    last.channel_cap = last.channel_cap.max(item.channel_cap);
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

type WeightedNeighbor = (String, f64, f64, Vec<(usize, usize, usize)>);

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
fn context_surprisal_motifs(
    engine: &SpanEngine,
    record: &crate::model::Record,
    limit: usize,
) -> Vec<String> {
    let total_bits_ranking = std::env::var("SPANMDL_TUNE_ASSOC_TOTALBITS")
        .ok()
        .and_then(|value| value.parse::<u8>().ok())
        .unwrap_or(1)
        != 0;
    if !total_bits_ranking {
        return high_surprisal_motifs(&engine.model, &record.normalized, limit)
            .into_iter()
            .map(|motif| motif.text)
            .collect();
    }
    let scan_limit = 512;
    let mut motifs = high_surprisal_motifs(&engine.model, &record.normalized, scan_limit);
    motifs.sort_by(|a, b| {
        b.total_bits
            .total_cmp(&a.total_bits)
            .then(a.start.cmp(&b.start))
    });
    motifs.truncate(limit);
    motifs.into_iter().map(|motif| motif.text).collect()
}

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
    for motif in &query_motifs {
        if motif.total_bits <= 0.0 || motif_is_ubiquitous(engine, &motif.text) {
            continue;
        }
        for &(neighbor_id, pmi) in codebook.neighbors_for(&motif.text) {
            let neighbor = codebook.motif_text(neighbor_id);
            if neighbor.is_empty()
                || analysis.normalized.contains(neighbor)
                || posting_df_rate_is_ubiquitous(engine, codebook.postings_for(neighbor).len())
            {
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

    let mut seed_scratch = SeedLookupScratch::default();
    let context_motif_limit = std::env::var("SPANMDL_TUNE_ASSOC_MOTIFS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(16);
    let mut context_motif_cache: FastMap<usize, Vec<String>> = FastMap::default();
    struct Cooccurrence {
        count: f64,
        query_bits: f64,
        self_sources: HashSet<usize>,
        external_targets: HashSet<usize>,
    }
    let mut cooccurrences: FastMap<String, Cooccurrence> = FastMap::default();
    for motif in &query_motifs {
        if motif.total_bits <= 0.0 || motif_is_ubiquitous(engine, &motif.text) {
            continue;
        }
        let hits = seed_indexed_motif_hits(engine, &motif.text, &mut seed_scratch);
        if std::env::var_os("SPANMDL_DEBUG_ASSOC").is_some() {
            println!(
                "assoc query motif {:?} exact_hits={} first={:?}",
                motif.text,
                hits.len(),
                hits.first()
            );
        }
        let mut hit_records = HashSet::new();
        for (hit_record, _, _) in hits.into_iter().take(128) {
            if !hit_records.insert(hit_record) {
                continue;
            }
            for step in [-2isize, -1, 0, 1, 2] {
                let context_record = if step == 0 {
                    Some(hit_record)
                } else {
                    structural_neighbor(engine, hit_record, step)
                };
                let Some(context_record) = context_record else {
                    continue;
                };
                let distance_weight = match step.unsigned_abs() {
                    0 => 1.0,
                    1 => 0.72,
                    _ => 0.52,
                };
                let Some(record) = engine.record(context_record) else {
                    continue;
                };
                let context_motifs =
                    context_motif_cache
                        .entry(context_record)
                        .or_insert_with(|| {
                            context_surprisal_motifs(engine, record, context_motif_limit)
                        });
                for neighbor in context_motifs.iter() {
                    let neighbor = neighbor.as_str();
                    if neighbor.is_empty()
                        || neighbor == motif.text
                        || analysis.normalized.contains(neighbor)
                    {
                        continue;
                    }
                    let entry =
                        cooccurrences
                            .entry(neighbor.to_owned())
                            .or_insert_with(|| Cooccurrence {
                                count: 0.0,
                                query_bits: 0.0,
                                self_sources: HashSet::new(),
                                external_targets: HashSet::new(),
                            });
                    entry.count += distance_weight;
                    entry.query_bits = entry.query_bits.max(motif.total_bits);
                    if step == 0 {
                        if record.session_id.is_none() {
                            entry.self_sources.insert(hit_record);
                        }
                    } else {
                        entry.external_targets.insert(context_record);
                    }
                }
            }
        }
    }
    let assoc_scale = std::env::var("SPANMDL_TUNE_ASSOC_SCALE")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(1.0);
    let spec_power = std::env::var("SPANMDL_TUNE_ASSOC_SPEC")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(1.0);
    let spread_power = std::env::var("SPANMDL_TUNE_ASSOC_SPREAD")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(1.0);
    let count_power = std::env::var("SPANMDL_TUNE_ASSOC_COUNT")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.0);
    let mut weighted_neighbors: Vec<WeightedNeighbor> = Vec::new();
    for (neighbor, entry) in cooccurrences {
        let raw_hits = seed_indexed_motif_hits(engine, &neighbor, &mut seed_scratch);
        let df = raw_hits.len();
        if df == 0 || posting_df_rate_is_ubiquitous(engine, df) {
            continue;
        }
        // Do not bounce a non-session record's own step-0 motifs back onto the
        // same record unless a distinct structural neighbor also links to it;
        // otherwise long files with many unique tokens self-amplify on
        // incidental matches.
        let hits: Vec<_> = if entry.self_sources.is_empty() {
            raw_hits
        } else {
            raw_hits
                .into_iter()
                .filter(|(record_index, _, _)| {
                    !entry.self_sources.contains(record_index)
                        || entry.external_targets.contains(record_index)
                })
                .collect()
        };
        if hits.is_empty() {
            continue;
        }
        let count = entry.count;
        let query_bits = entry.query_bits;
        let support = count / (count + 1.0);
        let repeat = count.clamp(1.0, 8.0).powf(count_power);
        let specificity = (1.0 + (df as f64).ln_1p()).powf(-spec_power);
        let mass = query_bits * 0.32 * support * repeat * specificity * assoc_scale;
        if mass > 0.0 {
            weighted_neighbors.push((neighbor, count, mass, hits));
        }
    }
    weighted_neighbors.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
    if std::env::var_os("SPANMDL_DEBUG_ASSOC").is_some() {
        for (neighbor, count, mass, hits) in weighted_neighbors.iter().take(64) {
            println!(
                "assoc neighbor {neighbor:?} count={count:.2} mass={mass:.3} hits={} first={:?}",
                hits.len(),
                hits.first()
            );
        }
    }
    weighted_neighbors.truncate(64);
    for (neighbor, _, mass, hits) in weighted_neighbors {
        let spread = (hits.len() as f64).powf(0.5 * spread_power).max(1.0);
        let mass = mass / spread;
        let mut hit_records = HashSet::new();
        for (record_index, _, _) in hits.into_iter().take(128) {
            if !hit_records.insert(record_index) {
                continue;
            }
            let Some(record) = engine.record(record_index) else {
                continue;
            };
            let Some(focus_start) = record.normalized.find(&neighbor) else {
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
    let cap_fraction = std::env::var("SPANMDL_TUNE_ASSOC_CAP")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.075);
    let per_record_cap = cap_fraction * direct_query_bits;
    for pulse in raw.values_mut() {
        if pulse.gain > per_record_cap {
            let scale = per_record_cap / pulse.gain;
            pulse.gain = per_record_cap;
            pulse.best_mass *= scale;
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
        let complete =
            covers_complete_token(&analysis.normalized, item.query_start, item.query_end);
        let retention = if complete {
            ALPHA
        } else {
            INCOMPLETE_TOKEN_RETENTION
        };
        let mut item_gain = 0.0;
        for residual_bit in residual.iter().take(item.query_end).skip(item.query_start) {
            let initial = *residual_bit;
            let reduced = retention * initial + (1.0 - retention) * item.copy_cost_per_byte;
            item_gain += ((initial - reduced).max(0.0)) / (1.0 - ALPHA);
        }
        total += item_gain.min(item.channel_cap);
    }
    total
}

fn covers_complete_token(normalized: &str, start: usize, end: usize) -> bool {
    if normalized.get(start..end).is_some_and(|matched| {
        matched
            .chars()
            .filter(|c| c.is_alphanumeric() && !c.is_ascii())
            .take(4)
            .count()
            == 4
    }) {
        return true;
    }
    let mut token_start: Option<usize> = None;
    let mut token_chars = 0usize;
    for (index, c) in normalized
        .char_indices()
        .chain(std::iter::once((normalized.len(), ' ')))
    {
        let token_char = c.is_alphanumeric() || matches!(c, '_' | '-');
        if token_char {
            if token_start.is_none() {
                token_start = Some(index);
                token_chars = 0;
            }
            token_chars += 1;
        }
        if let Some(first) = token_start {
            if !token_char {
                if first >= start && index <= end && token_chars >= 3 {
                    return true;
                }
                token_start = None;
                token_chars = 0;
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

#[derive(Clone, Debug, Default)]
struct PayloadSignature {
    entries: Vec<(u64, f64)>,
    total_bits: f64,
}

fn payload_hash(text: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ text.len() as u64;
    for &byte in text.as_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x1000_0000_01b3);
    }
    crate::model::mix64(hash)
}

fn motif_bits(engine: &SpanEngine, motif: &str) -> f64 {
    engine
        .model
        .bits_for_normalized(motif)
        .iter()
        .map(|bit| f64::from(*bit))
        .sum()
}

/// Signature of the high-surprisal payload surrounding a candidate's query
/// anchors. Query substrings are deliberately excluded: the signature measures
/// what additional evidence a record carries, not the bytes already demanded
/// by the query. The motifs come from the corpus character-surprisal index
/// built at ingest time, so selection does not rescan whole records for every
/// greedy iteration.
fn candidate_payload_signature(
    engine: &SpanEngine,
    analysis: &QueryAnalysis,
    candidate: &Candidate,
) -> PayloadSignature {
    let Some(record) = engine.record(candidate.record_index) else {
        return PayloadSignature::default();
    };
    let focus = matched_text_focus(&candidate.matches, candidate.associative_focus);
    let center = focus
        .map(|(start, end)| (start + end) / 2)
        .unwrap_or(record.normalized.len() / 2);
    let local = record.normalized.len() <= 1536;
    let radius = 384usize;
    let mut entries = Vec::new();
    for &(raw_start, raw_end) in &record.pmi_motifs {
        let start = raw_start as usize;
        let end = raw_end as usize;
        let Some(motif) = record.normalized.get(start..end) else {
            continue;
        };
        if motif.is_empty()
            || analysis.normalized.contains(motif)
            || motif_is_ubiquitous(engine, motif)
        {
            continue;
        }
        if !local && (end < center.saturating_sub(radius) || start > center + radius) {
            continue;
        }
        let bits = motif_bits(engine, motif);
        if bits <= 0.0 {
            continue;
        }
        entries.push((payload_hash(motif), bits));
    }
    entries.sort_unstable_by_key(|(hash, _)| *hash);
    entries.dedup_by(|right, left| {
        if left.0 == right.0 {
            left.1 = left.1.max(right.1);
            true
        } else {
            false
        }
    });
    let total_bits = entries.iter().map(|(_, bits)| *bits).sum();
    PayloadSignature {
        entries,
        total_bits,
    }
}

fn conditional_payload_novelty(
    signature: &PayloadSignature,
    covered_payload: &HashSet<u64>,
) -> f64 {
    if signature.total_bits <= 0.0 {
        return 0.0;
    }
    let uncovered: f64 = signature
        .entries
        .iter()
        .filter(|(hash, _)| !covered_payload.contains(hash))
        .map(|(_, bits)| *bits)
        .sum();
    (uncovered / signature.total_bits).clamp(0.0, 1.0)
}

fn absorb_payload_signature(signature: &PayloadSignature, covered_payload: &mut HashSet<u64>) {
    covered_payload.extend(signature.entries.iter().map(|(hash, _)| *hash));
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
        let retention = if complete {
            ALPHA
        } else {
            INCOMPLETE_TOKEN_RETENTION
        };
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

fn candidate_evidence_static_gain(candidate: &Candidate) -> f64 {
    let has_text_copy = candidate.matches.iter().any(|item| !item.timestamp);
    if has_text_copy {
        candidate.static_gain
    } else {
        0.30 * candidate.static_gain
    }
}

pub(crate) fn select_anchors(
    engine: &SpanEngine,
    analysis: &QueryAnalysis,
    candidates: &[Candidate],
    max_anchors: usize,
    bridge: bool,
    use_set_mdl: bool,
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
    let payload_signatures: Vec<_> = if use_set_mdl {
        candidates
            .iter()
            .map(|candidate| candidate_payload_signature(engine, analysis, candidate))
            .collect()
    } else {
        Vec::new()
    };
    let payload_length_power = std::env::var("SPANMDL_TUNE_PAYLOAD_LENGTH_POWER")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.75);
    let payload_density: Vec<f64> = candidates
        .iter()
        .zip(&payload_signatures)
        .map(|(candidate, signature)| {
            let tokens = engine
                .record(candidate.record_index)
                .map(|record| record.estimate_text_tokens(0, record.text.len()).max(1) as f64)
                .unwrap_or(1.0);
            signature.total_bits / tokens.powf(payload_length_power)
                * 64.0f64.powf(payload_length_power - 1.0)
        })
        .collect();
    let strongest_static = candidates
        .iter()
        .map(|candidate| candidate.static_gain)
        .fold(0.0f64, f64::max);
    let strong_static_threshold = 0.28 * strongest_static;
    let mut strong_contexts: Vec<usize> = Vec::new();
    for candidate in candidates.iter().filter(|_| use_set_mdl) {
        if candidate.static_gain < strong_static_threshold {
            continue;
        }
        let Some(record) = engine.record(candidate.record_index) else {
            continue;
        };
        if record.session_id.is_some()
            && !strong_contexts.iter().any(|&other_index| {
                engine
                    .record(other_index)
                    .is_some_and(|other| same_record_context(record, other))
            })
        {
            strong_contexts.push(candidate.record_index);
            if strong_contexts.len() == 2 {
                break;
            }
        }
    }
    let multi_instance_evidence = strong_contexts.len() >= 2;
    let max_evidence_static = candidates
        .iter()
        .map(candidate_evidence_static_gain)
        .fold(0.0f64, f64::max);
    let mut covered_payload = HashSet::new();
    let mut seen_sources = HashSet::new();
    let mut seen_sessions = HashSet::new();
    let score = |index: usize,
                 seen_sources: &HashSet<&str>,
                 seen_sessions: &HashSet<&str>,
                 residual_gain: f64,
                 payload: &HashSet<u64>| {
        let candidate = &candidates[index];
        let set_neighborhood_scale = std::env::var("SPANMDL_TUNE_SET_NEIGHBORHOOD")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .unwrap_or(0.50);
        let neighborhood = if use_set_mdl {
            set_neighborhood_scale * neighborhood_gain[index]
        } else {
            neighborhood_gain[index]
        };
        let base_gain = neighborhood + candidate.associative_gain + candidate.pair_gain;
        let context = engine.record(candidate.record_index).and_then(|record| {
            record
                .session_id
                .as_deref()
                .map(|session| (record.source.as_str(), session))
        });
        let Some((source, session)) = context.filter(|_| use_set_mdl) else {
            return residual_gain + 0.60 * candidate.static_gain + base_gain;
        };
        let payload_novelty = conditional_payload_novelty(&payload_signatures[index], payload);
        let independent_instance = (!seen_sources.contains(source)
            || !seen_sessions.contains(session))
            || payload_novelty >= 0.65;
        let cross_session_floor = if independent_instance && multi_instance_evidence {
            candidate_evidence_static_gain(candidate) * payload_novelty
        } else {
            0.0
        };
        let query_gain = residual_gain.max(cross_session_floor);
        let payload_novelty_weight = if independent_instance {
            1.0
        } else {
            0.35 + 0.65 * payload_novelty
        };
        let evidence_static = candidate_evidence_static_gain(candidate);
        let relevance_gate = if max_evidence_static > 0.0 {
            (evidence_static / max_evidence_static).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let payload_bonus =
            4.0 * payload_density[index] * payload_novelty_weight * relevance_gate * relevance_gate;
        let instance_support = if independent_instance {
            0.60
        } else {
            0.15 + 0.45 * payload_novelty
        };
        query_gain + instance_support * evidence_static + payload_bonus + base_gain
    };
    while anchors.len() < max_anchors {
        let mut best: Option<(usize, f64)> = None;
        for (index, candidate) in candidates.iter().enumerate() {
            if chosen[index] {
                continue;
            }
            let gain = score(
                index,
                &seen_sources,
                &seen_sessions,
                marginal_gains[index],
                &covered_payload,
            );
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
        if let Some(signature) = payload_signatures.get(index) {
            absorb_payload_signature(signature, &mut covered_payload);
            if let Some(record) = engine.record(candidate.record_index) {
                seen_sources.insert(record.source.as_str());
                if let Some(session) = record.session_id.as_deref() {
                    seen_sessions.insert(session);
                }
            }
        }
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
            static_gain: if use_set_mdl {
                candidate_evidence_static_gain(candidate)
            } else {
                0.0
            },
            payload_density: payload_density.get(index).copied().unwrap_or(0.0),
            bridge,
            focus_override: candidate.associative_focus,
            adds_query_bytes,
        });
    }

    let primary_gain_floor = anchors
        .iter()
        .map(|anchor| anchor.gain)
        .fold(f64::INFINITY, f64::min);
    while anchors.len() < max_anchors {
        let mut best: Option<(usize, f64)> = None;
        for (index, candidate) in candidates.iter().enumerate() {
            if chosen[index] || (candidate.static_gain <= 0.0 && candidate.associative_gain <= 0.0)
            {
                continue;
            }
            let base_gain = score(
                index,
                &seen_sources,
                &seen_sessions,
                marginal_gains[index],
                &covered_payload,
            );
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
            let gain = (0.55 * base_gain * source_saturation).min(0.95 * primary_gain_floor);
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
        if let Some(signature) = payload_signatures.get(index) {
            absorb_payload_signature(signature, &mut covered_payload);
            if let Some(record) = engine.record(candidate.record_index) {
                seen_sources.insert(record.source.as_str());
                if let Some(session) = record.session_id.as_deref() {
                    seen_sessions.insert(session);
                }
            }
        }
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
            static_gain: if use_set_mdl {
                candidate_evidence_static_gain(candidate)
            } else {
                0.0
            },
            payload_density: payload_density.get(index).copied().unwrap_or(0.0),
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
    engine: &SpanEngine,
    found: &mut Vec<(f64, String)>,
    seen: &mut HashSet<String>,
    query: &str,
    text: &str,
    score: f64,
) {
    if score < 2.35
        || query.contains(text)
        || bridge_pivot_is_ubiquitous(engine, text)
        || !seen.insert(text.to_owned())
    {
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
                                    engine,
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
                            engine,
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
                engine,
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

#[derive(Clone, Copy, Debug, Default)]
struct BridgeAccumulation {
    total_gain: f64,
    best_gain: f64,
    focus_start: usize,
    focus_end: usize,
}

/// Highest-surprisal payload motifs in a primary hit that can act as the
/// middle vertex of a two-hop evidence path. Query bytes are excluded so the
/// bridge supplies conditional information rather than restating the query.
fn primary_bridge_motifs(
    engine: &SpanEngine,
    analysis: &QueryAnalysis,
    anchor: &SelectedAnchor,
) -> Vec<(String, f64)> {
    let Some(record) = engine.record(anchor.record_index) else {
        return Vec::new();
    };
    let focus = matched_text_focus(&anchor.matches, anchor.focus_override);
    let center = focus
        .map(|(start, end)| (start + end) / 2)
        .unwrap_or(record.normalized.len() / 2);
    let radius = 448usize;
    let local_window = record.normalized.len() > 2 * radius;
    let mut scored = Vec::new();
    for &(start, end) in &record.pmi_motifs {
        let (start, end) = (start as usize, end as usize);
        if local_window && (end < center.saturating_sub(radius) || start > center + radius) {
            continue;
        }
        let Some(motif) = record.normalized.get(start..end) else {
            continue;
        };
        if motif.is_empty()
            || analysis.normalized.contains(motif)
            || bridge_pivot_is_ubiquitous(engine, motif)
        {
            continue;
        }
        let copy_position_bits = (record.normalized.len().max(1) as f64).log2();
        let savings = motif_bits(engine, motif) - copy_position_bits;
        if savings <= 0.0 {
            continue;
        }
        let motif_center = (start + end) / 2;
        let distance = motif_center.abs_diff(center) as f64;
        let information = savings / (1.0 + distance / 384.0);
        scored.push((motif.to_owned(), information));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    scored.dedup_by(|right, left| {
        if left.0 == right.0 {
            left.1 = left.1.max(right.1);
            true
        } else {
            false
        }
    });
    scored.truncate(6);
    scored
}

fn motif_seed_windows(engine: &SpanEngine, motif: &str) -> Vec<(usize, SeedWindow)> {
    let chars: Vec<(usize, char)> = motif.char_indices().collect();
    let mut seeds: Vec<(usize, SeedWindow)> = Vec::new();
    let ascii_token = !chars.is_empty()
        && chars
            .iter()
            .all(|(_, c)| c.is_ascii() && !c.is_ascii_whitespace());
    if ascii_token && chars.len() >= 5 {
        // Token-boundary trigrams are inserted unconditionally for ASCII runs
        // of length at least five. Interior high-surprisal trigrams are
        // context-dependent and can be absent in one occurrence, so they are
        // only a fallback rather than the primary bridge lookup key.
        for triple in [&chars[..3], &chars[chars.len() - 3..]] {
            let start = triple[0].0;
            let end = triple[2].0 + triple[2].1.len_utf8();
            let key = seed_key(3, &[triple[0].1, triple[1].1, triple[2].1]);
            let df = engine.seeds.doc_freq(key);
            if df > 0 {
                seeds.push((
                    df,
                    SeedWindow {
                        start,
                        end,
                        key,
                        score: 0.0,
                    },
                ));
            }
        }
    }
    if seeds.is_empty() {
        let motif_analysis = QueryAnalysis::new(engine, motif);
        seeds = seed_windows(&motif_analysis)
            .into_iter()
            .filter_map(|seed| {
                let df = engine.seeds.doc_freq(seed.key);
                (df > 0).then_some((df, seed))
            })
            .collect();
    }
    seeds.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then(b.1.score.total_cmp(&a.1.score))
            .then(a.1.start.cmp(&b.1.start))
    });
    seeds.dedup_by_key(|(_, seed)| seed.key);
    seeds.truncate(3);
    seeds
}

fn motif_seed_df_rate(engine: &SpanEngine, motif: &str) -> Option<(usize, f64)> {
    let best_df = motif_seed_windows(engine, motif)
        .first()
        .map(|(df, _)| *df)?;
    Some((
        best_df,
        best_df as f64 / engine.record_count().max(1) as f64,
    ))
}

fn statistically_ubiquitous(df: usize, df_rate: f64) -> bool {
    // A two-hit motif in a tiny fixture can exceed 0.20 merely because the
    // denominator is small. The ubiquity gate is therefore frequency-based
    // only once the absolute support is large enough to be a stable corpus
    // phenomenon; large benchmark corpora are entirely in the rate regime.
    df >= 4 && df_rate > ubiquitous_df_rate()
}

fn motif_is_ubiquitous(engine: &SpanEngine, motif: &str) -> bool {
    engine.record_count() >= CHANNEL_CAPACITY_CORPUS_FLOOR
        && motif_seed_df_rate(engine, motif)
            .is_some_and(|(df, df_rate)| statistically_ubiquitous(df, df_rate))
}

fn bridge_pivot_is_ubiquitous(engine: &SpanEngine, motif: &str) -> bool {
    let record_count = engine.record_count();
    if record_count < CHANNEL_CAPACITY_CORPUS_FLOOR {
        return false;
    }
    let max_rare_df = (record_count as f64 * BRIDGE_PIVOT_UBIQUITOUS_DF_RATE).floor() as usize;
    let mut df = 0usize;
    for record in &engine.records {
        if record.normalized.contains(motif) {
            df += 1;
            if df > max_rare_df {
                return true;
            }
        }
    }
    false
}

fn posting_df_rate_is_ubiquitous(engine: &SpanEngine, df: usize) -> bool {
    engine.record_count() >= CHANNEL_CAPACITY_CORPUS_FLOOR
        && statistically_ubiquitous(df, df as f64 / engine.record_count().max(1) as f64)
}

/// Find exact occurrences of a bridge motif through the corpus seed index.
/// The seed lookup is only a probabilistic/inverted-index filter; every hit is
/// byte-verified at the seed-aligned position before it can become a bridge.
fn seed_indexed_motif_hits(
    engine: &SpanEngine,
    motif: &str,
    scratch: &mut SeedLookupScratch,
) -> Vec<(usize, usize, usize)> {
    let seeds = motif_seed_windows(engine, motif);
    let best_df = seeds.first().map(|(df, _)| *df).unwrap_or(0);
    let record_count = engine.record_count().max(1);
    let posting_cap = (record_count / 3).clamp(3, 192);
    if best_df == 0 || best_df > posting_cap {
        return Vec::new();
    }
    let limit = posting_limit(engine).min(384);
    let mut hits = Vec::new();
    let mut seen = HashSet::new();
    for (_, seed) in seeds {
        engine.seeds.lookup_into(seed.key, limit, scratch);
        for &(record_index, raw_position) in scratch.hits() {
            if (raw_position as u32 & TIMESTAMP_POSITION_FLAG) != 0 {
                continue;
            }
            let position = raw_position & !(TIMESTAMP_POSITION_FLAG as usize);
            let Some(start) = position.checked_sub(seed.start) else {
                continue;
            };
            let end = start.saturating_add(motif.len());
            let Some(record) = engine.record(record_index) else {
                continue;
            };
            if record.normalized.get(start..end) != Some(motif) {
                continue;
            }
            if seen.insert((record_index, start)) {
                hits.push((record_index, start, end));
            }
            if hits.len() >= 128 {
                return hits;
            }
        }
    }
    hits.sort_unstable();
    hits
}

/// Reuse a query-free character motif from primary evidence in another
/// session. The match must survive byte verification. Its score is a
/// discounted reduction in character code length under the corpus model.
pub(crate) fn cross_session_bridge_anchors(
    engine: &SpanEngine,
    analysis: &QueryAnalysis,
    anchors: &mut [SelectedAnchor],
    max_new: usize,
) -> Vec<SelectedAnchor> {
    if max_new == 0 || anchors.is_empty() {
        return Vec::new();
    }
    let mut primary_order: Vec<_> = anchors.iter().filter(|anchor| !anchor.bridge).collect();
    primary_order.sort_by(|a, b| {
        b.gain
            .total_cmp(&a.gain)
            .then(a.record_index.cmp(&b.record_index))
    });
    let primary_limit = std::env::var("SPANMDL_TUNE_BRIDGE_PRIMARIES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(12)
        .clamp(1, 32);
    primary_order.truncate(primary_limit);
    if primary_order.is_empty() {
        return Vec::new();
    }
    let strongest_primary = primary_order
        .first()
        .map(|anchor| anchor.gain)
        .unwrap_or(0.0);
    let anchor_positions: FastMap<usize, usize> = anchors
        .iter()
        .enumerate()
        .map(|(index, anchor)| (anchor.record_index, index))
        .collect();
    let selected_content: HashSet<u64> = anchors
        .iter()
        .filter_map(|anchor| engine.record(anchor.record_index))
        .map(|record| payload_hash(&record.normalized))
        .collect();
    let mut aggregate: FastMap<usize, BridgeAccumulation> = FastMap::default();
    let mut seen_motifs = HashSet::new();
    let mut lookup_scratch = SeedLookupScratch::default();
    for primary in primary_order {
        let Some(primary_record) = engine.record(primary.record_index) else {
            continue;
        };
        let Some(session) = primary_record.session_id.as_ref() else {
            continue;
        };
        for (motif, motif_information) in primary_bridge_motifs(engine, analysis, primary) {
            if !seen_motifs.insert(motif.clone()) {
                continue;
            }
            let hits = seed_indexed_motif_hits(engine, &motif, &mut lookup_scratch);
            let shared_information = 0.50 * motif_information;
            if shared_information < 3.0 {
                continue;
            }
            for (record_index, focus_start, focus_end) in hits {
                let Some(record) = engine.record(record_index) else {
                    continue;
                };
                if record
                    .session_id
                    .as_ref()
                    .is_none_or(|other| other == session)
                {
                    continue;
                }
                let is_direct_anchor = anchor_positions.contains_key(&record_index);
                if !is_direct_anchor && selected_content.contains(&payload_hash(&record.normalized))
                {
                    continue;
                }
                let pointwise_information = shared_information + 0.10 * primary.gain.max(0.0);
                let entry = aggregate.entry(record_index).or_default();
                entry.total_gain += pointwise_information;
                if pointwise_information > entry.best_gain
                    || (pointwise_information == entry.best_gain && focus_start < entry.focus_start)
                {
                    entry.best_gain = pointwise_information;
                    entry.focus_start = focus_start;
                    entry.focus_end = focus_end;
                }
            }
        }
    }
    let cap = 0.70 * strongest_primary.max(0.0) + 6.0;
    let motif_trial_power = std::env::var("SPANMDL_TUNE_BRIDGE_TRIAL_POWER")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.5);
    let mut out = Vec::new();
    let corroboration_scale = std::env::var("SPANMDL_TUNE_BRIDGE_CORROBORATION")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.35)
        .clamp(0.0, 1.0);
    let existing_anchor_boost = std::env::var("SPANMDL_TUNE_BRIDGE_EXISTING")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.55)
        .clamp(0.0, 2.0);
    for (record_index, item) in aggregate {
        let corroborated =
            item.best_gain + corroboration_scale * (item.total_gain - item.best_gain);
        // Each additional payload motif is another chance for accidental
        // co-occurrence. The multiple-hypothesis correction therefore scales
        // with the square root of the record's approximate motif trials;
        // concise evidence keeps its full pointwise information while very
        // long turns cannot accumulate bridge mass merely by enumerating
        // topical details.
        let motif_trials = engine
            .record(record_index)
            .map(|record| {
                (record.estimate_text_tokens(0, record.text.len()) as f64 / 48.0).max(1.0)
            })
            .unwrap_or(1.0);
        let corrected = corroborated / motif_trials.powf(motif_trial_power);
        let gain = corrected.min(cap);
        if gain <= 2.5 {
            continue;
        }
        if let Some(&direct_position) = anchor_positions.get(&record_index) {
            anchors[direct_position].gain += existing_anchor_boost * gain;
        }
        out.push(SelectedAnchor {
            record_index,
            matches: Vec::new(),
            gain,
            static_gain: 0.0,
            payload_density: 0.0,
            bridge: true,
            focus_override: Some((item.focus_start, item.focus_end)),
            adds_query_bytes: false,
        });
    }
    out.sort_by(|a, b| {
        b.gain
            .total_cmp(&a.gain)
            .then(a.record_index.cmp(&b.record_index))
    });
    out.truncate(max_new);
    out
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

fn selected_evidence_score(anchor: &SelectedAnchor) -> f64 {
    anchor
        .gain
        .max(0.80 * anchor.static_gain + 1.5 * anchor.payload_density)
}

fn focus_span_anchors(
    engine: &SpanEngine,
    anchors: &[SelectedAnchor],
    use_set_mdl: bool,
) -> Vec<SpanAnchor> {
    let mut out = Vec::new();
    for anchor in anchors {
        let direct_query_evidence = anchor
            .matches
            .iter()
            .any(|item| !item.timestamp && item.record_end > item.record_start);
        let adds_query_bytes = anchor.adds_query_bytes || (use_set_mdl && direct_query_evidence);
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
                    score: selected_evidence_score(anchor),
                    bridge: anchor.bridge,
                    adds_query_bytes,
                });
            }
            continue;
        };
        out.push(SpanAnchor {
            record_index: anchor.record_index,
            normalized_start: best.record_start,
            normalized_end: best.record_end,
            score: selected_evidence_score(anchor),
            bridge: anchor.bridge,
            adds_query_bytes,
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
                score: selected_evidence_score(anchor) * MULTI_FOCUS_DISCOUNT,
                bridge: anchor.bridge,
                adds_query_bytes,
            });
        }
    }
    out
}

fn primary_match_information(anchor: &SelectedAnchor) -> f64 {
    anchor
        .matches
        .iter()
        .filter(|item| !item.timestamp)
        .map(|item| item.weight)
        .fold(0.0, f64::max)
}

fn primary_signal_floor() -> f64 {
    tuned_f64("SPANMDL_TUNE_PRIMARY_SIGNAL_BITS", 4.5)
}

fn high_signal_primary_anchor(anchor: &SelectedAnchor, strongest_information: f64) -> bool {
    if anchor.bridge {
        return false;
    }
    let information = primary_match_information(anchor);
    information > primary_signal_floor() && information >= 0.18 * strongest_information
}

fn high_signal_diffusion_seed(anchor: &SelectedAnchor, strongest_information: f64) -> bool {
    high_signal_primary_anchor(anchor, strongest_information)
        || (anchor.bridge
            && anchor.focus_override.is_some()
            && selected_evidence_score(anchor) > primary_signal_floor())
}

pub(crate) fn diffused_span_anchors(
    engine: &SpanEngine,
    analysis: &QueryAnalysis,
    anchors: &[SelectedAnchor],
    use_set_mdl: bool,
) -> Vec<SpanAnchor> {
    fn add(out: &mut Vec<SpanAnchor>, item: SpanAnchor, use_set_mdl: bool) {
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
            old.score = if use_set_mdl {
                old.score.hypot(item.score)
            } else {
                old.score + item.score
            };
            let empty_old = old.normalized_end <= old.normalized_start;
            let direct_replaces_bridge = !item.bridge && old.bridge;
            if item.normalized_end > item.normalized_start && (empty_old || direct_replaces_bridge)
            {
                old.normalized_start = item.normalized_start;
                old.normalized_end = item.normalized_end;
                old.bridge = item.bridge;
            }
            old.bridge = old.bridge && item.bridge;
            old.adds_query_bytes |= item.adds_query_bytes;
        } else {
            out.push(item);
        }
    }

    let mut out = Vec::new();
    for item in focus_span_anchors(engine, anchors, use_set_mdl) {
        add(&mut out, item, use_set_mdl);
    }
    let set_radius = std::env::var("SPANMDL_TUNE_DIFFUSION_RADIUS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(3);
    let diffusion_decay_one = std::env::var("SPANMDL_TUNE_DIFFUSION_DECAY1")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.56);
    let diffusion_decay_two = std::env::var("SPANMDL_TUNE_DIFFUSION_DECAY2")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.32);
    let strongest_information = anchors
        .iter()
        .map(primary_match_information)
        .fold(0.0, f64::max);
    for anchor in anchors
        .iter()
        .filter(|anchor| high_signal_diffusion_seed(anchor, strongest_information))
    {
        let anchor_evidence = selected_evidence_score(anchor);
        let max_distance = if use_set_mdl { set_radius } else { 2 };
        for distance in 1..=max_distance {
            let decay = match distance {
                1 => diffusion_decay_one,
                2 => diffusion_decay_two,
                3 => 0.18,
                _ => 0.10,
            };
            for direction in [-1isize, 1] {
                let step = direction * distance as isize;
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
                        score: (anchor_evidence * decay).min(0.85 * anchor_evidence)
                            + if use_set_mdl {
                                let Some(anchor_record) = engine.record(anchor.record_index) else {
                                    continue;
                                };
                                let Some(neighbor_record) = engine.record(neighbor) else {
                                    continue;
                                };
                                let mut total_bits = 0.0;
                                let mut novel_bits = 0.0;
                                for &(start, end) in &neighbor_record.pmi_motifs {
                                    let start = start as usize;
                                    let end = end as usize;
                                    let Some(motif) = neighbor_record.normalized.get(start..end)
                                    else {
                                        continue;
                                    };
                                    if motif_is_ubiquitous(engine, motif) {
                                        continue;
                                    }
                                    let bits = motif_bits(engine, motif);
                                    total_bits += bits;
                                    if !analysis.normalized.contains(motif)
                                        && !anchor_record.normalized.contains(motif)
                                    {
                                        novel_bits += bits;
                                    }
                                }
                                let novelty = if total_bits > 0.0 {
                                    novel_bits / total_bits
                                } else {
                                    0.0
                                };
                                (0.030 * novel_bits * novelty).min(4.5)
                            } else {
                                0.0
                            },
                        bridge: use_set_mdl || anchor.bridge,
                        adds_query_bytes: false,
                    },
                    use_set_mdl,
                );
            }
        }
    }
    out
}

/// Add conditional information from nearby turns to the rendering candidates.
/// The query match establishes where to look. The neighboring turn contributes
/// only the character information that neither the query nor the anchor can
/// explain. These scores never enter the direct-copy coverage calculation.
pub(crate) fn pair_episode_turns(
    engine: &SpanEngine,
    analysis: &QueryAnalysis,
    anchors: &[SelectedAnchor],
    spans: &mut Vec<SpanAnchor>,
) {
    let strongest_information = anchors
        .iter()
        .map(primary_match_information)
        .fold(0.0, f64::max);
    let mut seeds: Vec<_> = anchors
        .iter()
        .filter(|anchor| high_signal_primary_anchor(anchor, strongest_information))
        .collect();
    seeds.sort_unstable_by(|a, b| {
        selected_evidence_score(b)
            .total_cmp(&selected_evidence_score(a))
            .then(a.record_index.cmp(&b.record_index))
    });
    let Some(strongest) = seeds.first().map(|anchor| selected_evidence_score(anchor)) else {
        return;
    };
    let pair_radius = std::env::var("SPANMDL_TUNE_PAIR_RADIUS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(2);
    let mut episode_seeds = HashSet::new();
    let mut paired = FastMap::<usize, SpanAnchor>::default();
    for anchor in seeds.into_iter().take(48) {
        let strength = selected_evidence_score(anchor);
        if strength < 0.12 * strongest || episode_seeds.contains(&anchor.record_index) {
            continue;
        }
        let Some(record) = engine.record(anchor.record_index) else {
            continue;
        };
        let Some(session) = record.session_id.as_ref() else {
            continue;
        };
        for direction in [-1isize, 1] {
            for distance in 1..=pair_radius {
                let Some((index, neighbor)) = anchor
                    .record_index
                    .checked_add_signed(direction * distance as isize)
                    .and_then(|index| engine.record(index).map(|record| (index, record)))
                else {
                    break;
                };
                if neighbor.session_id.as_ref() != Some(session) {
                    break;
                }
                if neighbor.normalized.is_empty() {
                    continue;
                }
                if distance == 1 {
                    episode_seeds.insert(index);
                }
                let mut total_bits = 0.0;
                let mut new_bits = 0.0;
                let mut focus = (0, 0);
                let mut peak = 0.0;
                for &(start, end) in &neighbor.pmi_motifs {
                    let start = start as usize;
                    let end = end as usize;
                    let motif = &neighbor.normalized[start..end];
                    if motif_is_ubiquitous(engine, motif) {
                        continue;
                    }
                    let bits = motif_bits(engine, motif);
                    total_bits += bits;
                    if !analysis.normalized.contains(motif) && !record.normalized.contains(motif) {
                        new_bits += bits;
                        if bits > peak {
                            peak = bits;
                            focus = (start, end);
                        }
                    }
                }
                let novelty = if total_bits > 0.0 {
                    new_bits / total_bits
                } else if analysis.normalized.contains(neighbor.normalized.as_str())
                    || record.normalized.contains(neighbor.normalized.as_str())
                {
                    0.0
                } else {
                    0.5
                };
                let distance_code = (1.0 + (distance as f64).log2()).sqrt();
                let pair_strength_scale = std::env::var("SPANMDL_TUNE_PAIR_STRENGTH")
                    .ok()
                    .and_then(|value| value.parse::<f64>().ok())
                    .unwrap_or(0.75);
                let pair_information_scale = std::env::var("SPANMDL_TUNE_PAIR_INFORMATION")
                    .ok()
                    .and_then(|value| value.parse::<f64>().ok())
                    .unwrap_or(0.25);
                let score = (pair_strength_scale * strength * novelty / distance_code)
                    .min((pair_information_scale * new_bits + 1.0) / distance_code);
                if score <= 0.0 {
                    continue;
                }
                let candidate = SpanAnchor {
                    record_index: index,
                    normalized_start: focus.0,
                    normalized_end: focus.1,
                    score,
                    bridge: true,
                    adds_query_bytes: false,
                };
                let best = paired.entry(index).or_insert(candidate);
                if score > best.score {
                    *best = candidate;
                }
            }
        }
    }
    let mut used = HashSet::new();
    for span in spans.iter_mut() {
        if let Some(pair) = paired.get(&span.record_index) {
            span.score = span.score.hypot(pair.score);
            if is_any_focus(span) {
                span.normalized_start = pair.normalized_start;
                span.normalized_end = pair.normalized_end;
            }
            used.insert(span.record_index);
        }
    }
    spans.extend(
        paired
            .into_values()
            .filter(|item| !used.contains(&item.record_index)),
    );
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

fn render_verdict(report: &AbstentionReport, _budget_tokens: usize) -> String {
    format!(
        "[Verdict] {:?} c={:.2} cov={:.2}\n",
        report.verdict, report.confidence, report.coverage_ratio
    )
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
    let label_counts = count_group_labels(group_labels.values());
    let coherent_episodes = budget_tokens > 800;
    let mut current_group: Option<(String, Option<String>)> = None;
    let mut previous_in_group: Option<&ExtractedSpan> = None;
    for span in spans {
        let group = (span.source.clone(), span.session_id.clone());
        if current_group.as_ref() != Some(&group) {
            if coherent_episodes && !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&render_evidence_header(
                &span.source,
                span.session_id.as_deref(),
                group_labels.get(&group).and_then(|label| label.as_deref()),
                compact,
                &label_counts,
            ));
            current_group = Some(group);
        } else if coherent_episodes && span.session_id.is_some() {
            if let Some(previous) = previous_in_group {
                if span.record_index > previous.record_index + 1 {
                    out.push_str("...\n");
                }
            }
        }
        if span.session_id.is_none() {
            if compact {
                out.push_str("- ");
            } else {
                out.push_str(&format!("[L{}-{}] ", span.line_start, span.line_end));
            }
        }
        out.push_str(&rendered_span_text(span, budget_tokens));
        out.push('\n');
        previous_in_group = Some(span);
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

fn fit_rendered_context(
    render_spans: &mut Vec<ExtractedSpan>,
    mut render_diffs: Vec<StateDiff>,
    report: &AbstentionReport,
    budget_tokens: usize,
) -> String {
    let mut render_report = report.clone();
    sort_spans_for_render(render_spans);
    let mut rendered = compose_rendered(render_spans, &render_diffs, &render_report, budget_tokens);
    while estimate_tokens(&rendered) > budget_tokens {
        if render_spans.len() <= 2 && !render_diffs.is_empty() {
            render_diffs.pop();
        } else if render_spans.len() > 1 {
            let Some(drop_position) = weakest_render_span_position(render_spans) else {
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
        rendered = compose_rendered(render_spans, &render_diffs, &render_report, budget_tokens);
    }
    truncate_to_budget(&mut rendered, budget_tokens);

    rendered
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
    #[serde(skip)]
    pub retrieved_context: String,
}

pub(crate) fn cross_session_bridge_limit() -> usize {
    std::env::var("SPANMDL_TUNE_BRIDGE_LIMIT")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(24)
}

pub(crate) fn anchor_limit_for_budget(budget_tokens: usize) -> usize {
    std::env::var("SPANMDL_TUNE_ANCHOR_LIMIT")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(if budget_tokens <= 800 { 128 } else { 240 })
}

pub fn search(engine: &SpanEngine, query: &str, budget_tokens: usize) -> SearchOutput {
    let analysis = QueryAnalysis::new(engine, query);
    let mut direct_candidates = retrieve_direct_candidates(engine, &analysis);
    direct_candidates.truncate(candidate_limit(engine));
    let direct_limit = anchor_limit_for_budget(budget_tokens);
    // Abstention is a counterfactual exact-copy measurement. Ranking for
    // rendering may use associative PMI pulses, but the coverage mask and
    // explained-bit total are computed by an independent direct-only pass.
    // The exact-copy pass is therefore always single-owner: when no pulse is
    // present it is also the ranking pass, and when a pulse exists the direct
    // vector is moved into ranking after all exact-copy measurements below.
    let use_set_mdl = budget_tokens >= EPISODE_BUDGET
        && engine
            .records
            .windows(2)
            .any(|pair| pair[0].session_id.is_some() && pair[0].session_id == pair[1].session_id);
    let (direct_only_anchors, residual, covered) = select_anchors(
        engine,
        &analysis,
        &direct_candidates,
        direct_limit,
        false,
        use_set_mdl,
    );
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
        select_anchors(
            engine,
            &analysis,
            &candidates,
            direct_limit,
            false,
            use_set_mdl,
        )
        .0
    };

    let cross_session_bridges = if use_set_mdl {
        cross_session_bridge_anchors(
            engine,
            &analysis,
            &mut anchors,
            cross_session_bridge_limit(),
        )
    } else {
        Vec::new()
    };
    let mut existing: HashSet<usize> = anchors.iter().map(|anchor| anchor.record_index).collect();
    for anchor in cross_session_bridges {
        if existing.insert(anchor.record_index) {
            anchors.push(anchor);
        }
    }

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
                    select_anchors(
                        engine,
                        bridge_analysis,
                        &bridge_candidates,
                        6,
                        true,
                        use_set_mdl,
                    )
                    .0
                })
            })
            .collect();
        jobs.into_iter()
            .map(|job| job.join().unwrap_or_default())
            .collect()
    });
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
    let reserved_diff_tokens = if budget_tokens <= 800 {
        if engine
            .records
            .iter()
            .any(|record| record.session_id.is_some())
        {
            8
        } else {
            48
        }
    } else if use_set_mdl {
        0
    } else {
        90
    };
    let span_budget = budget_tokens.saturating_sub(verdict_tokens + reserved_diff_tokens);
    let mut span_anchors = diffused_span_anchors(engine, &analysis, &anchors, use_set_mdl);
    if use_set_mdl {
        pair_episode_turns(engine, &analysis, &anchors, &mut span_anchors);
    }
    let mut plan = DialoguePlan::default();
    let mut spans =
        extract_spans_with_budgets(engine, &span_anchors, budget_tokens, span_budget, &mut plan);
    let chat = crate::dialogue::ChatPlan::select(engine, query, budget_tokens, &mut spans);
    let activated: HashSet<usize> = spans.iter().map(|span| span.record_index).collect();
    let mut state_diffs = detect_state_diffs(engine, query, &activated);
    if let Some(chat) = &chat {
        state_diffs.retain(|diff| chat.relevant_change(&diff.anchor));
    }

    let abstaining = report.verdict == crate::abstain::Verdict::Abstain;
    let mut output_spans = spans;
    let mut retrieved_context = fit_rendered_context(
        &mut output_spans,
        state_diffs.clone(),
        &report,
        budget_tokens,
    );
    if (chat.is_some() || !plan.is_empty()) && !output_spans.is_empty() {
        let slack = budget_tokens.saturating_sub(estimate_tokens(&retrieved_context));
        if let Some(chat) = chat {
            chat.widen(engine, &mut output_spans, budget_tokens, slack);
        } else {
            plan.apply(engine, &mut output_spans, budget_tokens, slack);
        }
        retrieved_context = fit_rendered_context(
            &mut output_spans,
            state_diffs.clone(),
            &report,
            budget_tokens,
        );
    }
    let rendered = if abstaining {
        fit_rendered_context(&mut Vec::new(), Vec::new(), &report, budget_tokens)
    } else {
        retrieved_context.clone()
    };
    let estimated_tokens = estimate_tokens(&rendered);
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
        retrieved_context,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::RecordInput;
    use crate::span::render_group_header;

    #[test]
    fn direct_focus_dominates_bridge_when_merging_diffused_anchors() {
        for reverse in [false, true] {
            let mut engine = SpanEngine::new();
            engine.append_record(RecordInput {
                id: "turn".into(),
                source: "memory/S1".into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some("S1".into()),
                text: "Alice: qxintro starts the turn and qxanswer finishes it.".into(),
            });
            engine.prepare();
            let answer = engine.records[0].normalized.find("qxanswer").unwrap();
            let analysis = QueryAnalysis::new(&engine, "qxanswer");
            let direct = SelectedAnchor {
                record_index: 0,
                matches: vec![MatchedRange {
                    query_start: 0,
                    query_end: "qxanswer".len(),
                    record_start: answer,
                    record_end: answer + "qxanswer".len(),
                    copy_cost_per_byte: 1.0,
                    weight: 8.0,
                    channel_cap: 16.0,
                    timestamp: false,
                }],
                gain: 8.0,
                static_gain: 8.0,
                payload_density: 0.0,
                bridge: false,
                focus_override: None,
                adds_query_bytes: true,
            };
            let bridge = SelectedAnchor {
                record_index: 0,
                matches: Vec::new(),
                gain: 20.0,
                static_gain: 0.0,
                payload_density: 0.0,
                bridge: true,
                focus_override: Some((0, 1)),
                adds_query_bytes: false,
            };
            let mut anchors = vec![bridge, direct];
            if reverse {
                anchors.reverse();
            }
            let spans = diffused_span_anchors(&engine, &analysis, &anchors, false);
            let merged: Vec<_> = spans.iter().filter(|span| span.record_index == 0).collect();
            assert_eq!(merged.len(), 1, "duplicate merged anchors: {spans:?}");
            assert!(
                !merged[0].bridge,
                "bridge pulse reclassified direct evidence (reverse={reverse}): {spans:?}"
            );
            assert_eq!(
                (merged[0].normalized_start, merged[0].normalized_end),
                (answer, answer + "qxanswer".len())
            );
        }
    }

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
    fn wide_dialogue_temporal_grounding_is_render_only() {
        let mut engine = SpanEngine::new();
        engine.append_record(RecordInput {
            id: "D1:3".into(),
            source: "locomo/S1".into(),
            timestamp_epoch: None,
            timestamp_label: Some("1:56 pm on 8 May, 2023".into()),
            session_id: Some("S1".into()),
            text: "Caroline: I went to a LGBTQ support group yesterday and it was powerful.".into(),
        });
        let output = search(
            &engine,
            "When did Caroline go to the LGBTQ support group?",
            1500,
        );
        assert!(!output.spans.is_empty());
        assert!(output
            .spans
            .iter()
            .all(|span| engine.records[span.record_index].text.contains(&span.text)));
        assert!(
            output
                .spans
                .iter()
                .all(|span| !span.text.contains("[7 May 2023]")),
            "temporal annotation mutated a verbatim span: {:?}",
            output.spans
        );
        assert!(
            output.rendered.contains("yesterday [7 May 2023]"),
            "rendered context lacks temporal grounding:\n{}",
            output.rendered
        );
        assert!(output.estimated_tokens <= 1500);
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
    fn ubiquitous_project_symbol_yields_to_rare_symbol() {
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
            !candidates.iter().any(|candidate| candidate
                .matches
                .iter()
                .any(|matched| matched.query_start == 0 && matched.query_end >= 6)),
            "ubiquitous project symbol escaped Shannon capacity: {candidates:?}"
        );
        let estimate_pos = analysis.normalized.find("estimate_tokens").unwrap();
        assert!(
            candidates
                .iter()
                .any(|candidate| candidate
                    .matches
                    .iter()
                    .any(|matched| matched.query_start <= estimate_pos
                        && estimate_pos < matched.query_end
                        && matched.weight > 8.0)),
            "rare project symbol missing or underweighted: {candidates:?}"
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
            output
                .spans
                .iter()
                .any(|span| span.text.contains("estimate_tokens")),
            "rare symbol was not matched directly: {:?}",
            output.spans
        );
    }

    #[test]
    fn shannon_capacity_suppresses_ubiquitous_speaker_echoes() {
        let mut engine = SpanEngine::new();
        for index in 0..24usize {
            let speaker = if index % 2 == 0 { "evans" } else { "mel" };
            let mut text = format!("{speaker}: ordinary small talk and household planning");
            if index == 0 {
                text.push_str(" lentilzz is the favorite food");
            }
            engine.append_record(RecordInput {
                id: format!("turn{index}"),
                source: "memory/S1".into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some("S1".into()),
                text,
            });
        }
        let query = "What food did evans mention lentilzz?";
        let analysis = QueryAnalysis::new(&engine, query);
        let candidates = retrieve_direct_candidates(&engine, &analysis);
        let common_pos = analysis.normalized.find("evans").unwrap();
        let rare_pos = analysis.normalized.find("lentilzz").unwrap();
        let mut common_weight: Option<f64> = None;
        let mut rare_weight: Option<f64> = None;
        for candidate in &candidates {
            for matched in &candidate.matches {
                if matched.query_start <= common_pos && common_pos < matched.query_end {
                    common_weight = Some(common_weight.unwrap_or(0.0).max(matched.weight));
                }
                if matched.query_start <= rare_pos && rare_pos < matched.query_end {
                    rare_weight = Some(rare_weight.unwrap_or(0.0).max(matched.weight));
                }
            }
        }
        let common_weight = common_weight.unwrap_or(0.0);
        let rare_weight = rare_weight.expect("rare content seed was not matched");
        let speaker_cap = record_channel_capacity(12, engine.record_count());
        assert_eq!(
            speaker_cap, 0.0,
            "a speaker in half the corpus still has record-selection capacity"
        );
        assert!(
            common_weight <= speaker_cap + 1e-9,
            "speaker echo escaped its Shannon capacity: weight={common_weight} cap={speaker_cap}"
        );
        assert!(
            rare_weight > 8.0,
            "rare content did not receive rarity compensation: rare={rare_weight}"
        );
    }

    #[test]
    fn shannon_capacity_is_true_record_selection_information() {
        assert!(record_channel_capacity(1, 15).is_infinite());
        assert_eq!(record_channel_capacity(8, 16), 0.0);
        assert!((record_channel_capacity(4, 16) - 2.5).abs() < 1e-9);
        let rare_cap = record_channel_capacity(3, 200);
        assert!(rare_cap > 12.0, "rare seed capacity too low: {rare_cap}");
    }

    #[test]
    fn rarity_floor_lifts_complete_three_character_token_only_when_mdl_is_positive() {
        let engine = SpanEngine::new();
        let analysis = QueryAnalysis::new(&engine, "car");
        let bits = analysis.bits(0, analysis.normalized.len());
        let channel_cap = channel_cap_scale() * 5.0;
        let positive_copy = bits - 0.05;
        let (_, weight) = cap_copy_and_weight(
            &analysis,
            0,
            analysis.normalized.len(),
            positive_copy,
            channel_cap,
        );
        let expected_floor = (2.8f64 * 4.0).min(channel_cap);
        assert!(
            (weight - expected_floor).abs() < 1e-9,
            "complete rare token did not reach rarity floor: weight={weight} floor={expected_floor}"
        );

        let negative_copy = bits + 1.0;
        let (_, negative_weight) = cap_copy_and_weight(
            &analysis,
            0,
            analysis.normalized.len(),
            negative_copy,
            channel_cap,
        );
        assert!(
            negative_weight < 0.0,
            "negative-MDL evidence received rarity compensation: {negative_weight}"
        );

        let fragment_analysis = QueryAnalysis::new(&engine, "scar");
        let fragment_start = fragment_analysis.normalized.find("car").unwrap();
        let fragment_bits =
            fragment_analysis.bits(fragment_start, fragment_analysis.normalized.len());
        let fragment_copy = fragment_bits - 0.05;
        let (_, fragment_weight) = cap_copy_and_weight(
            &fragment_analysis,
            fragment_start,
            fragment_analysis.normalized.len(),
            fragment_copy,
            channel_cap,
        );
        assert!(
            fragment_weight < 1.0,
            "token fragment received rarity compensation: {fragment_weight}"
        );
    }

    #[test]
    fn complete_short_token_seed_scan_ignores_embedding_words() {
        let mut engine = SpanEngine::new();
        for index in 0..128 {
            let text = if index < 4 {
                format!("car {index}")
            } else if index < 12 {
                format!("careful scare cards aftermath {index}")
            } else {
                format!("ordinary filler record {index}")
            };
            engine.append_record(RecordInput {
                id: format!("r{index}"),
                source: "memory".into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: None,
                text,
            });
        }
        let analysis = QueryAnalysis::new(&engine, "what kind of car does evan drive");
        let candidates = retrieve_direct_candidates(&engine, &analysis);
        for index in 0..4 {
            let candidate = candidates
                .iter()
                .find(|candidate| candidate.record_index == index)
                .unwrap_or_else(|| panic!("exact car record {index} missing: {candidates:?}"));
            assert!(
                candidate.static_gain > 5.0,
                "exact car record underweighted: gain={}",
                candidate.static_gain
            );
        }
        assert!(
            !candidates
                .iter()
                .any(|candidate| (4..12).contains(&candidate.record_index)),
            "embedded car trigram produced a candidate: {candidates:?}"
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
                    channel_cap: f64::INFINITY,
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
                    channel_cap: f64::INFINITY,
                    timestamp: false,
                }],
                static_gain: 0.01,
                associative_gain: 0.0,
                associative_focus: None,
                pair_gain: 0.0,
            },
        ];
        let (anchors, _, _) = select_anchors(&engine, &analysis, &candidates, 4, false, false);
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
                .to_string();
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
        assert!(
            !output.spans.is_empty(),
            "no spans verdict={:?} missing={:?} rendered={:?}",
            output.verdict,
            output.missing_spans,
            output.rendered
        );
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
            output.spans.len() >= 12,
            "only {} coherent spans fit in compact output",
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
    fn shannon_channel_capacity_bounds_ubiquitous_matches() {
        let mut engine = SpanEngine::new();
        for index in 0..16 {
            let text = if index < 8 {
                format!("zxecho routine smalltalk entry {index} with ordinary context")
            } else if index == 15 {
                "rare note zxginger evidence with ordinary context".to_owned()
            } else {
                format!("ordinary notebook entry {index} with neutral context")
            };
            engine.append_record(RecordInput {
                id: format!("r{index}"),
                source: "memory/channel".into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some("channel".into()),
                text,
            });
        }
        engine.prepare();
        let query = "zxecho zxginger";
        let analysis = QueryAnalysis::new(&engine, query);
        let candidates = retrieve_direct_candidates(&engine, &analysis);
        let echo_start = analysis.normalized.find("zxecho").expect("echo query");
        let echo_end = echo_start + "zxecho".len();
        let rare_start = analysis.normalized.find("zxginger").expect("rare query");
        let rare_end = rare_start + "zxginger".len();
        let weight_overlapping = |record_index: usize, start: usize, end: usize| {
            candidates
                .iter()
                .find(|candidate| candidate.record_index == record_index)
                .and_then(|candidate| {
                    candidate
                        .matches
                        .iter()
                        .filter(|item| !item.timestamp)
                        .filter(|item| item.query_start < end && start < item.query_end)
                        .map(|item| item.weight)
                        .reduce(f64::max)
                })
        };
        let common_weight = (0..8)
            .filter_map(|record_index| weight_overlapping(record_index, echo_start, echo_end))
            .fold(0.0, f64::max);
        let rare_weight = weight_overlapping(15, rare_start, rare_end)
            .unwrap_or_else(|| panic!("rare evidence match missing: {candidates:?}"));
        let ubiquitous_cap = record_channel_capacity(8, engine.record_count());
        assert_eq!(
            ubiquitous_cap, 0.0,
            "half-corpus echo retained record-selection capacity"
        );
        assert!(
            common_weight <= ubiquitous_cap + 1e-9,
            "ubiquitous echo escaped Shannon capacity: weight={common_weight} cap={ubiquitous_cap}"
        );
        assert!(
            rare_weight > 5.0,
            "rare evidence did not receive a useful rarity floor: rare={rare_weight}"
        );
    }

    #[test]
    fn contiguous_unsegmented_script_is_not_penalized_as_a_token_fragment() {
        let mut engine = SpanEngine::new();
        for index in 0..16 {
            let text = if index == 3 {
                "説明: 長い対話向けの決定論的な検索エンジンです。".to_owned()
            } else {
                format!("ordinary ascii readme filler {index} with retrieval notes")
            };
            engine.append_record(RecordInput {
                id: format!("r{index}"),
                source: "docs/test".into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: None,
                text,
            });
        }
        engine.prepare();
        let query = "日本語の README が説明する決定論的な検索エンジンは？";
        let analysis = QueryAnalysis::new(&engine, query);
        let candidates = retrieve_direct_candidates(&engine, &analysis);
        let start = analysis.normalized.find("決定").expect("query phrase");
        let end = analysis.normalized.find("エンジン").expect("query phrase") + "エンジン".len();
        let weight = candidates
            .iter()
            .find(|candidate| candidate.record_index == 3)
            .and_then(|candidate| {
                candidate
                    .matches
                    .iter()
                    .filter(|item| item.query_start < end && start < item.query_end)
                    .map(|item| item.weight)
                    .reduce(f64::max)
            })
            .unwrap_or_else(|| panic!("contiguous script match missing: {candidates:?}"));
        let rare_cap = record_channel_capacity(1, engine.record_count());
        assert!(
            weight >= 0.9 * rare_cap,
            "contiguous unsegmented evidence was fragment-penalized: weight={weight} cap={rare_cap}"
        );
    }

    #[test]
    fn coherent_episode_rendering_marks_gaps_and_separates_groups_within_budget() {
        fn rendered_span(
            record_index: usize,
            session: &str,
            label: &str,
            text: &str,
        ) -> ExtractedSpan {
            ExtractedSpan {
                record_id: format!("{session}:{record_index}"),
                source: format!("memory/{session}"),
                session_id: Some(session.into()),
                timestamp_epoch: None,
                timestamp_label: Some(label.into()),
                record_index,
                line_start: 1,
                line_end: 1,
                byte_start: 0,
                byte_end: text.len(),
                text: text.into(),
                score: 1.0,
                bridge: false,
            }
        }
        let mut spans = vec![
            rendered_span(1, "S1", "1 May 2023", "Alice: first evidence"),
            rendered_span(3, "S1", "1 May 2023", "Alice: third evidence"),
            rendered_span(4, "S1", "1 May 2023", "Alice: fourth evidence"),
            rendered_span(8, "S2", "2 May 2023", "Sam: later evidence"),
        ];
        sort_spans_for_render(&mut spans);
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
        let rendered = compose_rendered(&spans, &[], &report, 900);
        assert!(
            rendered.contains("first evidence\n...\nAlice: third evidence"),
            "non-contiguous same-session turns lack a gap marker:\n{rendered}"
        );
        assert!(
            rendered.contains("third evidence\nAlice: fourth evidence"),
            "contiguous turns received an unnecessary gap marker:\n{rendered}"
        );
        assert!(
            rendered.contains("fourth evidence\n\n[2 May 2023]"),
            "distinct session groups lack blank-line separation:\n{rendered}"
        );
        assert!(
            estimate_tokens(&rendered) <= 900,
            "rendered context exceeded budget: {}",
            estimate_tokens(&rendered)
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
                "プロジェクト担当: 田中です。連絡先は内線4821です。",
            ),
            (
                "ja-new",
                2,
                "ja2",
                "プロジェクト担当: 佐藤です。連絡先は内線4821です。",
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
        let (anchors, _, _) = select_anchors(&logs, &analysis, &candidates, 6, false, false);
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
        let (anchors, _, _) = select_anchors(&configs, &analysis, &candidates, 4, false, false);
        for record_index in [0usize, 1] {
            assert!(
                anchors
                    .iter()
                    .any(|anchor| anchor.record_index == record_index),
                "state fork record {record_index} was incorrectly suppressed: {anchors:?}"
            );
        }
    }

    #[test]
    fn cross_session_payload_novelty_outranks_same_session_repetition() {
        let mut engine = SpanEngine::new();
        for (id, session, text) in [
            (
                "primary",
                "S1",
                "zxcamp happened beside Pinecone Lanterns with measurable silence",
            ),
            (
                "same-session",
                "S1",
                "zxcamp happened beside ordinary turnout and a repeating committee",
            ),
            (
                "cross-session",
                "S2",
                "zxcamp happened beside Granite Kestrels under violet weather",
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
        let analysis = QueryAnalysis::new(&engine, "When did zxcamp happen?");
        let query_start = analysis.normalized.find("zxcamp").unwrap();
        let query_end = query_start + "zxcamp".len();
        let candidates: Vec<_> = (0..3)
            .map(|record_index| {
                let record = &engine.records[record_index];
                let record_start = record.normalized.find("zxcamp").unwrap();
                Candidate {
                    record_index,
                    static_gain: 10.0,
                    matches: vec![MatchedRange {
                        query_start,
                        query_end,
                        record_start,
                        record_end: record_start + "zxcamp".len(),
                        copy_cost_per_byte: 0.0,
                        weight: 1.0,
                        channel_cap: f64::INFINITY,
                        timestamp: false,
                    }],
                    associative_gain: 0.0,
                    associative_focus: None,
                    pair_gain: 0.0,
                }
            })
            .collect();
        let (anchors, _, _) = select_anchors(&engine, &analysis, &candidates, 3, false, true);
        let same = anchors
            .iter()
            .position(|anchor| anchor.record_index == 1)
            .unwrap_or(usize::MAX);
        let cross = anchors
            .iter()
            .position(|anchor| anchor.record_index == 2)
            .expect("cross-session independent instance was not selected");
        assert!(
            cross < same,
            "cross-session payload novelty did not win selection order: {anchors:?}"
        );
    }

    #[test]
    fn episode_pairs_novel_turns_and_stops_at_a_session_boundary() {
        let mut engine = SpanEngine::new();
        let anchor_text = "The schedule for the cobalt beacon";
        for (id, session, text) in [
            ("echo", "S1", anchor_text),
            ("anchor", "S1", anchor_text),
            ("answer", "S1", "Replacement transponder arrives Thursday"),
            (
                "different",
                "S2",
                "An unrelated spectrometer was recalibrated",
            ),
            ("resumed", "S1", "Former session resumes much later"),
        ] {
            engine.append_record(RecordInput {
                id: id.into(),
                source: session.into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some(session.into()),
                text: text.into(),
            });
        }
        let analysis = QueryAnalysis::new(&engine, anchor_text);
        let end = analysis.normalized.len();
        let anchor = SelectedAnchor {
            record_index: 1,
            matches: vec![MatchedRange {
                query_start: 0,
                query_end: end,
                record_start: 0,
                record_end: end,
                copy_cost_per_byte: 1.0,
                weight: 20.0,
                channel_cap: f64::INFINITY,
                timestamp: false,
            }],
            gain: 20.0,
            static_gain: 20.0,
            payload_density: 0.0,
            bridge: false,
            focus_override: None,
            adds_query_bytes: true,
        };
        let mut spans = Vec::new();
        pair_episode_turns(&engine, &analysis, &[anchor], &mut spans);
        assert_eq!(spans.len(), 1, "{spans:?}");
        assert_eq!(spans[0].record_index, 2);
        assert!(spans[0].bridge && !spans[0].adds_query_bytes);
    }

    #[test]
    fn diffused_neighbors_reward_conditional_payload_novelty() {
        let mut engine = SpanEngine::new();
        let anchor_text = "Find the cobalt beacon schedule";
        for (id, session, text) in [
            ("anchor", "S1", anchor_text),
            (
                "novel",
                "S1",
                "A replacement transponder arrives Thursday with a violet serial plate",
            ),
            ("boundary", "S2", "An unrelated note in another session"),
        ] {
            engine.append_record(RecordInput {
                id: id.into(),
                source: session.into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some(session.into()),
                text: text.into(),
            });
        }
        engine.prepare();
        let analysis = QueryAnalysis::new(&engine, anchor_text);
        let end = analysis.normalized.len();
        let anchor = SelectedAnchor {
            record_index: 0,
            matches: vec![MatchedRange {
                query_start: 0,
                query_end: end,
                record_start: 0,
                record_end: end,
                copy_cost_per_byte: 1.0,
                weight: 20.0,
                channel_cap: f64::INFINITY,
                timestamp: false,
            }],
            gain: 20.0,
            static_gain: 20.0,
            payload_density: 0.0,
            bridge: false,
            focus_override: None,
            adds_query_bytes: true,
        };
        let spans = diffused_span_anchors(&engine, &analysis, &[anchor], true);
        let neighbor = spans
            .iter()
            .find(|span| span.record_index == 1)
            .expect("same-session neighbor was not diffused");
        assert!(
            neighbor.score > 20.0 * 0.56 + 1.0,
            "conditional payload novelty did not improve neighbor score: {spans:?}"
        );
        assert!(neighbor.bridge && !neighbor.adds_query_bytes);
    }

    #[test]
    fn cross_session_seed_bridge_reaches_zero_overlap_record() {
        let mut engine = SpanEngine::new();
        for (id, session, text) in [
            (
                "primary",
                "S1",
                "Alice discussed Project Kestrelvim during the design review",
            ),
            (
                "bridge",
                "S2",
                "Project Kestrelvim requires checkpoint ZQ-771 before launch",
            ),
            (
                "filler",
                "S3",
                "ordinary notes about unrelated household planning",
            ),
            ("filler-b", "S4", "ledger inventory for garden tools"),
            ("filler-c", "S5", "travel checklist and weather remarks"),
            ("filler-d", "S6", "recipe notes with ordinary pantry items"),
            ("filler-e", "S7", "music practice schedule and errands"),
            (
                "filler-f",
                "S8",
                "workshop safety instructions and measurements",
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
        let analysis = QueryAnalysis::new(&engine, "What did Alice discuss?");
        let candidates = retrieve_candidates(&engine, &analysis);
        let (mut anchors, _, _) = select_anchors(&engine, &analysis, &candidates, 8, false, true);
        let bridges = cross_session_bridge_anchors(&engine, &analysis, &mut anchors, 4);
        assert!(
            bridges.iter().any(|anchor| anchor.record_index == 1),
            "cross-session bridge did not reach zero-overlap record: direct={anchors:?} bridges={bridges:?}"
        );
        assert!(
            bridges.iter().all(
                |anchor| engine.records[anchor.record_index].session_id.as_deref() != Some("S1")
            ),
            "bridge leaked back into the primary session: {bridges:?}"
        );
    }

    #[test]
    fn bridge_pivots_use_stricter_df_selectivity() {
        let mut engine = SpanEngine::new();
        for index in 0..16 {
            let token = match index {
                0 => "ubiqzx rarezx comxmon",
                1 => "ubiqzx computer",
                2 => "ubiqzx monitor",
                _ => "ordinary filler",
            };
            engine.append_record(RecordInput {
                id: format!("r{index}"),
                source: "memory".into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some(format!("s{index}")),
                text: format!("{token} workload note {index}"),
            });
        }

        assert_eq!(engine.record_count(), 16);
        assert!(bridge_pivot_is_ubiquitous(&engine, "ubiqzx"));
        assert!(!bridge_pivot_is_ubiquitous(&engine, "rarezx"));
        assert!(!motif_is_ubiquitous(&engine, "ubiqzx"));
        let (_, comxmon_seed_rate) = motif_seed_df_rate(&engine, "comxmon").expect("comxmon seed");
        assert!(comxmon_seed_rate > BRIDGE_PIVOT_UBIQUITOUS_DF_RATE);
        assert!(!bridge_pivot_is_ubiquitous(&engine, "comxmon"));
    }

    #[test]
    fn bridge_boosts_low_gain_instances_sharing_rare_payload() {
        let mut engine = SpanEngine::new();
        for (id, session, text) in [
            (
                "hub",
                "S1",
                "user: I just exchanged a pair of boots I got from Zara and I still need to pick up the new pair. Do you have any tips on how to keep track of items I need to pick up or return?",
            ),
            (
                "cross-target",
                "S3",
                "user: I need to return some boots to Zara, actually. I got them on February 5th, but they were too small, so I exchanged them for a larger size.",
            ),
            (
                "same-hub",
                "S2",
                "user: I still need to pick up my dry cleaning for the navy blue blazer I wore to a meeting.",
            ),
            (
                "same-target",
                "S2",
                "user: I think I'll take a break and pick up my dry cleaning for the navy blue blazer I wore to a meeting. What's the best way to care for it?",
            ),
            ("filler", "S4", "assistant: ordinary household advice with no shared payload"),
        ] {
            engine.append_record(RecordInput {
                id: id.into(),
                source: format!("memory/{session}/{id}"),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some(session.into()),
                text: text.into(),
            });
        }
        let analysis = QueryAnalysis::new(
            &engine,
            "How many items of clothing do I need to pick up or return from a store?",
        );
        let candidates = retrieve_candidates(&engine, &analysis);
        let (mut anchors, _, _) = select_anchors(&engine, &analysis, &candidates, 24, false, true);
        let before: Vec<_> = anchors
            .iter()
            .map(|anchor| (anchor.record_index, anchor.gain))
            .collect();
        let bridges = cross_session_bridge_anchors(&engine, &analysis, &mut anchors, 8);
        let after: Vec<_> = anchors
            .iter()
            .map(|anchor| (anchor.record_index, anchor.gain))
            .collect();
        let boosted = [1usize, 3].into_iter().any(|target| {
            let before_gain = before
                .iter()
                .find(|(record_index, _)| *record_index == target)
                .map(|(_, gain)| *gain)
                .unwrap_or(0.0);
            let after_gain = after
                .iter()
                .find(|(record_index, _)| *record_index == target)
                .map(|(_, gain)| *gain)
                .unwrap_or(0.0);
            after_gain > before_gain + 1.0
        });
        assert!(
            boosted || bridges.iter().any(|anchor| [1, 3].contains(&anchor.record_index)),
            "rare payload did not boost target instances: before={before:?} after={after:?} bridges={bridges:?}"
        );
    }

    #[test]
    fn ragged_ascii_boundary_bleed_does_not_outrank_exact_code_identifier() {
        let mut engine = SpanEngine::new();
        let padding = "def ordinary_helper_step(value):\n    return value + 1\n".repeat(45);
        for index in 0..24usize {
            let text = match index {
                0 => format!(
                    "{padding}\n# common filler how did does caroline retrieval interface\n"
                ),
                1 => format!(
                    "{padding}\n# common filler tries the short statement for logging\n"
                ),
                2 => format!(
                    "{padding}\n# common filler does caroline study retrieval interface\n"
                ),
                3 => format!(
                    "{padding}\ndef compile_pipeline_stages(graph):\n    return link_stage_changes(graph)\n"
                ),
                4 => format!(
                    "{padding}\nfrom engine.compiler import compile_pipeline_stages\n"
                ),
                _ => format!(
                    "{padding}\n# common module {index} manages stages and comments\n"
                ),
            };
            engine.append_record(RecordInput {
                id: format!("src/mod_{index}.py"),
                source: format!("src/mod_{index}.py"),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: None,
                text,
            });
        }
        engine.prepare();

        let query = "How does compile_pipeline_stages link stage changes?";
        let output = search(&engine, query, 500);
        assert_ne!(output.verdict, crate::abstain::Verdict::Abstain);
        assert!(output.estimated_tokens <= 500);
        assert!(
            output
                .spans
                .iter()
                .any(|span| span.text.contains("compile_pipeline_stages")),
            "exact identifier missing at 500 tokens: {:?}",
            output.spans
        );
        for span in &output.spans {
            let record = engine.record(span.record_index).unwrap();
            assert!(
                record.text.contains(&span.text),
                "extracted span was not verbatim"
            );
        }

        let absent = search(
            &engine,
            "How does nonexistent_zxqv_stage_compiler detect state changes?",
            500,
        );
        assert_ne!(
            absent.verdict,
            crate::abstain::Verdict::Grounded,
            "absent identifier was grounded: {:?}",
            absent.verdict
        );
    }

    #[test]
    fn associative_pulses_do_not_self_echo_long_file_private_tokens() {
        let mut engine = SpanEngine::new();
        for index in 0..24usize {
            let text = if index < 5 {
                let unique_hashes: String = (0..16)
                    .map(|k| format!("hash{index:02}x{k:02}qzxv{index}k{k}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                format!(
                    "# comment: this module does not mutate input\n{}\n{unique_hashes}\n",
                    "x = 1\n".repeat(400)
                )
            } else {
                format!("# neutral file {index}\nvalue = {index}\n")
            };
            engine.append_record(RecordInput {
                id: format!("file_{index}.py"),
                source: format!("src/file_{index}.py"),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: None,
                text,
            });
        }
        engine.prepare();

        let analysis = QueryAnalysis::new(&engine, "How does this module work?");
        let pulses = associative_pulses(&engine, &analysis);
        for record_index in 0..5 {
            let gain = pulses
                .iter()
                .find(|(idx, _)| *idx == record_index)
                .map(|(_, pulse)| pulse.gain)
                .unwrap_or(0.0);
            assert!(
                gain == 0.0,
                "long file {record_index} self-echoed its own private tokens: gain={gain}"
            );
        }
    }

    #[test]
    fn dialogue_speaker_names_retain_shannon_capacity() {
        let mut engine = SpanEngine::new();
        for index in 0..24usize {
            let text = if index < 8 {
                format!("Caroline: ordinary smalltalk turn {index}")
            } else if index == 23 {
                "Melanie: unique answer zxqvkiln".to_owned()
            } else {
                format!("Melanie: routine turn {index}")
            };
            engine.append_record(RecordInput {
                id: format!("turn_{index}"),
                source: "memory/S1".into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some("S1".into()),
                text,
            });
        }
        engine.prepare();

        let analysis = QueryAnalysis::new(&engine, "What did Caroline say about zxqvkiln?");
        let candidates = retrieve_direct_candidates(&engine, &analysis);
        let speaker_pos = analysis.normalized.find("caroline").unwrap();
        let speaker_cap = record_channel_capacity(8, engine.record_count());
        let max_speaker_weight = candidates
            .iter()
            .flat_map(|candidate| candidate.matches.iter())
            .filter(|matched| matched.query_start <= speaker_pos && speaker_pos < matched.query_end)
            .map(|matched| matched.weight)
            .fold(0.0f64, f64::max);
        assert!(
            max_speaker_weight <= speaker_cap + 1e-9,
            "dialogue speaker name escaped Shannon capacity: weight={max_speaker_weight} cap={speaker_cap}"
        );
    }
}
