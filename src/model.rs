use serde::{Deserialize, Serialize};
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{Arc, Mutex};

/// Dependency-free deterministic hasher used only for in-memory tables.
#[derive(Default)]
pub struct FastHasher(u64);

impl Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x1000_0000_01b3);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = mix64(self.0 ^ value);
    }

    fn write_u128(&mut self, value: u128) {
        self.write_u64(value as u64);
        self.write_u64((value >> 64) as u64);
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }
}

pub type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

pub fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RecordInput {
    pub id: String,
    pub source: String,
    #[serde(default)]
    pub timestamp_epoch: Option<i64>,
    #[serde(default)]
    pub timestamp_label: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
    pub text: String,
}

#[derive(Clone, Copy, Debug)]
enum TokenRunKind {
    LowerAscii,
    UpperAscii,
    Digit,
    FixedOne,
    FixedTwo,
}

#[derive(Clone, Copy, Debug)]
struct TokenRun {
    start: u32,
    end: u32,
    kind: TokenRunKind,
}

/// Exact indexed form of `estimate_tokens` for one immutable record. Token
/// boundaries are precomputed once at ingest; range queries then touch only
/// the two boundary runs plus O(1) prefix sums for the interior.
#[derive(Debug, Default)]
pub(crate) struct TokenIndex {
    runs: Vec<TokenRun>,
    prefix_costs: Vec<u32>,
    enabled: bool,
}

impl TokenIndex {
    fn new(text: &str) -> Self {
        let mut index = Self {
            enabled: text.len() <= u32::MAX as usize,
            ..Default::default()
        };
        index.prefix_costs.push(0);
        if !index.enabled {
            return index;
        }
        let bytes = text.as_bytes();
        let mut offset = 0;
        while offset < bytes.len() {
            if !index.enabled {
                break;
            }
            let byte = bytes[offset];
            if byte.is_ascii_alphabetic() || byte.is_ascii_digit() {
                let start = offset;
                let digit = byte.is_ascii_digit();
                let uppercase = byte.is_ascii_uppercase();
                offset += 1;
                while offset < bytes.len()
                    && if digit {
                        bytes[offset].is_ascii_digit()
                    } else if uppercase {
                        bytes[offset].is_ascii_uppercase()
                    } else {
                        bytes[offset].is_ascii_lowercase()
                    }
                {
                    offset += 1;
                }
                let kind = if digit {
                    TokenRunKind::Digit
                } else if uppercase {
                    TokenRunKind::UpperAscii
                } else {
                    TokenRunKind::LowerAscii
                };
                let length = offset - start;
                let cost = match kind {
                    TokenRunKind::Digit => length,
                    TokenRunKind::UpperAscii => (2 * length).div_ceil(3),
                    TokenRunKind::LowerAscii => length.div_ceil(4),
                    TokenRunKind::FixedOne | TokenRunKind::FixedTwo => unreachable!(),
                };
                index.push_run(start, offset, kind, cost);
                continue;
            }
            if byte >= 0xe0 {
                index.push_run(offset, offset + 1, TokenRunKind::FixedTwo, 2);
            } else if byte == b'\n' || (!byte.is_ascii_whitespace() && byte & 0xc0 != 0x80) {
                index.push_run(offset, offset + 1, TokenRunKind::FixedOne, 1);
            }
            offset += 1;
        }
        index
    }

    fn push_run(&mut self, start: usize, end: usize, kind: TokenRunKind, cost: usize) {
        self.runs.push(TokenRun {
            start: start as u32,
            end: end as u32,
            kind,
        });
        let previous = self.prefix_costs.last().copied().unwrap_or(0);
        let Some(next) = previous.checked_add(cost as u32) else {
            self.enabled = false;
            self.runs.clear();
            self.prefix_costs.truncate(1);
            return;
        };
        self.prefix_costs.push(next);
    }

    fn partial_cost(run: &TokenRun, start: usize, end: usize) -> usize {
        let run_start = run.start as usize;
        let run_end = run.end as usize;
        let overlap_start = run_start.max(start);
        let overlap_end = run_end.min(end);
        if overlap_start >= overlap_end {
            return 0;
        }
        let length = overlap_end - overlap_start;
        match run.kind {
            TokenRunKind::Digit => length,
            TokenRunKind::UpperAscii => (2 * length).div_ceil(3),
            TokenRunKind::LowerAscii => length.div_ceil(4),
            TokenRunKind::FixedOne => usize::from(overlap_start == run_start),
            TokenRunKind::FixedTwo => 2 * usize::from(overlap_start == run_start),
        }
    }

    fn estimate(&self, start: usize, end: usize) -> usize {
        if start >= end || !self.enabled {
            return 0;
        }
        let start32 = start as u32;
        let end32 = end as u32;
        let left = self.runs.partition_point(|run| run.end <= start32);
        let right = self.runs.partition_point(|run| run.start < end32);
        if left >= right {
            return 0;
        }
        if left + 1 == right {
            return Self::partial_cost(&self.runs[left], start, end);
        }
        let interior = (self.prefix_costs[right - 1] - self.prefix_costs[left + 1]) as usize;
        interior
            + Self::partial_cost(&self.runs[left], start, end)
            + Self::partial_cost(&self.runs[right - 1], start, end)
    }

    fn estimated_bytes(&self) -> usize {
        self.runs.len() * 12 + self.prefix_costs.len() * 4
    }
}

#[derive(Debug)]
pub struct Record {
    pub id: String,
    pub source: String,
    pub timestamp_epoch: Option<i64>,
    pub timestamp_label: Option<String>,
    pub normalized_timestamp: Option<String>,
    pub session_id: Option<String>,
    pub text: String,
    pub normalized: String,
    /// (normalized byte offset, original byte offset), at character boundaries.
    /// Empty when normalization preserved every byte offset.
    pub offset_map: Vec<(usize, usize)>,
    /// Original-byte offsets of line starts.
    pub line_starts: Vec<usize>,
    pub(crate) line_density_cache: Mutex<Option<(u64, Arc<Vec<f64>>)>>,
    pub(crate) token_index: TokenIndex,
    /// Bounded high-surprisal motif byte ranges captured while the record was
    /// already being scanned for seed indexing.
    pub(crate) pmi_motifs: Vec<(u32, u32)>,
}

impl Record {
    pub fn normalized_to_original(&self, start: usize, end: usize) -> Option<(usize, usize)> {
        if self.offset_map.is_empty() {
            if start <= end && end <= self.text.len() {
                return Some((start, end));
            }
            return None;
        }
        let map_point = |point: usize| -> Option<usize> {
            match self
                .offset_map
                .binary_search_by_key(&point, |entry| entry.0)
            {
                Ok(index) => Some(self.offset_map[index].1),
                Err(index) => {
                    if index == 0 || index >= self.offset_map.len() {
                        None
                    } else {
                        Some(self.offset_map[index].1)
                    }
                }
            }
        };
        let original_start = map_point(start)?;
        let original_end = map_point(end)?;
        if original_start <= original_end && original_end <= self.text.len() {
            Some((original_start, original_end))
        } else {
            None
        }
    }

    pub fn line_number_at(&self, byte: usize) -> usize {
        match self.line_starts.binary_search(&byte) {
            Ok(index) => index + 1,
            Err(index) => index,
        }
    }

    pub(crate) fn estimate_text_tokens(&self, start: usize, end: usize) -> usize {
        let start = start.min(self.text.len());
        let end = end.min(self.text.len());
        if self.token_index.enabled {
            self.token_index.estimate(start, end)
        } else if start < end {
            estimate_tokens(&self.text[start..end])
        } else {
            0
        }
    }
}

#[derive(Clone, Debug)]
pub struct NormalizedText {
    pub text: String,
    pub offset_map: Vec<(usize, usize)>,
}

/// Lowercase one Unicode scalar at a time. Multi-character lowercase expansions
/// are deliberately retained unchanged so every normalized character has one
/// source character and verbatim byte ranges can be reconstructed exactly.
fn casefold_char(c: char) -> char {
    let mut lowered = c.to_lowercase();
    let first = lowered.next().unwrap_or(c);
    if lowered.next().is_none() {
        first
    } else {
        c
    }
}

pub fn normalize_text(input: &str) -> NormalizedText {
    let mut text = String::with_capacity(input.len());
    let mut positions = Vec::new();
    for (original_pos, c) in input.char_indices() {
        positions.push((text.len(), original_pos));
        let folded = casefold_char(c);
        text.push(folded);
    }
    positions.push((text.len(), input.len()));
    let identity = text.len() == input.len()
        && positions
            .iter()
            .all(|(normalized, original)| normalized == original);
    NormalizedText {
        text,
        offset_map: if identity { Vec::new() } else { positions },
    }
}

#[derive(Debug, Default)]
pub struct ContextModel {
    counts: FastMap<u128, u64>,
    total_chars: u64,
    vocab: u64,
    history: VecDeque<char>,
}

impl ContextModel {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn total_chars(&self) -> u64 {
        self.total_chars
    }

    pub fn vocab(&self) -> u64 {
        self.vocab
    }

    pub fn entry_count(&self) -> usize {
        self.counts.len()
    }

    fn encode(seq: &[char]) -> u128 {
        let mut key = 0u128;
        for &c in seq {
            key = (key << 21) | u128::from(c as u32);
        }
        key | (seq.len() as u128) << 110
    }

    fn increment(&mut self, seq: &[char]) -> u64 {
        let key = Self::encode(seq);
        let count = self.counts.entry(key).or_insert(0);
        *count += 1;
        *count
    }

    pub fn push_char(&mut self, c: char) {
        self.history.push_back(c);
        if self.history.len() > 4 {
            self.history.pop_front();
        }
        let available = self.history.len();
        let mut history = [char::MAX; 4];
        for (index, value) in self.history.iter().copied().enumerate() {
            history[index] = value;
        }
        for length in 1..=available.min(4) {
            let start = available - length;
            let count = self.increment(&history[start..available]);
            if length == 1 && count == 1 {
                self.vocab += 1;
            }
        }
        self.total_chars += 1;
    }

    pub fn append_normalized(&mut self, text: &str) {
        for c in text.chars() {
            self.push_char(c);
        }
    }

    pub fn push_record_boundary(&mut self) {
        // The maximum Unicode scalar is a deterministic record separator in the
        // model stream. It keeps n-gram denominators well-defined without
        // crossing semantic record boundaries in the seed index.
        self.push_char(char::MAX);
    }

    pub fn count(&self, seq: &[char]) -> u64 {
        if seq.is_empty() || seq.len() > 4 {
            return 0;
        }
        self.counts.get(&Self::encode(seq)).copied().unwrap_or(0)
    }

    pub fn probability(&self, context: &[char], c: char) -> f64 {
        let vocabulary = (self.vocab + 1).max(2) as f64;
        for order in (1..=3).rev() {
            if context.len() < order {
                continue;
            }
            let ctx = &context[context.len() - order..];
            let denominator = self.count(ctx);
            if denominator == 0 {
                continue;
            }
            let mut extended = [char::MAX; 4];
            extended[..order].copy_from_slice(ctx);
            extended[order] = c;
            let numerator = self.count(&extended[..order + 1]);
            return (numerator as f64 + 0.5) / (denominator as f64 + 0.5 * vocabulary);
        }
        let numerator = self.count(&[c]);
        (numerator as f64 + 0.5) / (self.total_chars.max(1) as f64 + 0.5 * vocabulary)
    }

    pub fn bits_for_normalized(&self, text: &str) -> Vec<f32> {
        let mut history: Vec<char> = Vec::with_capacity(3);
        let mut out = Vec::new();
        for c in text.chars() {
            let p = self.probability(&history, c).clamp(1e-12, 1.0);
            out.push(-p.log2() as f32);
            history.push(c);
            if history.len() > 3 {
                history.remove(0);
            }
        }
        out
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct SeedHead {
    head: u32,
    document_count: u32,
    last_record: u32,
}

#[derive(Debug, Default)]
pub struct SeedIndex {
    heads: FastMap<u64, SeedHead>,
    keys: Vec<u64>,
    records: Vec<u32>,
    positions: Vec<u32>,
    next: Vec<u32>,
    record_count: usize,
}

/// Reusable per-call scratch for seed posting expansion. The generation stamp
/// lets every per-record position vector keep its allocation across query seeds
/// without exposing stale postings or clearing the whole corpus-sized table.
#[derive(Debug, Default)]
pub(crate) struct SeedLookupScratch {
    generation: u32,
    generations: Vec<u32>,
    positions: Vec<Vec<u32>>,
    record_order: Vec<u32>,
    hits: Vec<(usize, usize)>,
    scan_complete: bool,
}

impl SeedLookupScratch {
    fn begin(&mut self, record_count: usize) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.generations.fill(0);
            self.generation = 1;
        }
        if self.generations.len() < record_count {
            self.generations.resize(record_count, 0);
            self.positions.resize_with(record_count, Vec::new);
        }
        self.record_order.clear();
        self.hits.clear();
        self.scan_complete = false;
    }

    pub(crate) fn hits(&self) -> &[(usize, usize)] {
        &self.hits
    }

    pub(crate) fn scan_complete(&self) -> bool {
        self.scan_complete
    }
}

impl SeedIndex {
    pub fn posting_count(&self) -> usize {
        self.keys.len()
    }

    pub fn key_count(&self) -> usize {
        self.heads.len()
    }

    pub fn document_frequency(&self, key: u64) -> usize {
        self.heads
            .get(&key)
            .map(|head| head.document_count as usize)
            .unwrap_or(0)
    }

    pub fn doc_freq(&self, key: u64) -> usize {
        self.document_frequency(key)
    }

    pub fn estimated_bytes(&self) -> usize {
        self.keys.len() * (8 + 4 + 4 + 4) + self.heads.len() * 32
    }

    fn insert(&mut self, key: u64, record: u32, position: u32) {
        self.record_count = self.record_count.max(record as usize + 1);
        let old = self.heads.get(&key).copied().unwrap_or_default();
        let index = self.keys.len() as u32;
        self.keys.push(key);
        self.records.push(record);
        self.positions.push(position);
        let first_insert = old.document_count == 0;
        self.next
            .push(if first_insert { u32::MAX } else { old.head });
        let new_document = first_insert || old.last_record != record;
        self.heads.insert(
            key,
            SeedHead {
                head: index,
                document_count: old.document_count.saturating_add(u32::from(new_document)),
                last_record: record,
            },
        );
    }

    pub(crate) fn lookup_into(
        &self,
        key: u64,
        limit: usize,
        scratch: &mut SeedLookupScratch,
    ) -> usize {
        scratch.begin(self.record_count);
        let Some(head) = self.heads.get(&key).copied() else {
            return 0;
        };
        let per_record_limit = (limit / 32).clamp(4, 16);
        let scan_limit = limit.saturating_mul(2).min(2048);
        let mut scanned = 0usize;
        let mut cursor = head.head;
        while cursor != u32::MAX && scanned < scan_limit {
            let index = cursor as usize;
            scanned += 1;
            let record = self.records[index];
            let record_index = record as usize;
            if scratch.generations[record_index] != scratch.generation {
                scratch.generations[record_index] = scratch.generation;
                scratch.positions[record_index].clear();
                scratch.record_order.push(record);
            }
            scratch.positions[record_index].push(self.positions[index]);
            cursor = self.next[index];
        }
        scratch.scan_complete = cursor == u32::MAX;
        for &record in &scratch.record_order {
            let positions = &mut scratch.positions[record as usize];
            positions.sort_unstable();
            positions.dedup();
            if positions.len() > per_record_limit {
                let last = positions.len() - 1;
                let stride_last = per_record_limit - 1;
                for slot in 0..per_record_limit {
                    positions[slot] = positions[slot * last / stride_last];
                }
                positions.truncate(per_record_limit);
            }
        }
        if scratch.record_order.len() > limit && limit > 1 {
            let last = scratch.record_order.len() - 1;
            let stride_last = limit - 1;
            for slot in 0..limit {
                scratch.record_order[slot] = scratch.record_order[slot * last / stride_last];
            }
            scratch.record_order.truncate(limit);
        }
        'slots: for slot in 0..per_record_limit {
            for record in &scratch.record_order {
                if let Some(&position) = scratch.positions[*record as usize].get(slot) {
                    scratch.hits.push((*record as usize, position as usize));
                    if scratch.hits.len() >= limit {
                        break 'slots;
                    }
                }
            }
        }
        scratch.hits.sort_unstable();
        head.document_count as usize
    }

    pub fn lookup(&self, key: u64, limit: usize) -> (Vec<(usize, usize)>, usize) {
        let mut scratch = SeedLookupScratch::default();
        let df = self.lookup_into(key, limit, &mut scratch);
        (scratch.hits.clone(), df)
    }
}
pub(crate) fn seed_key(scale: u8, chars: &[char]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ u64::from(scale);
    for &c in chars {
        hash ^= u64::from(c as u32);
        hash = hash.wrapping_mul(0x1000_0000_01b3);
        hash ^= hash >> 29;
    }
    mix64(hash)
}

pub(crate) const TIMESTAMP_POSITION_FLAG: u32 = 1 << 31;

#[derive(Clone, Debug)]
pub(crate) struct SurprisalMotif {
    pub text: String,
    pub start: usize,
    pub end: usize,
    pub total_bits: f64,
}

fn motif_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '-' | '\'')
}

#[derive(Clone, Debug)]
struct MotifCandidate {
    start: usize,
    end: usize,
    bits_per_byte: f64,
    total_bits: f64,
}

fn motif_quality_cmp(a: &MotifCandidate, b: &MotifCandidate) -> std::cmp::Ordering {
    b.bits_per_byte
        .total_cmp(&a.bits_per_byte)
        .then(b.total_bits.total_cmp(&a.total_bits))
        .then(a.start.cmp(&b.start))
        .then(a.end.cmp(&b.end))
}

struct RankedMotif(MotifCandidate);

impl PartialEq for RankedMotif {
    fn eq(&self, other: &Self) -> bool {
        motif_quality_cmp(&self.0, &other.0) == std::cmp::Ordering::Equal
    }
}

impl Eq for RankedMotif {}

impl PartialOrd for RankedMotif {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RankedMotif {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        motif_quality_cmp(&self.0, &other.0)
    }
}

const MOTIF_CANDIDATE_CAP: usize = 1024;

/// Extract the highest-surprisal contiguous character motifs in a normalized
/// string. The segmentation uses only Unicode character classes and the
/// corpus's own conditional character model; there are no stopword lists,
/// stemmers, dictionaries, or language-specific date tables.
pub(crate) fn high_surprisal_motifs(
    model: &ContextModel,
    normalized: &str,
    limit: usize,
) -> Vec<SurprisalMotif> {
    if normalized.is_empty() || limit == 0 {
        return Vec::new();
    }
    let bits = model.bits_for_normalized(normalized);
    let chars: Vec<(usize, char)> = normalized.char_indices().collect();
    if chars.is_empty() {
        return Vec::new();
    }
    let mut positions: Vec<usize> = chars.iter().map(|(index, _)| *index).collect();
    positions.push(normalized.len());

    let mut candidates = BinaryHeap::new();
    let mut push_range = |first: usize, last: usize| {
        if first >= last || last > chars.len() {
            return;
        }
        let start = positions[first];
        let end = positions[last];
        if end <= start {
            return;
        }
        let total_bits: f64 = bits[first..last].iter().map(|bit| f64::from(*bit)).sum();
        let byte_len = (end - start) as f64;
        let candidate = MotifCandidate {
            start,
            end,
            bits_per_byte: total_bits / byte_len,
            total_bits,
        };
        if candidates.len() < MOTIF_CANDIDATE_CAP {
            candidates.push(RankedMotif(candidate));
        } else if candidates.peek().is_some_and(|worst| {
            motif_quality_cmp(&candidate, &worst.0) == std::cmp::Ordering::Less
        }) {
            candidates.pop();
            candidates.push(RankedMotif(candidate));
        }
    };

    let mut runs: Vec<(usize, usize, bool)> = Vec::new();
    let mut run_start: Option<usize> = None;
    for index in 0..=chars.len() {
        let token_char = index < chars.len() && motif_char(chars[index].1);
        if token_char && run_start.is_none() {
            run_start = Some(index);
        }
        if run_start.is_some() && (!token_char || index == chars.len()) {
            let first = run_start.take().unwrap();
            let nonascii = chars[first..index].iter().any(|(_, c)| !c.is_ascii());
            runs.push((first, index, nonascii));
        }
    }

    for (first, last, nonascii) in runs {
        let length = last - first;
        if nonascii {
            if (2..=12).contains(&length) {
                push_range(first, last);
            } else if length > 12 {
                for width in [4usize, 6, 8, 12] {
                    if length < width {
                        continue;
                    }
                    for part in 0..=length - width {
                        push_range(first + part, first + part + width);
                    }
                }
            }
        } else if length >= 4 {
            if length <= 24 {
                push_range(first, last);
            } else {
                for width in [8usize, 12, 16, 24] {
                    if length < width {
                        continue;
                    }
                    for part in 0..=length - width {
                        push_range(first + part, first + part + width);
                    }
                }
            }
        }
    }

    let mut candidates: Vec<MotifCandidate> =
        candidates.into_iter().map(|ranked| ranked.0).collect();
    candidates.sort_by(motif_quality_cmp);
    let mut selected: Vec<SurprisalMotif> = Vec::new();
    for candidate in candidates {
        let text = normalized[candidate.start..candidate.end].to_owned();
        if selected.iter().any(|old| old.text == text) {
            continue;
        }
        if selected
            .iter()
            .any(|old| old.start < candidate.end && candidate.start < old.end)
        {
            continue;
        }
        selected.push(SurprisalMotif {
            text,
            start: candidate.start,
            end: candidate.end,
            total_bits: candidate.total_bits,
        });
        if selected.len() == limit {
            break;
        }
    }
    selected
}

#[derive(Clone, Copy, Debug)]
struct PmiMotifCandidate {
    start: usize,
    end: usize,
    bits_per_byte: f64,
    total_bits: f64,
}

fn push_pmi_window(
    candidates: &mut Vec<PmiMotifCandidate>,
    positions: &[usize],
    prefix_bits: &[f32],
    first: usize,
    last: usize,
) {
    if first >= last || last >= positions.len() {
        return;
    }
    let start = positions[first];
    let end = positions[last];
    if end <= start {
        return;
    }
    let total_bits = f64::from(prefix_bits[last] - prefix_bits[first]);
    candidates.push(PmiMotifCandidate {
        start,
        end,
        bits_per_byte: total_bits / (end - start) as f64,
        total_bits,
    });
}

/// Extract a bounded set of high-surprisal motif byte ranges in one scan of
/// the record. Long runs are represented by a constant number of edge/middle
/// windows rather than every overlapping substring, keeping indexing linear
/// and avoiding duplicate string materialization in the PMI builder.
fn pmi_motif_ranges(normalized: &str, bits: &[f32], limit: usize) -> Vec<(u32, u32)> {
    if normalized.is_empty() || limit == 0 || bits.is_empty() {
        return Vec::new();
    }
    let chars: Vec<(usize, char)> = normalized.char_indices().collect();
    if chars.is_empty() {
        return Vec::new();
    }
    let mut positions: Vec<usize> = chars.iter().map(|(index, _)| *index).collect();
    positions.push(normalized.len());
    let mut prefix_bits = vec![0.0f32; chars.len() + 1];
    for (index, bit) in bits.iter().copied().take(chars.len()).enumerate() {
        prefix_bits[index + 1] = prefix_bits[index] + bit;
    }

    let mut candidates = Vec::new();
    let mut run_start: Option<usize> = None;
    for index in 0..=chars.len() {
        let token_char = index < chars.len() && motif_char(chars[index].1);
        if token_char && run_start.is_none() {
            run_start = Some(index);
        }
        if run_start.is_none() || (token_char && index != chars.len()) {
            continue;
        }
        let first = run_start.take().unwrap();
        let length = index - first;
        let nonascii = chars[first..index].iter().any(|(_, c)| !c.is_ascii());
        if nonascii {
            if (2..=12).contains(&length) {
                push_pmi_window(&mut candidates, &positions, &prefix_bits, first, index);
            } else if length > 12 {
                for width in [4usize, 6, 8, 12] {
                    if length < width {
                        continue;
                    }
                    let max_offset = length - width;
                    for offset in [0usize, max_offset / 2, max_offset] {
                        push_pmi_window(
                            &mut candidates,
                            &positions,
                            &prefix_bits,
                            first + offset,
                            first + offset + width,
                        );
                    }
                }
            }
        } else if length >= 4 {
            if length <= 24 {
                push_pmi_window(&mut candidates, &positions, &prefix_bits, first, index);
            } else {
                push_pmi_window(&mut candidates, &positions, &prefix_bits, first, index);
                for width in [8usize, 12, 16, 24] {
                    if length < width {
                        continue;
                    }
                    let max_offset = length - width;
                    for offset in [0usize, max_offset / 2, max_offset] {
                        push_pmi_window(
                            &mut candidates,
                            &positions,
                            &prefix_bits,
                            first + offset,
                            first + offset + width,
                        );
                    }
                }
            }
        }
    }

    candidates.sort_by(|a, b| {
        b.bits_per_byte
            .total_cmp(&a.bits_per_byte)
            .then(b.total_bits.total_cmp(&a.total_bits))
            .then(a.start.cmp(&b.start))
            .then(a.end.cmp(&b.end))
    });
    let mut selected: Vec<(u32, u32)> = Vec::new();
    for candidate in candidates {
        if selected.iter().any(|&(start, end)| {
            let start = start as usize;
            let end = end as usize;
            start == candidate.start && end == candidate.end
        }) {
            continue;
        }
        if selected.iter().any(|&(start, end)| {
            let start = start as usize;
            let end = end as usize;
            start < candidate.end && candidate.start < end
        }) {
            continue;
        }
        selected.push((candidate.start as u32, candidate.end as u32));
        if selected.len() == limit {
            break;
        }
    }
    selected
}

const PMI_VOCAB_CAP: usize = 16384;
const PMI_PAIR_CAP: usize = 32768;
const PMI_POSTING_CAP: usize = 131_072;

#[derive(Debug, Default)]
pub(crate) struct PmiCodebook {
    ids: FastMap<u64, u32>,
    motifs: Vec<String>,
    neighbors: Vec<Vec<(u32, f64)>>,
    postings: Vec<Vec<u32>>,
}

fn motif_hash(text: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ text.len() as u64;
    for &byte in text.as_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x1000_0000_01b3);
    }
    mix64(hash)
}

impl PmiCodebook {
    fn lookup_id(&self, motif: &str) -> Option<u32> {
        let id = self.ids.get(&motif_hash(motif)).copied()?;
        (self.motif_text(id) == motif).then_some(id)
    }

    pub(crate) fn motif_text(&self, id: u32) -> &str {
        self.motifs
            .get(id as usize)
            .map(String::as_str)
            .unwrap_or("")
    }

    pub(crate) fn neighbors_for(&self, motif: &str) -> &[(u32, f64)] {
        self.lookup_id(motif)
            .and_then(|id| self.neighbors.get(id as usize))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub(crate) fn postings_for(&self, motif: &str) -> &[u32] {
        self.lookup_id(motif)
            .and_then(|id| self.postings.get(id as usize))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub(crate) fn estimated_bytes(&self) -> usize {
        let strings: usize = self.motifs.iter().map(String::len).sum();
        strings
            + self.neighbors.len() * 32
            + self
                .neighbors
                .iter()
                .map(|row| row.len() * 12)
                .sum::<usize>()
            + self.postings.len() * 24
            + self.postings.iter().map(|row| row.len() * 4).sum::<usize>()
            + self.ids.len() * 48
    }
}

pub(crate) fn same_local_line(a: &Record, b: &Record) -> bool {
    match (&a.session_id, &b.session_id) {
        (Some(left), Some(right)) => left == right,
        _ => a.source == b.source,
    }
}

pub(crate) fn same_record_context(a: &Record, b: &Record) -> bool {
    a.source == b.source
        || matches!(
            (&a.session_id, &b.session_id),
            (Some(left), Some(right)) if left == right
        )
}

#[derive(Debug, Default)]
pub struct SpanEngine {
    pub records: Vec<Record>,
    pub model: ContextModel,
    pub seeds: SeedIndex,
    pub(crate) model_version: u64,
    pub(crate) pmi_cache: Mutex<Option<(u64, Arc<PmiCodebook>)>>,
}

impl SpanEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn append_record(&mut self, input: RecordInput) -> usize {
        self.model_version = self.model_version.wrapping_add(1);
        let normalized = normalize_text(&input.text);
        let normalized_timestamp = input
            .timestamp_label
            .as_deref()
            .map(normalize_text)
            .map(|normalized| normalized.text)
            .filter(|text| !text.is_empty());
        self.model.append_normalized(&normalized.text);
        self.model.push_record_boundary();
        if let Some(timestamp) = &normalized_timestamp {
            self.model.append_normalized(timestamp);
            self.model.push_record_boundary();
        }
        let record_id = self.records.len();
        let text_bits = self.model.bits_for_normalized(&normalized.text);
        let pmi_motifs = pmi_motif_ranges(&normalized.text, &text_bits, 8);
        self.index_seeds(record_id, &normalized.text, 0, &text_bits);
        if let Some(timestamp) = &normalized_timestamp {
            let timestamp_bits = self.model.bits_for_normalized(timestamp);
            self.index_seeds(
                record_id,
                timestamp,
                TIMESTAMP_POSITION_FLAG,
                &timestamp_bits,
            );
        }

        let mut line_starts = vec![0];
        for (index, byte) in input.text.bytes().enumerate() {
            if byte == b'\n' {
                line_starts.push(index + 1);
            }
        }
        let token_index = TokenIndex::new(&input.text);
        self.records.push(Record {
            id: input.id,
            source: input.source,
            timestamp_epoch: input.timestamp_epoch,
            timestamp_label: input.timestamp_label,
            normalized_timestamp,
            session_id: input.session_id,
            text: input.text,
            normalized: normalized.text,
            offset_map: normalized.offset_map,
            line_starts,
            line_density_cache: Mutex::new(None),
            token_index,
            pmi_motifs,
        });
        record_id
    }

    pub fn append_batch<I>(&mut self, inputs: I) -> Vec<usize>
    where
        I: IntoIterator<Item = RecordInput>,
    {
        inputs
            .into_iter()
            .map(|input| self.append_record(input))
            .collect()
    }

    fn index_seeds(
        &mut self,
        record_id: usize,
        normalized: &str,
        position_flag: u32,
        bits: &[f32],
    ) {
        let metadata = position_flag != 0;
        let mut window: VecDeque<(usize, char, f32)> = VecDeque::with_capacity(4);
        for (char_index, (position, c)) in normalized.char_indices().enumerate() {
            let bit = bits.get(char_index).copied().unwrap_or(8.0);
            window.push_back((position, c, bit));
            if window.len() > 3 {
                window.pop_front();
            }
            if window.len() >= 2 {
                let pair: Vec<(usize, char, f32)> =
                    window.iter().rev().take(2).rev().copied().collect();
                if pair.len() == 2 && (pair[0].1 as u32 > 0x7f || pair[1].1 as u32 > 0x7f) {
                    let mean_bits = (pair[0].2 + pair[1].2) * 0.5;
                    if metadata
                        || mean_bits >= 3.15
                        || (mean_bits >= 2.30 && pair[0].0.is_multiple_of(2))
                    {
                        let key = seed_key(2, &[pair[0].1, pair[1].1]);
                        self.seeds.insert(
                            key,
                            record_id as u32,
                            (pair[0].0 as u32) | position_flag,
                        );
                    }
                }
            }
            if window.len() == 3 {
                let triple: Vec<(usize, char, f32)> = window.iter().copied().collect();
                if triple
                    .iter()
                    .all(|&(_, c, _)| c.is_ascii() && !c.is_ascii_whitespace() && c != char::MAX)
                {
                    let mean_bits = (triple[0].2 + triple[1].2 + triple[2].2) / 3.0;
                    if metadata
                        || mean_bits >= 3.35
                        || (mean_bits >= 2.45 && triple[0].0.is_multiple_of(4))
                    {
                        let key = seed_key(3, &[triple[0].1, triple[1].1, triple[2].1]);
                        self.seeds.insert(
                            key,
                            record_id as u32,
                            (triple[0].0 as u32) | position_flag,
                        );
                    }
                }
            }
        }

        let chars: Vec<(usize, char)> = normalized.char_indices().collect();
        for token in chars.split(|(_, c)| {
            !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-')) && *c != char::MAX
        }) {
            if token.len() >= if metadata { 3 } else { 5 }
                && token
                    .iter()
                    .all(|(_, c)| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
            {
                for triple in [&token[..3], &token[token.len() - 3..]] {
                    let key = seed_key(3, &[triple[0].1, triple[1].1, triple[2].1]);
                    self.seeds
                        .insert(key, record_id as u32, (triple[0].0 as u32) | position_flag);
                }
            }
        }
    }

    fn build_pmi_codebook(&self) -> PmiCodebook {
        let mut codebook = PmiCodebook::default();
        let mut df: Vec<u32> = Vec::new();
        let mut by_record: Vec<Vec<u32>> = Vec::new();
        let mut posting_total = 0usize;
        for (record_index, record) in self.records.iter().enumerate() {
            let mut ids_in_record: Vec<u32> = Vec::with_capacity(record.pmi_motifs.len());
            for &(start, end) in &record.pmi_motifs {
                let Some(motif) = record
                    .normalized
                    .get(start as usize..end as usize)
                    .filter(|motif| !motif.is_empty())
                else {
                    continue;
                };
                let hash = motif_hash(motif);
                let id = match codebook.ids.get(&hash) {
                    Some(&id) if codebook.motif_text(id) == motif => id,
                    Some(_) => continue,
                    None => {
                        if codebook.ids.len() >= PMI_VOCAB_CAP {
                            continue;
                        }
                        let id = codebook.motifs.len() as u32;
                        codebook.ids.insert(hash, id);
                        codebook.motifs.push(motif.to_owned());
                        codebook.postings.push(Vec::new());
                        df.push(0);
                        id
                    }
                };
                if ids_in_record.contains(&id) {
                    continue;
                }
                ids_in_record.push(id);
                df[id as usize] = df[id as usize].saturating_add(1);
                if posting_total < PMI_POSTING_CAP {
                    codebook.postings[id as usize].push(record_index as u32);
                    posting_total += 1;
                }
            }
            by_record.push(ids_in_record);
        }

        let mut cooc: FastMap<u64, u32> = FastMap::default();
        let mut episode_pairs = 0u64;
        for left in 0..self.records.len() {
            for distance in 1usize..=2 {
                let right = left + distance;
                if right >= self.records.len() {
                    break;
                }
                if !same_local_line(&self.records[left], &self.records[right]) {
                    continue;
                }
                episode_pairs += 1;
                for &u in &by_record[left] {
                    for &v in &by_record[right] {
                        if u == v {
                            continue;
                        }
                        let (low, high) = if u < v { (u, v) } else { (v, u) };
                        let key = (u64::from(low) << 32) | u64::from(high);
                        if cooc.len() >= PMI_PAIR_CAP && !cooc.contains_key(&key) {
                            continue;
                        }
                        *cooc.entry(key).or_insert(0) += 1;
                    }
                }
            }
        }

        let mut neighbor_lists: Vec<Vec<(u32, f64)>> = vec![Vec::new(); codebook.motifs.len()];
        if episode_pairs > 0 {
            for (key, count) in cooc {
                let u = (key >> 32) as u32;
                let v = key as u32;
                let numerator = count as f64 * episode_pairs as f64;
                let denominator = df[u as usize] as f64 * df[v as usize] as f64 + 1.0;
                let pmi = (numerator / denominator).log2().max(0.0);
                if pmi >= 1.5 {
                    neighbor_lists[u as usize].push((v, pmi));
                    neighbor_lists[v as usize].push((u, pmi));
                }
            }
        }
        for list in &mut neighbor_lists {
            list.sort_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| codebook.motifs[a.0 as usize].cmp(&codebook.motifs[b.0 as usize]))
                    .then(a.0.cmp(&b.0))
            });
            list.truncate(8);
        }
        codebook.neighbors = neighbor_lists;
        codebook
    }

    /// Eagerly finish all lazy corpus-level preparation. Benchmarks call this
    /// at the indexing/query boundary; interactive callers may still rely on
    /// the lazy path inside search.
    pub fn prepare(&self) {
        let _ = self.ensure_pmi_codebook();
    }

    pub(crate) fn ensure_pmi_codebook(&self) -> Arc<PmiCodebook> {
        let version = self.model_version();
        let mut cache = self
            .pmi_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let stale = cache
            .as_ref()
            .is_none_or(|(cached_version, _)| *cached_version != version);
        if stale {
            *cache = Some((version, Arc::new(self.build_pmi_codebook())));
        }
        Arc::clone(&cache.as_ref().expect("PMI cache initialized").1)
    }

    pub fn model_version(&self) -> u64 {
        self.model_version
    }

    pub fn query_surprisal_bits(&self, query: &str) -> Vec<f64> {
        let normalized = normalize_text(query);
        self.model
            .bits_for_normalized(&normalized.text)
            .into_iter()
            .map(f64::from)
            .collect()
    }

    pub fn normalized_query(query: &str) -> NormalizedText {
        normalize_text(query)
    }

    pub fn record(&self, index: usize) -> Option<&Record> {
        self.records.get(index)
    }

    pub fn record_count(&self) -> usize {
        self.records.len()
    }

    pub fn memory_estimate_bytes(&self) -> usize {
        let record_bytes: usize = self
            .records
            .iter()
            .map(|record| {
                record.text.len()
                    + record.normalized.len()
                    + record.offset_map.len() * 16
                    + record.line_starts.len() * 8
                    + record
                        .normalized_timestamp
                        .as_deref()
                        .map(str::len)
                        .unwrap_or(0)
                    + record.id.len()
                    + record.source.len()
                    + record.pmi_motifs.len() * 8
                    + record.token_index.estimated_bytes()
            })
            .sum();
        let pmi_bytes = self
            .pmi_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .map(|(_, codebook)| codebook.estimated_bytes())
            .unwrap_or(0);
        record_bytes
            + self.seeds.estimated_bytes()
            + self.model.entry_count() * 24
            + self.records.len() * 192
            + pmi_bytes
    }
}

/// Conservative token estimator calibrated upward for English, Japanese,
/// digits, identifiers, punctuation, and source code.
pub fn estimate_tokens(text: &str) -> usize {
    let mut count = 0;
    let mut offset = 0;
    let bytes = text.as_bytes();
    while offset < bytes.len() {
        let byte = bytes[offset];
        if byte.is_ascii_alphabetic() || byte.is_ascii_digit() {
            let start = offset;
            let digit = byte.is_ascii_digit();
            let uppercase = byte.is_ascii_uppercase();
            offset += 1;
            while offset < bytes.len()
                && if digit {
                    bytes[offset].is_ascii_digit()
                } else if uppercase {
                    bytes[offset].is_ascii_uppercase()
                } else {
                    bytes[offset].is_ascii_lowercase()
                }
            {
                offset += 1;
            }
            let length = offset - start;
            count += if digit {
                length
            } else if uppercase {
                (2 * length).div_ceil(3)
            } else {
                length.div_ceil(4)
            };
            continue;
        }
        if byte >= 0xe0 {
            count += 2;
        } else if byte == b'\n' || (!byte.is_ascii_whitespace() && byte & 0xc0 != 0x80) {
            count += 1;
        }
        offset += 1;
    }
    count
}

pub(crate) fn estimated_token_prefix_end(text: &str, budget: usize) -> usize {
    if text.is_empty() {
        return 0;
    }
    let bytes = text.as_bytes();
    let mut count = 0usize;
    let mut end = 0usize;
    let mut offset = 0usize;
    while offset < bytes.len() {
        let byte = bytes[offset];
        if byte.is_ascii_alphabetic() || byte.is_ascii_digit() {
            let start = offset;
            let digit = byte.is_ascii_digit();
            let uppercase = byte.is_ascii_uppercase();
            offset += 1;
            while offset < bytes.len()
                && if digit {
                    bytes[offset].is_ascii_digit()
                } else if uppercase {
                    bytes[offset].is_ascii_uppercase()
                } else {
                    bytes[offset].is_ascii_lowercase()
                }
            {
                offset += 1;
            }
            let length = offset - start;
            let cost = |length: usize| {
                if digit {
                    length
                } else if uppercase {
                    (2 * length).div_ceil(3)
                } else {
                    length.div_ceil(4)
                }
            };
            let available = budget - count;
            let full_cost = cost(length);
            if full_cost <= available {
                count += full_cost;
                end = offset;
                continue;
            }
            let mut low = 0usize;
            let mut high = length;
            while low < high {
                let middle = (low + high).div_ceil(2);
                if cost(middle) <= available {
                    low = middle;
                } else {
                    high = middle - 1;
                }
            }
            return start + low;
        }
        let cost = if byte >= 0xe0 {
            2
        } else if byte == b'\n' || (!byte.is_ascii_whitespace() && byte & 0xc0 != 0x80) {
            1
        } else {
            0
        };
        if cost > budget - count {
            break;
        }
        count += cost;
        offset += 1;
        if text.is_char_boundary(offset) {
            end = offset;
        }
    }
    end
}

pub fn is_probably_binary(bytes: &[u8]) -> bool {
    let probe = &bytes[..bytes.len().min(8192)];
    if probe.contains(&0) {
        return true;
    }
    let control = probe
        .iter()
        .filter(|&&b| b < 0x20 && !matches!(b, b'\n' | b'\r' | b'\t' | 0x0c))
        .count();
    control * 20 > probe.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_preserves_verbatim_offsets_for_ascii() {
        let n = normalize_text("Hello WORLD");
        assert_eq!(n.text, "hello world");
        assert!(n.offset_map.is_empty());
    }

    #[test]
    fn model_is_deterministic() {
        let mut a = ContextModel::new();
        let mut b = ContextModel::new();
        for text in ["the quick brown fox", "the quick blue fox"] {
            a.append_normalized(text);
            a.push_record_boundary();
            b.append_normalized(text);
            b.push_record_boundary();
        }
        assert_eq!(
            a.bits_for_normalized("quick"),
            b.bits_for_normalized("quick")
        );
    }

    #[test]
    fn token_estimator_is_conservative_on_cjk() {
        assert!(estimate_tokens("東京") >= 4);
        assert!(estimate_tokens("1234567890") >= 10);
    }

    #[test]
    fn token_index_matches_scanner_on_every_char_boundary_range() {
        let text = "packer alphaBeta GAMMA 12345 ._- 東京 éclair\nnext line";
        let index = TokenIndex::new(text);
        let mut boundaries: Vec<usize> = text.char_indices().map(|(byte, _)| byte).collect();
        boundaries.push(text.len());
        for &start in &boundaries {
            for &end in boundaries.iter().filter(|&&end| end >= start) {
                assert_eq!(
                    index.estimate(start, end),
                    estimate_tokens(&text[start..end]),
                    "token mismatch for {start}..{end} in {text:?}"
                );
            }
        }
    }

    #[test]
    fn motif_cap_retains_highest_surprisal_candidates() {
        let text = format!("{}{}", "aaaa ".repeat(1100), "zzzzqqqq");
        let mut model = ContextModel::default();
        model.append_normalized(&text);
        let motifs = high_surprisal_motifs(&model, &text, 8);
        assert!(
            motifs.iter().any(|motif| motif.text == "zzzzqqqq"),
            "highest-surprisal motif lost under cap: {motifs:?}"
        );
    }

    #[test]
    fn seed_lookup_spreads_crowded_postings_across_positions_and_records() {
        let mut engine = SpanEngine::new();
        engine.append_record(RecordInput {
            id: "early".into(),
            source: "s".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: "zxspread early needle".into(),
        });
        engine.append_record(RecordInput {
            id: "crowded".into(),
            source: "s".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: "zxspread ".repeat(220),
        });
        let key = seed_key(3, &['z', 'x', 's']);
        let (hits, df) = engine.seeds.lookup(key, 256);
        assert_eq!(df, 2, "repeated postings in one record inflated df");
        assert!(
            hits.iter().any(|(record, _)| *record == 0),
            "crowded newest record displaced the older record: {hits:?}"
        );
        let crowded_positions: Vec<_> = hits
            .iter()
            .filter(|(record, _)| *record == 1)
            .map(|(_, position)| *position)
            .collect();
        assert!(
            crowded_positions.iter().any(|position| *position < 100),
            "positions were not spread across the crowded record: {crowded_positions:?}"
        );
    }

    #[test]
    fn seed_lookup_spreads_records_across_a_wide_corpus() {
        let mut engine = SpanEngine::new();
        for index in 0..300usize {
            engine.append_record(RecordInput {
                id: format!("sparse{index}"),
                source: "s".into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: None,
                text: format!("zxspread sparse {index}"),
            });
        }
        let key = seed_key(3, &['z', 'x', 's']);
        let (hits, df) = engine.seeds.lookup(key, 256);
        assert_eq!(df, 300);
        assert_eq!(hits.len(), 256);
        assert!(
            hits.iter().any(|(record, _)| *record == 0),
            "record sampling lost the oldest sparse record: {hits:?}"
        );
        assert!(
            hits.iter().any(|(record, _)| *record == 299),
            "record sampling lost the newest sparse record: {hits:?}"
        );
    }

    #[test]
    fn pmi_codebook_memory_remains_bounded_on_wide_streams() {
        let mut engine = SpanEngine::new();
        for index in 0..6000 {
            engine.append_record(RecordInput {
                id: format!("r{index}"),
                source: "memory/s".into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some("s".into()),
                text: format!(
                    "zxq{index:05}alpha vrt{index:05}beta nbl{index:05}gamma ordinary filler"
                ),
            });
        }
        let codebook = engine.ensure_pmi_codebook();
        assert!(
            codebook.estimated_bytes() < 5 * 1024 * 1024,
            "PMI codebook estimate {} bytes",
            codebook.estimated_bytes()
        );
    }
}
