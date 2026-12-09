use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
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

#[derive(Debug)]
pub struct Record {
    pub id: String,
    pub source: String,
    pub timestamp_epoch: Option<i64>,
    pub timestamp_label: Option<String>,
    pub session_id: Option<String>,
    pub text: String,
    pub normalized: String,
    /// (normalized byte offset, original byte offset), at character boundaries.
    /// Empty when normalization preserved every byte offset.
    pub offset_map: Vec<(usize, usize)>,
    /// Original-byte offsets of line starts.
    pub line_starts: Vec<usize>,
    pub(crate) line_density_cache: Mutex<Option<(u64, Arc<Vec<f64>>)>>,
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
    count: u32,
}

#[derive(Debug, Default)]
pub struct SeedIndex {
    heads: FastMap<u64, SeedHead>,
    keys: Vec<u64>,
    records: Vec<u32>,
    positions: Vec<u32>,
    next: Vec<u32>,
}

impl SeedIndex {
    pub fn posting_count(&self) -> usize {
        self.keys.len()
    }

    pub fn key_count(&self) -> usize {
        self.heads.len()
    }

    pub fn estimated_bytes(&self) -> usize {
        self.keys.len() * (8 + 4 + 4 + 4) + self.heads.len() * 24
    }

    fn insert(&mut self, key: u64, record: u32, position: u32) {
        let old = self.heads.get(&key).copied().unwrap_or_default();
        let index = self.keys.len() as u32;
        self.keys.push(key);
        self.records.push(record);
        self.positions.push(position);
        self.next
            .push(if old.count == 0 { u32::MAX } else { old.head });
        self.heads.insert(
            key,
            SeedHead {
                head: index,
                count: old.count.saturating_add(1),
            },
        );
    }

    pub fn lookup(&self, key: u64, limit: usize) -> (Vec<(usize, usize)>, usize) {
        let Some(head) = self.heads.get(&key).copied() else {
            return (Vec::new(), 0);
        };
        let mut hits = Vec::new();
        let mut cursor = head.head;
        while cursor != u32::MAX && hits.len() < limit {
            let index = cursor as usize;
            hits.push((self.records[index] as usize, self.positions[index] as usize));
            cursor = self.next[index];
        }
        hits.sort_unstable();
        (hits, head.count as usize)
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

#[derive(Debug, Default)]
pub struct SpanEngine {
    pub records: Vec<Record>,
    pub model: ContextModel,
    pub seeds: SeedIndex,
    pub(crate) model_version: u64,
}

impl SpanEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn append_record(&mut self, input: RecordInput) -> usize {
        self.model_version = self.model_version.wrapping_add(1);
        let normalized = normalize_text(&input.text);
        self.model.append_normalized(&normalized.text);
        self.model.push_record_boundary();
        let record_id = self.records.len();
        self.index_seeds(record_id, &normalized.text);

        let mut line_starts = vec![0];
        for (index, byte) in input.text.bytes().enumerate() {
            if byte == b'\n' {
                line_starts.push(index + 1);
            }
        }
        self.records.push(Record {
            id: input.id,
            source: input.source,
            timestamp_epoch: input.timestamp_epoch,
            timestamp_label: input.timestamp_label,
            session_id: input.session_id,
            text: input.text,
            normalized: normalized.text,
            offset_map: normalized.offset_map,
            line_starts,
            line_density_cache: Mutex::new(None),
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

    fn index_seeds(&mut self, record_id: usize, normalized: &str) {
        let bits = self.model.bits_for_normalized(normalized);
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
                    if mean_bits >= 3.15 || (mean_bits >= 2.30 && pair[0].0.is_multiple_of(2)) {
                        let key = seed_key(2, &[pair[0].1, pair[1].1]);
                        self.seeds.insert(key, record_id as u32, pair[0].0 as u32);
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
                    if mean_bits >= 3.35 || (mean_bits >= 2.45 && triple[0].0.is_multiple_of(4)) {
                        let key = seed_key(3, &[triple[0].1, triple[1].1, triple[2].1]);
                        self.seeds.insert(key, record_id as u32, triple[0].0 as u32);
                    }
                }
            }
        }

        let chars: Vec<(usize, char)> = normalized.char_indices().collect();
        for token in chars.split(|(_, c)| {
            !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-')) && *c != char::MAX
        }) {
            if token.len() >= 5
                && token
                    .iter()
                    .all(|(_, c)| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
            {
                for triple in [&token[..3], &token[token.len() - 3..]] {
                    let key = seed_key(3, &[triple[0].1, triple[1].1, triple[2].1]);
                    self.seeds.insert(key, record_id as u32, triple[0].0 as u32);
                }
            }
        }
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

    pub fn memory_estimate_bytes(&self) -> usize {
        let record_bytes: usize = self
            .records
            .iter()
            .map(|record| {
                record.text.len()
                    + record.normalized.len()
                    + record.offset_map.len() * 16
                    + record.line_starts.len() * 8
                    + record.id.len()
                    + record.source.len()
            })
            .sum();
        record_bytes
            + self.seeds.estimated_bytes()
            + self.model.entry_count() * 24
            + self.records.len() * 192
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
}
