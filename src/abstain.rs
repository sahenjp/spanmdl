use serde::Serialize;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum Verdict {
    Grounded,
    Partial,
    Abstain,
}

#[derive(Clone, Debug, Serialize)]
pub struct AbstentionReport {
    pub verdict: Verdict,
    pub confidence: f64,
    pub total_bits: f64,
    pub explained_bits: f64,
    pub coverage_ratio: f64,
    pub rare_coverage: f64,
    pub missing_spans: Vec<String>,
}

fn is_boundary(c: char) -> bool {
    c.is_whitespace() || (!c.is_alphanumeric() && (c as u32) <= 0x7f)
}

/// Extract high-surprisal contiguous query spans that received little direct
/// exact explanation. All returned strings are verbatim substrings of the
/// original query whenever normalization is byte-position preserving (the
/// overwhelmingly common case); otherwise they are normalized query spans.
pub fn evaluate_abstention(
    original_query: &str,
    normalized_query: &str,
    byte_bits: &[f32],
    covered: &[bool],
    explained_bits: f64,
) -> AbstentionReport {
    let char_ranges: Vec<(usize, usize, char)> = normalized_query
        .char_indices()
        .map(|(start, c)| (start, start + c.len_utf8(), c))
        .collect();
    let mut char_bits = Vec::with_capacity(char_ranges.len());
    let mut char_covered = Vec::with_capacity(char_ranges.len());
    for &(start, end, _) in &char_ranges {
        let mut bits = 0.0;
        let mut any = false;
        for byte in start..end {
            bits += f64::from(byte_bits.get(byte).copied().unwrap_or(0.0));
            any |= covered.get(byte).copied().unwrap_or(false);
        }
        char_bits.push(bits);
        char_covered.push(any);
    }
    let total_bits: f64 = char_bits.iter().sum();
    let mean = if char_bits.is_empty() {
        0.0
    } else {
        total_bits / char_bits.len() as f64
    };
    let variance = if char_bits.is_empty() {
        0.0
    } else {
        char_bits
            .iter()
            .map(|bit| (bit - mean) * (bit - mean))
            .sum::<f64>()
            / char_bits.len() as f64
    };
    let threshold = (mean + 0.35 * variance.sqrt()).max(2.1);

    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut open: Option<usize> = None;
    let mut gap = 0usize;
    for (index, &(_, _, c)) in char_ranges.iter().enumerate() {
        let high = char_bits[index] >= threshold && !is_boundary(c);
        if high {
            if open.is_none() {
                open = Some(index);
            }
            gap = 0;
        } else if open.is_some() {
            gap += 1;
            if gap > 1 || index + 1 == char_ranges.len() {
                let end = if gap > 1 { index + 1 - gap } else { index + 1 };
                if let Some(start) = open.take() {
                    if end > start {
                        runs.push((start, end));
                    }
                }
                gap = 0;
            }
        }
    }
    if let Some(start) = open.take() {
        runs.push((start, char_ranges.len()));
    }

    let mut rare_total = 0.0;
    let mut rare_explained = 0.0;
    for (index, &bit) in char_bits.iter().enumerate() {
        if bit >= threshold {
            rare_total += bit;
            if char_covered[index] {
                rare_explained += bit;
            }
        }
    }
    let coverage_ratio = if total_bits > 0.0 {
        (explained_bits / total_bits).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let rare_coverage = if rare_total > 0.0 {
        (rare_explained / rare_total).clamp(0.0, 1.0)
    } else {
        coverage_ratio
    };

    let mut missing = Vec::new();
    let mut missing_rare_bits = 0.0;
    let mut central_missing_span = false;
    for (start_char, end_char) in runs {
        if start_char >= end_char || end_char > char_ranges.len() {
            continue;
        }
        let covered_count = char_covered[start_char..end_char]
            .iter()
            .filter(|covered| **covered)
            .count();
        let fraction = covered_count as f64 / (end_char - start_char) as f64;
        if fraction >= 0.35 {
            continue;
        }
        let byte_start = char_ranges[start_char].0;
        let byte_end = char_ranges[end_char - 1].1;
        let touches_query_edge = byte_start == 0 || byte_end == normalized_query.len();
        if !touches_query_edge {
            missing_rare_bits += char_bits[start_char..end_char].iter().sum::<f64>();
        }
        let mut pieces = Vec::new();
        let normalized_piece = normalized_query[byte_start..byte_end].trim();
        if normalized_piece.chars().count() <= 72 {
            pieces.push(normalized_piece.to_owned());
        } else {
            let mut piece_start = byte_start;
            for (offset, c) in normalized_query[byte_start..byte_end].char_indices() {
                if is_boundary(c) {
                    let absolute = byte_start + offset;
                    let piece = normalized_query[piece_start..absolute].trim();
                    if piece.chars().count() >= 2 {
                        pieces.push(piece.to_owned());
                    }
                    piece_start = absolute + c.len_utf8();
                }
            }
            let piece = normalized_query[piece_start..byte_end].trim();
            if piece.chars().count() >= 2 {
                pieces.push(piece.to_owned());
            }
        }
        for piece in pieces {
            let significant_chars = piece
                .chars()
                .filter(|c| c.is_alphanumeric() || (*c as u32) > 0x7f)
                .count();
            let has_non_ascii = piece.chars().any(|c| (c as u32) > 0x7f);
            if significant_chars < if has_non_ascii { 2 } else { 3 } {
                continue;
            }
            if !touches_query_edge && significant_chars >= if has_non_ascii { 2 } else { 4 } {
                central_missing_span = true;
            }
            let verbatim = if original_query.len() == normalized_query.len() {
                original_query
                    .get(byte_start..byte_end)
                    .map(|text| text.trim_matches(is_boundary))
                    .filter(|text| !text.is_empty())
                    .unwrap_or(&piece)
                    .to_owned()
            } else {
                piece.trim_matches(is_boundary).to_owned()
            };
            if !missing.contains(&verbatim) {
                missing.push(verbatim);
            }
            if missing.len() == 8 {
                break;
            }
        }
        if missing.len() == 8 {
            break;
        }
    }

    let missing_rare_ratio = if rare_total > 0.0 {
        (missing_rare_bits / rare_total).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let verdict = if central_missing_span || missing_rare_ratio >= 0.25 {
        Verdict::Abstain
    } else if (coverage_ratio >= 0.28 && rare_coverage >= 0.55)
        || (coverage_ratio >= 0.52 && rare_coverage >= 0.42)
        || coverage_ratio >= 0.40
    {
        Verdict::Grounded
    } else if coverage_ratio >= 0.08 || rare_coverage >= 0.12 {
        Verdict::Partial
    } else {
        Verdict::Abstain
    };
    let confidence = ((0.58 * coverage_ratio + 0.42 * rare_coverage) * (1.0 - missing_rare_ratio))
        .clamp(0.0, 1.0);
    AbstentionReport {
        verdict,
        confidence,
        total_bits,
        explained_bits,
        coverage_ratio,
        rare_coverage,
        missing_spans: missing,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unmatched_rare_query_abstains() {
        let bits = vec![4.0f32; 20];
        let covered = vec![false; 20];
        let report = evaluate_abstention(
            "zebraxylophone alpha",
            "zebraxylophone alpha",
            &bits,
            &covered,
            0.0,
        );
        assert_eq!(report.verdict, Verdict::Abstain);
        assert!(!report.missing_spans.is_empty());
    }
}
