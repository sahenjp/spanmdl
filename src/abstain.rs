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
    pub contiguous_coverage: f64,
    pub coverage_islands: usize,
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
    forced_missing: &[String],
    strong_nonascii_copy: bool,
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

    let mut best_run_bits = 0.0f64;
    let mut current_run_bits = 0.0f64;
    let mut best_run_chars = 0usize;
    let mut current_run_chars = 0usize;
    let mut coverage_islands = 0usize;
    let mut was_covered = false;
    for (index, &bit) in char_bits.iter().enumerate() {
        if char_covered[index] {
            if !was_covered {
                coverage_islands += 1;
            }
            current_run_bits += bit;
            current_run_chars += 1;
            best_run_bits = best_run_bits.max(current_run_bits);
            best_run_chars = best_run_chars.max(current_run_chars);
            was_covered = true;
        } else {
            current_run_bits = 0.0;
            current_run_chars = 0;
            was_covered = false;
        }
    }
    let contiguous_coverage = if total_bits > 0.0 {
        (best_run_bits / total_bits).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let _max_contiguous_chars = best_run_chars;

    let missing_rare_ratio = if rare_total > 0.0 {
        (missing_rare_bits / rare_total).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Identifier-like ASCII runs are indivisible evidence atoms. A copy of a
    // short substring inside a long invented identifier is not evidence for
    // the identifier itself; require a contiguous majority of the atom.
    let mut fragmented_rare_token = false;
    let mut run_start: Option<usize> = None;
    for index in 0..=char_ranges.len() {
        let token_char = index < char_ranges.len() && {
            let c = char_ranges[index].2;
            c.is_ascii_alphanumeric() || c == '_' || c == '-'
        };
        if token_char && run_start.is_none() {
            run_start = Some(index);
        }
        let close = run_start.is_some() && (!token_char || index == char_ranges.len());
        if close {
            let start = run_start.take().unwrap();
            let end = index;
            let length = end - start;
            if length >= 6 {
                let bit_sum: f64 = char_bits[start..end].iter().sum();
                let rare_enough = bit_sum / length as f64 >= threshold * 0.72;
                let mut best_contiguous = 0usize;
                let mut current = 0usize;
                let mut covered_total = 0usize;
                for covered in &char_covered[start..end] {
                    if *covered {
                        current += 1;
                        covered_total += 1;
                        best_contiguous = best_contiguous.max(current);
                    } else {
                        current = 0;
                    }
                }
                if rare_enough && best_contiguous * 2 < length && covered_total * 4 < length * 3 {
                    fragmented_rare_token = true;
                    let byte_start = char_ranges[start].0;
                    let byte_end = char_ranges[end - 1].1;
                    let piece = if original_query.len() == normalized_query.len() {
                        original_query
                            .get(byte_start..byte_end)
                            .unwrap_or(&normalized_query[byte_start..byte_end])
                            .to_owned()
                    } else {
                        normalized_query[byte_start..byte_end].to_owned()
                    };
                    if !missing.contains(&piece) {
                        missing.push(piece);
                    }
                }
            }
        }
    }

    for piece in forced_missing {
        if !piece.is_empty() && !missing.contains(piece) {
            missing.push(piece.clone());
        }
    }
    let forced_fragmented = !forced_missing.is_empty();
    let strong_nonascii_explanation = strong_nonascii_copy
        && coverage_ratio >= 0.14
        && explained_bits >= 10.0
        && coverage_islands <= 4;
    let weak_nonascii_explanation = strong_nonascii_copy
        && explained_bits >= 5.0
        && rare_coverage >= 0.08
        && contiguous_coverage >= 0.18
        && coverage_islands <= 3;
    let strong_local_explanation = (coverage_ratio >= 0.32
        && rare_coverage >= 0.38
        && contiguous_coverage >= 0.30
        && coverage_islands <= 4)
        || (explained_bits >= 20.0
            && rare_coverage >= 0.10
            && contiguous_coverage >= 0.24
            && coverage_islands <= 3)
        || strong_nonascii_explanation;
    let verdict = if forced_fragmented
        || ((fragmented_rare_token || central_missing_span || missing_rare_ratio >= 0.25)
            && !strong_local_explanation
            && !weak_nonascii_explanation)
    {
        Verdict::Abstain
    } else if strong_local_explanation
        || (coverage_ratio >= 0.28 && rare_coverage >= 0.55 && coverage_islands <= 4)
        || (coverage_ratio >= 0.52 && rare_coverage >= 0.42)
        || coverage_ratio >= 0.38
    {
        Verdict::Grounded
    } else if strong_nonascii_copy && !strong_nonascii_explanation && !weak_nonascii_explanation {
        Verdict::Abstain
    } else if weak_nonascii_explanation || coverage_ratio >= 0.08 || rare_coverage >= 0.12 {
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
        contiguous_coverage,
        coverage_islands,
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
            &[],
            false,
        );
        assert_eq!(report.verdict, Verdict::Abstain);
        assert!(!report.missing_spans.is_empty());
    }

    #[test]
    fn incidental_nonascii_coverage_below_floor_abstains() {
        let query = "未記録の惑星会議はどこですか";
        let len = query.len();
        let bits = vec![2.0f32; len + 1];
        let mut covered = vec![false; len + 1];
        for (index, byte) in covered.iter_mut().enumerate().take(len) {
            *byte = index % 5 == 0;
        }
        let total_bits: f64 = (0..len).map(|index| f64::from(bits[index])).sum();
        let report =
            evaluate_abstention(query, query, &bits, &covered, total_bits * 0.136, &[], true);
        assert!((report.coverage_ratio - 0.136).abs() < 0.002);
        assert_eq!(report.verdict, Verdict::Abstain);
    }
}
