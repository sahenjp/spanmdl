use crate::model::{normalize_text, SpanEngine};
use serde::Serialize;
use std::collections::HashSet;

#[derive(Clone, Debug, Serialize)]
pub struct StateDiff {
    pub anchor: String,
    pub earlier_record_id: String,
    pub later_record_id: String,
    pub earlier_source: String,
    pub later_source: String,
    pub earlier_text: String,
    pub later_text: String,
    pub score: f64,
}

#[derive(Clone)]
struct LineRow {
    record_index: usize,
    line: String,
    order: i64,
}

fn common_prefix_chars(a: &str, b: &str) -> usize {
    let mut count = 0;
    for (ca, cb) in a.chars().zip(b.chars()) {
        if ca != cb {
            break;
        }
        count += 1;
    }
    count
}

fn byte_len_for_chars(text: &str, chars: usize) -> usize {
    text.char_indices()
        .nth(chars)
        .map(|(index, _)| index)
        .unwrap_or(text.len())
}

fn word_boundary_safe_prefix_chars(a: &str, b: &str, mut prefix_chars: usize) -> usize {
    if prefix_chars == 0 {
        return 0;
    }
    let prefix_bytes_a = byte_len_for_chars(a, prefix_chars);
    let prefix_bytes_b = byte_len_for_chars(b, prefix_chars);
    let prefix_ends_alphanumeric = a[..prefix_bytes_a]
        .chars()
        .last()
        .is_some_and(char::is_alphanumeric);
    let continues_alphanumeric = a[prefix_bytes_a..]
        .chars()
        .next()
        .is_some_and(char::is_alphanumeric)
        || b[prefix_bytes_b..]
            .chars()
            .next()
            .is_some_and(char::is_alphanumeric);
    if !prefix_ends_alphanumeric || !continues_alphanumeric {
        return prefix_chars;
    }
    while prefix_chars > 0 {
        let end = byte_len_for_chars(a, prefix_chars);
        if !a[..end].chars().last().is_some_and(char::is_alphanumeric) {
            break;
        }
        prefix_chars -= 1;
    }
    prefix_chars
}

fn trim_snippet(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_owned();
    }
    let end = byte_len_for_chars(trimmed, max_chars);
    trimmed[..end].trim().to_owned()
}

fn motif_overlap(a: &str, b: &str) -> f64 {
    fn motifs(text: &str) -> HashSet<(char, char)> {
        let chars: Vec<char> = normalize_text(text).text.chars().collect();
        chars.windows(2).map(|w| (w[0], w[1])).collect()
    }
    let ma = motifs(a);
    let mb = motifs(b);
    if ma.is_empty() || mb.is_empty() {
        return 0.0;
    }
    let intersection = ma.intersection(&mb).count() as f64;
    let union = ma.union(&mb).count() as f64;
    intersection / union
}

fn mean_bits(engine: &SpanEngine, text: &str) -> f64 {
    if text.is_empty() {
        return 0.0;
    }
    let normalized = normalize_text(text);
    let bits = engine.model.bits_for_normalized(&normalized.text);
    if bits.is_empty() {
        0.0
    } else {
        bits.iter().map(|bit| f64::from(*bit)).sum::<f64>() / bits.len() as f64
    }
}

fn query_activated(line: &str, normalized_query: &str) -> bool {
    if normalized_query.is_empty() {
        return false;
    }
    let normalized_line = normalize_text(line).text;
    let positions: Vec<usize> = normalized_line
        .char_indices()
        .map(|(index, _)| index)
        .chain(std::iter::once(normalized_line.len()))
        .collect();
    for width in [8usize, 6, 4, 3, 2] {
        if positions.len() <= width {
            continue;
        }
        for start in 0..positions.len() - width {
            let slice = &normalized_line[positions[start]..positions[start + width]];
            let non_ascii = slice.chars().any(|c| (c as u32) > 0x7f);
            if (width >= 4 || non_ascii)
                && slice
                    .chars()
                    .any(|c| c.is_alphanumeric() || (c as u32) > 0x7f)
                && normalized_query.contains(slice)
            {
                return true;
            }
        }
    }
    false
}

fn distinct_state(row_a: &LineRow, row_b: &LineRow, engine: &SpanEngine) -> bool {
    let a = &engine.records[row_a.record_index];
    let b = &engine.records[row_b.record_index];
    if let (Some(x), Some(y)) = (a.timestamp_epoch, b.timestamp_epoch) {
        return x != y;
    }
    match (&a.timestamp_label, &b.timestamp_label) {
        (Some(x), Some(y)) if x != y => return true,
        _ => {}
    }
    match (&a.session_id, &b.session_id) {
        (Some(x), Some(y)) if x != y => return true,
        _ => {}
    }
    a.source != b.source || row_a.record_index != row_b.record_index
}

fn ordered_state_evidence(row_a: &LineRow, row_b: &LineRow, engine: &SpanEngine) -> bool {
    let a = &engine.records[row_a.record_index];
    let b = &engine.records[row_b.record_index];
    if a.timestamp_epoch.is_some() || b.timestamp_epoch.is_some() {
        return match (a.timestamp_epoch, b.timestamp_epoch) {
            (Some(left), Some(right)) => left != right,
            _ => true,
        };
    }
    let same_stream = a.source == b.source
        || matches!(
            (&a.session_id, &b.session_id),
            (Some(left), Some(right)) if left == right
        );
    same_stream && row_a.record_index < row_b.record_index
}

pub fn detect_state_diffs(
    engine: &SpanEngine,
    query: &str,
    activated_records: &HashSet<usize>,
) -> Vec<StateDiff> {
    let normalized_query = normalize_text(query).text;
    let mut rows = Vec::new();
    let mut active_records: Vec<usize> = activated_records.iter().copied().collect();
    active_records.sort_unstable();
    active_records.truncate(48);
    for &record_index in &active_records {
        let Some(record) = engine.record(record_index) else {
            continue;
        };
        for line in record.text.lines().take(80) {
            let trimmed = line.trim();
            let char_len = trimmed.chars().count();
            if !(8..=260).contains(&char_len) {
                continue;
            }
            if !query_activated(trimmed, &normalized_query) {
                continue;
            }
            rows.push(LineRow {
                record_index,
                line: trimmed.to_owned(),
                order: record.timestamp_epoch.unwrap_or(record_index as i64),
            });
        }
    }
    rows.sort_by(|a, b| {
        a.record_index
            .cmp(&b.record_index)
            .then(a.line.cmp(&b.line))
    });
    rows.dedup_by(|a, b| a.record_index == b.record_index && a.line == b.line);

    let mut diffs = Vec::new();
    for left in 0..rows.len() {
        for right in left + 1..rows.len() {
            let a = &rows[left];
            let b = &rows[right];
            if a.record_index == b.record_index
                || !distinct_state(a, b, engine)
                || !ordered_state_evidence(a, b, engine)
            {
                continue;
            }
            let mut prefix_chars = word_boundary_safe_prefix_chars(
                &a.line,
                &b.line,
                common_prefix_chars(&a.line, &b.line),
            );
            if prefix_chars < 8 {
                continue;
            }
            let mut prefix_bytes_a = byte_len_for_chars(&a.line, prefix_chars);
            let mut prefix_bytes_b = byte_len_for_chars(&b.line, prefix_chars);
            let mut prefix = &a.line[..prefix_bytes_a];
            if let Some(colon_byte) = prefix.find(": ") {
                let post_colon = &prefix[colon_byte + 2..];
                if !post_colon.is_empty() && post_colon.chars().count() < 10 {
                    prefix_chars = prefix[..colon_byte + 2].chars().count();
                    if prefix_chars < 8 {
                        continue;
                    }
                    prefix_bytes_a = byte_len_for_chars(&a.line, prefix_chars);
                    prefix_bytes_b = byte_len_for_chars(&b.line, prefix_chars);
                    prefix = &a.line[..prefix_bytes_a];
                }
            }
            if prefix
                .chars()
                .all(|c| c.is_ascii_whitespace() || c.is_ascii_punctuation())
            {
                continue;
            }
            if !query_activated(prefix, &normalized_query) {
                continue;
            }
            let raw_suffix_a = a.line[prefix_bytes_a..].trim();
            let raw_suffix_b = b.line[prefix_bytes_b..].trim();
            let single_character_value_fork = raw_suffix_a.chars().count() == 1
                && raw_suffix_b.chars().count() == 1
                && raw_suffix_a.chars().all(|c| c.is_alphanumeric())
                && raw_suffix_b.chars().all(|c| c.is_alphanumeric())
                && prefix_chars >= 8;
            if raw_suffix_a == raw_suffix_b
                || (!single_character_value_fork
                    && (raw_suffix_a.chars().count() < 2 || raw_suffix_b.chars().count() < 2))
            {
                continue;
            }
            let chars_a: Vec<char> = raw_suffix_a.chars().collect();
            let chars_b: Vec<char> = raw_suffix_b.chars().collect();
            let mut common_tail = 0usize;
            while common_tail < chars_a.len().min(chars_b.len())
                && chars_a[chars_a.len() - 1 - common_tail]
                    == chars_b[chars_b.len() - 1 - common_tail]
            {
                common_tail += 1;
            }
            let strip_tail = common_tail >= 3;
            let effective_a = if strip_tail && chars_a.len() > common_tail + 1 {
                chars_a[..chars_a.len() - common_tail]
                    .iter()
                    .collect::<String>()
            } else {
                raw_suffix_a.to_owned()
            };
            let effective_b = if strip_tail && chars_b.len() > common_tail + 1 {
                chars_b[..chars_b.len() - common_tail]
                    .iter()
                    .collect::<String>()
            } else {
                raw_suffix_b.to_owned()
            };
            let suffix_a = effective_a.as_str();
            let suffix_b = effective_b.as_str();
            if suffix_a == suffix_b
                || (!single_character_value_fork
                    && (suffix_a.chars().count() < 2 || suffix_b.chars().count() < 2))
            {
                continue;
            }
            let overlap = motif_overlap(suffix_a, suffix_b);
            if overlap > 0.45 {
                continue;
            }
            let anchor_bits = mean_bits(engine, prefix);
            let continuation_bits = mean_bits(engine, suffix_a).max(mean_bits(engine, suffix_b));
            let continuation_floor = if single_character_value_fork {
                1.2
            } else {
                2.2
            };
            if anchor_bits < 1.65 || continuation_bits < continuation_floor {
                continue;
            }
            let score = anchor_bits * prefix_chars as f64
                + continuation_bits * (suffix_a.chars().count() + suffix_b.chars().count()) as f64
                    / 2.0
                - overlap * 8.0;
            let (earlier, later) = if a.order <= b.order { (a, b) } else { (b, a) };
            diffs.push(StateDiff {
                anchor: trim_snippet(prefix, 80),
                earlier_record_id: engine.records[earlier.record_index].id.clone(),
                later_record_id: engine.records[later.record_index].id.clone(),
                earlier_source: engine.records[earlier.record_index].source.clone(),
                later_source: engine.records[later.record_index].source.clone(),
                earlier_text: trim_snippet(&earlier.line, 150),
                later_text: trim_snippet(&later.line, 150),
                score,
            });
        }
    }
    diffs.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(a.anchor.cmp(&b.anchor))
            .then(a.earlier_record_id.cmp(&b.earlier_record_id))
    });
    diffs.dedup_by(|a, b| {
        a.anchor == b.anchor && a.earlier_text == b.earlier_text && a.later_text == b.later_text
    });
    diffs.truncate(3);
    diffs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::RecordInput;

    fn append_pair(
        engine: &mut SpanEngine,
        ts_a: Option<i64>,
        ts_b: Option<i64>,
        a: &str,
        b: &str,
    ) {
        for (id, timestamp, text) in [("a", ts_a, a), ("b", ts_b, b)] {
            engine.append_record(RecordInput {
                id: id.into(),
                source: id.into(),
                timestamp_epoch: timestamp,
                timestamp_label: None,
                session_id: Some(id.into()),
                text: text.into(),
            });
        }
    }

    #[test]
    fn detects_prefix_fork_without_rules() {
        let mut engine = SpanEngine::new();
        append_pair(
            &mut engine,
            Some(1),
            Some(2),
            "Alice lives in Austin.",
            "Alice lives in Seattle.",
        );
        let active = HashSet::from([0, 1]);
        let diffs = detect_state_diffs(&engine, "Where does Alice live?", &active);
        assert!(!diffs.is_empty());
        assert!(diffs[0].earlier_text.contains("Austin"));
        assert!(diffs[0].later_text.contains("Seattle"));
    }

    #[test]
    fn shared_dialogue_word_stem_does_not_create_false_fork() {
        let mut engine = SpanEngine::new();
        append_pair(
            &mut engine,
            Some(1),
            Some(2),
            "Nate: Sorry, I forgot to bring the drinks.",
            "Nate: Sounds like a good plan.",
        );
        let active = HashSet::from([0, 1]);
        let diffs = detect_state_diffs(&engine, "What did Nate say?", &active);
        assert!(
            diffs.is_empty(),
            "shared dialogue stem emitted a false fork: {diffs:?}"
        );
    }

    #[test]
    fn punctuation_bounded_japanese_assignment_fork_is_detected() {
        let mut engine = SpanEngine::new();
        append_pair(
            &mut engine,
            Some(1),
            Some(2),
            "プロジェクト担当: 田中です。連絡先は内線4821です。",
            "プロジェクト担当: 佐藤です。連絡先は内線4821です。",
        );
        let active = HashSet::from([0, 1]);
        let diffs = detect_state_diffs(&engine, "プロジェクト担当は誰ですか？", &active);
        assert!(!diffs.is_empty());
        assert!(diffs[0].earlier_text.contains("田中"));
        assert!(diffs[0].later_text.contains("佐藤"));
    }

    #[test]
    fn speaker_colon_dialogue_guard_requires_substantive_shared_content() {
        let mut dialogue_engine = SpanEngine::new();
        append_pair(
            &mut dialogue_engine,
            Some(1),
            Some(2),
            "John: We had a blast",
            "John: We went camping",
        );
        let active = HashSet::from([0, 1]);
        let diffs = detect_state_diffs(&dialogue_engine, "What did John say?", &active);
        assert!(
            diffs.is_empty(),
            "short shared dialogue content emitted a false fork: {diffs:?}"
        );

        let mut assignment_engine = SpanEngine::new();
        append_pair(
            &mut assignment_engine,
            Some(1),
            Some(2),
            "プロジェクト担当: 田中",
            "プロジェクト担当: 佐藤",
        );
        let active = HashSet::from([0, 1]);
        let diffs = detect_state_diffs(&assignment_engine, "プロジェクト担当は誰ですか？", &active);
        assert!(!diffs.is_empty());
        assert!(diffs[0].earlier_text.contains("田中"));
        assert!(diffs[0].later_text.contains("佐藤"));
    }

    #[test]
    fn simultaneous_timestamps_emit_no_temporal_diff() {
        let mut engine = SpanEngine::new();
        append_pair(
            &mut engine,
            Some(7),
            Some(7),
            "Alice lives in Austin.",
            "Alice lives in Seattle.",
        );
        let active = HashSet::from([0, 1]);
        let diffs = detect_state_diffs(&engine, "Where does Alice live?", &active);
        assert!(diffs.is_empty());
    }

    #[test]
    fn one_character_config_value_fork_is_detected() {
        let mut engine = SpanEngine::new();
        append_pair(
            &mut engine,
            Some(1),
            Some(2),
            "replicas = 1",
            "replicas = 2",
        );
        let active = HashSet::from([0, 1]);
        let diffs = detect_state_diffs(&engine, "What is replicas now?", &active);
        assert!(!diffs.is_empty());
        assert!(diffs[0].earlier_text.contains("replicas = 1"));
        assert!(diffs[0].later_text.contains("replicas = 2"));
    }

    #[test]
    fn absent_timestamps_use_strict_record_order() {
        let mut engine = SpanEngine::new();
        for (id, text) in [("first", "replicas = 1"), ("second", "replicas = 2")] {
            engine.append_record(RecordInput {
                id: id.into(),
                source: "same.jsonl".into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: None,
                text: text.into(),
            });
        }
        let active = HashSet::from([0, 1]);
        let diffs = detect_state_diffs(&engine, "What is replicas now?", &active);
        assert!(!diffs.is_empty());
        assert_eq!(diffs[0].earlier_record_id, "first");
        assert_eq!(diffs[0].later_record_id, "second");
    }

    #[test]
    fn untimestamped_cross_file_static_code_emits_no_state_diff() {
        let mut engine = SpanEngine::new();
        for (id, source, text) in [
            (
                "scanner",
                "src/scanner.py",
                "from retrieval.engine.wavefront import alpha_scanner",
            ),
            (
                "planner",
                "src/planner.py",
                "from retrieval.engine.wavefront import beta_planner",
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
        let active = HashSet::from([0, 1]);
        let diffs = detect_state_diffs(&engine, "retrieval wavefront import", &active);
        assert!(diffs.is_empty(), "unexpected static-code diff: {diffs:?}");
    }

    #[test]
    fn untimestamped_same_session_stream_preserves_record_order_diffs() {
        let mut engine = SpanEngine::new();
        for (id, source, text) in [
            ("first", "notes/a.md", "deployment status = alpha"),
            ("second", "notes/b.md", "deployment status = beta"),
        ] {
            engine.append_record(RecordInput {
                id: id.into(),
                source: source.into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some("ordered-stream".into()),
                text: text.into(),
            });
        }
        let active = HashSet::from([0, 1]);
        let diffs = detect_state_diffs(&engine, "deployment status", &active);
        assert!(!diffs.is_empty());
        assert_eq!(diffs[0].earlier_record_id, "first");
        assert_eq!(diffs[0].later_record_id, "second");
    }

    #[test]
    fn active_record_cap_is_deterministic_across_hashset_iteration() {
        let mut engine = SpanEngine::new();
        append_pair(
            &mut engine,
            Some(1),
            Some(2),
            "parameter alpha value = 111",
            "parameter alpha value = 222",
        );
        for index in 2..70 {
            engine.append_record(RecordInput {
                id: format!("filler-{index}"),
                source: "filler".into(),
                timestamp_epoch: Some(index as i64 + 10),
                timestamp_label: None,
                session_id: Some(format!("filler-{index}")),
                text: format!("parameter alpha filler row xq{index:02} zzz"),
            });
        }

        let mut expected = None;
        for iteration in 0..100 {
            let mut active = HashSet::new();
            for step in 0..70 {
                active.insert((step * 37 + iteration * 11) % 70);
            }
            let diffs = detect_state_diffs(&engine, "parameter alpha value", &active);
            let fingerprint: Vec<_> = diffs
                .iter()
                .map(|diff| {
                    (
                        diff.anchor.clone(),
                        diff.earlier_record_id.clone(),
                        diff.later_record_id.clone(),
                        diff.earlier_text.clone(),
                        diff.later_text.clone(),
                        diff.score.to_bits(),
                    )
                })
                .collect();
            if let Some(expected) = &expected {
                assert_eq!(*expected, fingerprint, "iteration {iteration} differed");
            } else {
                expected = Some(fingerprint);
            }
        }
    }
}
