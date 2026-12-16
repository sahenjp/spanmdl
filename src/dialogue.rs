use crate::model::{estimate_tokens, FastMap, SpanEngine};
use crate::span::{rendered_span_text_tokens, ExtractedSpan};
use std::collections::HashSet;

fn span(engine: &SpanEngine, index: usize, start: usize, end: usize, score: f64) -> ExtractedSpan {
    let record = &engine.records[index];
    ExtractedSpan {
        record_index: index,
        record_id: record.id.clone(),
        source: record.source.clone(),
        session_id: record.session_id.clone(),
        timestamp_epoch: record.timestamp_epoch,
        timestamp_label: record.timestamp_label.clone(),
        line_start: record.line_number_at(start),
        line_end: record.line_number_at(end.saturating_sub(1)),
        byte_start: start,
        byte_end: end,
        text: record.text[start..end].to_owned(),
        score,
        bridge: false,
    }
}

struct Weights {
    grams: FastMap<[u8; 4], f64>,
    quantity: bool,
}

fn grams(s: &str) -> impl Iterator<Item = [u8; 4]> + '_ {
    s.as_bytes().windows(4).map(|w| [w[0], w[1], w[2], w[3]])
}

// Count overlapping query copies across the stream. A repeated copy in
// one turn costs bits in the background model but earns coverage only once.
// Seven bits is the reference cost of one literal ASCII character.
fn rank(engine: &SpanEngine, question: &str) -> (Vec<f64>, Weights, bool) {
    let query = crate::model::normalize_text(question).text;
    let reply = format!(" {query}").contains(" you");
    let quantity =
        query.starts_with("how ") || query.starts_with("when ") || query.contains("total");
    let mut index = FastMap::default();
    for gram in grams(&query) {
        let slot = index.len();
        index.entry(gram).or_insert(slot);
    }
    let mut freq = vec![0usize; index.len()];
    let mut rows = Vec::with_capacity(engine.records.len());
    let mut last_record = vec![0; index.len()];
    let mut bytes = 0;
    for (i, record) in engine.records.iter().enumerate() {
        let mut hits = Vec::new();
        for gram in grams(&record.normalized) {
            if let Some(&slot) = index.get(&gram) {
                freq[slot] += 1;
                if last_record[slot] != i + 1 {
                    hits.push(slot);
                    last_record[slot] = i + 1;
                }
            }
        }
        bytes += record.normalized.len();
        rows.push(hits);
    }
    let weights: Vec<_> = freq
        .iter()
        .map(|&count| (((bytes as f64 + 1.) / (count as f64 + 1.)).log2() - 7.).max(0.1))
        .collect();
    let mut scores = Vec::with_capacity(rows.len());
    for (record, hits) in engine.records.iter().zip(rows) {
        let user = record.text.starts_with("user: ");
        let mut score = hits.into_iter().map(|slot| weights[slot]).sum::<f64>()
            / (1. + record.text.len() as f64 / 1400.).sqrt();
        if user && !reply {
            score *= 1.8;
        }
        if quantity && record.text.bytes().any(|b| b.is_ascii_digit()) {
            score *= 1.25;
        }
        scores.push(score);
    }
    // Exchange support once per prompt/reply pair, never across sessions.
    let raw = scores.clone();
    for i in 1..scores.len() {
        if engine.records[i].text.starts_with("assistant: ")
            && engine.records[i - 1].text.starts_with("user: ")
            && engine.records[i - 1].source == engine.records[i].source
            && engine.records[i - 1].session_id == engine.records[i].session_id
        {
            scores[i] += raw[i - 1] * if reply { 0.9 } else { 0.3 };
            scores[i - 1] += raw[i] * 0.3;
        }
    }
    (
        scores,
        Weights {
            grams: index
                .into_iter()
                .map(|(gram, slot)| (gram, weights[slot]))
                .collect(),
            quantity,
        },
        reply,
    )
}

// Whitespace provides display boundaries only. Score byte copies within
// each fragment and find the highest-gain contiguous interval in one pass.
// The caller charges actual rendered cost, including newlines and dates.
fn window(
    engine: &SpanEngine,
    index: usize,
    score: f64,
    weights: &Weights,
    limit: usize,
) -> ExtractedSpan {
    let record = &engine.records[index];
    let text = &record.text;
    if estimate_tokens(text) <= limit {
        return span(engine, index, 0, text.len(), score);
    }
    let mut parts = Vec::new();
    let mut cursor = 0;
    for fragment in text.split_whitespace() {
        // split_whitespace yields non-overlapping slices in source order.
        let start = cursor
            + text[cursor..]
                .find(fragment)
                .expect("fragment came from this suffix");
        cursor = start + fragment.len();
        let mut gain = 0.05;
        gain += grams(&fragment.to_lowercase())
            .map(|value| weights.grams.get(&value).copied().unwrap_or(0.))
            .sum::<f64>();
        if fragment.bytes().any(|b| b.is_ascii_digit()) {
            gain += if weights.quantity { 16. } else { 3. };
        } else if fragment.len() > 2 && fragment.as_bytes()[0].is_ascii_uppercase() {
            gain += 1.5;
        }
        parts.push((
            start,
            start + fragment.len(),
            gain,
            estimate_tokens(fragment),
        ));
    }
    let mut left = 0;
    let mut cost = 0;
    let mut total = 0.;
    let mut best = (0., 0, 0);
    for (right, &(_, end, value, tokens)) in parts.iter().enumerate() {
        cost += tokens;
        total += value;
        while cost > limit {
            total -= parts[left].2;
            cost -= parts[left].3;
            left += 1;
        }
        if left <= right && total > best.0 {
            best = (total, parts[left].0, end);
        }
    }
    span(engine, index, best.1, best.2, score)
}

/// Extra evidence for a role-labelled transcript. Ordinary conversations,
/// files and mixed streams keep the general MDL extractor.
pub(crate) struct ChatPlan {
    weights: Weights,
    reply: bool,
}

impl ChatPlan {
    pub(crate) fn select(
        engine: &SpanEngine,
        query: &str,
        budget: usize,
        spans: &mut Vec<ExtractedSpan>,
    ) -> Option<Self> {
        if budget < 384 || spans.is_empty() || engine.records.len() < 24 || query.len() < 4 {
            return None;
        }
        let mut prompts = 0;
        for record in &engine.records {
            record.session_id.as_ref()?;
            if record.text.starts_with("user: ") {
                prompts += 1;
            } else if !record.text.starts_with("assistant: ") {
                return None;
            }
        }
        if prompts < 12 || prompts == engine.records.len() {
            return None;
        }
        let (scores, weights, reply) = rank(engine, query);
        let mut ranked: Vec<_> = (0..scores.len()).filter(|&i| scores[i] > 0.).collect();
        // Reserve roughly 32 tokens per direct turn before expansion. Beyond
        // 48 direct hits, spend the remaining budget on wider context.
        let limit = budget.div_ceil(32).min(48);
        let cmp = |a: &usize, b: &usize| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b));
        if ranked.len() > limit {
            ranked.select_nth_unstable_by(limit, cmp);
            ranked.truncate(limit);
        }
        ranked.sort_by(cmp);
        if ranked.len() < 12 {
            return None;
        }
        // Wider budgets also retain the MDL episode candidates, including
        // indirect evidence without a direct four-byte query match.
        if budget > 800 {
            let mut seen: HashSet<_> = ranked.iter().copied().collect();
            ranked.extend(
                spans
                    .iter()
                    .map(|s| s.record_index)
                    .filter(|&i| seen.insert(i)),
            );
        }
        let mut selected = Vec::with_capacity(ranked.len());
        for i in ranked {
            let s = window(engine, i, scores[i], &weights, 8);
            if !s.text.is_empty() && rendered_span_text_tokens(&s, budget) <= 16 {
                selected.push(s);
            }
        }
        if selected.len() < 12 {
            return None;
        }
        *spans = selected;
        Some(Self { weights, reply })
    }

    // Generic shared openings such as "assistant: Here are" do not
    // identify a changed fact. Require a distinctive copy from the query.
    pub(crate) fn relevant_change(&self, anchor: &str) -> bool {
        grams(&anchor.to_lowercase())
            .any(|g| self.weights.grams.get(&g).is_some_and(|&bits| bits >= 5.))
    }

    pub(crate) fn widen(
        &self,
        engine: &SpanEngine,
        spans: &mut [ExtractedSpan],
        budget: usize,
        mut spare: usize,
    ) {
        let mut order: Vec<_> = (0..spans.len()).collect();
        order.sort_by(|&i, &j| {
            spans[j]
                .score
                .total_cmp(&spans[i].score)
                .then(spans[i].record_index.cmp(&spans[j].record_index))
        });
        // Replies can include long lists or examples. Give those windows
        // more room than first-person facts at the same budget.
        let cap = match (budget > 800, self.reply) {
            (true, true) => 560,
            (true, false) => 112,
            (false, true) => 126,
            (false, false) => 88,
        };
        for i in order {
            if spare < 4 {
                break;
            }
            let s = &mut spans[i];
            let old = rendered_span_text_tokens(s, budget);
            let bigger = window(
                engine,
                s.record_index,
                s.score,
                &self.weights,
                old.saturating_add(spare).min(cap),
            );
            let cost = rendered_span_text_tokens(&bigger, budget);
            if cost > old && cost - old <= spare {
                *s = bigger;
                spare -= cost - old;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::RecordInput;

    fn transcript() -> SpanEngine {
        let mut engine = SpanEngine::new();
        for n in 0..20 {
            let user = if n == 12 {
                "user: I took the mountain train yesterday. My folding bicycle cost 327 euros at the station in Zürich.".to_owned()
            } else {
                format!("user: My bicycle trip to village {n} was a long one. Can you recommend routes?")
            };
            for text in [
                user,
                format!("assistant: Here is a bicycle route near village {n}."),
            ] {
                let session = format!("session-{n}");
                engine.append_record(RecordInput {
                    id: engine.records.len().to_string(),
                    source: format!("archive/{session}"),
                    session_id: Some(session),
                    timestamp_epoch: None,
                    timestamp_label: Some("2026-03-05".to_owned()),
                    text,
                });
            }
        }
        engine
    }

    #[test]
    fn prompt_support_stops_at_a_session_boundary() {
        let mut engine = transcript();
        let q = "What did you say about Zürich?";
        let joined = rank(&engine, q).0;
        engine.records[25].session_id = Some("another".to_string());
        let separate = rank(&engine, q).0;
        assert!(joined[25] > separate[25]);
        assert_eq!(joined[26], separate[26]);
    }

    #[test]
    fn mixed_streams_and_short_queries_keep_original_spans() {
        let mut engine = transcript();
        let mut original = vec![span(&engine, 0, 0, 5, 1.)];
        assert!(ChatPlan::select(&engine, "x", 500, &mut original).is_none());
        engine.records[3].session_id = None;
        assert!(ChatPlan::select(&engine, "my bicycle", 500, &mut original).is_none());
        assert_eq!(original.len(), 1);
        assert_eq!(original[0].text, "user:");
    }

    #[test]
    fn chat_windows_retain_numbers_and_verbatim_unicode_under_budget() {
        let engine = transcript();
        let q = "How much did my folding bicycle cost in Zürich?";
        for budget in [384, 500, 800, 801, 4500] {
            let result = crate::search(&engine, q, budget);
            assert!(result.estimated_tokens <= budget);
            assert!(estimate_tokens(&result.retrieved_context) <= budget);
            assert!(
                result.retrieved_context.contains("327 euros"),
                "{}",
                result.retrieved_context
            );
            assert_eq!(
                result.retrieved_context,
                crate::search(&engine, q, budget).retrieved_context
            );
            let mut seen = HashSet::new();
            for s in result.spans {
                assert!(seen.insert(s.record_index));
                assert_eq!(
                    s.text,
                    engine.records[s.record_index].text[s.byte_start..s.byte_end]
                );
                assert!(!s.text.is_empty());
            }
        }
    }
}
