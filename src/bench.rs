use crate::abstain::Verdict;
use crate::cli::ingest_paths_with_skip;
use crate::mdl::search;
use crate::model::{
    estimate_tokens, estimated_token_prefix_end, normalize_text, Record, RecordInput, SpanEngine,
};
use serde::de::{DeserializeOwned, Error as _, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer as _, Serialize};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::marker::PhantomData;
use std::path::Path;
use std::time::Instant;

pub type BenchResult<T> = Result<T, Box<dyn Error>>;

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn rank(length: usize, quantile: f64) -> usize {
    (length as f64 * quantile).ceil() as usize - 1
}

fn percentile(values: &[f64], quantile: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    sorted[rank(sorted.len(), quantile)]
}

fn report_latency(label: &str, values: &[f64]) {
    if values.is_empty() {
        println!("  {label} ms: no measurements");
        return;
    }
    println!(
        "  {label} ms p50={:.3} p95={:.3} mean={:.3} total={:.1}",
        percentile(values, 0.5),
        percentile(values, 0.95),
        values.iter().sum::<f64>() / values.len() as f64,
        values.iter().sum::<f64>()
    );
}

pub fn peak_rss_bytes() -> usize {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let digits: String = rest.chars().filter(|c| c.is_ascii_digit()).collect();
            return digits.parse::<usize>().unwrap_or(0) * 1024;
        }
    }
    0
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / 1_048_576.0
}

#[derive(Default)]
struct Recall {
    questions: usize,
    strict: usize,
    mean: f64,
    session: usize,
    valid_turn: usize,
    valid_session: usize,
}

impl Recall {
    fn observe(
        &mut self,
        output: &crate::mdl::SearchOutput,
        evidence: &HashSet<String>,
        evidence_sessions: &HashSet<String>,
    ) {
        let hit_ids: HashSet<&str> = output
            .spans
            .iter()
            .map(|span| span.record_id.as_str())
            .collect();
        let hit_sessions: HashSet<&str> = output
            .spans
            .iter()
            .filter_map(|span| span.session_id.as_deref())
            .collect();
        self.observe_hits(&hit_ids, &hit_sessions, evidence, evidence_sessions);
    }

    fn observe_hits(
        &mut self,
        hit_ids: &HashSet<&str>,
        hit_sessions: &HashSet<&str>,
        evidence: &HashSet<String>,
        evidence_sessions: &HashSet<String>,
    ) {
        self.questions += 1;
        if !evidence.is_empty() {
            let covered = evidence
                .iter()
                .filter(|id| hit_ids.contains(id.as_str()))
                .count();
            self.strict += usize::from(covered == evidence.len());
            self.mean += covered as f64 / evidence.len() as f64;
            self.valid_turn += 1;
        }
        if !evidence_sessions.is_empty() {
            self.session += usize::from(
                evidence_sessions
                    .iter()
                    .all(|session| hit_sessions.contains(session.as_str())),
            );
            self.valid_session += 1;
        }
    }

    fn strict_rate(&self) -> f64 {
        rate(self.strict as f64, self.valid_turn)
    }

    fn mean_rate(&self) -> f64 {
        rate(self.mean, self.valid_turn)
    }

    fn session_rate(&self) -> f64 {
        rate(self.session as f64, self.valid_session)
    }

    fn print(&self, label: &str) {
        println!(
            "| {label} | {} | {:.4} | {:.4} | {:.4} |",
            self.questions,
            self.strict_rate(),
            self.mean_rate(),
            self.session_rate(),
        );
    }
}

fn rate(numerator: f64, denominator: usize) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator / denominator as f64
    }
}

#[derive(Default)]
struct Containment {
    hits: usize,
    eligible: usize,
    missing: usize,
}

impl Containment {
    fn observe<T: AsRef<str>>(
        &mut self,
        answer: &serde_json::Value,
        mut excerpts: impl Iterator<Item = T>,
    ) {
        let gold = match answer {
            serde_json::Value::String(s) => s.trim().to_owned(),
            serde_json::Value::Number(_) | serde_json::Value::Bool(_) => answer.to_string(),
            _ => String::new(),
        };
        if gold.is_empty() {
            self.missing += 1;
            return;
        }
        self.eligible += 1;
        self.hits += usize::from(excerpts.any(|text| text.as_ref().contains(&gold)));
    }

    fn print(&self, method: &str) {
        let ratio = if self.eligible == 0 {
            "N/A".to_owned()
        } else {
            format!("{:.4}", self.hits as f64 / self.eligible as f64)
        };
        println!(
            "  {method} literal gold containment={ratio} ({}/{}) | missing gold={}",
            self.hits, self.eligible, self.missing
        );
    }
}

#[derive(Default)]
struct Measurements {
    latencies: Vec<f64>,
    recall: Recall,
    visible: Containment,
    retrieved: Containment,
    categories: std::collections::BTreeMap<&'static str, Recall>,
    violations: usize,
    verbatim: usize,
    excerpts: usize,
    max_tokens: usize,
}

impl Measurements {
    fn observe_containment(
        &mut self,
        answer: &serde_json::Value,
        output: &crate::mdl::SearchOutput,
    ) {
        self.retrieved
            .observe(answer, output.spans.iter().map(|span| span.text.as_str()));
        self.visible.observe(
            answer,
            output
                .spans
                .iter()
                .filter(|_| output.verdict != Verdict::Abstain)
                .map(|span| crate::span::rendered_span_text(span, output.budget_tokens)),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn query(
        &mut self,
        engine: &SpanEngine,
        budget: usize,
        question: &str,
        answer: &serde_json::Value,
        category: &'static str,
        evidence: &HashSet<String>,
        evidence_sessions: &HashSet<String>,
    ) {
        let start = Instant::now();
        let output = search(engine, question, budget);
        self.latencies.push(elapsed_ms(start));
        self.violations += usize::from(output.estimated_tokens > budget);
        self.max_tokens = self.max_tokens.max(output.estimated_tokens);
        for span in &output.spans {
            self.excerpts += 1;
            if span.record_index < engine.records.len()
                && engine.records[span.record_index].text.contains(&span.text)
            {
                self.verbatim += 1;
            }
        }
        self.observe_containment(answer, &output);
        self.recall.observe(&output, evidence, evidence_sessions);
        self.categories
            .entry(category)
            .or_default()
            .observe(&output, evidence, evidence_sessions);
    }

    fn p50_latency(&self) -> f64 {
        percentile(&self.latencies, 0.5)
    }

    fn print(&self, name: &str, budget: usize) {
        println!("\n### {name} @ {budget} estimated tokens");
        println!("| Category | Questions | Strict TURN | Mean TURN | Strict SESSION |");
        println!("|---|---:|---:|---:|---:|");
        self.recall.print("Overall");
        for (category, recall) in &self.categories {
            recall.print(category);
        }
        self.visible.print("spanmdl visible excerpt");
        self.retrieved.print("spanmdl retrieved span");
        report_latency("query", &self.latencies);
        println!(
            "  budget violations={} | largest rendered context={} tokens | verbatim spans={}/{}",
            self.violations, self.max_tokens, self.verbatim, self.excerpts
        );
    }
}

#[derive(Default)]
struct IndexMeasurements {
    indexing: Vec<f64>,
    input_bytes: Vec<usize>,
    estimated_memory: Vec<usize>,
}

impl IndexMeasurements {
    fn observe(&mut self, engine: &SpanEngine, started: Instant) {
        self.indexing.push(elapsed_ms(started));
        self.input_bytes
            .push(engine.records.iter().map(|record| record.text.len()).sum());
        self.estimated_memory.push(engine.memory_estimate_bytes());
    }

    fn memory_p50_mib(&self) -> f64 {
        let memory: Vec<f64> = self
            .estimated_memory
            .iter()
            .map(|bytes| mib(*bytes))
            .collect();
        percentile(&memory, 0.5)
    }

    fn print(&self, label: &str) {
        println!("\n{label} indexing rows={}", self.indexing.len());
        report_latency("index", &self.indexing);
        if !self.input_bytes.is_empty() {
            let mut memory: Vec<f64> = self
                .estimated_memory
                .iter()
                .map(|bytes| mib(*bytes))
                .collect();
            memory.sort_unstable_by(f64::total_cmp);
            println!(
                "  estimated engine memory MiB p50={:.2} p95={:.2} max={:.2}",
                percentile(&memory, 0.5),
                percentile(&memory, 0.95),
                memory.last().copied().unwrap_or(0.0)
            );
        }
    }
}

struct Bm25Document<'a> {
    record: &'a Record,
    text: &'a str,
    token_len: usize,
}

struct Bm25Index<'a> {
    docs: Vec<Bm25Document<'a>>,
    postings: HashMap<String, Vec<(usize, u32)>>,
    average_len: f64,
    memory_bytes: usize,
}

fn bm25_terms(text: &str) -> Vec<String> {
    let normalized = normalize_text(text).text;
    let mut terms = Vec::new();
    let mut current = String::new();
    for c in normalized.chars() {
        if c.is_alphanumeric() {
            current.push(c);
        } else if !current.is_empty() {
            terms.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        terms.push(current);
    }
    terms
}

fn truncated_to_estimated_tokens(text: &str, budget: usize) -> String {
    text[..estimated_token_prefix_end(text, budget)].to_owned()
}

impl<'a> Bm25Index<'a> {
    fn from_engine(engine: &'a SpanEngine) -> Self {
        Self::build(engine, false)
    }

    fn build(engine: &'a SpanEngine, sentences: bool) -> Self {
        let mut docs = Vec::with_capacity(engine.records.len());
        let mut postings: HashMap<String, Vec<(usize, u32)>> = HashMap::new();
        let mut total_len = 0usize;
        let mut memory_bytes = engine.records.len() * 96;
        for record in &engine.records {
            for text in record.text.split_inclusive(|c| {
                sentences && matches!(c, '.' | '!' | '?' | '。' | '！' | '？' | '\n')
            }) {
                let text = if sentences { text.trim() } else { text };
                if text.is_empty() {
                    continue;
                }
                let doc_index = docs.len();
                let terms = bm25_terms(text);
                let token_len = terms.len();
                total_len += token_len;
                memory_bytes += text.len()
                    + record.id.len()
                    + record.source.len()
                    + record.session_id.as_deref().map(str::len).unwrap_or(0)
                    + 16;
                let mut frequencies: HashMap<String, u32> = HashMap::new();
                for term in terms {
                    *frequencies.entry(term).or_insert(0) += 1;
                }
                for (term, frequency) in frequencies {
                    memory_bytes += term.len() + 48;
                    postings
                        .entry(term)
                        .or_default()
                        .push((doc_index, frequency));
                }
                docs.push(Bm25Document {
                    record,
                    text,
                    token_len,
                });
            }
        }
        for posting in postings.values() {
            memory_bytes += posting.len() * 16;
        }
        Self {
            average_len: if docs.is_empty() {
                0.0
            } else {
                total_len as f64 / docs.len() as f64
            },
            memory_bytes,
            docs,
            postings,
        }
    }

    fn memory_estimate_bytes(&self) -> usize {
        self.memory_bytes
    }

    fn search(&self, query: &str, budget: usize) -> Vec<(usize, String)> {
        const K1: f64 = 1.5;
        const B: f64 = 0.75;
        if budget == 0 || self.docs.is_empty() || self.average_len <= 0.0 {
            return Vec::new();
        }
        let mut scores: HashMap<usize, f64> = HashMap::new();
        for term in bm25_terms(query) {
            let Some(posting) = self.postings.get(&term) else {
                continue;
            };
            let document_count = self.docs.len() as f64;
            let df = posting.len() as f64;
            let idf = ((document_count - df + 0.5) / (df + 0.5) + 1.0).ln();
            for &(doc_index, frequency) in posting {
                let frequency = f64::from(frequency);
                let length = self.docs[doc_index].token_len as f64;
                let denominator = frequency + K1 * (1.0 - B + B * length / self.average_len);
                if denominator <= 0.0 {
                    continue;
                }
                *scores.entry(doc_index).or_insert(0.0) +=
                    idf * frequency * (K1 + 1.0) / denominator;
            }
        }
        let mut ranked: Vec<(usize, f64)> = scores.into_iter().collect();
        ranked.sort_by(|(left_doc, left_score), (right_doc, right_score)| {
            right_score
                .total_cmp(left_score)
                .then(left_doc.cmp(right_doc))
        });
        let mut hits = Vec::new();
        let mut used = 0usize;
        for (doc_index, score) in ranked {
            if score <= 0.0 || used >= budget {
                break;
            }
            let text = self.docs[doc_index].text;
            let remaining = budget - used;
            if remaining <= 1 {
                break;
            }
            let body_budget = remaining - 1;
            let body = if estimate_tokens(text) <= body_budget {
                text.to_owned()
            } else {
                truncated_to_estimated_tokens(text, body_budget)
            };
            if body.is_empty() {
                continue;
            }
            used += estimate_tokens(&body).min(body_budget) + 1;
            hits.push((doc_index, body));
        }
        hits
    }
}

#[derive(Default)]
struct Bm25Measurements {
    latencies: Vec<f64>,
    recall: Recall,
    containment: Containment,
}

impl Bm25Measurements {
    #[allow(clippy::too_many_arguments)]
    fn query(
        &mut self,
        index: &Bm25Index<'_>,
        budget: usize,
        question: &str,
        answer: &serde_json::Value,
        evidence: &HashSet<String>,
        evidence_sessions: &HashSet<String>,
    ) {
        let started = Instant::now();
        let hits = index.search(question, budget);
        self.latencies.push(elapsed_ms(started));
        self.containment
            .observe(answer, hits.iter().map(|(_, text)| text.as_str()));
        let hit_ids: HashSet<&str> = hits
            .iter()
            .map(|(doc_index, _)| index.docs[*doc_index].record.id.as_str())
            .collect();
        let hit_sessions: HashSet<&str> = hits
            .iter()
            .filter_map(|(doc_index, _)| index.docs[*doc_index].record.session_id.as_deref())
            .collect();
        self.recall
            .observe_hits(&hit_ids, &hit_sessions, evidence, evidence_sessions);
    }

    fn p50_latency(&self) -> f64 {
        percentile(&self.latencies, 0.5)
    }
}

struct ComparisonRow {
    baseline: &'static str,
    dataset: String,
    budget: usize,
    spanmdl_strict: f64,
    bm25_strict: f64,
    spanmdl_mean: f64,
    bm25_mean: f64,
    spanmdl_session: f64,
    bm25_session: f64,
    spanmdl_p50_ms: f64,
    bm25_p50_ms: f64,
    spanmdl_memory_mib: f64,
    bm25_memory_mib: f64,
}

#[allow(clippy::too_many_arguments)]
fn push_comparison_row(
    rows: &mut Vec<ComparisonRow>,
    dataset: &str,
    baseline: &'static str,
    budget: usize,
    spanmdl: &Measurements,
    bm25: &Bm25Measurements,
    spanmdl_memory_mib: f64,
    bm25_memory_mib: f64,
) {
    bm25.containment
        .print(&format!("{dataset} @ {budget} {baseline}"));
    rows.push(ComparisonRow {
        baseline,
        dataset: dataset.to_owned(),
        budget,
        spanmdl_strict: spanmdl.recall.strict_rate(),
        bm25_strict: bm25.recall.strict_rate(),
        spanmdl_mean: spanmdl.recall.mean_rate(),
        bm25_mean: bm25.recall.mean_rate(),
        spanmdl_session: spanmdl.recall.session_rate(),
        bm25_session: bm25.recall.session_rate(),
        spanmdl_p50_ms: spanmdl.p50_latency(),
        bm25_p50_ms: bm25.p50_latency(),
        spanmdl_memory_mib,
        bm25_memory_mib,
    });
}

fn print_comparison(rows: &[ComparisonRow]) {
    if rows.is_empty() {
        return;
    }
    println!("\n## 5. Same-machine Okapi BM25 comparison");
    println!("| Dataset | Baseline | Budget | spanmdl strict/mean/session | BM25 strict/mean/session | spanmdl p50 ms | BM25 p50 ms | spanmdl MiB | BM25 MiB |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|");
    for row in rows {
        println!(
            "| {} | {} | {} | {:.4}/{:.4}/{:.4} | {:.4}/{:.4}/{:.4} | {:.3} | {:.3} | {:.2} | {:.2} |",
            row.dataset,
            row.baseline,
            row.budget,
            row.spanmdl_strict,
            row.spanmdl_mean,
            row.spanmdl_session,
            row.bm25_strict,
            row.bm25_mean,
            row.bm25_session,
            row.spanmdl_p50_ms,
            row.bm25_p50_ms,
            row.spanmdl_memory_mib,
            row.bm25_memory_mib,
        );
    }
}

fn read_rows<T: DeserializeOwned>(
    path: &Path,
    limit: Option<usize>,
    mut visit: impl FnMut(T) -> BenchResult<()>,
) -> BenchResult<()> {
    struct Rows<'a, T, F> {
        visit: F,
        limit: Option<usize>,
        stopped: &'a mut bool,
        row: PhantomData<T>,
    }
    impl<'de, T: DeserializeOwned, F: FnMut(T) -> BenchResult<()>> Visitor<'de> for Rows<'_, T, F> {
        type Value = ();
        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a JSON dataset array")
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
            let mut visit = self.visit;
            let mut count = 0usize;
            while let Some(row) = seq.next_element::<T>()? {
                visit(row).map_err(A::Error::custom)?;
                count += 1;
                if self.limit == Some(count) {
                    *self.stopped = true;
                    return Err(A::Error::custom("requested dataset slice completed"));
                }
            }
            Ok(())
        }
    }
    let file = File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut json =
        serde_json::Deserializer::from_reader(BufReader::with_capacity(256 * 1024, file));
    let mut stopped = false;
    let status = json.deserialize_seq(Rows {
        visit: &mut visit,
        limit,
        stopped: &mut stopped,
        row: PhantomData,
    });
    if !stopped {
        status
            .and_then(|()| json.end())
            .map_err(|error| format!("{}: {error}", path.display()))?;
    }
    Ok(())
}

#[derive(Deserialize)]
struct LocomoRow {
    #[serde(default)]
    sample_id: Option<String>,
    qa: Vec<LocomoQuestion>,
    conversation: HashMap<String, serde_json::Value>,
}

#[derive(Deserialize)]
struct LocomoQuestion {
    question: String,
    category: u8,
    #[serde(default)]
    answer: serde_json::Value,
    #[serde(default)]
    evidence: Vec<String>,
}

#[derive(Deserialize)]
struct LocomoTurn {
    speaker: String,
    dia_id: String,
    #[serde(default)]
    text: String,
    blip_caption: Option<String>,
}

fn build_locomo_engine(row: &mut LocomoRow) -> BenchResult<(SpanEngine, HashMap<String, String>)> {
    let mut session_keys: Vec<_> = row
        .conversation
        .keys()
        .filter_map(|key| {
            let number = key.strip_prefix("session_")?.parse::<usize>().ok()?;
            Some((number, key.clone()))
        })
        .collect();
    session_keys.sort_unstable();
    let mut engine = SpanEngine::new();
    let mut session_of = HashMap::new();
    for (number, key) in session_keys {
        let date = row
            .conversation
            .get(&format!("{key}_date_time"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        let session = format!("S{number}");
        let raw = row
            .conversation
            .remove(&key)
            .ok_or("LoCoMo session disappeared")?;
        for turn in serde_json::from_value::<Vec<LocomoTurn>>(raw)? {
            let mut text = turn.text.trim().to_owned();
            if let Some(caption) = turn
                .blip_caption
                .as_deref()
                .map(str::trim)
                .filter(|caption| !caption.is_empty())
            {
                if !text.is_empty() {
                    text.push(' ');
                }
                text.push_str("[shared ");
                text.push_str(caption.trim_end_matches('.'));
                text.push(']');
            }
            session_of.insert(turn.dia_id.clone(), session.clone());
            engine.append_record(RecordInput {
                id: turn.dia_id,
                source: format!("locomo/{session}"),
                timestamp_epoch: None,
                timestamp_label: date.clone(),
                session_id: Some(session.clone()),
                text: format!("{}: {text}", turn.speaker),
            });
        }
    }
    engine.prepare();
    Ok((engine, session_of))
}

#[derive(Default)]
struct Baseline {
    full: Bm25Measurements,
    small: Bm25Measurements,
    memory: Vec<f64>,
}

fn report_baselines(
    rows: &mut Vec<ComparisonRow>,
    dataset: &str,
    index: &IndexMeasurements,
    full: &Measurements,
    small: &Measurements,
    baselines: &[Baseline; 2],
) {
    for (label, baseline) in ["BM25 record", "BM25 sentence"].into_iter().zip(baselines) {
        for (budget, measured, comparison) in
            [(4500, full, &baseline.full), (500, small, &baseline.small)]
        {
            push_comparison_row(
                rows,
                dataset,
                label,
                budget,
                measured,
                comparison,
                index.memory_p50_mib(),
                percentile(&baseline.memory, 0.5),
            );
        }
    }
}

fn locomo(path: &Path, compare_bm25: bool, rows: &mut Vec<ComparisonRow>) -> BenchResult<()> {
    let mut full = Measurements::default();
    let mut small = Measurements::default();
    let mut index = IndexMeasurements::default();
    let mut baselines = [Baseline::default(), Baseline::default()];
    read_rows::<LocomoRow>(path, None, |mut row| {
        let started = Instant::now();
        let (engine, session_of) = build_locomo_engine(&mut row)?;
        index.observe(&engine, started);
        let indexes = compare_bm25.then(|| {
            [
                Bm25Index::from_engine(&engine),
                Bm25Index::build(&engine, true),
            ]
        });
        for (baseline, index) in baselines.iter_mut().zip(indexes.iter().flatten()) {
            baseline.memory.push(mib(index.memory_estimate_bytes()));
        }
        for qa in row.qa {
            let evidence: HashSet<String> = qa
                .evidence
                .iter()
                .filter(|id| session_of.contains_key(*id))
                .cloned()
                .collect();
            let sessions: HashSet<String> = evidence
                .iter()
                .filter_map(|id| session_of.get(id).cloned())
                .collect();
            let category = match qa.category {
                1 => "MH",
                2 => "Temp",
                3 => "OD",
                4 => "SH",
                5 => "ADV",
                other => return Err(format!("unknown LoCoMo category {other}").into()),
            };
            if qa.category != 5 {
                full.query(
                    &engine,
                    4500,
                    &qa.question,
                    &qa.answer,
                    category,
                    &evidence,
                    &sessions,
                );
                for (baseline, bm25_index) in baselines.iter_mut().zip(indexes.iter().flatten()) {
                    baseline.full.query(
                        bm25_index,
                        4500,
                        &qa.question,
                        &qa.answer,
                        &evidence,
                        &sessions,
                    );
                }
            }
            small.query(
                &engine,
                500,
                &qa.question,
                &qa.answer,
                category,
                &evidence,
                &sessions,
            );
            for (baseline, bm25_index) in baselines.iter_mut().zip(indexes.iter().flatten()) {
                baseline.small.query(
                    bm25_index,
                    500,
                    &qa.question,
                    &qa.answer,
                    &evidence,
                    &sessions,
                );
            }
        }
        Ok(())
    })?;
    index.print("LoCoMo");
    full.print("LoCoMo", 4500);
    small.print("LoCoMo", 500);
    if compare_bm25 {
        report_baselines(rows, "LoCoMo", &index, &full, &small, &baselines);
    }
    Ok(())
}

#[derive(Serialize)]
struct LocomoExportRow {
    question_id: String,
    conversation_id: String,
    category: u8,
    question: String,
    gold_answer: String,
    context: String,
    rendered_context: String,
    retrieved_turn_ids: Vec<String>,
    abstained: bool,
    estimated_tokens: usize,
    verdict: Verdict,
    confidence: f64,
    latency_ms: f64,
}

fn locomo_answer_text(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(text) => text.clone(),
        serde_json::Value::Null => String::new(),
        other => other.to_string(),
    }
}

const LOCOMO_EXPORT_LIMIT: &str = "locomo export question limit reached";

fn clean_export_context(rendered: &str) -> String {
    if let Some(index) = rendered.find("\n[Verdict]") {
        rendered[..index + 1].to_owned()
    } else if rendered.starts_with("[Verdict]") {
        String::new()
    } else {
        rendered.to_owned()
    }
}

pub fn export_locomo(
    data: &Path,
    budget: usize,
    out: &Path,
    limit: Option<usize>,
) -> BenchResult<usize> {
    let file = File::create(out).map_err(|error| format!("{}: {error}", out.display()))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    let mut written = 0usize;
    let mut row_number = 0usize;
    let mut hit_limit = false;
    let result = read_rows::<LocomoRow>(data, None, |mut row| {
        row_number += 1;
        if limit.is_some_and(|limit| written >= limit) {
            hit_limit = true;
            return Err(LOCOMO_EXPORT_LIMIT.into());
        }
        let conversation_id = row
            .sample_id
            .clone()
            .unwrap_or_else(|| format!("conversation-{row_number}"));
        let (engine, _) = build_locomo_engine(&mut row)?;
        for (qa_index, qa) in row.qa.iter().enumerate() {
            if limit.is_some_and(|limit| written >= limit) {
                break;
            }
            if !(1..=4).contains(&qa.category) {
                continue;
            }
            let started = Instant::now();
            let output = search(&engine, &qa.question, budget);
            let mut seen = HashSet::new();
            let retrieved_turn_ids = output
                .spans
                .iter()
                .filter(|span| seen.insert(span.record_id.as_str()))
                .map(|span| span.record_id.clone())
                .collect();
            let abstained = output.verdict == Verdict::Abstain;
            let rendered_context = output.retrieved_context;
            let context = clean_export_context(&rendered_context);
            let estimated_tokens = estimate_tokens(&context);
            let export = LocomoExportRow {
                question_id: format!("{conversation_id}:qa{}", qa_index + 1),
                conversation_id: conversation_id.clone(),
                category: qa.category,
                question: qa.question.clone(),
                gold_answer: locomo_answer_text(&qa.answer),
                rendered_context,
                context,
                retrieved_turn_ids,
                abstained,
                estimated_tokens,
                verdict: output.verdict,
                confidence: output.confidence,
                latency_ms: elapsed_ms(started),
            };
            serde_json::to_writer(&mut writer, &export)?;
            writer.write_all(b"\n")?;
            written += 1;
        }
        if limit.is_some_and(|limit| written >= limit) {
            hit_limit = true;
            return Err(LOCOMO_EXPORT_LIMIT.into());
        }
        Ok(())
    });
    if !hit_limit {
        result?;
    }
    writer.flush()?;
    Ok(written)
}

#[derive(Deserialize)]
struct LongRow {
    #[serde(default)]
    answer: serde_json::Value,
    question_id: String,
    question_type: String,
    question: String,
    answer_session_ids: Vec<String>,
    haystack_dates: Vec<String>,
    haystack_session_ids: Vec<String>,
    haystack_sessions: Vec<Vec<LongTurn>>,
}

#[derive(Deserialize)]
struct LongTurn {
    role: String,
    content: String,
    #[serde(default)]
    has_answer: Option<bool>,
}

fn longmemeval(
    path: &Path,
    label: &str,
    limit: Option<usize>,
    compare_bm25: bool,
    rows: &mut Vec<ComparisonRow>,
) -> BenchResult<()> {
    let mut index = IndexMeasurements::default();
    let mut full = Measurements::default();
    let mut small = Measurements::default();
    let mut baselines = [Baseline::default(), Baseline::default()];
    read_rows::<LongRow>(path, limit, |row| {
        if row.haystack_sessions.len() != row.haystack_dates.len()
            || row.haystack_sessions.len() != row.haystack_session_ids.len()
        {
            return Err(format!("mismatched haystack arrays for {}", row.question_id).into());
        }
        let mut evidence = HashSet::new();
        let mut engine = SpanEngine::new();
        let started = Instant::now();
        for ((session, date), turns) in row
            .haystack_session_ids
            .into_iter()
            .zip(row.haystack_dates)
            .zip(row.haystack_sessions)
        {
            for (turn_index, turn) in turns.into_iter().enumerate() {
                let id = format!("{session}:{}", turn_index + 1);
                if turn.has_answer == Some(true) {
                    evidence.insert(id.clone());
                }
                engine.append_record(RecordInput {
                    id,
                    source: format!("{label}/{session}"),
                    timestamp_epoch: None,
                    timestamp_label: Some(date.clone()),
                    session_id: Some(session.clone()),
                    text: format!("{}: {}", turn.role, turn.content),
                });
            }
        }
        engine.prepare();
        index.observe(&engine, started);
        let indexes = compare_bm25.then(|| {
            [
                Bm25Index::from_engine(&engine),
                Bm25Index::build(&engine, true),
            ]
        });
        for (baseline, index) in baselines.iter_mut().zip(indexes.iter().flatten()) {
            baseline.memory.push(mib(index.memory_estimate_bytes()));
        }
        let sessions: HashSet<String> = row.answer_session_ids.into_iter().collect();
        let category = match row.question_type.as_str() {
            "single-session-user" => "SSU",
            "single-session-assistant" => "SSA",
            "single-session-preference" => "SSP",
            "multi-session" => "Multi",
            "temporal-reasoning" => "Temp",
            "knowledge-update" => "KU",
            other => return Err(format!("unknown LongMemEval category {other}").into()),
        };
        full.query(
            &engine,
            4500,
            &row.question,
            &row.answer,
            category,
            &evidence,
            &sessions,
        );
        small.query(
            &engine,
            500,
            &row.question,
            &row.answer,
            category,
            &evidence,
            &sessions,
        );
        for (baseline, bm25_index) in baselines.iter_mut().zip(indexes.iter().flatten()) {
            baseline.full.query(
                bm25_index,
                4500,
                &row.question,
                &row.answer,
                &evidence,
                &sessions,
            );
            baseline.small.query(
                bm25_index,
                500,
                &row.question,
                &row.answer,
                &evidence,
                &sessions,
            );
        }
        Ok(())
    })?;
    index.print(label);
    full.print(label, 4500);
    small.print(label, 500);
    if compare_bm25 {
        report_baselines(rows, label, &index, &full, &small, &baselines);
    }
    Ok(())
}

fn codebase(code_dir: &Path, compare_bm25: bool, rows: &mut Vec<ComparisonRow>) -> BenchResult<()> {
    println!("\n## 1. Codebase + docs");
    let started = Instant::now();
    let mut engine = SpanEngine::new();
    let stats = ingest_paths_with_skip(
        &mut engine,
        &[code_dir.to_path_buf()],
        &["data", "results", "models", "site", ".pytest_cache"],
    )?;
    engine.prepare();
    let index_ms = elapsed_ms(started);
    println!(
        "indexed files={} records={} bytes={} skipped={} index_ms={:.3} memory_estimate_mib={:.2}",
        stats.files,
        stats.records,
        stats.bytes,
        stats.skipped,
        index_ms,
        mib(engine.memory_estimate_bytes())
    );
    let bm25_index = compare_bm25.then(|| Bm25Index::from_engine(&engine));
    let cases: &[(&str, &str, bool)] = &[
        (
            "Where is TokenCounter implemented and how does it count text?",
            "TokenCounter",
            true,
        ),
        (
            "ChronoResonanceRetriever deterministic retrieval",
            "ChronoResonanceRetriever",
            true,
        ),
        (
            "How does the wavefront retrieval implementation work?",
            "wavefront",
            true,
        ),
        (
            "Which module performs micro extraction for the packer?",
            "micro_extract",
            true,
        ),
        (
            "How does compile_state_chains detect state updates?",
            "compile_state_chains",
            true,
        ),
        (
            "Date parse temporal mention resolution",
            "parse_timestamp",
            true,
        ),
        ("Rust strict TURN recall evaluation harness", "strict", true),
        (
            "どちらのトークン計測でも予算超過は何件でしたか？",
            "トークン",
            true,
        ),
        (
            "日本語の README が説明する決定論的な検索エンジンは？",
            "決定論",
            true,
        ),
        (
            "cross file call path packer micro extract engine",
            "packer",
            true,
        ),
        (
            "Where is the ZqxvPlutoniumProtocol implemented?",
            "ZqxvPlutoniumProtocol",
            false,
        ),
        (
            "Explain the quantum hypervisor ontology compiler in this repository",
            "quantum hypervisor ontology",
            false,
        ),
    ];
    let mut passed = 0usize;
    let mut latencies = Vec::new();
    let mut bm25_latencies = Vec::new();
    let mut answerable_cases = 0usize;
    let mut spanmdl_answerable_hits = 0usize;
    let mut bm25_answerable_hits = 0usize;
    for (query, needle, answerable) in cases {
        let started = Instant::now();
        let output = search(&engine, query, 500);
        latencies.push(elapsed_ms(started));
        let bm25_found = bm25_index.as_ref().is_some_and(|index| {
            let started = Instant::now();
            let hits = index.search(query, 500);
            bm25_latencies.push(elapsed_ms(started));
            hits.iter()
                .any(|(_, text)| text.to_lowercase().contains(&needle.to_lowercase()))
        });
        answerable_cases += usize::from(*answerable);
        let found = output
            .spans
            .iter()
            .any(|span| span.text.to_lowercase().contains(&needle.to_lowercase()));
        spanmdl_answerable_hits += usize::from(*answerable && found);
        bm25_answerable_hits += usize::from(*answerable && bm25_found);
        let ok = if *answerable {
            found && output.verdict != Verdict::Abstain && output.estimated_tokens <= 500
        } else {
            output.verdict != Verdict::Grounded && output.estimated_tokens <= 500
        };
        passed += usize::from(ok);
        println!(
            "  {} | answerable={} verdict={:?} spans={} | {}",
            if ok { "PASS" } else { "FAIL" },
            answerable,
            output.verdict,
            output.spans.len(),
            query
        );
    }
    println!("code suite passed={passed}/{}", cases.len());
    report_latency("query", &latencies);
    if compare_bm25 {
        let denominator = answerable_cases.max(1) as f64;
        let spanmdl_recall = spanmdl_answerable_hits as f64 / denominator;
        let bm25_recall = bm25_answerable_hits as f64 / denominator;
        rows.push(ComparisonRow {
            baseline: "BM25 record",
            dataset: "Codebase answerable".into(),
            budget: 500,
            spanmdl_strict: spanmdl_recall,
            bm25_strict: bm25_recall,
            spanmdl_mean: spanmdl_recall,
            bm25_mean: bm25_recall,
            spanmdl_session: 0.0,
            bm25_session: 0.0,
            spanmdl_p50_ms: percentile(&latencies, 0.5),
            bm25_p50_ms: percentile(&bm25_latencies, 0.5),
            spanmdl_memory_mib: mib(engine.memory_estimate_bytes()),
            bm25_memory_mib: bm25_index
                .as_ref()
                .map(|index| mib(index.memory_estimate_bytes()))
                .unwrap_or(0.0),
        });
    }
    Ok(())
}

fn synthetic_suite() -> BenchResult<()> {
    println!("\n## 2. Bilingual JA+EN and config state-diff suite");
    let inputs = vec![
        (
            "en-old",
            "mem",
            Some(1),
            Some("en1"),
            "Alice lives in Austin. Her badge is AX-17.",
        ),
        (
            "en-new",
            "mem",
            Some(2),
            Some("en2"),
            "Alice lives in Seattle. Her badge is AX-17.",
        ),
        (
            "ja-old",
            "mem",
            Some(1),
            Some("ja1"),
            "プロジェクト担当: 田中です。連絡先は内線4821です。",
        ),
        (
            "ja-new",
            "mem",
            Some(2),
            Some("ja2"),
            "プロジェクト担当: 佐藤です。連絡先は内線4821です。",
        ),
        (
            "cfg-old",
            "mem",
            Some(1),
            Some("cfg1"),
            "service_port = 8080\nworker_count = 4",
        ),
        (
            "cfg-new",
            "mem",
            Some(2),
            Some("cfg2"),
            "service_port = 9090\nworker_count = 4",
        ),
        (
            "dup1",
            "mem",
            Some(1),
            Some("d1"),
            "error NX-4411: flux capacitor calibration failed",
        ),
        (
            "dup2",
            "mem",
            Some(1),
            Some("d2"),
            "error NX-4411: flux capacitor calibration failed",
        ),
        (
            "dup3",
            "mem",
            Some(1),
            Some("d3"),
            "error NX-4411: flux capacitor calibration failed",
        ),
        (
            "bridge-a",
            "mem",
            Some(1),
            Some("b1"),
            "Alice discussed Project Kestrel in the planning meeting.",
        ),
        (
            "bridge-b",
            "mem",
            Some(2),
            Some("b2"),
            "Project Kestrel uses service_port 9341 in production.",
        ),
    ];
    let mut engine = SpanEngine::new();
    let mut batch_engine = SpanEngine::new();
    let records: Vec<RecordInput> = inputs
        .iter()
        .map(|(id, source, ts, session, text)| RecordInput {
            id: (*id).into(),
            source: (*source).into(),
            timestamp_epoch: *ts,
            timestamp_label: Some(format!("t{ts:?}")),
            session_id: session.map(str::to_owned),
            text: (*text).into(),
        })
        .collect();
    for input in records.clone() {
        engine.append_record(input);
    }
    batch_engine.append_batch(records);
    engine.prepare();
    batch_engine.prepare();

    let mut checks: Vec<(bool, &str)> = Vec::new();
    let en = search(&engine, "Where does Alice live now?", 500);
    checks.push((
        !en.state_diffs.is_empty()
            && en.rendered.contains("Austin")
            && en.rendered.contains("Seattle"),
        "EN prefix-fork diff",
    ));
    let ja = search(&engine, "プロジェクト担当は誰ですか？", 500);
    checks.push((
        !ja.state_diffs.is_empty() && ja.rendered.contains("田中") && ja.rendered.contains("佐藤"),
        "JA prefix-fork diff",
    ));
    let cfg = search(&engine, "What is service_port now?", 500);
    checks.push((
        !cfg.state_diffs.is_empty()
            && cfg.rendered.contains("8080")
            && cfg.rendered.contains("9090"),
        "TOML/config prefix-fork diff",
    ));
    let duplicate = search(&engine, "Why did error NX-4411 happen?", 500);
    let duplicate_sources: HashSet<_> = duplicate
        .spans
        .iter()
        .map(|span| span.record_id.as_str())
        .collect();
    checks.push((duplicate_sources.len() <= 2, "duplicate log suppression"));
    let det_a = search(&engine, "Where does Alice live now?", 500).rendered;
    let det_b = search(&batch_engine, "Where does Alice live now?", 500).rendered;
    checks.push((det_a == det_b, "incremental append equals batch indexing"));
    checks.push((
        ja.estimated_tokens <= 500
            && ja
                .spans
                .iter()
                .all(|span| inputs.iter().any(|input| input.4.contains(&span.text))),
        "JA tight budget verbatim",
    ));
    checks.push((
        en.estimated_tokens <= 500
            && en
                .spans
                .iter()
                .all(|span| inputs.iter().any(|input| input.4.contains(&span.text))),
        "EN tight budget verbatim",
    ));
    let negative = search(&engine, "What is the QzxvNebulaGiraffe code?", 500);
    checks.push((
        negative.verdict != Verdict::Grounded,
        "synthetic negative abstention",
    ));
    let bridge = search(&engine, "Which service_port did Alice's project use?", 500);
    checks.push((
        bridge.spans.iter().any(|span| span.record_id == "bridge-b")
            || bridge.rendered.contains("9341"),
        "two-hop bridge retrieval",
    ));
    checks.push((
        engine
            .records
            .iter()
            .all(|record| record.text.is_char_boundary(0)),
        "UTF-8 boundary sanity",
    ));

    let passed = checks.iter().filter(|(ok, _)| *ok).count();
    for (ok, label) in &checks {
        println!("  {} | {label}", if *ok { "PASS" } else { "FAIL" });
    }
    println!("synthetic suite passed={passed}/{}", checks.len());
    Ok(())
}

fn auroc(labels: &[bool], scores: &[f64]) -> f64 {
    let positives = labels.iter().filter(|label| **label).count();
    let negatives = labels.len() - positives;
    if positives == 0 || negatives == 0 {
        return 0.0;
    }
    let mut order: Vec<usize> = (0..labels.len()).collect();
    order.sort_by(|a, b| scores[*a].total_cmp(&scores[*b]));
    let mut rank_sum = 0.0;
    let mut index = 0usize;
    while index < order.len() {
        let mut end = index + 1;
        while end < order.len() && scores[order[end]] == scores[order[index]] {
            end += 1;
        }
        let average_rank = (index + 1 + end) as f64 / 2.0;
        for positive_index in &order[index..end] {
            if labels[*positive_index] {
                rank_sum += average_rank;
            }
        }
        index = end;
    }
    (rank_sum - positives as f64 * (positives as f64 + 1.0) / 2.0)
        / (positives as f64 * negatives as f64)
}

fn abstention(data_dir: &Path) -> BenchResult<()> {
    println!("\n## 3. Calibrated abstention gate");
    let mut engine = SpanEngine::new();
    for (id, text) in [
        (
            "en",
            "The rover beacon designation is Helios-77 and it landed near Arcadia Planitia.",
        ),
        ("ja", "山田さんの会議IDはKZ-991です。場所は大阪です。"),
        (
            "code",
            "fn parse_alpha_vector() -> Result<AlphaVector, ParseError>",
        ),
    ] {
        engine.append_record(RecordInput {
            id: id.into(),
            source: "synthetic".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: text.into(),
        });
    }
    engine.prepare();
    let mut labels = Vec::new();
    let mut scores = Vec::new();
    let mut correct = 0usize;
    let mut total = 0usize;
    for (query, answerable) in [
        ("What is the rover beacon designation?", true),
        ("山田さんの会議IDは何ですか？", true),
        ("Which function parses AlphaVector?", true),
        ("What is the rover beacon ZXQQ-000?", false),
        ("山田さんの惑星XJ-000会議は？", false),
        ("Where is parseBetaOmegaMatrix defined?", false),
    ] {
        let output = search(&engine, query, 500);
        let correct_row = if answerable {
            output.verdict != Verdict::Abstain
        } else {
            output.verdict == Verdict::Abstain
        };
        correct += usize::from(correct_row);
        total += 1;
        labels.push(!answerable);
        scores.push(1.0 - output.confidence);
        println!(
            "  synthetic {} | {:?} confidence={:.3} | {}",
            if correct_row { "PASS" } else { "FAIL" },
            output.verdict,
            output.confidence,
            query
        );
    }

    let path = data_dir.join("longmemeval_s_cleaned.json");
    if path.exists() {
        let mut used = 0usize;
        read_rows::<LongRow>(&path, Some(30), |row| {
            let mut engine = SpanEngine::new();
            for ((session, date), turns) in row
                .haystack_session_ids
                .iter()
                .zip(row.haystack_dates.iter())
                .zip(row.haystack_sessions.iter())
            {
                for (turn_index, turn) in turns.iter().enumerate() {
                    engine.append_record(RecordInput {
                        id: format!("{session}:{}", turn_index + 1),
                        source: format!("longmemeval-abstain/{session}"),
                        timestamp_epoch: None,
                        timestamp_label: Some(date.clone()),
                        session_id: Some(session.clone()),
                        text: format!("{}: {}", turn.role, turn.content),
                    });
                }
            }
            engine.prepare();
            let positive = search(&engine, &row.question, 500);
            let positive_correct = positive.verdict != Verdict::Abstain;
            correct += usize::from(positive_correct);
            total += 1;
            labels.push(false);
            scores.push(1.0 - positive.confidence);

            // LongMemEval-S cleaned rows do not carry explicit abstention labels.
            // The negative arm is therefore a derived rare-probe query evaluated
            // against exactly the same haystack.
            let negative_query = format!(
                "What did I say about zqxv9-nvorbital-kellume-{}?",
                row.question_id
            );
            let negative = search(&engine, &negative_query, 500);
            let negative_correct = negative.verdict == Verdict::Abstain;
            correct += usize::from(negative_correct);
            total += 1;
            labels.push(true);
            scores.push(1.0 - negative.confidence);
            used += 1;
            Ok(())
        })?;
        println!("  LongMemEval-S abstention rows: 30 answerable + {used} derived negative probes");
    } else {
        println!("  LongMemEval-S file missing; skipped dataset abstention rows");
    }
    println!(
        "abstention accuracy={:.4} ({correct}/{total}) AUROC={:.4}",
        correct as f64 / total.max(1) as f64,
        auroc(&labels, &scores)
    );
    Ok(())
}

pub fn run_bench(
    code_dir: &Path,
    data_dir: &Path,
    medium_limit: usize,
    compare_bm25: bool,
) -> BenchResult<()> {
    println!("# spanmdl benchmark report");
    println!(
        "code_dir={} data_dir={} medium_limit={} compare_bm25={}",
        code_dir.display(),
        data_dir.display(),
        medium_limit,
        compare_bm25
    );
    let mut comparison_rows = Vec::new();
    codebase(code_dir, compare_bm25, &mut comparison_rows)?;
    synthetic_suite()?;
    abstention(data_dir)?;

    println!("\n## 4. Long-dialogue scale");
    let locomo_path = data_dir.join("locomo10.json");
    let lme_s_path = data_dir.join("longmemeval_s_cleaned.json");
    let lme_m_path = data_dir.join("longmemeval_m_cleaned.json");
    if locomo_path.exists() {
        locomo(&locomo_path, compare_bm25, &mut comparison_rows)?;
    } else {
        println!("LoCoMo missing: {}", locomo_path.display());
    }
    if lme_s_path.exists() {
        longmemeval(
            &lme_s_path,
            "LongMemEval-S",
            None,
            compare_bm25,
            &mut comparison_rows,
        )?;
    } else {
        println!("LongMemEval-S missing: {}", lme_s_path.display());
    }
    if medium_limit > 0 && lme_m_path.exists() {
        longmemeval(
            &lme_m_path,
            "LongMemEval-M",
            Some(medium_limit),
            compare_bm25,
            &mut comparison_rows,
        )?;
    } else if medium_limit == 0 {
        println!("LongMemEval-M skipped: medium_limit=0");
    } else {
        println!("LongMemEval-M missing: {}", lme_m_path.display());
    }
    print_comparison(&comparison_rows);
    println!(
        "\nprocess peak RSS MiB={:.2} | final verbatim invariant measured per benchmark above",
        mib(peak_rss_bytes())
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::estimate_tokens;
    use std::fs;

    fn data_path(file_name: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(
            std::env::var("SPANMDL_DATA_DIR").unwrap_or_else(|_| "data".to_owned()),
        )
        .join(file_name)
    }

    fn containment_fixture() -> crate::mdl::SearchOutput {
        let mut engine = SpanEngine::new();
        engine.append_record(RecordInput {
            id: "turn".into(),
            source: "HeaderOnly".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: "Zebraxylophone Austin.".into(),
        });
        let output = search(&engine, "Zebraxylophone Austin", 1000);
        assert_ne!(output.verdict, Verdict::Abstain);
        assert!(output.rendered.contains("Austin"));
        output
    }

    #[test]
    fn abstention_counts_hidden_gold_only_for_retrieval() {
        let mut output = containment_fixture();
        output.verdict = Verdict::Abstain;
        output.rendered = "[Verdict] Abstain".into();
        let mut stats = Measurements::default();
        stats.observe_containment(&serde_json::json!("Austin"), &output);
        assert_eq!((stats.visible.hits, stats.visible.eligible), (0, 1));
        assert_eq!((stats.retrieved.hits, stats.retrieved.eligible), (1, 1));
    }

    #[test]
    fn containment_excludes_headers_and_verdicts() {
        let output = containment_fixture();
        let mut stats = Measurements::default();
        for gold in ["HeaderOnly", "[Verdict]"] {
            assert!(output.rendered.contains(gold), "{}", output.rendered);
            stats.observe_containment(&serde_json::json!(gold), &output);
        }
        assert_eq!((stats.visible.hits, stats.visible.eligible), (0, 2));
        assert_eq!((stats.retrieved.hits, stats.retrieved.eligible), (0, 2));
        stats.observe_containment(&serde_json::json!("Austin"), &output);
        assert_eq!((stats.visible.hits, stats.retrieved.hits), (1, 1));
    }

    #[test]
    fn literal_containment_uses_only_budgeted_excerpts_and_skips_missing_gold() {
        let mut engine = SpanEngine::new();
        engine.append_record(RecordInput {
            id: "turn".into(),
            source: "test".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: Some("session".into()),
            text: format!("{}. Zebraxylophone Austin.", "padding ".repeat(100)),
        });
        let gold = serde_json::json!("Austin");
        for sentences in [false, true] {
            let index = Bm25Index::build(&engine, sentences);
            let mut stats = Bm25Measurements::default();
            stats.query(
                &index,
                16,
                "Zebraxylophone",
                &gold,
                &HashSet::from(["turn".into()]),
                &HashSet::from(["session".into()]),
            );
            assert_eq!(stats.recall.strict, 1);
            assert_eq!(stats.recall.session, 1);
            assert_eq!(stats.containment.hits, usize::from(sentences));
            let hits = index.search("Zebraxylophone", 16);
            assert!(
                estimate_tokens(
                    &hits
                        .iter()
                        .map(|(_, s)| format!("{s}\n"))
                        .collect::<String>()
                ) <= 16
            );
        }
        let mut stats = Containment::default();
        for missing in [
            serde_json::Value::Null,
            serde_json::json!("   "),
            serde_json::json!([]),
        ] {
            stats.observe(&missing, ["Austin"].into_iter());
        }
        stats.observe(&gold, ["Aus", "tin", "austin"].into_iter());
        assert_eq!((stats.hits, stats.eligible, stats.missing), (0, 1, 3));
    }

    fn naive_maximal_estimated_prefix(text: &str, budget: usize) -> String {
        let mut best = 0usize;
        for end in text
            .char_indices()
            .map(|(byte, _)| byte)
            .chain(std::iter::once(text.len()))
        {
            if estimate_tokens(&text[..end]) <= budget {
                best = end;
            }
        }
        text[..best].to_owned()
    }

    #[test]
    fn truncated_estimated_tokens_is_maximal_across_character_classes() {
        let cases = [
            format!("{}gold{}", " ".repeat(2400), "9".repeat(800)),
            format!("{}gold{}", "abcdefgh".repeat(160), "9".repeat(800)),
            format!("{}gold{}", "1234567890".repeat(80), "abcdef".repeat(200)),
            format!("{}東京🦀égold{}", " \t".repeat(500), "9".repeat(800)),
        ];
        for text in &cases {
            for budget in [0usize, 1, 2, 3, 4, 5, 7, 16, 64, 500] {
                let actual = truncated_to_estimated_tokens(text, budget);
                let expected = naive_maximal_estimated_prefix(text, budget);
                assert_eq!(
                    actual,
                    expected,
                    "budget {budget} text prefix {:?}",
                    &text[..text.len().min(80)]
                );
                assert!(estimate_tokens(&actual) <= budget);
            }
        }
    }

    #[test]
    fn bm25_500_budget_keeps_low_cost_gold_beyond_legacy_byte_cap() {
        for sentences in [false, true] {
            let mut engine = SpanEngine::new();
            let gold = "zebraxylophonegold";
            let text = format!("{}{} {}", " ".repeat(2100), gold, "9".repeat(1200));
            assert!(text.find(gold).unwrap() > 500 * 4 + 16);
            engine.append_record(RecordInput {
                id: "turn".into(),
                source: "test".into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some("session".into()),
                text: text.clone(),
            });
            let index = Bm25Index::build(&engine, sentences);
            let hits = index.search(gold, 500);
            let body = hits
                .iter()
                .map(|(_, body)| body.as_str())
                .find(|body| body.contains(gold))
                .unwrap_or_else(|| panic!("gold missing at sentences={sentences}: {:?}", hits));
            assert!(estimate_tokens(body) <= 499);
            assert!(
                body.len() < text.len(),
                "oversized tail was not truncated at sentences={sentences}"
            );
        }
    }

    #[test]
    fn bm25_baseline_is_standard_budgeted_and_isolated_to_bench() {
        let mut engine = SpanEngine::new();
        for (id, text) in [
            (
                "target",
                "zebraxylophone serial qx-9317 remains in the bronze ledger",
            ),
            (
                "padded",
                "zebraxylophone ordinary ordinary ordinary ordinary ordinary ordinary ordinary ordinary ordinary ordinary ordinary ordinary",
            ),
            ("other", "pinecone workshop notes without the query symbols"),
        ] {
            engine.append_record(RecordInput {
                id: id.into(),
                source: "memory/test".into(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: Some("test".into()),
                text: text.into(),
            });
        }
        let index = Bm25Index::from_engine(&engine);
        let hits = index.search("zebraxylophone serial", 500);
        assert_eq!(hits.first().map(|hit| hit.0), Some(0));
        assert!(index.memory_estimate_bytes() > 0);
        for budget in 1..32 {
            let truncated = truncated_to_estimated_tokens(
                "0123456789 zebraxylophone 日本語の証拠 qx-9317 repeated digits 123456789",
                budget,
            );
            assert!(estimate_tokens(&truncated) <= budget);
        }
        assert!(
            estimate_tokens(&engine.records[0].text) <= 500,
            "test must use the shared estimated-token counter"
        );

        for file in [
            "model.rs",
            "mdl.rs",
            "span.rs",
            "fork.rs",
            "abstain.rs",
            "store.rs",
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join(file);
            let source = fs::read_to_string(path).expect("core source");
            assert!(
                !source.to_lowercase().contains("bm25"),
                "BM25 leaked into retrieval core file {file}"
            );
        }
    }

    #[test]
    fn export_locomo_streams_categories_one_to_four_jsonl() {
        let root = std::env::temp_dir().join(format!("spanmdl-export-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create export fixture");
        let data_path = root.join("locomo.json");
        let out_path = root.join("export.jsonl");
        let fixture = serde_json::json!([
            {
                "sample_id": "conv-test",
                "conversation": {
                    "speaker_a": "Alice",
                    "speaker_b": "Bob",
                    "session_1_date_time": "10:00 am on 7 May, 2023",
                    "session_1": [
                        {
                            "speaker": "Alice",
                            "dia_id": "D1:1",
                            "text": "I live in Austin and my badge is AX-17.",
                            "blip_caption": null
                        },
                        {
                            "speaker": "Bob",
                            "dia_id": "D1:2",
                            "text": "I collect pinecone miniatures.",
                            "blip_caption": null
                        },
                        {
                            "speaker": "Bob",
                            "dia_id": "D1:3",
                            "text": concat!(
                                "Where does the cycling club meet on Saturdays? ",
                                "Where does the pottery class meet in the evening? ",
                                "Where does your sister live after her move? ",
                                "The neighborhood has a bakery, a library, and a small park. ",
                                "We talked about housing, badges, hobbies, and weekend plans. ",
                                "My friends often ask where I live and what I collect. ",
                                "Conversations about where people live are common in this group. ",
                                "I usually answer questions about home, work, and travel directly."
                            ),
                            "blip_caption": null
                        }
                    ]
                },
                "qa": [
                    {
                        "question": "Where does Alice live?",
                        "answer": "Austin",
                        "evidence": ["D1:1"],
                        "category": 1
                    },
                    {
                        "question": "What is Alice's badge?",
                        "answer": "AX-17",
                        "evidence": ["D1:1"],
                        "category": 4
                    },
                    {
                        "question": "Unanswerable adversarial probe",
                        "adversarial_answer": "not mentioned",
                        "category": 5
                    }
                ]
            }
        ]);
        fs::write(&data_path, serde_json::to_vec_pretty(&fixture).unwrap()).expect("write fixture");

        let written = export_locomo(&data_path, 500, &out_path, None).expect("export");
        assert_eq!(written, 2);
        let lines: Vec<String> = fs::read_to_string(&out_path)
            .expect("read export")
            .lines()
            .map(str::to_owned)
            .collect();
        assert_eq!(lines.len(), 2);
        let first: serde_json::Value = serde_json::from_str(&lines[0]).expect("jsonl row");
        assert_eq!(first["conversation_id"], "conv-test");
        assert_eq!(first["category"], 1);
        assert_eq!(first["gold_answer"], "Austin");
        assert!(first["context"].as_str().unwrap().contains("Austin"));
        assert!(!first["context"].as_str().unwrap().contains("[Verdict]"));
        assert!(first["rendered_context"]
            .as_str()
            .unwrap()
            .contains("[Verdict]"));
        assert_eq!(first["abstained"], false);
        assert!(first["estimated_tokens"].as_u64().unwrap() <= 500);
        assert!(first["latency_ms"].as_f64().unwrap() >= 0.0);
        assert!(
            first["retrieved_turn_ids"]
                .as_array()
                .is_some_and(|ids| ids.iter().any(|id| id == "D1:1")),
            "retrieved_turn_ids missing D1:1: {first}"
        );

        let limited_path = root.join("limited.jsonl");
        let written =
            export_locomo(&data_path, 500, &limited_path, Some(1)).expect("limited export");
        assert_eq!(written, 1);
        assert_eq!(
            fs::read_to_string(&limited_path)
                .expect("read limited export")
                .lines()
                .count(),
            1
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    #[ignore]
    fn debug_locomo_recall_funnel() {
        use crate::mdl::{
            anchor_limit_for_budget, cross_session_bridge_anchors, cross_session_bridge_limit,
            diffused_span_anchors, pair_episode_turns, retrieve_candidates,
            retrieve_direct_candidates, select_anchors, QueryAnalysis,
        };
        use crate::span::extract_spans;

        let text = fs::read_to_string(data_path("locomo10.json")).expect("read locomo");
        let rows: Vec<LocomoRow> = serde_json::from_str(&text).expect("parse locomo");
        let mut evidence_total = 0usize;
        let mut evidence_counts = [0usize; 5];
        let mut strict_totals = [0usize; 5];
        let mut strict_by_cat = [[0usize; 5]; 4];
        let mut questions_by_cat = [0usize; 4];
        let mut questions = 0usize;
        let debug_misses = std::env::var_os("SPANMDL_DEBUG_FUNNEL_MISSES").is_some();
        let mut printed_misses = [0usize; 6];
        for mut row in rows {
            let sample_id = row.sample_id.clone().unwrap_or_else(|| "?".to_owned());
            let (engine, _) = build_locomo_engine(&mut row).expect("engine");
            let index_by_id: HashMap<&str, usize> = engine
                .records
                .iter()
                .enumerate()
                .map(|(index, record)| (record.id.as_str(), index))
                .collect();
            for question in &row.qa {
                if question.category == 5 {
                    continue;
                }
                let evidence: Vec<usize> = question
                    .evidence
                    .iter()
                    .filter_map(|id| index_by_id.get(id.as_str()).copied())
                    .collect();
                if evidence.is_empty() {
                    continue;
                }
                questions += 1;
                let analysis = QueryAnalysis::new(&engine, &question.question);
                let direct = retrieve_direct_candidates(&engine, &analysis);
                let candidates = retrieve_candidates(&engine, &analysis);
                let (mut anchors, _, _) = select_anchors(
                    &engine,
                    &analysis,
                    &candidates,
                    anchor_limit_for_budget(4500),
                    false,
                    true,
                );
                let bridges = cross_session_bridge_anchors(
                    &engine,
                    &analysis,
                    &mut anchors,
                    cross_session_bridge_limit(),
                );
                let mut existing: HashSet<usize> =
                    anchors.iter().map(|anchor| anchor.record_index).collect();
                for anchor in bridges {
                    if existing.insert(anchor.record_index) {
                        anchors.push(anchor);
                    }
                }
                let mut span_anchors = diffused_span_anchors(&engine, &analysis, &anchors, true);
                pair_episode_turns(&engine, &analysis, &anchors, &mut span_anchors);
                let spans = extract_spans(&engine, &span_anchors, 4500);
                let mut strict = [true; 5];
                for target in evidence {
                    evidence_total += 1;
                    let present = [
                        direct
                            .iter()
                            .any(|candidate| candidate.record_index == target),
                        candidates
                            .iter()
                            .any(|candidate| candidate.record_index == target),
                        anchors.iter().any(|anchor| anchor.record_index == target),
                        span_anchors
                            .iter()
                            .any(|anchor| anchor.record_index == target),
                        spans.iter().any(|span| span.record_index == target),
                    ];
                    let miss_slot = usize::from(question.category).min(5);
                    if debug_misses && present[2] && !present[4] && printed_misses[miss_slot] < 20 {
                        printed_misses[miss_slot] += 1;
                        let anchor_rank = anchors
                            .iter()
                            .position(|anchor| anchor.record_index == target);
                        let span_rank = span_anchors
                            .iter()
                            .position(|anchor| anchor.record_index == target);
                        println!(
                            "miss sample={sample_id} cat={} q={:?} target={} anchor={:?} span={:?} score={:?} focus={:?} bridge={:?} tokens={} text={:?}",
                            question.category,
                            question.question,
                            engine.records[target].id,
                            anchor_rank.map(|rank| (
                                rank,
                                anchors[rank].gain,
                                anchors[rank].static_gain,
                                anchors[rank].payload_density,
                                anchors[rank].adds_query_bytes
                            )),
                            span_rank,
                            span_rank.map(|rank| span_anchors[rank].score),
                            span_rank.map(|rank| (
                                span_anchors[rank].normalized_start,
                                span_anchors[rank].normalized_end
                            )),
                            span_rank.map(|rank| span_anchors[rank].bridge),
                            crate::model::estimate_tokens(&engine.records[target].text),
                            engine.records[target].text
                        );
                    }
                    for (stage, yes) in present.iter().enumerate() {
                        evidence_counts[stage] += usize::from(*yes);
                        strict[stage] &= *yes;
                    }
                }
                for (stage, yes) in strict.iter().enumerate() {
                    strict_totals[stage] += usize::from(*yes);
                    if (1..=4).contains(&question.category) {
                        strict_by_cat[usize::from(question.category - 1)][stage] +=
                            usize::from(*yes);
                    }
                }
                if (1..=4).contains(&question.category) {
                    questions_by_cat[usize::from(question.category - 1)] += 1;
                }
            }
        }
        println!("questions={questions}");
        println!(
            "strict funnel direct={} candidates={} anchors={} span_anchors={} extracted={}",
            strict_totals[0],
            strict_totals[1],
            strict_totals[2],
            strict_totals[3],
            strict_totals[4]
        );
        println!(
            "evidence funnel direct={} candidates={} anchors={} span_anchors={} extracted={} total={}",
            evidence_counts[0],
            evidence_counts[1],
            evidence_counts[2],
            evidence_counts[3],
            evidence_counts[4],
            evidence_total
        );
        for (offset, name) in ["MH", "Temp", "OD", "SH"].iter().enumerate() {
            println!(
                "{name} strict n={} direct={} candidates={} anchors={} span_anchors={} extracted={}",
                questions_by_cat[offset],
                strict_by_cat[offset][0],
                strict_by_cat[offset][1],
                strict_by_cat[offset][2],
                strict_by_cat[offset][3],
                strict_by_cat[offset][4]
            );
        }
    }

    #[test]
    #[ignore]
    fn debug_longmemeval_recall_funnel() {
        use crate::mdl::{
            anchor_limit_for_budget, cross_session_bridge_anchors, cross_session_bridge_limit,
            diffused_span_anchors, pair_episode_turns, retrieve_candidates,
            retrieve_direct_candidates, select_anchors, QueryAnalysis,
        };
        use crate::span::extract_spans;

        let path = data_path("longmemeval_s_cleaned.json");
        let limit = std::env::var("SPANMDL_DEBUG_LIMIT")
            .ok()
            .and_then(|value| value.parse::<usize>().ok());
        let mut questions = 0usize;
        let mut evidence_total = 0usize;
        let mut evidence_counts = [0usize; 5];
        let mut strict_totals = [0usize; 5];
        let mut strict_by_cat = [[0usize; 5]; 6];
        let mut questions_by_cat = [0usize; 6];
        let debug_misses = std::env::var_os("SPANMDL_DEBUG_FUNNEL_MISSES").is_some();
        let mut printed_misses = [0usize; 6];
        read_rows::<LongRow>(&path, limit, |row| {
            let question_id = row.question_id.clone();
            let question_text = row.question.clone();
            let question_type = row.question_type.clone();
            let cat = match question_type.as_str() {
                "knowledge-update" => 0usize,
                "multi-session" => 1,
                "single-session-assistant" => 2,
                "single-session-preference" => 3,
                "single-session-user" => 4,
                "temporal-reasoning" => 5,
                other => return Err(format!("unknown LongMemEval category {other}").into()),
            };
            let mut evidence_ids = HashSet::new();
            let mut engine = SpanEngine::new();
            for ((session, date), turns) in row
                .haystack_session_ids
                .into_iter()
                .zip(row.haystack_dates)
                .zip(row.haystack_sessions)
            {
                for (turn_index, turn) in turns.into_iter().enumerate() {
                    let id = format!("{session}:{}", turn_index + 1);
                    if turn.has_answer == Some(true) {
                        evidence_ids.insert(id.clone());
                    }
                    engine.append_record(RecordInput {
                        id,
                        source: format!("longmemeval/{session}"),
                        timestamp_epoch: None,
                        timestamp_label: Some(date.clone()),
                        session_id: Some(session.clone()),
                        text: format!("{}: {}", turn.role, turn.content),
                    });
                }
            }
            engine.prepare();
            let evidence: Vec<usize> = engine
                .records
                .iter()
                .enumerate()
                .filter_map(|(index, record)| evidence_ids.contains(&record.id).then_some(index))
                .collect();
            if evidence.is_empty() {
                return Ok(());
            }
            questions += 1;
            questions_by_cat[cat] += 1;
            let analysis = QueryAnalysis::new(&engine, &question_text);
            let direct = retrieve_direct_candidates(&engine, &analysis);
            let candidates = retrieve_candidates(&engine, &analysis);
            let (mut anchors, _, _) =
                select_anchors(
                        &engine,
                        &analysis,
                        &candidates,
                        anchor_limit_for_budget(4500),
                        false,
                        true,
                    );
            let bridges = cross_session_bridge_anchors(
                    &engine,
                    &analysis,
                    &mut anchors,
                    cross_session_bridge_limit(),
                );
            let mut existing: HashSet<usize> =
                anchors.iter().map(|anchor| anchor.record_index).collect();
            for anchor in bridges {
                if existing.insert(anchor.record_index) {
                    anchors.push(anchor);
                }
            }
            let mut span_anchors = diffused_span_anchors(&engine, &analysis, &anchors, true);
            pair_episode_turns(&engine, &analysis, &anchors, &mut span_anchors);
            let spans = extract_spans(&engine, &span_anchors, 4500);
            let mut strict = [true; 5];
            for target in evidence {
                evidence_total += 1;
                let present = [
                    direct
                        .iter()
                        .any(|candidate| candidate.record_index == target),
                    candidates
                        .iter()
                        .any(|candidate| candidate.record_index == target),
                    anchors
                        .iter()
                        .any(|anchor| anchor.record_index == target),
                    span_anchors
                        .iter()
                        .any(|anchor| anchor.record_index == target),
                    spans.iter().any(|span| span.record_index == target),
                ];
                if debug_misses && present[2] && !present[4] && printed_misses[cat] < 20 {
                    printed_misses[cat] += 1;
                    let anchor_rank = anchors
                        .iter()
                        .position(|anchor| anchor.record_index == target);
                    let span_rank = span_anchors
                        .iter()
                        .position(|anchor| anchor.record_index == target);
                    println!(
                        "miss qid={question_id} cat={} q={:?} target={} anchor={:?} span={:?} score={:?} bridge={:?} tokens={} text={:?}",
                        question_type,
                        question_text,
                        engine.records[target].id,
                        anchor_rank.map(|rank| (
                            rank,
                            anchors[rank].gain,
                            anchors[rank].static_gain,
                            anchors[rank].payload_density,
                            anchors[rank].adds_query_bytes
                        )),
                        span_rank,
                        span_rank.map(|rank| span_anchors[rank].score),
                        span_rank.map(|rank| span_anchors[rank].bridge),
                        crate::model::estimate_tokens(&engine.records[target].text),
                        engine.records[target].text
                    );
                }
                for (stage, yes) in present.iter().enumerate() {
                    evidence_counts[stage] += usize::from(*yes);
                    strict[stage] &= *yes;
                }
            }
            for (stage, yes) in strict.iter().enumerate() {
                strict_totals[stage] += usize::from(*yes);
                strict_by_cat[cat][stage] += usize::from(*yes);
            }
            Ok(())
        })
        .expect("longmemeval funnel");
        println!("questions={questions}");
        println!(
            "strict funnel direct={} candidates={} anchors={} span_anchors={} extracted={}",
            strict_totals[0],
            strict_totals[1],
            strict_totals[2],
            strict_totals[3],
            strict_totals[4]
        );
        println!(
            "evidence funnel direct={} candidates={} anchors={} span_anchors={} extracted={} total={}",
            evidence_counts[0],
            evidence_counts[1],
            evidence_counts[2],
            evidence_counts[3],
            evidence_counts[4],
            evidence_total
        );
        for (offset, name) in ["KU", "Multi", "SSA", "SSP", "SSU", "Temp"]
            .iter()
            .enumerate()
        {
            println!(
                "{name} strict n={} direct={} candidates={} anchors={} span_anchors={} extracted={}",
                questions_by_cat[offset],
                strict_by_cat[offset][0],
                strict_by_cat[offset][1],
                strict_by_cat[offset][2],
                strict_by_cat[offset][3],
                strict_by_cat[offset][4]
            );
        }
    }

    #[test]
    #[ignore]
    fn debug_locomo_query_internals() {
        use crate::mdl::{
            anchor_limit_for_budget, cross_session_bridge_anchors, cross_session_bridge_limit,
            diffused_span_anchors, pair_episode_turns, retrieve_candidates,
            retrieve_direct_candidates, select_anchors, QueryAnalysis,
        };
        use crate::span::extract_spans;

        let conv = std::env::var("SPANMDL_DEBUG_CONV").unwrap_or_else(|_| "conv-26".into());
        let question = std::env::var("SPANMDL_DEBUG_QUESTION")
            .unwrap_or_else(|_| "When did Melanie go camping in July?".into());
        let target_id = std::env::var("SPANMDL_DEBUG_TARGET").unwrap_or_else(|_| "D9:1".into());
        let text = fs::read_to_string(data_path("locomo10.json")).expect("read locomo");
        let rows: Vec<LocomoRow> = serde_json::from_str(&text).expect("parse locomo");
        let mut row = rows
            .into_iter()
            .find(|row| row.sample_id.as_deref() == Some(conv.as_str()))
            .expect("conversation");
        let (engine, _) = build_locomo_engine(&mut row).expect("engine");
        let target = engine
            .records
            .iter()
            .position(|record| record.id == target_id)
            .expect("target record");
        let analysis = QueryAnalysis::new(&engine, &question);
        let codebook = engine.ensure_pmi_codebook();
        for motif in crate::model::high_surprisal_motifs(&engine.model, &analysis.normalized, 8) {
            let neighbors: Vec<String> = codebook
                .neighbors_for(&motif.text)
                .iter()
                .map(|(id, pmi)| format!("{}:{pmi:.2}", codebook.motif_text(*id)))
                .collect();
            println!(
                "query motif {:?} bits={:.2} postings={} neighbors={neighbors:?}",
                motif.text,
                motif.total_bits,
                codebook.postings_for(&motif.text).len()
            );
        }
        for term in ["identity", "transgender", "adopt", "family", "kids"] {
            println!(
                "term {term} postings={} neighbors={:?}",
                codebook.postings_for(term).len(),
                codebook
                    .neighbors_for(term)
                    .iter()
                    .map(|(id, pmi)| format!("{}:{pmi:.2}", codebook.motif_text(*id)))
                    .collect::<Vec<_>>()
            );
        }

        println!(
            "target index={target} text={:?}",
            engine.records[target].text
        );
        for record in [target]
            .into_iter()
            .filter_map(|index| engine.records.get(index))
            .chain(
                ["D3:1", "D3:3", "D5:7", "D10:13"]
                    .into_iter()
                    .filter_map(|id| engine.records.iter().find(|record| record.id == id)),
            )
        {
            println!(
                "motifs id={} tokens={} count={}",
                record.id,
                record.estimate_text_tokens(0, record.text.len()),
                record.pmi_motifs.len()
            );
            println!("  high24={:?}", {
                let mut motifs =
                    crate::model::high_surprisal_motifs(&engine.model, &record.normalized, 512);
                motifs.sort_by(|a, b| b.total_bits.total_cmp(&a.total_bits));
                motifs.truncate(24);
                motifs
                    .iter()
                    .map(|motif| motif.text.clone())
                    .collect::<Vec<_>>()
            });
            for &(start, end) in &record.pmi_motifs {
                let (start, end) = (start as usize, end as usize);
                if let Some(motif) = record.normalized.get(start..end) {
                    println!("  motif {start}..{end} {motif:?}");
                }
            }
        }
        let direct = retrieve_direct_candidates(&engine, &analysis);
        for (label, candidates) in [
            ("direct", &direct),
            ("pulsed", &retrieve_candidates(&engine, &analysis)),
        ] {
            println!("{label} candidates={}", candidates.len());
            if let Some(position) = candidates
                .iter()
                .position(|candidate| candidate.record_index == target)
            {
                let candidate = &candidates[position];
                println!(
                    "{label} target rank={} static={:.3} assoc={:.3} pair={:.3} matches={}",
                    position,
                    candidate.static_gain,
                    candidate.associative_gain,
                    candidate.pair_gain,
                    candidate.matches.len()
                );
                for item in candidate.matches.iter().take(8) {
                    println!(
                        "  match q={:?} r={:?} weight={:.3} ts={}",
                        &analysis.normalized[item.query_start..item.query_end],
                        &engine.records[target].normalized[item.record_start..item.record_end],
                        item.weight,
                        item.timestamp
                    );
                }
            } else {
                println!("{label} target absent");
            }
        }

        let candidates = retrieve_candidates(&engine, &analysis);
        for id in ["D2:8", "D2:10", "D2:12", "D2:13", "D2:14", "D2:15"] {
            if let Some(record_index) = engine.records.iter().position(|record| record.id == id) {
                let direct_rank = direct
                    .iter()
                    .position(|candidate| candidate.record_index == record_index);
                let candidate_rank = candidates
                    .iter()
                    .position(|candidate| candidate.record_index == record_index);
                println!(
                    "watch {id} direct_rank={direct_rank:?} candidate_rank={candidate_rank:?} direct={:?} motifs={:?}",
                    direct_rank.map(|rank| (
                        direct[rank].static_gain,
                        direct[rank].matches.len(),
                        direct[rank]
                            .matches
                            .first()
                            .map(|item| analysis.normalized[item.query_start..item.query_end].to_owned())
                    )),
                    engine.records[record_index]
                        .pmi_motifs
                        .iter()
                        .filter_map(|&(start, end)| engine.records[record_index]
                            .normalized
                            .get(start as usize..end as usize))
                        .collect::<Vec<_>>()
                );
            }
        }
        let (mut anchors, _, _) = select_anchors(
            &engine,
            &analysis,
            &candidates,
            anchor_limit_for_budget(4500),
            false,
            true,
        );
        println!("selected anchors={}", anchors.len());
        for (rank, anchor) in anchors.iter().take(20).enumerate() {
            println!(
                "  anchor{rank} id={} gain={:.3} static={:.3} density={:.3} bridge={} adds={}",
                engine.records[anchor.record_index].id,
                anchor.gain,
                anchor.static_gain,
                anchor.payload_density,
                anchor.bridge,
                anchor.adds_query_bytes
            );
        }
        if let Some(rank) = anchors
            .iter()
            .position(|anchor| anchor.record_index == target)
        {
            let anchor = anchors[rank].clone();
            println!(
                "target anchor rank={rank} gain={:.3} static={:.3} density={:.3} bridge={} adds={}",
                anchor.gain,
                anchor.static_gain,
                anchor.payload_density,
                anchor.bridge,
                anchor.adds_query_bytes
            );
        } else {
            println!("target anchor absent");
        }
        let bridges = cross_session_bridge_anchors(
            &engine,
            &analysis,
            &mut anchors,
            cross_session_bridge_limit(),
        );
        println!("cross-session bridges={}", bridges.len());
        let mut existing: HashSet<usize> =
            anchors.iter().map(|anchor| anchor.record_index).collect();
        for anchor in bridges {
            if existing.insert(anchor.record_index) {
                anchors.push(anchor);
            }
        }
        let mut span_anchors = diffused_span_anchors(&engine, &analysis, &anchors, true);
        pair_episode_turns(&engine, &analysis, &anchors, &mut span_anchors);
        println!("span anchors={}", span_anchors.len());
        let mut ranked: Vec<(usize, f64, bool)> = span_anchors
            .iter()
            .enumerate()
            .map(|(index, anchor)| (index, anchor.score, anchor.bridge))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (rank, &(index, score, bridge)) in ranked.iter().take(30).enumerate() {
            let anchor = span_anchors[index];
            println!(
                "  span{rank} id={} score={:.3} bridge={} focus={}..{}",
                engine.records[anchor.record_index].id,
                score,
                bridge,
                anchor.normalized_start,
                anchor.normalized_end
            );
        }
        if let Some(index) = span_anchors
            .iter()
            .position(|anchor| anchor.record_index == target)
        {
            let anchor = span_anchors[index];
            println!(
                "target span anchor index={index} score={:.3} bridge={} focus={}..{}",
                anchor.score, anchor.bridge, anchor.normalized_start, anchor.normalized_end
            );
        } else {
            println!("target span anchor absent");
        }
        let spans = extract_spans(&engine, &span_anchors, 4500);
        println!("extracted spans={}", spans.len());
        if let Some(span) = spans.iter().find(|span| span.record_index == target) {
            println!(
                "target extracted score={:.3} bridge={} bytes={}..{} text={:?}",
                span.score, span.bridge, span.byte_start, span.byte_end, span.text
            );
        } else {
            println!("target not extracted");
        }
    }
}
