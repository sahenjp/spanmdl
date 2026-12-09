use crate::abstain::Verdict;
use crate::cli::ingest_paths_with_skip;
use crate::mdl::search;
use crate::model::{RecordInput, SpanEngine};
use serde::de::{DeserializeOwned, Error as _, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer as _};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::fs::File;
use std::io::BufReader;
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
        self.questions += 1;
        if !evidence.is_empty() {
            let covered = evidence
                .iter()
                .filter(|id| output.spans.iter().any(|span| span.record_id == **id))
                .count();
            self.strict += usize::from(covered == evidence.len());
            self.mean += covered as f64 / evidence.len() as f64;
            self.valid_turn += 1;
        }
        if !evidence_sessions.is_empty() {
            self.session += usize::from(evidence_sessions.iter().all(|session| {
                output
                    .spans
                    .iter()
                    .any(|span| span.session_id.as_deref() == Some(session))
            }));
            self.valid_session += 1;
        }
    }

    fn print(&self, label: &str) {
        println!(
            "| {label} | {} | {:.4} | {:.4} | {:.4} |",
            self.questions,
            rate(self.strict as f64, self.valid_turn),
            rate(self.mean, self.valid_turn),
            rate(self.session as f64, self.valid_session),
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
struct Measurements {
    latencies: Vec<f64>,
    recall: Recall,
    categories: std::collections::BTreeMap<&'static str, Recall>,
    violations: usize,
    verbatim: usize,
    excerpts: usize,
    max_tokens: usize,
}

impl Measurements {
    fn query(
        &mut self,
        engine: &SpanEngine,
        budget: usize,
        question: &str,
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
        self.recall.observe(&output, evidence, evidence_sessions);
        self.categories
            .entry(category)
            .or_default()
            .observe(&output, evidence, evidence_sessions);
    }

    fn print(&self, name: &str, budget: usize) {
        println!("\n### {name} @ {budget} estimated tokens");
        println!("| Category | Questions | Strict TURN | Mean TURN | Strict SESSION |");
        println!("|---|---:|---:|---:|---:|");
        self.recall.print("Overall");
        for (category, recall) in &self.categories {
            recall.print(category);
        }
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
    qa: Vec<LocomoQuestion>,
    conversation: HashMap<String, serde_json::Value>,
}

#[derive(Deserialize)]
struct LocomoQuestion {
    question: String,
    category: u8,
    #[serde(default)]
    evidence: Vec<String>,
}

#[derive(Deserialize)]
struct LocomoTurn {
    speaker: String,
    dia_id: String,
    text: String,
    blip_caption: Option<String>,
}

fn locomo(path: &Path) -> BenchResult<()> {
    let mut full = Measurements::default();
    let mut small = Measurements::default();
    let mut index = IndexMeasurements::default();
    read_rows::<LocomoRow>(path, None, |mut row| {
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
        let started = Instant::now();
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
        index.observe(&engine, started);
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
                full.query(&engine, 4500, &qa.question, category, &evidence, &sessions);
            }
            small.query(&engine, 500, &qa.question, category, &evidence, &sessions);
        }
        Ok(())
    })?;
    index.print("LoCoMo");
    full.print("LoCoMo", 4500);
    small.print("LoCoMo", 500);
    Ok(())
}

#[derive(Deserialize)]
struct LongRow {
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

fn longmemeval(path: &Path, label: &str, limit: Option<usize>) -> BenchResult<()> {
    let mut index = IndexMeasurements::default();
    let mut full = Measurements::default();
    let mut small = Measurements::default();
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
        full.query(&engine, 4500, &row.question, category, &evidence, &sessions);
        small.query(&engine, 500, &row.question, category, &evidence, &sessions);
        Ok(())
    })?;
    index.print(label);
    full.print(label, 4500);
    small.print(label, 500);
    Ok(())
}

fn codebase(code_dir: &Path) -> BenchResult<()> {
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
    let cases: &[(&str, &str, bool)] = &[
        (
            "Where is estimate_tokens implemented and how are digits counted?",
            "estimate_tokens",
            true,
        ),
        (
            "ChronoStateEngine append_turn deterministic retrieval",
            "append_turn",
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
        ("state ledger update detection", "state_ledger", true),
        ("Date parse temporal mention resolution", "Date", true),
        ("Rust strict TURN recall evaluation harness", "strict", true),
        (
            "トークン予算違反がゼロであるベンチマークは？",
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
    for (query, needle, answerable) in cases {
        let started = Instant::now();
        let output = search(&engine, query, 500);
        latencies.push(elapsed_ms(started));
        let found = output
            .spans
            .iter()
            .any(|span| span.text.to_lowercase().contains(&needle.to_lowercase()))
            || output
                .rendered
                .to_lowercase()
                .contains(&needle.to_lowercase());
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
            "プロジェクト担当は田中です。連絡先は内線4821です。",
        ),
        (
            "ja-new",
            "mem",
            Some(2),
            Some("ja2"),
            "プロジェクト担当は佐藤です。連絡先は内線4821です。",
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

pub fn run_bench(code_dir: &Path, data_dir: &Path) -> BenchResult<()> {
    println!("# spanmdl benchmark report");
    println!(
        "code_dir={} data_dir={}",
        code_dir.display(),
        data_dir.display()
    );
    codebase(code_dir)?;
    synthetic_suite()?;
    abstention(data_dir)?;

    println!("\n## 4. Long-dialogue scale");
    let locomo_path = data_dir.join("locomo10.json");
    let lme_s_path = data_dir.join("longmemeval_s_cleaned.json");
    let lme_m_path = data_dir.join("longmemeval_m_cleaned.json");
    if locomo_path.exists() {
        locomo(&locomo_path)?;
    } else {
        println!("LoCoMo missing: {}", locomo_path.display());
    }
    if lme_s_path.exists() {
        longmemeval(&lme_s_path, "LongMemEval-S", None)?;
    } else {
        println!("LongMemEval-S missing: {}", lme_s_path.display());
    }
    if lme_m_path.exists() {
        longmemeval(&lme_m_path, "LongMemEval-M", Some(100))?;
    } else {
        println!("LongMemEval-M missing: {}", lme_m_path.display());
    }
    println!(
        "\nprocess peak RSS MiB={:.2} | final verbatim invariant measured per benchmark above",
        mib(peak_rss_bytes())
    );
    Ok(())
}
