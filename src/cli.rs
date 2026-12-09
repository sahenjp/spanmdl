use crate::mdl::search;
use crate::model::{is_probably_binary, RecordInput, SpanEngine};
use serde::Serialize;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Debug, Default, Serialize)]
pub struct IngestStats {
    pub files: usize,
    pub records: usize,
    pub bytes: usize,
    pub skipped: usize,
}

fn skipped_name(name: &str, extra_skip: &[&str]) -> bool {
    matches!(
        name,
        ".git" | "target" | "node_modules" | "__pycache__" | ".deps"
    ) || extra_skip.contains(&name)
}

pub fn collect_files(
    path: &Path,
    extra_skip: &[&str],
    out: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let metadata = fs::metadata(path).map_err(|error| format!("{}: {error}", path.display()))?;
    if metadata.is_file() {
        out.push(path.to_path_buf());
        return Ok(());
    }
    if !metadata.is_dir() {
        return Ok(());
    }
    let mut entries = Vec::new();
    for entry in fs::read_dir(path).map_err(|error| format!("{}: {error}", path.display()))? {
        let entry = entry.map_err(|error| format!("{}: {error}", path.display()))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if skipped_name(&name, extra_skip) {
            continue;
        }
        entries.push((name, entry.path()));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    for (_, child) in entries {
        collect_files(&child, extra_skip, out)?;
    }
    Ok(())
}

fn text_from_json_line(line: &str) -> Option<String> {
    let value = serde_json::from_str::<Value>(line).ok()?;
    match value {
        Value::String(text) => Some(text),
        Value::Object(mut object) => object
            .remove("text")
            .or_else(|| object.remove("content"))
            .or_else(|| object.remove("message"))
            .and_then(|value| value.as_str().map(str::to_owned)),
        _ => None,
    }
}

pub fn ingest_file(
    engine: &mut SpanEngine,
    path: &Path,
    stats: &mut IngestStats,
) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    if is_probably_binary(&bytes) {
        stats.skipped += 1;
        return Ok(());
    }
    let Ok(text) = String::from_utf8(bytes) else {
        stats.skipped += 1;
        return Ok(());
    };
    stats.files += 1;
    stats.bytes += text.len();
    let display = path.display().to_string();
    let jsonl = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("jsonl"));
    if jsonl {
        for (index, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let body = text_from_json_line(line).unwrap_or_else(|| line.to_owned());
            engine.append_record(RecordInput {
                id: format!("{display}#{}", index + 1),
                source: display.clone(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: None,
                text: body,
            });
            stats.records += 1;
        }
    } else {
        engine.append_record(RecordInput {
            id: display.clone(),
            source: display,
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text,
        });
        stats.records += 1;
    }
    Ok(())
}

pub fn ingest_paths(engine: &mut SpanEngine, paths: &[PathBuf]) -> Result<IngestStats, String> {
    ingest_paths_with_skip(engine, paths, &[])
}

pub fn ingest_paths_with_skip(
    engine: &mut SpanEngine,
    paths: &[PathBuf],
    extra_skip: &[&str],
) -> Result<IngestStats, String> {
    let mut stats = IngestStats::default();
    for path in paths {
        let mut files = Vec::new();
        collect_files(path, extra_skip, &mut files)?;
        files.sort();
        for file in files {
            ingest_file(engine, &file, &mut stats)?;
        }
    }
    Ok(stats)
}

pub fn run_search(paths: &[PathBuf], query: &str, budget: usize, json: bool) -> Result<(), String> {
    let started = Instant::now();
    let mut engine = SpanEngine::new();
    let stats = ingest_paths(&mut engine, paths)?;
    let indexed = started.elapsed();
    let query_started = Instant::now();
    let output = search(&engine, query, budget);
    let query_ms = query_started.elapsed().as_secs_f64() * 1000.0;
    if json {
        let wrapped = serde_json::json!({
            "ingest": stats,
            "index_ms": indexed.as_secs_f64() * 1000.0,
            "query_ms": query_ms,
            "result": output,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&wrapped).map_err(|e| e.to_string())?
        );
    } else {
        print!("{}", output.rendered);
        if !output.rendered.ends_with('\n') {
            println!();
        }
        println!(
            "[Search] query_ms={query_ms:.3} index_ms={:.3} files={} records={} skipped={} memory_estimate_mib={:.2}",
            indexed.as_secs_f64() * 1000.0,
            stats.files,
            stats.records,
            stats.skipped,
            engine.memory_estimate_bytes() as f64 / 1_048_576.0
        );
    }
    Ok(())
}
