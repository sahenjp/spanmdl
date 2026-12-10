use crate::embed::{apply_embedding_fallback, EmbeddingConfig};
use crate::mdl::search;
use crate::model::{is_probably_binary, RecordInput, SpanEngine};
use crate::store::IndexStore;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Canonical key used only for overlap removal. The original path spelling is
/// still what gets indexed and reported, while this key makes `dir` plus
/// `dir/file`, `./` prefixes, redundant separators, and symlinks collapse to
/// one filesystem object in both direct ingest and persistent-index sync.
pub(crate) fn path_dedup_key(path: &Path) -> String {
    fs::canonicalize(path)
        .unwrap_or_else(|_| path.components().collect::<PathBuf>())
        .display()
        .to_string()
}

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

/// Records parsed out of one file, together with the UTF-8 payload size and
/// whether the file was rejected by the shared binary/UTF-8 rules.
pub struct FileRecords {
    pub records: Vec<RecordInput>,
    pub bytes: usize,
    pub skipped: bool,
}

pub fn is_jsonl_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("jsonl"))
}

/// Parse raw file bytes into indexable records. Directory ingest, the
/// persistent index store, and the MCP server all funnel through here so the
/// same file always yields byte-identical `RecordInput`s however it is reached.
pub fn records_from_bytes(display: &str, jsonl: bool, bytes: &[u8]) -> FileRecords {
    if is_probably_binary(bytes) {
        return FileRecords {
            records: Vec::new(),
            bytes: 0,
            skipped: true,
        };
    }
    let Ok(text) = std::str::from_utf8(bytes) else {
        return FileRecords {
            records: Vec::new(),
            bytes: 0,
            skipped: true,
        };
    };
    let mut records = Vec::new();
    if jsonl {
        for (index, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let body = text_from_json_line(line).unwrap_or_else(|| line.to_owned());
            records.push(RecordInput {
                id: format!("{display}#{}", index + 1),
                source: display.to_owned(),
                timestamp_epoch: None,
                timestamp_label: None,
                session_id: None,
                text: body,
            });
        }
    } else {
        records.push(RecordInput {
            id: display.to_owned(),
            source: display.to_owned(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: text.to_owned(),
        });
    }
    FileRecords {
        records,
        bytes: bytes.len(),
        skipped: false,
    }
}

pub fn ingest_file(
    engine: &mut SpanEngine,
    path: &Path,
    stats: &mut IngestStats,
) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let parsed = records_from_bytes(&path.display().to_string(), is_jsonl_path(path), &bytes);
    if parsed.skipped {
        stats.skipped += 1;
        return Ok(());
    }
    stats.files += 1;
    stats.bytes += parsed.bytes;
    for record in parsed.records {
        engine.append_record(record);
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
    let mut seen = BTreeSet::new();
    for path in paths {
        let mut files = Vec::new();
        collect_files(path, extra_skip, &mut files)?;
        files.sort();
        for file in files {
            if !seen.insert(path_dedup_key(&file)) {
                continue;
            }
            ingest_file(engine, &file, &mut stats)?;
        }
    }
    Ok(stats)
}

pub fn run_search(paths: &[PathBuf], query: &str, budget: usize, json: bool) -> Result<(), String> {
    run_search_with_embedding(paths, query, budget, json, None)
}

pub fn run_search_with_embedding(
    paths: &[PathBuf],
    query: &str,
    budget: usize,
    json: bool,
    embedding: Option<&EmbeddingConfig>,
) -> Result<(), String> {
    let started = Instant::now();
    let mut engine = SpanEngine::new();
    let stats = ingest_paths(&mut engine, paths)?;
    let indexed = started.elapsed();
    let query_started = Instant::now();
    let mut output = search(&engine, query, budget);
    if let Some(config) = embedding {
        apply_embedding_fallback(&engine, &mut output, config)?;
    }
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

/// Create or incrementally refresh a `.spanmdl` disk index and report exactly
/// what changed: which files were added, updated, removed, or skipped.
pub fn run_index(paths: &[PathBuf], out: &Path, json: bool) -> Result<(), String> {
    let started = Instant::now();
    let mut store = IndexStore::load_or_new(out)?;
    let stats = store.sync_paths(paths)?;
    store.save(out)?;
    let index_bytes = fs::metadata(out)
        .map(|metadata| metadata.len())
        .unwrap_or(0);
    if json {
        let wrapped = serde_json::json!({
            "index": out.display().to_string(),
            "index_bytes": index_bytes,
            "roots": store.roots,
            "sync": stats,
            "wall_ms": started.elapsed().as_secs_f64() * 1000.0,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&wrapped).map_err(|error| error.to_string())?
        );
    } else {
        println!(
            "[Index] {} bytes={index_bytes} added={} updated={} removed={} unchanged={} records={} elapsed_ms={:.3}",
            out.display(),
            stats.added,
            stats.updated,
            stats.removed,
            stats.unchanged,
            stats.total_records,
            stats.elapsed_ms
        );
    }
    Ok(())
}

/// Search a persisted `.spanmdl` index. `--sync` refreshes the tracked roots
/// first; untouched files are still skipped by `(size, mtime seconds, mtime
/// nanoseconds)` so a warm index never re-walks or re-reads unchanged content.
pub fn run_search_index(
    index_path: &Path,
    query: &str,
    budget: usize,
    json: bool,
    sync: bool,
) -> Result<(), String> {
    run_search_index_with_embedding(index_path, query, budget, json, sync, None)
}

pub fn run_search_index_with_embedding(
    index_path: &Path,
    query: &str,
    budget: usize,
    json: bool,
    sync: bool,
    embedding: Option<&EmbeddingConfig>,
) -> Result<(), String> {
    let mut store = IndexStore::load(index_path)?;
    let sync_stats = if sync {
        let roots: Vec<PathBuf> = store.roots.iter().map(PathBuf::from).collect();
        let stats = store.sync_paths(&roots)?;
        store.save(index_path)?;
        Some(stats)
    } else {
        None
    };
    let build_started = Instant::now();
    let engine = store.build_engine();
    let build_ms = build_started.elapsed().as_secs_f64() * 1000.0;
    let query_started = Instant::now();
    let mut output = search(&engine, query, budget);
    if let Some(config) = embedding {
        apply_embedding_fallback(&engine, &mut output, config)?;
    }
    let query_ms = query_started.elapsed().as_secs_f64() * 1000.0;
    if json {
        let mut wrapped = serde_json::json!({
            "index": index_path.display().to_string(),
            "index_ms": build_ms,
            "query_ms": query_ms,
            "result": output,
        });
        if let Some(stats) = sync_stats {
            wrapped["sync"] = serde_json::to_value(stats).unwrap_or(serde_json::Value::Null);
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&wrapped).map_err(|error| error.to_string())?
        );
    } else {
        print!("{}", output.rendered);
        if !output.rendered.ends_with('\n') {
            println!();
        }
        println!(
            "[Search] query_ms={query_ms:.3} index_ms={build_ms:.3} files={} records={} spans={} memory_estimate_mib={:.2}",
            store.manifest.len(),
            store.records.len(),
            output.spans.len(),
            engine.memory_estimate_bytes() as f64 / 1_048_576.0
        );
        if let Some(stats) = sync_stats {
            println!(
                "[Sync] added={} updated={} removed={} unchanged={} records={} elapsed_ms={:.3}",
                stats.added,
                stats.updated,
                stats.removed,
                stats.unchanged,
                stats.total_records,
                stats.elapsed_ms
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_dir(name: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("spanmdl-cli-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).expect("create fixture dir");
        directory
    }

    #[test]
    fn index_and_index_search_round_trip_through_the_cli() {
        let root = fixture_dir("cli");
        let index_dir = fixture_dir("cli-index");
        fs::write(
            root.join("ledger.txt"),
            "The bronze ledger records serial NX-4411 and nothing else.",
        )
        .expect("fixture");
        let index_path = index_dir.join("ledger.spanmdl");

        run_index(std::slice::from_ref(&root), &index_path, true).expect("index");
        assert!(index_path.exists());
        assert!(run_search_index(
            &index_path,
            "Which serial does the bronze ledger record?",
            500,
            true,
            false
        )
        .is_ok());

        fs::write(
            root.join("ledger.txt"),
            "The bronze ledger records serial NX-4411 plus a zebraxylophone appendix.",
        )
        .expect("edit fixture");
        assert!(run_search_index(&index_path, "zebraxylophone", 500, false, true).is_ok());
        let store = IndexStore::load(&index_path).expect("reload");
        assert_eq!(store.roots, vec![root.display().to_string()]);
        assert!(
            store
                .records
                .iter()
                .any(|record| record.text.contains("zebraxylophone")),
            "incremental sync did not update the stored records"
        );

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&index_dir);
    }

    #[test]
    fn directory_ingest_and_byte_parsing_share_one_rule_set() {
        let jsonl = "{\"text\":\"first line\"}\n\n{\"content\":\"second line\"}\n";
        let parsed = records_from_bytes("notes.jsonl", true, jsonl.as_bytes());
        assert!(!parsed.skipped);
        assert_eq!(parsed.bytes, jsonl.len());
        assert_eq!(parsed.records.len(), 2);
        assert_eq!(parsed.records[0].id, "notes.jsonl#1");
        assert_eq!(parsed.records[0].text, "first line");
        assert_eq!(parsed.records[1].text, "second line");

        let plain = records_from_bytes("notes.txt", false, b"single record");
        assert_eq!(plain.records.len(), 1);
        assert_eq!(plain.records[0].id, "notes.txt");
        assert!(records_from_bytes("blob.bin", false, &[0u8, 1, 2]).skipped);
    }
}
