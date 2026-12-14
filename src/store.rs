use crate::cli::{collect_files, is_jsonl_path, path_dedup_key, records_from_bytes};
use crate::model::{mix64, RecordInput, SpanEngine};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::hash::{BuildHasher, RandomState};
use std::io::{BufRead, BufReader, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};

/// On-disk index layout version. Loading any other version is an error rather
/// than a guess: a stale file must be rebuilt, never silently reinterpreted.
pub const INDEX_FORMAT_VERSION: u32 = 1;

/// Deterministic 64-bit content digest (FNV-1a avalanche-mixed). No hashing
/// crate, no randomized seed: the same bytes always produce the same digest on
/// every platform and every run.
pub fn content_hash(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    mix64(hash)
}

/// What the manifest remembers about one indexed file.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileEntry {
    pub size_bytes: u64,
    pub mtime_secs: u64,
    #[serde(default)]
    pub mtime_nanos: u32,
    pub content_hash: u64,
}

/// Per-sync bookkeeping, printed by the CLI and returned by the MCP tool.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct SyncStats {
    pub added: usize,
    pub updated: usize,
    pub removed: usize,
    pub unchanged: usize,
    pub total_records: usize,
    pub elapsed_ms: f64,
}

/// A serializable disk index: the roots it tracks, the `(size, mtime seconds,
/// mtime nanoseconds, hash)` manifest used to skip unchanged files, and the
/// flat record list the engine is rebuilt from.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IndexStore {
    pub format_version: u32,
    pub roots: Vec<String>,
    pub manifest: BTreeMap<String, FileEntry>,
    pub records: Vec<RecordInput>,
}

impl Default for IndexStore {
    fn default() -> Self {
        Self {
            format_version: INDEX_FORMAT_VERSION,
            roots: Vec::new(),
            manifest: BTreeMap::new(),
            records: Vec::new(),
        }
    }
}

fn mtime_parts(metadata: &fs::Metadata) -> (u64, u32) {
    metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| (duration.as_secs(), duration.subsec_nanos()))
        .unwrap_or((0, 0))
}

/// Sibling scratch path for the atomic rename. Kept next to the target so the
/// rename stays inside one filesystem.
fn temporary_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".{}.tmp", std::process::id()));
    path.with_file_name(name)
}

fn sync_parent_dir(path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::File::open(parent)
            .and_then(|dir| dir.sync_all())
            .map_err(|error| format!("{}: {error}", parent.display()))?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

pub fn wal_path_for(index_path: &Path) -> PathBuf {
    let mut path = index_path.as_os_str().to_os_string();
    path.push(".wal");
    PathBuf::from(path)
}

#[derive(Serialize, Deserialize)]
struct Snapshot<T> {
    #[serde(flatten)]
    store: T,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wal_checkpoint: Option<WalCheckpoint>,
}

#[derive(Serialize, Deserialize)]
struct WalCheckpoint {
    generation: Option<u64>,
    bytes: u64,
}

// A generation belongs to a WAL file, not to the record contents. Old JSONL
// files have no generation. Every newly created WAL gets a fresh one.
fn wal_generation(first_line: &[u8]) -> Option<u64> {
    #[derive(Deserialize)]
    struct Header {
        wal_generation: u64,
    }
    serde_json::from_slice::<Header>(first_line)
        .ok()
        .map(|h| h.wal_generation)
}

// Both checkpointing and append must agree on the position immediately
// after the last complete record, even if a crash tore the final write.
fn wal_end(mut file: &fs::File, path: &Path) -> std::io::Result<(u64, bool)> {
    let len = file.metadata()?.len();
    if len == 0 {
        return Ok((0, false));
    }
    file.seek(SeekFrom::End(-1))?;
    let mut last = [0];
    file.read_exact(&mut last)?;
    if last[0] == b'\n' {
        return Ok((len, false));
    }
    let bytes = fs::read(path)?;
    let start = bytes.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
    if serde_json::from_slice::<RecordInput>(&bytes[start..]).is_ok() {
        Ok((len, true))
    } else {
        Ok((start as u64, false))
    }
}

fn checkpoint(path: &Path) -> std::io::Result<Option<WalCheckpoint>> {
    let file = match fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let (bytes, _) = wal_end(&file, path)?;
    (&file).rewind()?;
    let mut first = Vec::new();
    BufReader::new(file).read_until(b'\n', &mut first)?;
    Ok(Some(WalCheckpoint {
        generation: wal_generation(&first),
        bytes,
    }))
}

impl IndexStore {
    pub fn load_or_new(path: &Path) -> Result<Self, String> {
        if path.exists() {
            Self::load(path)
        } else {
            let mut store = Self::default();
            store.replay_wal(path, None)?;
            Ok(store)
        }
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
        let Snapshot {
            mut store,
            wal_checkpoint,
        }: Snapshot<Self> = serde_json::from_slice(&bytes)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        if store.format_version != INDEX_FORMAT_VERSION {
            return Err(format!(
                "{}: unsupported index format version {}",
                path.display(),
                store.format_version
            ));
        }
        store.replay_wal(path, wal_checkpoint)?;
        Ok(store)
    }

    fn replay_wal(
        &mut self,
        index_path: &Path,
        checkpoint: Option<WalCheckpoint>,
    ) -> Result<(), String> {
        let wal_path = wal_path_for(index_path);
        let bytes = match fs::read(&wal_path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(format!("{}: {error}", wal_path.display())),
        };
        let mut bytes = bytes.as_slice();
        if let Some(mark) = checkpoint {
            let first = bytes.split(|b| *b == b'\n').next().unwrap_or_default();
            if mark.generation == wal_generation(first) {
                bytes = &bytes[mark.bytes.min(bytes.len() as u64) as usize..];
            }
        }
        let mut offset = 0usize;
        for (index, line) in bytes.split(|byte| *byte == b'\n').enumerate() {
            offset += line.len() + 1;
            if line.is_empty() {
                continue;
            }
            match serde_json::from_slice::<RecordInput>(line) {
                Ok(record) => self.records.push(record),
                Err(_) if offset >= bytes.len() => {
                    break;
                }
                Err(error) => {
                    return Err(format!(
                        "{}: invalid WAL JSON on line {}: {error}",
                        wal_path.display(),
                        index + 1
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn append_wal(index_path: &Path, record: &RecordInput) -> Result<(), String> {
        if let Some(parent) = index_path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
        }
        let wal_path = wal_path_for(index_path);
        let wal_existed = wal_path.exists();
        let mut file = fs::OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(&wal_path)
            .map_err(|error| format!("{}: {error}", wal_path.display()))?;
        let len = wal_end(&file, &wal_path)
            .and_then(|(len, needs_separator)| {
                if needs_separator {
                    file.write_all(b"\n")?;
                } else if len < file.metadata()?.len() {
                    file.set_len(len)?;
                }
                Ok(len)
            })
            .map_err(|error| format!("{}: {error}", wal_path.display()))?;
        #[derive(Serialize)]
        struct FirstRecord<'a> {
            wal_generation: u64,
            #[serde(flatten)]
            record: &'a RecordInput,
        }
        let mut line = if len == 0 {
            serde_json::to_string(&FirstRecord {
                wal_generation: RandomState::new().hash_one(index_path),
                record,
            })
        } else {
            serde_json::to_string(record)
        }
        .map_err(|error| error.to_string())?;
        line.push('\n');
        file.write_all(line.as_bytes())
            .and_then(|()| file.sync_data())
            .map_err(|error| format!("{}: {error}", wal_path.display()))?;
        if !wal_existed || len == 0 {
            sync_parent_dir(&wal_path)?;
        }
        Ok(())
    }

    /// Write through a temporary sibling and `rename` over the target, so an
    /// interrupted save leaves the previous index intact.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let wal_path = wal_path_for(path);
        let wal_checkpoint =
            checkpoint(&wal_path).map_err(|error| format!("{}: {error}", wal_path.display()))?;
        let bytes = serde_json::to_vec(&Snapshot {
            store: self,
            wal_checkpoint,
        })
        .map_err(|error| error.to_string())?;
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
        }
        let temporary = temporary_path(path);
        let write_result = (|| -> std::io::Result<()> {
            let mut file = fs::File::create(&temporary)?;
            file.write_all(&bytes)?;
            file.sync_all()
        })();
        if let Err(error) = write_result {
            let _ = fs::remove_file(&temporary);
            return Err(format!("{}: {error}", temporary.display()));
        }
        if let Err(error) = fs::rename(&temporary, path) {
            let _ = fs::remove_file(&temporary);
            return Err(format!("{}: {error}", path.display()));
        }
        sync_parent_dir(path)?;
        match fs::remove_file(&wal_path) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
            Err(error) => Err(format!("{}: {error}", wal_path.display())),
        }
    }

    /// Walk `paths` and bring the manifest and record list up to date, touching
    /// only files whose `(size_bytes, mtime_secs, mtime_nanos)` changed. Records
    /// belonging to no tracked file (for example ones appended over MCP) survive.
    pub fn sync_paths(&mut self, paths: &[PathBuf]) -> Result<SyncStats, String> {
        let started = Instant::now();
        if paths.is_empty() {
            return Ok(SyncStats {
                total_records: self.records.len(),
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                ..SyncStats::default()
            });
        }
        let known_root_keys: BTreeSet<String> = self
            .roots
            .iter()
            .map(|root| path_dedup_key(Path::new(root)))
            .collect();
        for path in paths {
            let display = path.display().to_string();
            if !self.roots.contains(&display) {
                self.roots.push(display);
            }
        }

        // Records whose `source` is not a tracked file are not part of any
        // walk and are carried over untouched.
        let tracked: BTreeSet<&str> = self.manifest.keys().map(String::as_str).collect();
        let untracked: Vec<RecordInput> = self
            .records
            .iter()
            .filter(|record| !tracked.contains(record.source.as_str()))
            .cloned()
            .collect();
        let mut existing: BTreeMap<String, Vec<RecordInput>> = BTreeMap::new();
        for record in &self.records {
            existing
                .entry(record.source.clone())
                .or_default()
                .push(record.clone());
        }

        let mut stats = SyncStats::default();
        let mut manifest: BTreeMap<String, FileEntry> = BTreeMap::new();
        let mut records: Vec<RecordInput> = Vec::new();
        let mut seen: BTreeSet<String> = BTreeSet::new();
        for path in paths {
            let mut files = Vec::new();
            match fs::metadata(path) {
                Ok(_) => collect_files(path, &[], &mut files)?,
                Err(error)
                    if error.kind() == ErrorKind::NotFound
                        && (known_root_keys.contains(&path_dedup_key(path))
                            || self
                                .manifest
                                .keys()
                                .any(|tracked| Path::new(tracked).starts_with(path))) => {}
                Err(error) => return Err(format!("{}: {error}", path.display())),
            }
            files.sort();
            for file in files {
                let display = file.display().to_string();
                if !seen.insert(path_dedup_key(&file)) {
                    continue;
                }
                let metadata =
                    fs::metadata(&file).map_err(|error| format!("{}: {error}", file.display()))?;
                let size_bytes = metadata.len();
                let (mtime_secs, mtime_nanos) = mtime_parts(&metadata);
                if let Some(previous) = self.manifest.get(&display) {
                    if previous.size_bytes == size_bytes
                        && previous.mtime_secs == mtime_secs
                        && previous.mtime_nanos == mtime_nanos
                    {
                        stats.unchanged += 1;
                        manifest.insert(display.clone(), previous.clone());
                        records.extend(existing.remove(display.as_str()).unwrap_or_default());
                        continue;
                    }
                }
                let bytes =
                    fs::read(&file).map_err(|error| format!("{}: {error}", file.display()))?;
                let hash = content_hash(&bytes);
                if let Some(previous) = self.manifest.get(&display) {
                    if previous.content_hash == hash {
                        // Rewritten with identical bytes (touch/replace): keep
                        // the records, refresh the timestamps.
                        stats.unchanged += 1;
                        manifest.insert(
                            display.clone(),
                            FileEntry {
                                size_bytes,
                                mtime_secs,
                                mtime_nanos,
                                content_hash: hash,
                            },
                        );
                        records.extend(existing.remove(display.as_str()).unwrap_or_default());
                        continue;
                    }
                    stats.updated += 1;
                } else {
                    stats.added += 1;
                }
                let parsed = records_from_bytes(&display, is_jsonl_path(&file), &bytes);
                records.extend(parsed.records);
                manifest.insert(
                    display,
                    FileEntry {
                        size_bytes,
                        mtime_secs,
                        mtime_nanos,
                        content_hash: hash,
                    },
                );
            }
        }

        // Prune entries deleted from the synced roots; entries tracked by roots
        // outside this call stay indexed.
        for (path, entry) in &self.manifest {
            if manifest.contains_key(path) {
                continue;
            }
            if paths.iter().any(|root| Path::new(path).starts_with(root)) {
                stats.removed += 1;
            } else {
                manifest.insert(path.clone(), entry.clone());
                records.extend(existing.remove(path.as_str()).unwrap_or_default());
            }
        }
        records.extend(untracked);

        self.manifest = manifest;
        self.records = records;
        stats.total_records = self.records.len();
        stats.elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(stats)
    }

    /// Rebuild the engine from the stored records in manifest order and finish
    /// corpus preparation eagerly, so search output is bit-identical to a fresh
    /// directory ingest.
    pub fn build_engine(&self) -> SpanEngine {
        let mut engine = SpanEngine::new();
        engine.append_batch(self.records.iter().cloned());
        engine.prepare();
        engine
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::ingest_paths;
    use crate::mdl::search;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(name: &str) -> Self {
            let base =
                std::env::temp_dir().join(format!("spanmdl-store-{}-{name}", std::process::id()));
            let _ = fs::remove_dir_all(&base);
            fs::create_dir_all(&base).expect("create temp dir");
            Self { path: base }
        }

        fn path(&self) -> &Path {
            &self.path
        }

        fn write(&self, name: &str, contents: &str) -> PathBuf {
            let path = self.path.join(name);
            fs::write(&path, contents).expect("write fixture");
            path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn span_signature(output: &crate::mdl::SearchOutput) -> Vec<(String, usize, usize, String)> {
        output
            .spans
            .iter()
            .map(|span| {
                (
                    span.record_id.clone(),
                    span.byte_start,
                    span.byte_end,
                    span.text.clone(),
                )
            })
            .collect()
    }

    #[test]
    fn save_load_round_trip_is_bit_identical_to_fresh_ingest() {
        let dir = TempDir::new("roundtrip");
        dir.write(
            "alpha.txt",
            "Alice keeps her Zebraxylophone serial QX-9317 in the blue box.\n",
        );
        dir.write(
            "beta.jsonl",
            "{\"text\":\"The bronze ledger mentions NX-4411 twice.\"}\n\
             {\"content\":\"A second line without that token.\"}\n",
        );
        // The index lives outside the tracked root so it never indexes itself.
        let index_dir = TempDir::new("roundtrip-index");
        let index_path = index_dir.path().join("index.spanmdl");

        let mut store = IndexStore::default();
        let stats = store
            .sync_paths(&[dir.path().to_path_buf()])
            .expect("initial sync");
        assert_eq!(stats.added, 2);
        assert_eq!(stats.unchanged, 0);
        assert_eq!(stats.updated, 0);
        assert_eq!(stats.total_records, 3);
        store.save(&index_path).expect("save");
        assert!(
            !temporary_path(&index_path).exists(),
            "temporary save file leaked"
        );

        let loaded = IndexStore::load(&index_path).expect("load");
        assert_eq!(loaded.format_version, INDEX_FORMAT_VERSION);
        assert_eq!(
            serde_json::to_string(&loaded.records).expect("records json"),
            serde_json::to_string(&store.records).expect("records json")
        );

        let mut fresh = SpanEngine::new();
        ingest_paths(&mut fresh, &[dir.path().to_path_buf()]).expect("fresh ingest");

        for (query, budget) in [
            ("Where is the Zebraxylophone serial QX-9317?", 500usize),
            ("Where is the Zebraxylophone serial QX-9317?", 4500usize),
            ("Which record mentions the bronze ledger NX-4411?", 500),
        ] {
            let stored_output = search(&loaded.build_engine(), query, budget);
            let fresh_output = search(&fresh, query, budget);
            assert_eq!(stored_output.rendered, fresh_output.rendered);
            assert_eq!(stored_output.verdict, fresh_output.verdict);
            assert_eq!(
                stored_output.confidence.to_bits(),
                fresh_output.confidence.to_bits()
            );
            assert_eq!(
                span_signature(&stored_output),
                span_signature(&fresh_output)
            );
            assert_eq!(
                stored_output.estimated_tokens,
                fresh_output.estimated_tokens
            );
        }
    }

    #[test]
    fn incremental_sync_skips_untouched_files_and_tracks_edits() {
        let dir = TempDir::new("incremental");
        let root = dir.path().to_path_buf();
        let alpha = dir.write("alpha.txt", "phase one ordinary ledger entry");
        dir.write("beta.txt", "second file without the rare token");

        let mut store = IndexStore::default();
        let first = store
            .sync_paths(std::slice::from_ref(&root))
            .expect("first sync");
        assert_eq!(
            (first.added, first.updated, first.removed, first.unchanged),
            (2, 0, 0, 0)
        );

        let second = store
            .sync_paths(std::slice::from_ref(&root))
            .expect("second sync");
        assert_eq!(
            (
                second.added,
                second.updated,
                second.removed,
                second.unchanged
            ),
            (0, 0, 0, 2),
            "unchanged files were not skipped"
        );

        let before = search(&store.build_engine(), "zebraxylophone", 500);
        assert!(
            before.spans.is_empty(),
            "stale edit was already searchable: {:?}",
            before.spans
        );

        fs::write(&alpha, "phase two expanded zebraxylophone ledger entry").expect("edit file");
        let third = store
            .sync_paths(std::slice::from_ref(&root))
            .expect("third sync");
        assert_eq!(
            (third.added, third.updated, third.removed, third.unchanged),
            (0, 1, 0, 1)
        );
        let after = search(&store.build_engine(), "zebraxylophone", 500);
        assert!(
            after.rendered.contains("zebraxylophone"),
            "edited content was not searchable: {}",
            after.rendered
        );

        fs::remove_file(root.join("beta.txt")).expect("delete file");
        let fourth = store
            .sync_paths(std::slice::from_ref(&root))
            .expect("fourth sync");
        assert_eq!(
            (
                fourth.added,
                fourth.updated,
                fourth.removed,
                fourth.unchanged
            ),
            (0, 0, 1, 1)
        );
        assert_eq!(fourth.total_records, 1);
        assert!(
            !store
                .records
                .iter()
                .any(|record| record.source.ends_with("beta.txt")),
            "deleted file kept its records: {:?}",
            store.records
        );
    }

    #[test]
    fn subsecond_same_size_edit_is_detected() {
        let dir = TempDir::new("subsecond-edit");
        let file = dir.write("alpha.txt", "alpha fixed-size ledger A");
        let set_time = |nanos: u32| {
            let opened = fs::OpenOptions::new()
                .write(true)
                .open(&file)
                .expect("open fixture");
            opened
                .set_modified(UNIX_EPOCH + std::time::Duration::new(1_700_000_000, nanos))
                .expect("set fixture mtime");
        };
        set_time(100_000_000);

        let mut store = IndexStore::default();
        let first = store
            .sync_paths(std::slice::from_ref(&file))
            .expect("first sync");
        assert_eq!(first.added, 1);

        fs::write(&file, "alpha fixed-size ledger B").expect("same-size edit");
        set_time(200_000_000);
        let second = store
            .sync_paths(std::slice::from_ref(&file))
            .expect("second sync");
        assert_eq!(
            (
                second.added,
                second.updated,
                second.removed,
                second.unchanged
            ),
            (0, 1, 0, 0),
            "same-size edit within one second was skipped"
        );
    }

    #[test]
    fn deleting_a_directly_tracked_file_root_prunes_it_cleanly() {
        let dir = TempDir::new("deleted-file-root");
        let file = dir.write("single.txt", "single directly indexed ledger");

        let mut store = IndexStore::default();
        let first = store
            .sync_paths(std::slice::from_ref(&file))
            .expect("first sync");
        assert_eq!(first.added, 1);
        assert_eq!(store.records.len(), 1);

        fs::remove_file(&file).expect("delete tracked root");
        let second = store
            .sync_paths(std::slice::from_ref(&file))
            .expect("deleted root sync");
        assert_eq!(
            (
                second.added,
                second.updated,
                second.removed,
                second.unchanged
            ),
            (0, 0, 1, 0)
        );
        assert!(store.records.is_empty());
        assert!(store.manifest.is_empty());
    }

    #[test]
    fn an_untracked_missing_root_still_errors() {
        let dir = TempDir::new("missing-never-tracked");
        let missing = dir.path().join("never-indexed.txt");
        let mut store = IndexStore::default();
        assert!(
            store.sync_paths(std::slice::from_ref(&missing)).is_err(),
            "a new missing input path was silently accepted"
        );
    }

    #[test]
    fn overlapping_directory_and_file_inputs_are_deduplicated_identically() {
        let dir = TempDir::new("overlap");
        let root = dir.path().to_path_buf();
        let file = dir.write(
            "ledger.txt",
            "The overlapping ledger keeps serial overlap-token-731.",
        );
        let paths = vec![root, file];

        let mut fresh = SpanEngine::new();
        let ingest = ingest_paths(&mut fresh, &paths).expect("fresh ingest");
        assert_eq!(ingest.files, 1, "overlapping input file was ingested twice");
        assert_eq!(fresh.records.len(), 1);

        let mut store = IndexStore::default();
        let sync = store.sync_paths(&paths).expect("store sync");
        assert_eq!(sync.added, 1);
        assert_eq!(store.manifest.len(), 1);
        assert_eq!(store.records.len(), 1);
        assert_eq!(store.records[0].id, fresh.records[0].id);
        assert_eq!(store.records[0].source, fresh.records[0].source);
        assert_eq!(store.records[0].text, fresh.records[0].text);

        for budget in [500usize, 4500usize] {
            let fresh_output = search(&fresh, "Where is overlap-token-731?", budget);
            let stored_output =
                search(&store.build_engine(), "Where is overlap-token-731?", budget);
            assert_eq!(
                serde_json::to_string(&stored_output).expect("stored output json"),
                serde_json::to_string(&fresh_output).expect("fresh output json"),
                "overlapping inputs produced different search output at budget {budget}"
            );
        }
    }

    #[test]
    fn binary_and_non_utf8_files_are_tracked_without_records() {
        let dir = TempDir::new("skips");
        let root = dir.path().to_path_buf();
        dir.write("plain.txt", "readable ledger text");
        fs::write(dir.path().join("blob.bin"), [0u8, 1, 2, 3, 4]).expect("binary fixture");
        fs::write(dir.path().join("broken.txt"), [0xffu8, 0xfe, 0xfd]).expect("utf8 fixture");

        let mut store = IndexStore::default();
        let first = store
            .sync_paths(std::slice::from_ref(&root))
            .expect("first sync");
        assert_eq!(first.added, 3);
        assert_eq!(first.total_records, 1);

        let second = store
            .sync_paths(std::slice::from_ref(&root))
            .expect("second sync");
        assert_eq!(
            (
                second.added,
                second.updated,
                second.removed,
                second.unchanged
            ),
            (0, 0, 0, 3)
        );
        assert_eq!(store.manifest.len(), 3);
        assert_eq!(store.records.len(), 1);
    }

    #[test]
    fn load_rejects_a_foreign_format_version() {
        let dir = TempDir::new("version");
        let index_path = dir.path().join("index.spanmdl");
        fs::write(
            &index_path,
            "{\"format_version\":99,\"roots\":[],\"manifest\":{},\"records\":[]}",
        )
        .expect("write index");
        let error = IndexStore::load(&index_path).expect_err("version mismatch must fail");
        assert!(error.contains("unsupported index format version"));
    }

    #[test]
    fn checkpoint_skips_only_compacted_prefix_even_for_identical_records() {
        for legacy in [true, false] {
            let dir = TempDir::new("wal-checkpoint");
            let path = dir.path().join("index.spanmdl");
            let wal = wal_path_for(&path);
            let record: RecordInput =
                serde_json::from_str(r#"{"id":"x","source":"s","text":"same"}"#).unwrap();
            fs::write(&path, serde_json::to_vec(&IndexStore::default()).unwrap()).unwrap();
            if legacy {
                fs::write(
                    &wal,
                    format!("{}\n", serde_json::to_string(&record).unwrap()),
                )
                .unwrap();
            } else {
                IndexStore::append_wal(&path, &record).unwrap();
            }
            let stale = fs::read(&wal).unwrap();
            IndexStore::load(&path).unwrap().save(&path).unwrap();
            fs::write(&wal, stale).unwrap(); // crash between rename and unlink
            assert_eq!(IndexStore::load(&path).unwrap().records.len(), 1);
            IndexStore::append_wal(&path, &record).unwrap();
            let recovered = IndexStore::load(&path).unwrap();
            assert_eq!(recovered.records.len(), 2);
            recovered.save(&path).unwrap();
            IndexStore::append_wal(&path, &record).unwrap();
            assert_eq!(IndexStore::load(&path).unwrap().records.len(), 3);
        }
    }

    #[test]
    fn wal_append_handles_a_bare_relative_index_path() {
        let name = format!(
            "spanmdl-store-{}-relative-index.spanmdl",
            std::process::id()
        );
        let index_path = PathBuf::from(&name);
        let wal_path = wal_path_for(&index_path);
        let _ = fs::remove_file(&wal_path);
        let _ = fs::remove_file(&index_path);
        let record = RecordInput {
            id: "relative".into(),
            source: "memory".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: "relative path wal record".into(),
        };
        IndexStore::append_wal(&index_path, &record).expect("append bare relative wal");
        assert!(wal_path.exists());
        let loaded = IndexStore::load_or_new(&index_path).expect("load bare relative wal");
        assert_eq!(loaded.records.len(), 1);
        assert_eq!(loaded.records[0].id, "relative");
        let _ = fs::remove_file(&wal_path);
        let _ = fs::remove_file(&index_path);
    }

    #[test]
    fn wal_append_replays_and_compacts_on_save() {
        let dir = TempDir::new("wal-roundtrip");
        let index_path = dir.path().join("index.spanmdl");
        let wal_path = wal_path_for(&index_path);
        assert_eq!(
            wal_path,
            dir.path().join("index.spanmdl.wal"),
            "WAL path must append .wal to the index path"
        );

        let mut store = IndexStore::default();
        store.records.push(RecordInput {
            id: "base".into(),
            source: "test".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: "base snapshot record".into(),
        });
        store.save(&index_path).expect("save base snapshot");
        assert!(!wal_path.exists());

        IndexStore::append_wal(
            &index_path,
            &RecordInput {
                id: "wal-1".into(),
                source: "memory".into(),
                timestamp_epoch: Some(42),
                timestamp_label: Some("t42".into()),
                session_id: Some("session".into()),
                text: "instant wal record".into(),
            },
        )
        .expect("append wal");
        assert!(wal_path.exists());
        assert!(
            !fs::read_to_string(&index_path)
                .expect("read snapshot")
                .contains("instant wal record"),
            "append_wal rewrote the full snapshot"
        );

        let replayed = IndexStore::load(&index_path).expect("load with wal");
        assert_eq!(replayed.records.len(), 2);
        assert_eq!(replayed.records[1].id, "wal-1");
        assert_eq!(replayed.records[1].text, "instant wal record");

        replayed.save(&index_path).expect("compacting save");
        assert!(!wal_path.exists(), "compacting save did not remove the WAL");
        let compacted = IndexStore::load(&index_path).expect("load compacted");
        assert_eq!(compacted.records.len(), 2);
        assert_eq!(compacted.records[1].id, "wal-1");
    }

    #[test]
    fn wal_replay_skips_a_trailing_partial_line() {
        let dir = TempDir::new("wal-partial");
        let index_path = dir.path().join("index.spanmdl");
        IndexStore::default().save(&index_path).expect("save empty");
        let record = RecordInput {
            id: "wal-1".into(),
            source: "memory".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: "complete wal record".into(),
        };
        let mut line = serde_json::to_string(&record).expect("serialize record");
        line.push('\n');
        line.push_str("{\"id\":\"partial\"");
        fs::write(wal_path_for(&index_path), &line).expect("write wal");

        let loaded = IndexStore::load(&index_path).expect("load with partial wal");
        assert_eq!(loaded.records.len(), 1);
        assert_eq!(loaded.records[0].text, "complete wal record");
        loaded.save(&index_path).unwrap();
        fs::write(wal_path_for(&index_path), line).unwrap();
        IndexStore::append_wal(&index_path, &record).unwrap();
        assert_eq!(IndexStore::load(&index_path).unwrap().records.len(), 2);
    }

    #[test]
    fn wal_only_store_loads_through_load_or_new() {
        let dir = TempDir::new("wal-only");
        let index_path = dir.path().join("index.spanmdl");
        let record = RecordInput {
            id: "wal-only".into(),
            source: "memory".into(),
            timestamp_epoch: None,
            timestamp_label: None,
            session_id: None,
            text: "wal-only record".into(),
        };
        IndexStore::append_wal(&index_path, &record).expect("append wal");
        assert!(!index_path.exists());

        let loaded = IndexStore::load_or_new(&index_path).expect("load wal-only store");
        assert_eq!(loaded.records.len(), 1);
        assert_eq!(loaded.records[0].id, "wal-only");
    }

    #[test]
    fn content_hash_is_stable_and_content_sensitive() {
        assert_eq!(content_hash(b"ledger"), content_hash(b"ledger"));
        assert_ne!(content_hash(b"ledger"), content_hash(b"ledger "));
        assert_eq!(content_hash(b""), content_hash(b""));
    }
}
