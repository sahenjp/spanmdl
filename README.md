# spanmdl

[日本語](README.ja.md)

`spanmdl` is a single-binary Rust search and memory engine. It depends only on `serde` and `serde_json`. The default retrieval path is deterministic, zero-LLM, and zero-embedding. It excludes:

- fixed-size chunking
- word tokenizers or dictionaries
- stopword lists
- stemmers
- regex rules
- BM25, TF-IDF, RRF, MMR, or PageRank
- dense embeddings
- LLM calls inside the retrieval engine

Retrieval uses online character-level information theory. An order-3 UTF-8 character surprisal model and a localized counterfactual minimum description length objective select verbatim byte-exact spans under a strict estimated-token budget.

## Architecture

- `src/model.rs`: online order-3 UTF-8 character surprisal model and seed index. The model trains incrementally on incoming text and scores candidate positions by predictive surprise without word-level segmentation.
- `src/mdl.rs`: localized LZ77 pointer-cost counterfactual MDL scoring, residual-bit submodular selection, and a 2-hop surprisal bridge for indirect evidence chains.
- `src/span.rs`: chunkless dynamic verbatim span extraction. Returned spans are byte-exact slices of the original input.
- `src/fork.rs`: zero-regex Prefix-Fork `[State Diff]` detection for state-changing updates inside ordered append-only streams.
- `src/abstain.rs`: calibrated abstention gate. Queries with insufficient evidence return an explicit `missing_spans` signal instead of forced retrieval.
- `src/store.rs`: persistent `.spanmdl` disk index. A `(size, mtime seconds, mtime nanoseconds, FNV-1a content hash)` manifest makes refreshes incremental. Incremental appends use an append-only `<index>.wal` JSONL write-ahead log, while full saves use a temporary sibling plus `rename` and compact the WAL away.
- `src/embed.rs`: optional plaintext HTTP client for a local OpenAI-compatible `/v1/embeddings` server. It is disabled unless `--embed-url` is passed, and it runs only after the pure MDL path abstains.

## Quickstart

Build the release binary:

```
cargo build --release
```

Search one or more paths with a token budget:

```
target/release/spanmdl search <path>... --query "<query>" --budget 500
```

Build or incrementally refresh a persistent index, then query it without re-reading unchanged files:

```
target/release/spanmdl index <path>... --out corpus.spanmdl
target/release/spanmdl search --index corpus.spanmdl --query "<query>" --budget 500
target/release/spanmdl search --index corpus.spanmdl --query "<query>" --sync
```

The persistent-index interface is `spanmdl index`, `spanmdl search --index --sync`, and `spanmdl mcp --index`. `spanmdl index` reports `added`, `updated`, `removed`, `unchanged`, `records`, and the index file size. A second run over an untouched tree reports `unchanged` for every file and re-reads nothing.

Embedding fallback is off by default. To enable it only for abstaining zero-overlap queries, start a local OpenAI-compatible embedding server and pass its URL explicitly:

```
target/release/spanmdl search <path>... --query "<query>" --budget 500 \
  --embed-url http://127.0.0.1:8080/v1/embeddings --embed-model <model>
```

The fallback embeds the query and candidate records over plaintext local HTTP, ranks them by cosine similarity, and inserts up to three verbatim `[Semantic Fallback]` spans only within the remaining token budget. Because record text is sent to the selected server, use a trusted local server.

Run the stdio JSON-RPC 2.0 MCP server:

```
target/release/spanmdl mcp --index corpus.spanmdl
```

The MCP server exposes `spanmdl_index_path`, `spanmdl_append`, `spanmdl_search`, and `spanmdl_status`. With `--index`, it loads the snapshot and `<index>.wal` on startup. Successful indexing compacts the snapshot atomically, while `spanmdl_append` persists one JSONL record to the WAL immediately instead of rewriting the full snapshot.

`spanmdl_search` returns one MCP text block containing the rendered context only. The budget covers that decoded text including headers, separators and verdict. JSON-RPC framing is outside the budget. The built-in `estimate_tokens` count can differ from a model tokenizer. Use CLI `search --json` for structured diagnostics.

A snapshot checkpoints the WAL generation and byte position of the last complete entry. After an interruption between snapshot replacement and WAL removal, startup skips only the compacted prefix of that generation. Later appends, including identical records, remain distinct. Legacy snapshots and plain JSONL logs are readable. A legacy snapshot without a checkpoint replays the entire log because its compaction history is unknown.

Export LoCoMo rows and run the benchmark suite:

```
target/release/spanmdl export-locomo --data <locomo10.json> --budget 4500 --out locomo.jsonl
target/release/spanmdl bench --medium-limit 500 --compare-bm25 --code-dir <repo> --data-dir <data>
```

Dialogue benchmarks report literal gold containment separately from TURN and SESSION ID recall. A hit requires the trimmed gold answer as a case-sensitive substring of a single excerpt.

- `spanmdl visible excerpt literal gold containment` checks rendered excerpt bodies, including date annotations. Abstention counts as a miss for every eligible answer.
- `spanmdl retrieved span literal gold containment` checks verbatim spans retained within the budget, including those hidden on abstention.
- BM25 checks budgeted excerpts.

Headers, verdicts, state diffs and unselected text do not count. Numbers and booleans use their JSON spelling. Missing, null, blank and non-scalar answers are counted separately and excluded from the denominator. No eligible answers yields `N/A`. This measures lexical coverage only.

For LoCoMo and LongMemEval, `--compare-bm25` runs both the original record baseline and sentence BM25 at the same 500 and 4500 estimated-token limits as spanmdl. Sentence boundaries use periods, question marks, exclamation marks, their Japanese equivalents and newlines. Each ranked excerpt retains its parent turn and session IDs. Both baselines charge one newline per excerpt and truncate the last excerpt to fit. The codebase comparison uses record BM25.

## Measured results

All numbers in this section are same-machine measurements. Engine memory is the modeled in-memory index footprint unless process RSS is stated explicitly.

### Comparison with same-machine Okapi BM25

![spanmdl vs BM25](docs/assets/spanmdl_vs_bm25.png)

| Workload | spanmdl | Okapi BM25 |
| --- | ---: | ---: |
| Codebase answerable @500 | 10/10 (100.0%) | 80.0% |
| LoCoMo @4500 | 0.782 | 0.660 |
| LoCoMo @500 | 0.762 | 0.505 |
| LongMemEval-S @4500 | 0.806 | 0.737 |
| LongMemEval-S @500 | 0.772 | 0.447 |
| LongMemEval-M ALL 500 Qs @4500 | 0.674 | 0.616 |
| LongMemEval-M ALL 500 Qs @500 | 0.656 | 0.399 |

Additional measured invariants:

- Benchmark process peak RSS: `85.7 MiB`
- `0` budget violations
- `100%` verbatim byte-exact spans

### Bilingual, configuration, and abstention checks

- Bilingual JA+EN and Config Prefix-Fork State-Diff: `10/10`
- Calibrated Abstention Gate: `100.0% (66/66), AUROC 0.9945`

### End-to-end LoCoMo reader pilot

A reader-model pilot used `Qwen3-4B-Q4_K_M` with thinking enabled, a stratified sample of `n=100, seed=123`, and `0` truncations. At the `@4500 est` setting, the mean actual prompt size was `3,407` tokens and the end-to-end reader score was `54.69` F1. The earlier `f7caa4e` measurement was `55.65` F1. The pipeline uses no English-specific rules or relative-date rewriting.

## Known limitations

- The runtime index is in memory. A `.spanmdl` file plus its append-only `<index>.wal` is a single-writer persistence format, not a multi-writer database or a memory-mapped model. The WAL is replayed on load and compacted away by the next full save.
- Pure zero-overlap synonyms without corpus co-occurrence still abstain in the default retrieval path. The optional `--embed-url` fallback can recover them only when explicitly enabled, and its quality depends on the user-selected local embedding model.
- Token budgets use a conservative built-in token estimator rather than an exact model BPE tokenizer.
- Compact group headers can be terse at tight budgets. Full metadata remains available in JSON output.
