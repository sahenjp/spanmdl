# spanmdl

`spanmdl` is a single-binary Rust search and memory engine. It depends only on `serde` and `serde_json`. The design deliberately excludes:

- fixed-size chunking
- word tokenizers or dictionaries
- stopword lists
- stemmers
- regex rules
- BM25, TF-IDF, RRF, MMR, or PageRank
- dense embeddings
- LLM calls

Instead, retrieval is built on online character-level information theory: an order-3 UTF-8 character surprisal model plus a localized counterfactual minimum description length (MDL) objective selects verbatim byte-exact spans under a strict token budget.

## Architecture

The engine is organized into five core modules:

- `src/model.rs`: online order-3 UTF-8 character surprisal model and seed index. The model trains incrementally on incoming text and scores candidate positions by predictive surprise without any word-level segmentation.
- `src/mdl.rs`: localized LZ77 pointer-cost counterfactual MDL scoring, residual-bit submodular selection, and a 2-hop surprisal bridge that recovers indirect evidence chains.
- `src/span.rs`: chunkless dynamic verbatim span extraction. Spans are emitted as byte-exact slices of the original input; every returned span is verified verbatim.
- `src/fork.rs`: zero-regex Prefix-Fork `[State Diff]` detection, which identifies state-changing updates inside ordered append-only streams.
- `src/abstain.rs`: calibrated abstention gate. Queries with insufficient evidence return an explicit `missing_spans` signal instead of forced retrieval.

## Quickstart

Build the release binary:

```
cargo build --release
```

Search one or more paths with a byte budget:

```
target/release/spanmdl search <path>... --query "<query>" --budget 500
```

Run the stdio JSON-RPC 2.0 MCP server, which exposes `spanmdl_index_path`, `spanmdl_append`, `spanmdl_search`, and `spanmdl_status`:

```
target/release/spanmdl mcp
```

Run the benchmark suite:

```
target/release/spanmdl bench --code-dir <repo> --data-dir <data>
```

## Benchmarks

All numbers below are measured on verified release builds. Engine memory is the modeled in-memory index footprint, not process RSS.

### Codebase and mixed documents

50 mixed Rust, Python, and Japanese Markdown files, 613 KB total.

- 12/12 PASS
- query p50 latency: 4.875 ms
- indexing time: 89.523 ms
- estimated engine memory: 9.63 MiB

### Bilingual and state-diff suite

EN/JA/TOML prefix-fork diffs, duplicate suppression, and incremental-append-equals-batch equivalence.

- 10/10 PASS

### Calibrated abstention gate

6 synthetic EN/JA/code cases plus 60 LongMemEval-S rows.

- accuracy: 92.42% (61/66)
- AUROC: 0.9605

### LoCoMo

1,540 questions at 4500 estimated tokens of context budget, 1,986 questions at 500 estimated tokens.

| Metric | @4500 | @500 |
| --- | --- | --- |
| Strict TURN | 0.731 | 0.690 |
| query p50 latency | 2.374 ms | 1.013 ms |

`SH` 0.908, Session 0.973 at @4500. Index latency p50/p95 was 11.435/13.651 ms. Engine memory p50/p95 was 1.17/1.31 MiB.

### LongMemEval-S

500 questions at both 4500 and 500 estimated tokens.

| Metric | @4500 | @500 |
| --- | --- | --- |
| Strict TURN | 0.777 | 0.576 |
| query p50 latency | 5.650 ms | 1.569 ms |

At @4500: Mean 0.846, SSA 1.000, SSU 0.984, KU 0.903. Index latency p50/p95 was 60.985/65.851 ms. Engine memory p50/p95 was 5.42/5.70 MiB.

### LongMemEval-M

First 100 questions, median 476 sessions per question, streaming ingestion.

| Metric | @4500 | @500 |
| --- | --- | --- |
| Strict TURN | 0.820 | 0.690 |
| query p50 latency | 7.334 ms | 2.335 ms |

Index latency p50/p95 was 670.212/761.722 ms. Engine memory p50/p95/max was 43.36/45.65/48.79 MiB. Benchmark process peak RSS was 74.45 MiB.

### Invariants across all runs

- 0 budget violations
- 100% verbatim byte-exact spans: 163,968 / 163,968
- `cargo test --release --lib`: 24/24 passed

## Known limitations

- The index is in-memory only. There is no persistent disk format yet, so indices must be rebuilt or re-appended on restart.
- Pure zero-overlap synonyms with no corpus co-occurrence cannot be resolved without semantic embeddings, which this engine deliberately does not use.
- Token budgets use a built-in conservative token estimator rather than an exact model-specific BPE tokenizer, so reported budgets are approximations.
- `LongMemEval-M` results are measured on the first-100-question prefix slice, not the full benchmark.
