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

Retrieval uses online character-level information theory. An order-3 UTF-8 character surprisal model and a localized counterfactual minimum description length objective select verbatim byte-exact spans (`ExtractedSpan.text`) under a strict estimated-token budget (`estimate_tokens`). For session-tagged records with a parseable `timestamp_label` at budgets of `240` estimated tokens or above, the presentation layer appends deterministic bracketed calendar groundings inline in rendered output while keeping the underlying extracted spans byte-verbatim.

## Architecture

- `src/model.rs`: online order-3 UTF-8 character surprisal model and seed index. The model trains incrementally on incoming text and scores candidate positions by predictive surprise without word-level segmentation.
- `src/mdl.rs`: localized LZ77 pointer-cost counterfactual MDL scoring, residual-bit submodular selection, and a 2-hop surprisal bridge for indirect evidence chains.
- `src/span.rs`: chunkless dynamic verbatim span extraction. Extracted spans (`ExtractedSpan.text`) are always byte-exact slices of the original input; `rendered_span_text` invokes render-only temporal grounding for session-tagged dialogue records when `budget >= 240`. For budgets of 240–800 estimated tokens with at least 24 distinct session-tagged candidates and no untagged candidates, the renderer fixes the turn set before reallocating body tokens to the highest-ranked excerpts. The renderer uses remaining space after headers, verdicts, state diffs and date annotations. It can also shorten lower-ranked excerpts that add no new query coverage. If a six-token window leaves fewer than five tokens after boundary adjustment, it retries with eight. Leading excerpts can grow to 48 tokens.
- `src/dialogue.rs`: role-labeled transcript planner (`ChatPlan`) for homogeneous multi-session `user: ` / `assistant: ` logs (`>= 24` records, `budget >= 384`, `>= 12` matching turns). It scores turns with corpus-calibrated 4-byte gram weights and intra-session prompt/reply exchange support, selects focused fragment windows (retaining MDL episode candidates at `budget > 800`), filters `[State Diff]` anchors to distinctive query matches, and widens ranked excerpts within remaining slack; ordinary files and mixed streams keep the general MDL path.
- `src/temporal.rs`: deterministic, regex-free English and Japanese relative-date grounding (`annotate_relative_dates`) built with character classes, byte positions, and civil-date arithmetic. It is not opt-in via a CLI or MCP flag: it runs automatically at render time whenever `session_id` is set, `timestamp_label` parses as a supported date, and `budget >= 240`, appending bracketed calendar groundings after matched mentions while keeping `ExtractedSpan.text` byte-verbatim. Plain file and JSONL CLI/MCP ingestion leaves `session_id` and `timestamp_label` unset (`None`).
- `src/fork.rs`: zero-regex Prefix-Fork `[State Diff]` detection for state-changing updates inside ordered append-only streams.
- `src/abstain.rs`: calibrated abstention gate. Queries with insufficient evidence return an explicit `missing_spans` signal instead of forced retrieval.
- `src/store.rs`: persistent `.spanmdl` disk index. A `(size_bytes, mtime_secs, mtime_nanos, FNV-1a content_hash)` manifest makes refreshes incremental. Incremental appends (`append_wal`) write JSONL entries to an append-only `<index>.wal` log (tagging the first entry of a new WAL with `wal_generation`), while full saves (`save`) record a `wal_checkpoint` (`generation` and byte offset of the last complete WAL entry), atomically replace the snapshot via a temporary sibling plus `rename`, and remove `<index>.wal`.
- `src/embed.rs`: optional plaintext `http://` client for a local OpenAI-compatible `/v1/embeddings` server. It is disabled unless `--embed-url` is passed, and it runs only after the pure MDL path abstains.

## Quickstart

Build the release binary:

```
cargo build --release
```

Search one or more paths with an estimated-token budget:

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

Embedding fallback is off by default. To enable it only for abstaining zero-overlap queries, start a local OpenAI-compatible embedding server over plaintext `http://` and pass its URL explicitly:

```
target/release/spanmdl search <path>... --query "<query>" --budget 500 \
  --embed-url http://127.0.0.1:8080/v1/embeddings --embed-model <model>
```

The fallback embeds the query and candidate records over plaintext local HTTP, ranks them by cosine similarity, and inserts up to three verbatim `[Semantic Fallback]` spans before `[Verdict]` only within the remaining token budget. Because record text is sent to the selected server, use a trusted local server.

Run the stdio JSON-RPC 2.0 MCP server:

```
target/release/spanmdl mcp --index corpus.spanmdl
```

The MCP server exposes `spanmdl_index_path`, `spanmdl_append`, `spanmdl_search`, and `spanmdl_status`. With `--index`, it loads the snapshot and `<index>.wal` on startup (and can start from a WAL-only store before a snapshot exists). Successful `spanmdl_index_path` indexing compacts the snapshot atomically and removes the WAL, whereas `spanmdl_append` persists one JSONL record to `<index>.wal` immediately (`sync_data`) instead of rewriting the full snapshot. Passing `session_id` and a supported `timestamp_label` to `spanmdl_append` enables render-time temporal grounding at `budget >= 240`.

`spanmdl_search` returns one MCP text block containing the rendered context only (default budget `2000` when omitted). The budget covers that decoded text including headers, separators, any render-time temporal annotations, `[State Diff]`, and `[Verdict]`. JSON-RPC framing is outside the budget. The built-in `estimate_tokens` count can differ from a model tokenizer. Use CLI `search --json` for structured diagnostics and verbatim `spans[*].text`.

A snapshot checkpoints the WAL generation and byte position of the last complete entry (`wal_checkpoint`) before replacing the index file. After an interruption between snapshot replacement and WAL removal, startup skips only the compacted prefix when the WAL matches the checkpoint generation (including legacy plain JSONL logs with no generation field). Later appends, including identical records, remain distinct. Legacy snapshots without a checkpoint, plain JSONL WALs, and WAL-only stores are readable; a legacy snapshot without a checkpoint replays the entire log because its compaction history is unknown. A torn trailing line at WAL EOF is ignored on replay and trimmed before the next `append_wal`.

Export LoCoMo rows and run the benchmark suite:

```
target/release/spanmdl export-locomo --data <locomo10.json> --budget 4500 --out locomo.jsonl
target/release/spanmdl bench --medium-limit 500 --compare-bm25 --code-dir <repo> --data-dir <data>
```

Dialogue benchmarks (`LoCoMo`, `LongMemEval-S`, `LongMemEval-M`) report literal gold containment separately from strict/mean TURN and SESSION ID recall. A hit requires the trimmed gold answer as a case-sensitive substring of a single excerpt.

- `spanmdl visible excerpt literal gold containment` checks rendered excerpt bodies, including render-time date annotations when triggered. Abstention (`Verdict::Abstain`) counts as a miss for every eligible answer.
- `spanmdl retrieved span literal gold containment` checks raw verbatim `span.text` retained within the budget, including spans hidden on abstention.
- BM25 checks budgeted excerpts.

Headers, `[Verdict]` lines, `[State Diff]` blocks, and unselected text do not count. Numbers and booleans use their JSON spelling. Missing, `null`, blank, and non-scalar answers are counted separately (`missing gold`) and excluded from the denominator. No eligible answers yields `N/A`. This measures lexical coverage only.

For `LoCoMo` and `LongMemEval`, `--compare-bm25` runs both `BM25 record` (record-level Okapi BM25) and `BM25 sentence` (sentence-level Okapi BM25) at the same `4500` and `500` estimated-token limits as `spanmdl`. Sentence boundaries split inclusively on `.`, `!`, `?`, `。`, `！`, `？`, and `\n` (trimmed, skipping empty fragments). Each ranked excerpt retains its parent turn and session IDs. Both baselines charge one estimated token per excerpt for a separating newline and truncate the last excerpt to fit. The Codebase + docs comparison uses `BM25 record` at `@500` over its answerable cases.

## Measured results

### Current codebase checks

- **Unit tests** (`cargo test --release --lib`): `144 passed, 3 ignored` (the 3 ignored tests are optional data-dependent debug funnel tests in `src/bench.rs`).
- **Benchmark suites**: Codebase + docs `12/12` (answerable `@500` vs `BM25 record`: `1.0000` vs `0.2000`), Bilingual JA+EN and config state-diff `10/10`, and Calibrated abstention gate `66/66` (`100.0%`, `AUROC 0.9954`; 6 synthetic probes plus 30 answerable and 30 derived negative `LongMemEval-S` rows).

### Long-dialogue comparison against same-machine Okapi BM25

![spanmdl vs BM25](docs/assets/spanmdl_vs_bm25.png)

Reproduce the chart from a benchmark report (`spanmdl bench --medium-limit 500 --compare-bm25 --code-dir <repo> --data-dir <data> > report.log`) with:

```
python3 scripts/plot_bm25_comparison.py report.log
```

All six workloads stayed within budget and every extracted span matched the source byte for byte. LongMemEval results pool hit counts and eligible counts across eight parallel partitions per dataset. The p50 column is a historical single-process measurement from before excerpt reallocation.

| Workload | Qs (Gold denom.) | Strict TURN (`spanmdl` / `BM25 record` / `BM25 sentence`) | Visible literal containment (`spanmdl` / `BM25 record` / `BM25 sentence`) | Prior p50 ms (`spanmdl` / `rec` / `sent`) |
|---|---:|---:|---:|---:|
| LoCoMo @4500 | 1,540 (1,540) | 0.8230 / 0.6604 / 0.7649 | 0.2623 / 0.2390 / 0.2175 | 87.451 / 0.108 / 0.141 |
| LoCoMo @500 | 1,986 (1,542) | 0.7683 / 0.5048 / 0.5787 | 0.1803 / 0.1634 / 0.1433 | 33.313 / 0.059 / 0.083 |
| LongMemEval-S @4500 | 500 (500) | 0.9186 / 0.7370 / 0.8497 | 0.4360 / 0.4120 / 0.3700 | 213.657 / 0.111 / 0.326 |
| LongMemEval-S @500 | 500 (500) | 0.7557 / 0.4468 / 0.6326 | 0.3380 / 0.2980 / 0.2780 | 141.680 / 0.054 / 0.211 |
| LongMemEval-M @4500 | 500 (500) | 0.8163 / 0.6159 / 0.6952 | 0.4220 / 0.3960 / 0.3720 | 799.575 / 0.512 / 3.034 |
| LongMemEval-M @500 | 500 (500) | 0.6785 / 0.3987 / 0.5052 | 0.3040 / 0.2840 / 0.2560 | 556.867 / 0.432 / 2.382 |

- **Populations and denominators**: `LoCoMo @4500` evaluates `1,540` non-`ADV` questions (`missing gold = 0`, containment denominator `1,540`). `LoCoMo @500` evaluates `1,986` questions because it includes `446` `ADV` (adversarial) questions; `444` rows without a scalar literal answer (`missing gold`) are excluded from the containment denominator (`1,542`). `LongMemEval-S` and `LongMemEval-M` evaluate `500` questions each (`missing gold = 0`). `Strict TURN` divides by questions with non-empty turn evidence (`valid_turn` in `src/bench.rs`).
spanmdl led on both Strict TURN (by 5.8 to 19.0 percentage points over sentence BM25) and visible literal gold containment (by 1.7 to 4.0 percentage points over record BM25) across all six workloads.

### Historical end-to-end LoCoMo reader pilot

An earlier reader-model pilot (run before render-time temporal grounding and subsequent retrieval updates) used `Qwen3-4B-Q4_K_M` with thinking enabled on a stratified sample (`n=100, seed=123`) with `0` truncations. At `@4500 est`, the mean actual prompt size was `3,407` tokens and the end-to-end score was `54.69` F1. This pilot has not been re-run on the current codebase.

## Known limitations

- The runtime index is in memory. A `.spanmdl` file plus its append-only `<index>.wal` is a single-writer persistence format, not a multi-writer database or a memory-mapped model. The WAL is replayed on load and checkpointed/removed by the next full save.
- Pure zero-overlap synonyms without corpus co-occurrence still abstain in the default retrieval path. The optional `--embed-url` fallback uses plaintext `http://` and can recover them only when explicitly enabled; its quality depends on the user-selected local embedding model.
- Token budgets use a conservative built-in token estimator (`estimate_tokens`) rather than an exact model BPE tokenizer.
- Compact group headers (`budget <= 800`) can be terse at tight budgets. Full metadata remains available in JSON output.
- Render-time temporal grounding (`src/temporal.rs`) uses a fixed set of English and Japanese relative-date rules and supported timestamp label formats, has no CLI or MCP flag to toggle it, and appends bracketed dates inline in rendered text (so rendered dialogue excerpts are not raw input substrings when grounding fires, even though `ExtractedSpan.text` stays byte-verbatim).
