# spanmdl

[English](README.md)

`spanmdl` は Rust 製の単一バイナリで動く検索・メモリエンジンです。依存クレートは `serde` と `serde_json` だけです。設計では次の仕組みを使っていません。

- 固定長チャンク
- 単語トークナイザや辞書
- ストップワードリスト
- ステマー
- 正規表現ルール
- BM25、TF-IDF、RRF、MMR、PageRank
- 埋め込みベクトル
- 検索エンジン内部からの LLM 呼び出し

検索にはオンラインの文字レベル情報理論を使います。order-3 UTF-8 文字サプライザルモデルと局所的な反事実最小記述長（MDL）目的関数が、厳密なトークン予算の下で原文のバイト列と完全一致するスパンを選びます。

## アーキテクチャ

- `src/model.rs`: オンライン order-3 UTF-8 文字サプライザルモデルとシード索引です。入力テキストから増分学習し、単語区切りを使わずに予測の意外性で候補位置を採点します。
- `src/mdl.rs`: 局所的な LZ77 ポインタコストで反事実 MDL 採点を行い、残余ビットのサブモジュラ選択と 2 ホップのサプライザルブリッジで間接的な証拠連鎖を拾います。
- `src/span.rs`: チャンクを使わず、原文どおりのスパンを動的に抽出します。返されるスパンは元の入力をバイト単位で正確に切り出したものです。
- `src/fork.rs`: 正規表現を使わない Prefix-Fork `[State Diff]` 検出です。順序付き追記専用ストリーム内で状態を変える更新を識別します。
- `src/abstain.rs`: 較正済みの棄権ゲートです。証拠が足りないクエリでは、無理に検索する代わりに明示的な `missing_spans` 信号を返します。
- `src/store.rs`: 永続化される `.spanmdl` ディスク索引です。`(size, mtime の秒, mtime のナノ秒, FNV-1a content hash)` のマニフェストを使い、変更のあったファイルだけを再処理します。保存は一時ファイルと `rename` を使うので、書き込みが中断しても既存索引を壊しません。

## クイックスタート

リリースバイナリをビルドします。

```
cargo build --release
```

トークン予算を指定して 1 つ以上のパスを検索します。

```
target/release/spanmdl search <path>... --query "<query>" --budget 500
```

永続索引を作成または増分更新し、変更されていないファイルを読み直さずに検索します。

```
target/release/spanmdl index <path>... --out corpus.spanmdl
target/release/spanmdl search --index corpus.spanmdl --query "<query>" --budget 500
target/release/spanmdl search --index corpus.spanmdl --query "<query>" --sync
```

永続索引のインターフェイスは `spanmdl index`、`spanmdl search --index --sync`、`spanmdl mcp --index` です。`spanmdl index` は `added`、`updated`、`removed`、`unchanged`、`records`、索引ファイルのサイズを表示します。変更のないツリーで再実行すると、すべてのファイルが `unchanged` になり、内容は読み直されません。

stdio JSON-RPC 2.0 MCP サーバーを起動します。

```
target/release/spanmdl mcp --index corpus.spanmdl
```

MCP サーバーは `spanmdl_index_path`、`spanmdl_append`、`spanmdl_search`、`spanmdl_status` を公開します。`--index` を付けると起動時に索引を読み込み、索引化または追加が成功するたびに原子的に書き戻します。

LoCoMo 行をエクスポートし、ベンチマークを実行します。

```
target/release/spanmdl export-locomo --data <locomo10.json> --budget 4500 --out locomo.jsonl
target/release/spanmdl bench --medium-limit 500 --compare-bm25 --code-dir <repo> --data-dir <data>
```

## 測定結果

この節の数値はすべて同一マシンでの測定値です。プロセス RSS と明記している場合を除き、エンジンメモリはインメモリ索引の推定占有量です。

### 同一マシンの Okapi BM25 との比較

![spanmdl vs BM25](docs/assets/spanmdl_vs_bm25.png)

| ワークロード | spanmdl | Okapi BM25 |
| --- | ---: | ---: |
| Codebase answerable @500 | 10/10 (100.0%) | 80.0% |
| LoCoMo @4500 | 0.782 | 0.660 |
| LoCoMo @500 | 0.762 | 0.505 |
| LongMemEval-S @4500 | 0.806 | 0.737 |
| LongMemEval-S @500 | 0.772 | 0.447 |
| LongMemEval-M ALL 500 Qs @4500 | 0.674 | 0.616 |
| LongMemEval-M ALL 500 Qs @500 | 0.656 | 0.399 |

ほかの測定値は次の通りです。

- ベンチマークプロセスのピーク RSS: `85.7 MiB`
- 予算違反: `0`
- バイト単位で完全一致した原文スパン: `100%`

### バイリンガル、設定、棄権の検査

- JA+EN バイリンガル / Config Prefix-Fork State-Diff: `10/10`
- Calibrated Abstention Gate: `100.0% (66/66), AUROC 0.9945`

### end-to-end LoCoMo リーダーパイロット

リーダーモデルのパイロットでは `Qwen3-4B-Q4_K_M` を使い、thinking を有効化しました。サンプルは層化抽出で `n=100, seed=123`、切り捨ては `0` 件です。`@4500 est` 設定では実プロンプトトークン数の平均が `3,407` で、end-to-end リーダースコアは `54.69` F1 でした。先行する `f7caa4e` の測定値は `55.65` F1 でした。このパイプラインでは英語専用ルールも相対日付の書き換えも使っていません。

## 既知の制限

- ランタイム索引はメモリ上にあります。`.spanmdl` ファイルはレコードとファイルメタデータを保持する単一ライター用のスナップショットであり、複数ライターのデータベースやメモリマップ済みモデルではありません。
- 語形がまったく重ならない同義語は、コーパス内に共起関係がなければ埋め込みなしでは解決できません。このエンジンは埋め込みを使いません。
- トークン予算にはモデル固有の BPE トークナイザではなく、内蔵の保守的なトークン推定器を使います。
- 厳しい予算ではコンパクトなグループヘッダが簡素になることがあります。完全なメタデータは JSON 出力に残ります。
- 静的なコード行の内容が分岐しているだけでも、`[State Diff]` が検出されることがあります。
- 棄権するクエリでも、`[Verdict]` の前にフォールバックスパンが含まれます。
