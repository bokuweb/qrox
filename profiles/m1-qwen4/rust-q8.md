# Rust 単体演算とサーバーの比較

## M1 Pro 32 GiB での実モデル生成

UD-Q4_K_M、[公開プロンプト](python-code.json)、入力49トークン、greedy 128トークン、4スレッド、ctx 1024。各1回、起動を除く。出力層は全行を計算。全3条件で生成トークン列のSHA-256が一致。抽出精度や6並列はこの試験の対象外。

| 順番 | tok/s | 入力込み秒 | Q8本体 ms | Expert ms | 出力層 ms | 読み込み MB |
|---|---:|---:|---:|---:|---:|---:|
| qrox + Rust Q8 |6.679|29.13|29.65|85.78|6.74|32.56|
| qrox |6.074|31.37|30.28|94.78|7.48|35.57|
| 標準 llama.cpp |7.022|27.39| — | — | — | — |

右4列は最後の127生成ステップの平均。各ステップで本体412演算、Expert 120演算、出力層1演算を集計。プロセス読み込み量と変更していないExpert時間の変動が大きい。qrox内での1.10倍をRustの効果と断定できない。標準比は0.95倍。重みが物理メモリを超える環境で、qrox側には計測負荷もある。Rust Q8は既定で無効。

Rust Q8 有効時の1トークンは約149.7ms。Expertは約57%を占める。ほかの時間が変わらないと仮定してExpert時間をゼロにしても約64msが残る。この環境で標準の4倍に必要な約35.6msを超える。Expert以外の本体、出力層、同期や読み込みを含む残りの時間も測定対象にする。この内訳をEPYCに外挿できない。

[測定値](rust-q8.jsonl) の末尾3行が上表。mix-lightは本体をQ4_0に再量子化して出力が変わったため不採用。mix-originalは対照。rust-abは初版、rust-v2は改良版。これらの探索では近似出力層を利用した。rust-abの初版測定は別の計測と一部重なった。

## Rust 単体

GGUF v3 の該当部分だけを読み込む。実重みと固定シードの合成入力を使用。1スレッド、読み込みを除き2回ウォームアップ後21回の中央値。M1 Proで blk.0 の attn_qkv_gate が584.92µs、ssm_out が271.96µs、hc_attn_down_inject が46.33µs。blk.32 の ffn_down_exps はExpert 0、127、255の順に44.62、43.79、41.75µs。各2048行がスカラー参照実装と一致。後続の[Expert 実験](rust-expert.md)でサーバーにも組み込んだ。

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release
target/release/qrox "$SHARD" blk.0.attn_qkv_gate.weight
target/release/qrox "$SHARD" blk.32.ffn_down_exps.weight 0
```

## 合成行列

[Q8](../../benches/q8.rs) と [Q6](../../benches/q6.rs) は同一の量子化済み入力を標準ggmlとRustに渡す。1スレッド、順番を交替して2回ウォームアップ後12回の中央値。倍率は標準の時間をRustの時間で割った値。8 Expert相当の行数に拡張した場合も入力は1個。実際のルーティング、6並列、長文処理は含まない。

| 型 | 入力幅 × 行数 | M1 Pro | [EPYC 9V45](https://github.com/bokuweb/qrox/actions/runs/52196946281) |
|---|---|---:|---:|
| Q8_0 |2048 × 12288|1.105|0.955|
| Q8_0 |8192 × 260|1.276|1.608|
| Q8_0 |4096 × 2048|1.229|1.451|
| Q8_0 |256 × 8192|1.390|1.716|
| Q8_0 |512 × 2048|1.335|1.174|

Q8_0 は両CPUで最大絶対誤差が表示桁で0。最大の行列でEPYC側が遅くなった。

| Q6_K 入力幅 × 行数 | M1 Pro | [Xeon 8573C 初版](https://github.com/bokuweb/qrox/actions/runs/52197349240) |
|---|---:|---:|
|512 × 2048|1.091|0.735|
|2048 × 512|1.042|0.632|
|512 × 16384|1.081|0.778|
|2048 × 4096|1.037|0.729|

Q6_K 最大絶対誤差はM1 Proで0.00000048、Xeonで0.00000119。初版のx86実装は32バイトずつ積を計算していた。改良版では64バイトずつ読み、4積の和が符号付き16ビットに収まることを利用して2組まとめてスケールを適用する。

[EPYC 7763](https://github.com/bokuweb/qrox/actions/runs/52197746716) はAVX-512非対応で、スカラー版が動いた。Q8は0.048〜0.068倍、Q6は0.050〜0.063倍。非対応CPUではサーバーのRust Q8を有効にしないこと。GitHub ActionsのCPUは割り当てごとに変わる。いずれもc7a.8xlargeでの測定ではない。

[再実行](https://github.com/bokuweb/qrox/actions/runs/52198021433) もEPYC 7763だった。改良版のAVX-512はznver4向けにクロスコンパイルした。実機での数値・速度検証は未完了。

### 再現方法

下記の SHARD は UD-Q4_K_M の第1ファイル。比較用ビルドがある状態でリポジトリ直下から実行する。合成演算だけの場合は `./build.sh --verify-only` で準備できる。生成試験は `./build.sh` で両サーバーを用意する。

```sh
for kind in q8 q6; do
  rustc --edition 2021 -O -C target-cpu=native "benches/$kind.rs" \
    -L native=build/base/bin -l dylib=ggml-cpu \
    -C link-arg=-Wl,-rpath,"$PWD/build/base/bin" -o "build/bench-$kind"
  "build/bench-$kind"
done
for flag in 1 0; do
  modes=qrox
  if test "$flag" = 0; then modes="qrox base"; fi
  QROX_RUST_Q8=$flag python3 workload.py "$SHARD" profiles/m1-qwen4/python-code.json \
    --threads 4 --ctx 1024 --single-only --low-memory --modes $modes \
    --limit 128 --runs 1 --trace-io --out "build/rust-full-$flag"
done
```
