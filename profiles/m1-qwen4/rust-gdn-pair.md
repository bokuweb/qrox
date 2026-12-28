# GDN の再帰更新を2行ずつ計算

`QROX_GDN_PAIR=1` は独立した状態2行で Q と K を共有する試作。各行の16レーンの積和と水平加算の順序は従来版を維持する。16ステップ分の状態と読み出し値をビット比較した。状態を保持する配列の大きさは同じ。既定は0。

## 再現

```sh
export RUSTFLAGS="-C target-cpu=native"
cargo test --release --locked --bin qrox -- pair_rows_match profile_row_pairs --include-ignored --nocapture
cargo build --release --locked
export QROX_THREADS=4,4,4,4,4,4,4,4,4 QROX_GDN_PAIR=0,0,1,1,0,1,0,0,1
head -1 profiles/m1-qwen4/forward6.ids >build/one.ids
QROX_PREDICT=48 target/release/qrox "$QROX_FIRST_SHARD" --generate build/one.ids
QROX_PREDICT=24 target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/forward6.ids
```

## 合成試験

1ワーカーで同じヘッドを512回更新する場合と、30層 × 32ヘッド分の60 MiBを順に更新する場合を比較した。ウォームアップ2回後の10回の中央値、単位は1ヘッドあたり ns。投影、ゲート、量子化を除く。

| CPU | 1ヘッド 従来 → 2行 | 960ヘッド 従来 → 2行 |
|---|---:|---:|
| M1 Pro | 4119 → 4097 | 3470 → 3672 |
| [Xeon 6975P-C](https://github.com/bokuweb/qrox/actions/runs/52224974238) | 3175 → 3101 | 9067 → 9865 |
| [EPYC 9V74](https://github.com/bokuweb/qrox/actions/runs/52225106992) | 2688 → 3379 | 2731 → 3694 |

## 実重みの比較

M1 Pro 32 GiB、UD-Q4_K_M、4ワーカー。固定の合成入力12トークン。上のコマンドで最初の1回を除外し、各条件4回の中央値を集計。単独は初回を除いた47トークン、6並列は23トークン × 6系列の合計速度。全試行で greedy の出力 ID が一致した。

| 系列 | 方式 | GDN Attention ms | GDN FFN ms | 語彙出力 ms | 合計 tok/s |
|---|---|---:|---:|---:|---:|
|1|従来|719.62|530.81|258.34|19.24|
|1|2行|701.73|521.70|251.56|19.67|
|6|従来|946.43|1208.49|381.94|34.59|
|6|2行|902.63|1099.54|369.15|36.54|

プロセスの累積ピーク RSS は単独6672 MiB、6並列13967 MiB。6並列の生成中の major fault は従来が3117、0、0、104回、試作が0、0、3、1回。FFNにも時間差がある。別の各2回の測定では単独19.35 → 18.54 tok/s、6並列35.62 → 37.05 tok/s。2行処理そのものによる安定した改善とは判定できない。EPYC の合成試験でも遅いため既定は変えない。

## AVX-512 の1行版

`QROX_GDN_REG=1` は AVX-512F 有効ビルド専用。以下では `QROX_GDN_PAIR=0` とした。128個の状態を8本のベクトルで保持し、更新後に書き戻す。Rust の関数単体を `-C target-cpu=znver4 -O` でコンパイルした場合、状態配列への512ビットストアは従来16回、試作8回。キャッシュ外との転送量の半減を意味しない。

各測定で1行版と従来版を交互に実行。16ステップ分の出力と状態、タイミング測定終了時の全状態のビット一致を検査した。合成試験で、実モデルの生成速度は未測定。

| CPU | 1ヘッド 従来 → レジスタ ns | 960ヘッド 従来 → レジスタ ns |
|---|---:|---:|
| [Xeon 6973P-C](https://github.com/bokuweb/qrox/actions/runs/52225291489) | 3267 → 2047 | 7532 → 5973 |
| [Xeon 8573C](https://github.com/bokuweb/qrox/actions/runs/52225413010) | 3396 → 2125 | 3854 → 2712 |
| [EPYC 9V74](https://github.com/bokuweb/qrox/actions/runs/52225767625) | 2684 → 2526 | 2921 → 2832 |
