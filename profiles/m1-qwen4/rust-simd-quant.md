# Q8_0 と Q8_K の入力を SIMD で量子化する

Rust の生成ループで AArch64 と AVX-512 VNNI 対応ビルドの既定を有効にした。`QROX_SIMD_QUANT=0` で従来経路に戻る。モデルの重みはそのまま使う。Q8_0 は32要素の絶対最大値を求める。AVX-512 では切り捨て後の端数を 0.5 と比較し、ちょうど半分のときはゼロから遠い側へ丸める。Q8_K は256要素の絶対最大値が最初に現れる位置から符号を取得し、従来通り偶数丸めを使う。

## 合成入力

256要素あたりの中央値、ns。Q8_0 は8ブロック分。ウォームアップ後に21回ずつ交互に測定。符号の異なる同率最大値、丸め境界、ゼロ、非有限値を含む2,048組で量子化値、スケール、Q8_K 部分和を照合。

| CPU | 形式 | 従来 | SIMD | 倍率 |
|---|---|---:|---:|---:|
| M1 Pro | Q8_0 | 235.66 | 96.64 | 2.44 |
| M1 Pro | Q8_K | 575.36 | 119.43 | 4.82 |
| [EPYC 9V45](https://github.com/bokuweb/qrox/actions/runs/52228556881) | Q8_0 | 410.71 | 53.44 | 7.69 |
| EPYC 9V45 | Q8_K | 592.74 | 195.18 | 3.04 |

## 実モデルでの生成

M1 Pro、4スレッド、Qwen4-35B-A3B UD-Q4_K_M、合成の入力IDを各12個。単独は32個、6並列は各16個生成。最初の1回を除き ABBA BAAB 順、各条件4回の中央値。速度は最初の出力を除く合計。各時間の単位はms、Attention と FFN はデコード中の全層の合計。RSS は同一プロセスの累積ピークの中央値で独立したメモリ差は測れない。

| 系列 | SIMD | Attention | FFN | デコード | 入力込み | tok/s | RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 無 | 612.95 | 459.92 | 1581.57 | 1879.91 | 19.61 | 5977.1 |
| 1 | 有 | 606.56 | 446.88 | 1548.06 | 1837.43 | 20.02 | 5976.9 |
| 6 | 無 | 807.68 | 997.79 | 2489.92 | 4324.50 | 36.15 | 12573 |
| 6 | 有 | 787.17 | 957.10 | 2429.08 | 4150.94 | 37.05 | 12573 |

全試行で出力IDは一致。単独の予備測定 ABBA では 19.75→19.13 tok/s と逆転し、改善幅は測定の揺れに近い。6並列の予備測定はビルドが重なったため除外。比較元は Rust の従来実装。c7a.8xlarge の実モデル速度、長文精度、llama.cpp 比は未測定。

```sh
export RUSTFLAGS='-C target-cpu=native'
cargo test --release --locked --bin qrox -- simd_quant --include-ignored --nocapture --test-threads=1
cargo build --release --locked
export QROX_THREADS=4,4,4,4,4,4,4,4,4 QROX_SIMD_QUANT=0,0,1,1,0,1,0,0,1
head -1 profiles/m1-qwen4/forward6.ids >target/one.ids
QROX_PREDICT=32 target/release/qrox "$QROX_FIRST_SHARD" --generate target/one.ids
QROX_PREDICT=16 target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/forward6.ids
```
