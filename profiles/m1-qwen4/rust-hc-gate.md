# 単独生成の残差混合

`QROX_FUSE_GATE=1` では Q8 の上向き射影を128列ずつ分担し、各ワーカーが4ストリームの同じ列の sigmoid と重み付き和まで計算する。8,192要素の中間配列をワーカーごとの128要素に縮小した。加算順は固定。既定は無効。6位置の一括処理には適用しない。

M1 Pro、Qwen4-35B-A3B UD-Q4_K_M。第1層の Attention 前の残差混合全体で実重みと合成の残差を使用。8回の準備後、無効・有効・有効・無効を100組実施。200回ずつの中央値。全試行で混合結果のビット列と注入係数が従来版と一致。

| スレッド | 無効 µs | 有効 µs | 速度比 |
|---:|---:|---:|---:|
| 2 | 114.10 | 104.02 | 1.097 |
| 4 | 131.48 | 133.38 | 0.986 |
| 8 | 129.52 | 129.96 | 0.997 |

## 単独生成

同じ実重みで合成入力12個から24個を生成。初回を除いて各4回の中央値。最初の出力後の23個が対象。混合時間は GDN と QSA の mix_ms の合計。

| スレッド | 無効 → 有効 tok/s | 混合時間 ms |
|---:|---:|---:|
| 4 | 9.82 → 9.13 | 460.93 → 511.58 |
| 2 | 14.49 → 14.05 | 238.20 → 237.61 |

初回を含む18回すべてで出力 ID が一致した。初回を除く生成中の major fault は全試行で0。4スレッド指定でも実効0.84〜1.64コアと負荷の変動があり、スレッド数間の直接比較には向かない。2スレッドの単層測定で見えた改善も生成全体では再現しなかった。

```sh
export RUSTFLAGS='-C target-cpu=native'
cargo test --release --locked --bin qrox profile_hc_gate -- --ignored --nocapture
cargo build --release --locked
mkdir -p build
head -1 profiles/m1-qwen4/forward6.ids >build/one.ids
for t in 4 2; do
  QROX_FUSE_GATE=0,0,1,1,0,1,0,0,1 QROX_PREDICT=24 QROX_THREADS=$t,$t,$t,$t,$t,$t,$t,$t,$t target/release/qrox "$QROX_FIRST_SHARD" --generate build/one.ids
done
```
