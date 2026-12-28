# GDN の6系列と連続6位置の比較

M1 Pro 32 GiB、4スレッド、Qwen4-35B-A3B UD-Q4_K_M の実重みと合成トークンを使用。各設定で同じ Rust の greedy 生成を使った。どちらも複数ワーカーと `QROX_GDN_FUSED=1` が必要。

## 6系列の同時生成

`QROX_GDN_PIPELINE6=1` では6列の QKVZ 射影後、Q/K を共有する値ヘッド i と i+16 を組にして処理する。各ワーカーは必要な128チャネルだけ読み、畳み込み、再帰状態の更新、ゲート、Q8 量子化までを担当する。通常時に各系列で確保していた12,288要素の投影コピーを省く。先読みを検証するときの復元用コピーは残す。

[合成入力](forward6.ids)各12トークンから16トークン生成。初回を除いた各4回の中央値。速度は最初の1個を除いた合計90トークンで計算した。9回とも96個の出力 ID が一致した。

| 設定 | GDN Attention ms | 生成時間 ms | 初回込み完了 ms | 合計 tok/s | 範囲 tok/s |
|---|---:|---:|---:|---:|---:|
| 既定 | 672.15 | 2723.71 | 4832.42 | 33.08 | 31.34〜34.43 |
| 2ヘッド単位 | 644.41 | 2638.59 | 4499.18 | 34.11 | 27.80〜34.39 |

速度の中央値は3.1%増えたが、試行間の変動が大きい。層単体でも差が小さいため、既定では無効にした。

## 連続6位置の入力処理

`QROX_GDN_STRIPE=1` は `QROX_GDN_TEMPORAL=1` を含む。ヘッド全体の64 KiBを毎回更新する代わりに、16行の8 KiBずつ6位置の更新を済ませる。各行の更新順を維持し、128行の出力が揃ってから RMS 正規化を行う。独立した6系列の通常生成には適用しない。

## 層単体

入出力射影を含む時間。合成の隠れ状態で実行順を交互に入れ替え、69回中最初の4回を除いた中央値。全出力が有限で一致し、最後の畳み込み履歴と再帰状態も一致した。連続6位置の比較元はヘッド全体をまとめて処理する既存の temporal 設定。

| 層 | 6系列 既定→2ヘッド µs | 連続6位置 64→8 KiB µs |
|---:|---:|---:|
| 0 | 1362.58 → 1398.21 | 1408.25 → 1386.25 |
| 17 | 1284.17 → 1320.29 | 1404.21 → 1397.71 |
| 38 | 1377.00 → 1348.58 | 1438.75 → 1462.83 |

## 180トークンの入力と4トークンの生成

初回を除く実行順。全7回の出力 ID は一致。入力時の GDN は Attention と残差合成を含む。

| 設定 | 入力 GDN ms | 最初の出力まで ms | 完了 ms |
|---|---:|---:|---:|
| 既定 | 1839.83 | 6021.40 | 6209.07 |
| 64 KiB | 1316.89 | 4739.45 | 4913.77 |
| 8 KiB | 1443.16 | 4849.21 | 5030.63 |
| 8 KiB | 1306.20 | 4594.35 | 4764.27 |
| 64 KiB | 1318.27 | 4614.67 | 4783.86 |
| 既定 | 1476.97 | 4800.35 | 4971.89 |

8 KiB 分割で従来の64 KiBから安定した短縮は確認できず、既定では無効とした。対象の AMD、UD-Q6_K、実文書での抽出は未測定。

## 再現

Blood 0.0.25 を PATH に置き、先頭の GGUF を QROX_FIRST_SHARD に設定する。先読みは使わない。

```sh
export RUSTFLAGS='-C target-cpu=native' QROX_BLOOD=1
cargo test --release --locked --bin qrox profile_fusion -- --ignored --nocapture
cargo build --release --locked
QROX_THREADS=4,4,4,4,4,4,4,4,4 QROX_GDN_PIPELINE6=0,0,1,1,0,1,0,0,1 QROX_PREDICT=16 \
  target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/forward6.ids
mkdir -p build
awk 'BEGIN{for(i=0;i<180;i++)printf "%d ",100+(i*7919)%32000;print ""}' >build/stripe.ids
QROX_THREADS=4,4,4,4,4,4,4 QROX_GDN_TEMPORAL=0,0,1,1,1,1,0 QROX_GDN_STRIPE=0,0,0,1,1,0,0 QROX_PREDICT=4 \
  target/release/qrox "$QROX_FIRST_SHARD" --generate build/stripe.ids
cargo test --release --locked --test forward -- --ignored --test-threads=1 lookup_six_recovers prefill_preserves_generation
```
