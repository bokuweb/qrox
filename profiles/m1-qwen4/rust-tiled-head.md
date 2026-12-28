# 語彙出力の最大値探索と最終層の入力処理

Qwen4-35B-A3B UD-Q4_K_M、M1 Pro、4スレッド。Rust 単体で合成した入力 ID を実重みに通した。以下の単独比較は同一プロセス内で最初の1回を除外し、無効・有効を各4回測った中央値。生成 ID は全試行で比較した。JSON Schema 制約や抽出の採点は含まない。

## 語彙出力

`QROX_TILED_HEAD=1` で greedy 生成時に語彙を256行ずつに分割する。各ワーカーが手元で最大値を求め、最後に結果を統合する。同点ならトークン ID が小さい方を選び、非有限値はエラーとする。予測候補をまとめて検証する場合も各位置で語彙全体を比較する。

スコア配列は従来の 248320 × 系列数 × 4 バイトから、実行中のタイルごとに 256 × 系列数 × 4 バイトになる。6並列の場合は全体で5.68 MiBから各ワーカー6 KiBへ縮小する。実際のピーク RSS は未測定。

| 入力 → 生成 | 語彙分割 | 初回後の出力層合計 ms | 合計 tok/s | 総時間 ms |
|---|---|---:|---:|---:|
| 1系列 12 → 32 | 無効 | 187.5 | 18.35 | 1987 |
| 1系列 12 → 32 | 有効 | 171.5 | 18.41 | 1980 |
| 6系列 各12 → 16 | 無効 | 253.3 | 35.18 | 4293 |
| 6系列 各12 → 16 | 有効 | 237.9 | 37.08 | 4138 |

この比較では最終層の省略と Q8 入力の並べ替えを無効化した。6系列の総時間差のうち出力層の短縮は約15 ms。ほかの区間も変動したため、全体の差をすべて語彙分割の効果とは判断できない。

## 最終層のキャッシュ更新

`QROX_PRUNE_LAST=1` で、最終層の出力を使わない位置では Attention への入力混合と KV・索引の更新だけを行う。Query、Attention の重み付けと出力射影、後段の混合と FFN を省く。プロンプト末尾の採点位置と投機的デコードの検証位置はすべて通常通り計算する。6系列の共通入力と予測棄却後の再実行では、採点しない全位置が対象になる。

第3層の実重みで合成した隠れ状態を2,064位置分与え、54位置で共通部分を切り離した。各6位置の処理後に未完成のプールを照合し、最後に共有部分を含む全 KV と完成したプール、次の位置の出力2,048要素の一致を確認した。この層の Attention だけの累計は通常 1057 ms、キャッシュ更新だけで 95 ms。省略できるのは最終層の未採点位置に限る。

次は語彙分割を有効にし、最終層の処理だけを切り替えた実測。Attention と FFN は入力時の QSA 全10層の合計。

| 入力 → 生成 | 省略 | Attention ms | FFN ms | 初回 ms | 総時間 ms |
|---|---|---:|---:|---:|---:|
| 1系列 180 → 8 | 無効 | 503 | 468 | 4591 | 4973 |
| 1系列 180 → 8 | 有効 | 470 | 397 | 4491 | 4906 |
| 6系列 各12 → 16 | 無効 | 156 | 180 | 1707 | 4119 |
| 6系列 各12 → 16 | 有効 | 150 | 163 | 1806 | 4389 |

6並列での入力時の QSA 処理は短くなったが、この測定では全体の中央値が悪化した。短い6系列の総時間の範囲は無効で4094〜5129 ms、有効で4100〜4714 ms。通常の生成位置では毎回最終層まで実行しており、生成中の速度改善はこの省略からは期待できない。


## 両方を併用した場合

各65トークンの6系列で各8トークンを生成し、共通部分の再利用を無効にした。初回を除き、無効・有効・有効・無効の順に測定した。両機能は既定で有効。

| 設定 | 初回 ms | 初回後の合計 tok/s | 総時間 ms（2回） |
|---|---:|---:|---:|
| 両方無効 | 9033 | 35.65 | 10394, 10032 |
| 両方有効 | 8606 | 37.42 | 9720, 9735 |

総時間の平均は10.21秒から9.73秒へ約4.8%短縮。試行数は少なく、EPYC や長文抽出での効果は未確認。

## 再現

```sh
export QROX_FIRST_SHARD=/path/to/first-shard.gguf
export RUSTFLAGS='-C target-cpu=native'
cargo build --release --locked
cargo test --release --locked --bin qrox cache_only_preserves -- --ignored --nocapture
cargo test --release --locked --test forward -- --ignored --test-threads=1
mkdir -p build
head -1 profiles/m1-qwen4/forward6.ids >build/one.ids
awk 'BEGIN { for (i=0;i<180;i++) printf "%d%s",100+(i*7919)%32000,(i==179?"\n":" ") }' >build/temporal.ids
export QROX_THREADS=4,4,4,4,4,4,4,4,4 QROX_PACK_Q8=0
export QROX_TILED_HEAD=1,0,1,1,0,1,0,0,1 QROX_PRUNE_LAST=0
QROX_PREDICT=32 target/release/qrox "$QROX_FIRST_SHARD" --generate build/one.ids
QROX_PREDICT=16 target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/forward6.ids
export QROX_PRUNE_LAST=1,0,1,1,0,1,0,0,1 QROX_TILED_HEAD=1
QROX_PREDICT=8 target/release/qrox "$QROX_FIRST_SHARD" --generate build/temporal.ids
QROX_PREDICT=16 target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/forward6.ids
QROX_THREADS=4,4,4,4,4 QROX_TILED_HEAD=1,0,1,1,0 QROX_PRUNE_LAST=1,0,1,1,0 QROX_PREFIX=0 QROX_PREDICT=8 target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/prefix6.ids
```
