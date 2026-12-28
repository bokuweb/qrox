# DFlash2 による CPU 先読み

[LocalMaxxer の配布設定](https://github.com/LocalMaxxer/LocalMaxxer/blob/9e79fe7884d0c8d0e74fcb51e85db691d7022f88/app/src/main/downloads.ts) と同じ [RadixArk Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) を使用。Rust で BF16 の行列をロード時に Q8_0 に丸め、前後のトークンの関係を表す2つの表は BF16 のまま参照する。正規化係数を含む重みの合計は約514 MiB。変換中は一時的に元のファイルもメモリに置く。ファイルの SHA-256 は下記の取得時に照合する。ローダーはサイズ、型、形状と範囲を確認する。

本体の層番号を0から数え、20・24・28・32・36層目の Attention 入力を取得する。[LocalMaxxer の中間出力取得位置](https://github.com/LocalMaxxer/LocalMaxxer/blob/9e79fe7884d0c8d0e74fcb51e85db691d7022f88/engine/src/gmodel.rs#L3223-L3234) に対応する。確定した位置のみを補助モデルの履歴に加え、2048位置の窓で参照する。補助モデルは5層、因果 Attention、起点1個とマスク5個を一括処理する。出力行列を本体と共有し、各位置の上位16候補を再評価する。確定には既存の6位置 greedy 検証とキャッシュ復旧を用いる。元の BF16 実装との中間値一致は未検証。

## 再現

```sh
mkdir -p build/dflash
curl -fL https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/model.safetensors -o build/dflash/model.safetensors
echo '50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d  build/dflash/model.safetensors' | shasum -a 256 -c -
cargo build --release --locked --bin qrox
QROX_DFLASH=build/dflash/model.safetensors QROX_DFLASH_ENABLE=0,1,1,0 \
  QROX_THREADS=4,4,4,4 QROX_PREDICT=24 target/release/qrox "$QROX_FIRST_SHARD" --generate profiles/m1-qwen4/variable.ids
```

単独生成のみ。パスを指定すると既定で有効。明示的に `QROX_EXAMPLE=1` などの候補生成も指定した場合はその候補を優先し、不足時のみ補助モデルを実行する。補助モデルを使用する回は長い候補の連結を止める。通常生成を含む比較でも重みは最初に一度だけ読み込む。オフの回も補助モデルの重みを保持する。

## M1 Pro 実モデル

Qwen4 UD-Q4_K_M、4スレッド、[合成番号抽出](variable.ids) 97入力・24出力。生成速度は最初の1個を除いた23個。CPU時間とメジャーページフォールトは生成区間の値。全体はモデルの読み込みを除く。補助モデル準備は1.11秒。

| 順番 | 先読み | 採用 | tok/s | CPU秒 | メジャーフォールト | 全体秒 |
|---|---|---:|---:|---:|---:|---:|
| 1 | 無効 | — | 1.046 | 6.77 | 165985 | 81.63 |
| 2 | 有効 | 15/15 | 2.717 | 5.60 | 119128 | 44.31 |
| 3 | 有効 | 15/15 | 3.039 | 4.37 | 91635 | 34.72 |
| 4 | 無効 | — | 2.620 | 5.98 | 104018 | 26.18 |

4回とも[通常生成](replay/variable.ids)と全IDが一致。補助モデル3回分の履歴処理・5層・出力処理は順に54/248/93 ms、129/345/123 ms。スワップ使用量約21 GiBで、同じ設定の初回と最終回に大きな差があり、別のビルドとも一部重なった。入力込みの最短は通常生成。CPU時間は2回平均で6.38秒から4.98秒に減った。固定版 llama.cpp との比較や専有 EPYC の結果は含まない。

## 自由文と休止制御

[自由文](story.ids) は `Once upon a time, in a small village` を BOS なしで変換した9入力、24出力。先読みを連続実行すると10回の検証で50候補中8個を採用した。18位置の状態を復旧し、[出力](replay/story.ids)は通常生成と全ID一致。初回は先読みあり0.961 tok/s、なし4.620 tok/s。生成CPU時間はそれぞれ12.59秒、4.22秒で、メジャーフォールトは234710件、11263件だった。

このため学習済み候補の採用が2回連続で各回1個以下なら、次の24トークンは通常生成に戻す。比較時は `QROX_DFLASH_BACKOFF=0` で解除できる。採用数による休止は要求長に依存せず、速度計測による `QROX_DRAFT_RATE` と併用できる。

```sh
QROX_DFLASH=build/dflash/model.safetensors QROX_DFLASH_ENABLE=0,1,1,0 \
  QROX_DFLASH_BACKOFF=1,1,0,1 QROX_THREADS=4,4,4,4 QROX_PREDICT=24 \
  target/release/qrox "$QROX_FIRST_SHARD" --generate profiles/m1-qwen4/story.ids
```

番号抽出は休止制御と長文の履歴窓制限を追加する前に測定した。以下は両方を追加した後の自由文の再測定。4回とも前の2回と同じ24個のIDを出力した。

| 順番 | 先読み | 採用 | 検証回数 | 復旧位置数 | tok/s | CPU秒 | メジャーフォールト | 全体秒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 無効 | — | 0 | 0 | 2.102 | 6.85 | 138267 | 15.49 |
| 2 | 休止あり | 0/10 | 2 | 2 | 1.798 | 9.81 | 203383 | 20.18 |
| 3 | 休止なし | 8/50 | 10 | 18 | 0.847 | 13.98 | 295595 | 35.06 |
| 4 | 無効 | — | 0 | 0 | 0.954 | 6.41 | 132957 | 30.04 |

休止により生成CPU時間は連続実行比で約30%減ったが、通常生成平均6.63秒と比べると約48%多い。4回目は別のコンパイルと重なった。通常生成でも速度が2倍以上変動しており、実時間での安定した高速化は確認できていない。

## 8ヘッドで履歴を共有する変更

補助モデルの注意計算で、同じキーと値を参照する8個のクエリヘッドをまとめた。内積はヘッド方向に並列化し、各ヘッド内の加算順は維持した。6位置 × 2組で独立した作業は12個になる。32コア環境での効果は未検証。

```sh
RAYON_NUM_THREADS=4 QROX_DFLASH=build/dflash/model.safetensors \
  cargo test --release --locked --bin qrox profile_dflash_layers -- --ignored --nocapture
```

M1 Proで実際の補助モデル重みを読み込み、合成した入力とKV履歴を使った。各位置で旧・新・新・旧の順に6巡し、方式ごとに12回の中央値を取った。5層を通した6位置 × 2048次元の出力を毎回比較し、全要素が一致した。位置4127でも履歴窓の上限は2048。表は3プロセスで得た中央値の中央値。補助モデルの履歴作成、候補選択、Qwen4本体による検証は含まない。6位置は単一要求内の先読みで、6件並列の測定ではない。

| 位置 | 従来の5層 (ms) | 変更後の5層 (ms) | 短縮率 |
|---:|---:|---:|---:|
| 96 | 53.096 | 60.368 | −13.7% |
| 956 | 105.870 | 75.516 | 28.7% |
| 4127 | 104.340 | 65.740 | 37.0% |

プロセス間でばらつきが大きく、例えば956位置の従来処理は59.614〜119.620 ms。各プロセス内で比べると956位置は25〜37%、4127位置は30〜37%短縮した。96位置は3回中2回遅くなったため、履歴128未満は従来処理を維持する。128は暫定値で、測定で特定した分岐点ではない。ベンチマークは分岐を通さず両方式を直接比較する。
