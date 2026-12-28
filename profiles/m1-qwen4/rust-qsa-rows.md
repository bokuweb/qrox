# 6系列のQSAを同時に処理する

Qwen4-35B-A3B UD-Q4_K_M の実重み、Apple M1 Pro 32 GiB、4スレッドで測定した。Rust の `--generate6` に `QROX_QSA_ROWS=1` を指定すると、Q・K・V の射影後、各系列の KV 追加、プール選択、Attention を同じ Rayon プールに渡す。各系列は専用のキャッシュ末尾と出力領域を持ち、共通のプレフィックスを読み取り専用で参照する。128位置以降では既存のヘッド並列化も併用できる。単一系列の連続6位置は順序依存があるため従来どおり順に計算する。

## 第3層での比較

各系列の開始位置を表の値から0〜5位置ずらした。KV・プールの初期値と隠れ状態は合成データ。入出力射影を含む6系列1ステップの時間を実行順を入れ替えながら36回測定し、最初の5回を除いた中央値を示す。

| 開始位置 | 系列を順に処理 µs | 系列並列 µs | 速度比 |
|---:|---:|---:|---:|
| 64 | 1703.1 | 1255.3 | 1.36 |
| 956 | 3299.8 | 2709.9 | 1.22 |
| 4096 | 6298.9 | 5461.5 | 1.15 |

各ステップの射影出力が有限で一致し、最後の KV、プール、未集約のキーも一致した。4,096位置の試験には疎なプール選択も含む。

## 再現手順

Blood 0.0.25 を PATH に置き、モデルの先頭シャードを QROX_FIRST_SHARD に設定する。

```sh
export RUSTFLAGS='-C target-cpu=native' QROX_BLOOD=1
cargo test --release --locked --bin qrox profile_qsa_rows -- --ignored --nocapture
cargo build --release --locked
QROX_THREADS=4,4,4,4,4 QROX_TEMPLATE_ONLY=1 QROX_QSA_ROWS=0,0,1,1,0 QROX_PREDICT=36 \
  target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/parcel6.ids
cargo test --release --locked --test forward lookup_six_recovers -- --ignored --test-threads=1
```

## 40層での生成

[小包番号の合成入力](parcel6.ids)を使い、各97トークンから36トークンを生成した。Blood での形式に基づく先読みを全試行で有効にした。初回を除き、以下は実行順。速度は各系列の最初のトークンを除く合計210個から算出した。完了時間には入力処理も含む。

| 系列並列 | QSA Attention ms | 合計 tok/s | 完了秒 | 生成中のメジャーページフォールト |
|---|---:|---:|---:|---:|
| 無効 | 655.37 | 34.754 | 16.82 | 2670 |
| 有効 | 532.00 | 29.346 | 18.27 | 1073 |
| 有効 | 464.75 | 37.806 | 16.57 | 0 |
| 無効 | 650.07 | 36.461 | 16.64 | 0 |

出力 ID は216個すべて同一で、各回で先読み候補90個をすべて採用した。生成中の QSA の Attention 時間は平均652.72 ms から498.38 ms へ23.6%短縮した。系列並列の2回の間で GDN 全体が4.84秒から3.59秒へ変動した。合計速度の算術平均は無効35.61 tok/s、有効33.58 tok/s で、生成全体への改善は確認できていない。既定では無効とする。
