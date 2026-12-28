# 6件のうち一部だけが共有する入力を再利用する

Apple M1 Pro、4スレッド、Qwen4-35B-A3B UD-Q4_K_M の実重み。合成 ID を入力し、各系列8個を貪欲生成した。比較元は全6件の共通部分を既に共有する qrox。初回出力は入力処理と最初の1個を含み、モデルを開く時間は除外する。重みのページインは含む。

`QROX_PREFIX_GROUPS=1` で15組の先頭を比較する。先頭から完全に一致し、分岐後も6個以上共有できる区間を1回処理し、GDN、QSA、PLE の状態を各系列に引き継ぐ。各入力の最後の1個以上を残し、残りの長さを揃えて6系列をまとめて処理する。短い共通部分では状態の複製や個別処理の費用が上回り得るため、既定では無効。`QROX_PREFIX=0` も共有をすべて無効にする。

## 65個 × 6件

[入力](groups6.ids)の先頭8個は全件共通。偶数行と奇数行の各3件でさらに27個ずつ、その中の各2件でさらに18個ずつ一致する。処理した入力は350個から206個に減った。最初の1回を除き、無効、有効、有効、無効の順に測定した各2回の中央値。

Blood で分岐位置を求めた場合の結果。全5回で生成 ID 48個が一致し、Rust 初版の出力にも一致した。

| 共有追加 | 初回出力 | 完了 | 初回後の合計 tok/s |
|---|---:|---:|---:|
| 無効 | 8.185秒 | 9.288秒 | 38.05 |
| 有効 | 5.088秒 | 6.219秒 | 37.16 |

完了までで1.49倍。比較したのは重複する推論を省く効果で、言語間の速度差は測っていない。

## 956〜961個 × 6件

全件で600個、3件ずつでさらに344個を共有。入力5,751個のうち処理したのは従来2,751個、今回1,375個。分岐ごとに Rust で一致を調べた初版で、プロセスごとに順番を入れ替えた。

| 順序 | 共有追加 | 初回出力 | 完了 | 初回までの major faults | プロセス最大 RSS (MiB) |
|---|---|---:|---:|---:|---:|
| A 1回目 | 無効 | 79.13秒 | 81.07秒 | 217284 | 14298.5 |
| A 2回目 | 有効 | 35.07秒 | 36.25秒 | 3891 | 14683.4 |
| B 1回目 | 有効 | 44.56秒 | 45.90秒 | 117981 | 14322.2 |
| B 2回目 | 無効 | 72.02秒 | 73.54秒 | 4084 | 14654.3 |

各2回の平均完了時間は77.30秒から41.08秒で1.88倍。全4回で生成 ID 48個が一致した。2回目同士の入力処理では GDN と QSA の FFN 合計が26.80秒から13.20秒、Attention 合計が30.64秒から14.88秒。最大 RSS はプロセス中の累積値で、独立したメモリ増分を示さない。初回のページ読み込みの差が大きく、各モードの測定数も少ない。

共通部分の多い合成入力で入力処理を省いた効果に限る。生成中の1トークン当たりの高速化、実際の抽出正解率、AMD や llama.cpp 比はこの実験では測定していない。

## 再現

Blood v0.0.25 を PATH に置き、`QROX_FIRST_SHARD` に先頭の GGUF を指定する。通常の Rust 版では `QROX_BLOOD` を外す。

```sh
export QROX_BLOOD=1 RUSTFLAGS='-C target-cpu=native'
cargo test --release --locked --bin qrox prefix
cargo build --release --locked
mkdir -p build
QROX_THREADS=4,4,4,4,4 QROX_PREFIX_GROUPS=0,0,1,1,0 QROX_PREDICT=8 target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/groups6.ids >build/tree-blood.log
awk 'BEGIN{for(r=0;r<6;r++){for(t=0;t<944;t++)printf "%d ",100+(7919*t+(t>=600?100*(r%2):0))%32000;for(t=0;t<12+r;t++)printf "%d ",16+t+r;print ""}}' >build/groups-long.ids
QROX_THREADS=4,4 QROX_PREFIX_GROUPS=0,1 QROX_PREDICT=8 target/release/qrox "$QROX_FIRST_SHARD" --generate6 build/groups-long.ids >build/tree-long.log
QROX_THREADS=4,4 QROX_PREFIX_GROUPS=1,0 QROX_PREDICT=8 target/release/qrox "$QROX_FIRST_SHARD" --generate6 build/groups-long.ids >build/tree-reverse.log
```
