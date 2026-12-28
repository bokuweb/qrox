# 6並列の履歴を使った投機的デコード

M1 Pro、4スレッド、実モデル Qwen4-35B-A3B UD-Q4_K_M、合成の数字列。入力長は12〜17、出力は各48トークン。初回を除いた ABBA 順の実測。表は最初の出力を除く282トークンの合計速度。比較元は同じ Rust エンジンでの通常生成。

| 条件 | 通常 tok/s | 投機あり tok/s |
|---|---|---|
| 既定 | 36.15、31.71 | 34.95、29.72 |
| FFN30 と WIDE_Q45 を両方有効 | 34.81、36.42 | 30.82、36.17 |

全試行で候補150個すべてが採用されても、安定した高速化は見られなかった。通常生成でも6系列で重みを共有しており、検証時も6列ずつ計算する。さらに既定の投機ありでは状態の保存に84〜105msかかった。既定は無効のままとする。AMD、長文抽出精度、llama.cpp 比はこの試験では測っていない。

6系列すべてで候補があり、各系列に6トークン以上の余裕がある場合のみ検証する。各系列で一致した候補の直後までモデルの出力を確定し、ずれた位置を保持して処理を続ける。先に完了した系列があれば残りを個別に生成する。Blood の [lookup_keep6](../../blood/lookup.blood) は採用長の計算を独立に試す。モデル推論は Rust。

別の入力 lookup6-miss.ids（16〜21トークン、各40生成）で候補149/150を採用。1系列だけ5位置を復元し最後の1トークンを個別に生成した。通常、射影再利用、再計算で240個の出力IDが完全一致。復元区間は再利用8.58ms、再計算253.46ms。各1回で保存時間は含まない。

```sh
export RUSTFLAGS='-C target-cpu=native'
cargo build --release --locked
for wide in 0 1; do
  QROX_FFN30=$wide QROX_WIDE_Q45=$wide QROX_THREADS=4,4,4,4,4 \
    QROX_LOOKUP=0,0,1,1,0 QROX_PREDICT=48 target/release/qrox \
    "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/lookup6.ids
done
cargo test --release --locked --test forward -- lookup --ignored --test-threads=1
```
