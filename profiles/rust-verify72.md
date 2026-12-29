# 6系列 × 12位置の語彙層を1回で走査する

`QROX_VERIFY72=1` は `--generate6` で `QROX_SIX12=1` により全系列が12位置まで延長されたときだけ効く。単独生成で `QROX_DRAFT72=1` を使う場合も `QROX_VERIFY72=1` で一括走査に切り替わる。既定の2分割は前半で候補が外れれば後半を省ける。

従来は3系列分の36位置を採点した後、残り3系列のために同じ語彙重みをもう一度走査した。新経路は語彙を行単位で分割し、各タイルを12組の6列積で共有する。全語彙の採点と各位置の積和順序を維持する。通常の Q8_0 では 248320 行 × 64 ブロック × 34 バイトの範囲を1回分まとめられる。これはキャッシュ再利用の機会で、実際のDRAM転送量は未測定。入力バッファは36位置分の76.5 KiB増える。

## 合成ベンチ

4スレッド、乱数の Q8_0 重みと入力で、36位置を2回と72位置を1回の勝者IDを毎回全列照合した。順番を交互に8組計測し、初回を除く7組の中央値を使用する。stream は AVX-512 VNNI を含む対応ビルドのみ。

```sh
export RUSTFLAGS="-C target-cpu=native" QROX_PROFILE_VERIFY72=1
cargo test --release --locked --bin qrox profile_direct_verification -- --ignored --nocapture
QROX_PROFILE_STREAM=1 cargo test --release --locked --bin qrox profile_direct_verification -- --ignored --nocapture
```

[AMD EPYC 9V45 の実行記録](https://github.com/bokuweb/qrox/actions/runs/52420496350)。表の各列は独立に3回の中央値を取った。倍率は各回の従来時間を新時間で割ったもの。全72位置で選択IDが一致した。

|カーネル|行数|36位置 × 2 (ms)|72位置 (ms)|倍率|
|---|---:|---:|---:|---:|
|packed|64|358.337|348.925|1.027×|
|packed|48|352.017|341.328|1.025×|
|packed|96|348.224|342.208|1.017×|
|stream|64|223.376|205.176|1.090×|
|stream|48|220.395|201.814|1.092×|
|stream|96|220.814|202.414|1.096×|

測定は語彙層のみ。モデルの他の層、候補の生成、検証の成功率は含まない。M1 Pro の合成測定は他のビルドと重なり、行数ごとに0.822〜1.259倍に振れたため採用判断には使わなかった。

## 実モデルの比較手順

[転記用の合成入力](m1-qwen4/online-example.md)を使用する。ログの `long_attempts` が正であること、4回とも全系列で生成IDが一致することを確認する。対応する x86 ビルドでは `QROX_VERIFY36=stream` に変更できる。

```sh
unset QROX_DFLASH
QROX_THREADS=4,4,4,4 QROX_TRACE_ROUTES=1 QROX_PREDICT=29 \
QROX_MMAP_Q8=1 QROX_TEMPLATE_ONLY=1 QROX_EXAMPLE_ONLINE=1 \
QROX_VERIFY36=1 QROX_FFN36=1 QROX_SIX12=1 QROX_VERIFY72=0,1,1,0 \
target/release/qrox "$QROX_FIRST_SHARD" --generate6 build/variable-six.ids
```

## 単独生成での早期終了

`QROX_VERIFY_PROBE=1` は、単独生成で12〜36位置（6の倍数）、または一括走査の72位置を検証する際に使える。対象は先頭から最大36位置までで、最後の6位置は除く。対象にIDが3072未満の候補があれば先頭3072語だけを採点する。候補がその範囲で負けた最初の位置を含む6位置単位の区間まで、全248320語を採点し直す。全語彙で不一致を確認できた場合のみ、そこで確定して後続位置の語彙計算を省く。確認できなければ従来の全位置検証に戻る。Transformer本体の計算は既に終わっている。

`probe_saved_positions` は省いた全語彙計算の位置数。`probe_fallback` は短縮した全語彙走査で不一致が確認できず再実行した回数。候補がすべて当たる場合は事前採点の分だけ仕事が増えるため既定では無効。

```sh
export RUSTFLAGS="-C target-cpu=native" QROX_PROFILE_PROBE=1
cargo test --release --locked --bin qrox profile_direct_verification -- --ignored --nocapture
QROX_PROFILE_STREAM=1 cargo test --release --locked --bin qrox profile_direct_verification -- --ignored --nocapture
```

[AMD EPYC 9V45、4スレッドの合成測定](https://github.com/bokuweb/qrox/actions/runs/52422865562)。36位置のうち35個が候補。乱数重みの先頭3072語のスケールを大きくし、全位置の勝者がその中に入るようにした。1件だけ候補を変更する場合と全候補一致を比較した。交互に8組走らせて初回を除いた7組の中央値。採点した全位置の勝者IDは通常の36位置検証と一致した。

|方式|最初の不一致|通常 ms|事前採点あり ms|倍率|
|---|---|---:|---:|---:|
|raw|1番目|127.535|27.843|4.581|
|raw|14番目|128.392|69.204|1.855|
|raw|なし|129.179|131.397|0.983|
|stream|1番目|79.732|27.611|2.888|
|stream|14番目|79.750|47.973|1.662|
|stream|なし|79.728|80.838|0.986|

語彙層のみの比較で、実際の日本語入力でどれだけ候補の不一致を検知できるかは未測定。6並列や実モデル生成全体、llama.cpp比の倍率には換算できない。

### 候補IDを集める方式

`QROX_VERIFY_PROBE=compact` は、先頭128語と、先読み中に現れる全候補の重みを連続した領域にコピーして採点する。重複は除き、同点の優先順位を保つためID順に並べる。36位置では最大163語（Q8_0の重み346.375 KiB）、72位置では最大199語（422.875 KiB）。全語彙による確認と復帰は同じ。正しい次トークンがこの集合にないと不一致を見逃し得るが、その場合も通常の検証まで実行する。

再現には上の合成測定の環境変数に `QROX_PROFILE_COMPACT=1` を加える。勝者をID 100000〜103071に限定し、誤候補を置いた位置の正解IDを後続の35番目に入れて集合内に競合があるケースを作る。実際の日本語でこの条件が何割成立するかを示す測定ではない。

実モデルでは以下の順で切り替え、全出力ID、生成時間、短縮できた位置数を比較する。

```sh
unset QROX_DFLASH
QROX_MMAP_Q8=1 QROX_THREADS=4,4,4,4 QROX_PREDICT=79 \
QROX_EXAMPLE=1 QROX_RECORDS=1 QROX_DRAFT_ADAPTIVE=1 \
QROX_DRAFT72=1 QROX_VERIFY72=1 QROX_VERIFY_PROBE=0,compact,compact,0 \
target/release/qrox "$QROX_FIRST_SHARD" --generate profiles/m1-qwen4/parcel-long.ids
```

[AMD EPYC 9V45、4スレッドの compact 合成測定](https://github.com/bokuweb/qrox/actions/runs/52423283503)。上記と同じ交互8組、初回除外の中央値。採点した全位置で通常版と勝者IDが一致した。低ID版とは候補と重みが異なるため、各行の通常版と比較する。

|方式|最初の不一致|通常 ms|compact ms|倍率|
|---|---|---:|---:|---:|
|raw|1番目|128.737|25.977|4.956|
|raw|14番目|135.163|70.685|1.912|
|raw|なし|130.590|130.577|1.000|
|stream|1番目|81.144|27.060|2.999|
|stream|14番目|80.998|47.547|1.704|
|stream|なし|81.194|81.647|0.994|
