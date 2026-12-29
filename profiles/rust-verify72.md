# 6系列 × 12位置の語彙層を1回で走査する

`QROX_VERIFY72=1` は `--generate6` で `QROX_SIX12=1` により全系列が12位置まで延長されたときだけ効く。単独生成の `QROX_DRAFT72` は前半で候補が外れれば後半を省けるため、その経路は変更しない。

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
