# Expert の Q4_K / Q5_K 単一入力

M1 Pro、4スレッド、UD-Q4_K_M、固定入力 forward6.ids（12 ID×6）を各64個生成。f6305ea で起動から3秒後に macOS の sample を8秒間、1 ms 間隔で採取。Q5_K 単一入力が5454サンプル、Q4_K 単一入力が3733、Q6_K 単一入力が1855。採取区間は主に入力処理で、全生成の比率には換算しない。

この試行の初回出力は10.50秒、以降は38.96秒。そのうち FFN は29.15秒、Attention は5.34秒。decode 時に major fault が777181件、平均使用コア数は1.30。ページ待ちの影響が大きい可能性があり、ウォーム時の比較には使わない。

## 変更点

各 Q8_K 入力ブロックの16個の部分和を8個にまとめ、全出力行で使い回す。32個の i8 の和は -4096〜4064 で i16 内に収まる。固定幅は gate/up の8ブロックと down の2ブロック。追加の一時領域は入力あたりそれぞれ128 B、32 B。重みの複製は不要。共有する入力が2件以上のペア・グループ積は従来どおり。

```sh
mkdir -p build
rustc --edition 2021 -C target-cpu=native -O benches/q45_group.rs -o build/q45_group
build/q45_group | grep 'inputs=1'
RUSTFLAGS='-C target-cpu=native' cargo build --release --locked
export QROX_THREADS=4,4,4,4,4,4,4,4,4 QROX_FIXED_Q4=0,0,1,1,0,1,0,0,1
head -1 profiles/m1-qwen4/forward6.ids >build/one.ids
QROX_PREDICT=16 target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/forward6.ids
QROX_PREDICT=32 target/release/qrox "$QROX_FIRST_SHARD" --generate build/one.ids
```

## 1入力の合成行列積

1スレッド、4回のウォームアップ後に交互に32回計測した中央値（µs）。毎回すべての行の出力をビット単位で比較した。512行は gate/up、2048行は down の形状。[EPYC 9V74](https://github.com/bokuweb/qrox/actions/runs/52226761650) は GitHub Actions の CPU。

|CPU|量子化|512行 従来→固定|2048行 従来→固定|
|---|---|---:|---:|
|M1 Pro|Q4_K|26.98→26.29|27.92→27.35|
|M1 Pro|Q5_K|35.83→40.67|37.35→42.94|
|EPYC 9V74|Q4_K|29.17→26.40|37.37→32.59|
|EPYC 9V74|Q5_K|36.77→35.45|36.89→34.87|
|[EPYC 9V45](https://github.com/bokuweb/qrox/actions/runs/52226892488)|Q4_K|16.22→14.61|16.24→14.95|
|EPYC 9V45|Q5_K|20.16→18.06|20.33→19.08|

## M1 Pro 実モデル

Q4_K のみ切り替え、Q5_K は従来版。最初の1回は除外して各4回の中央値。全試行で生成 ID が一致。FFN は GDN 30層分。最大 RSS は2条件共通のプロセス累積値。

|系列|出力数/件|合計 tok/s 従来→固定|decode ms 従来→固定|FFN ms 従来→固定|最大 RSS MiB|
|---|---:|---:|---:|---:|---:|
|1|32|16.93→17.41|1832→1781|392→383|6017|
|6|16|34.56→33.90|2607→2655|736→736|12824|

単独の最初の比較で従来313件、固定96件、6系列の従来で287件の major fault が発生。他は0件。数%の差には実行間の揺れを含む。

Rust CLI の生成時、AMD CPU で AVX-512 VNNI、BW、AVX2 を有効にビルドした場合に両方を既定で使う。従来の比較には QROX_FIXED_Q4=0 QROX_FIXED_Q5=0 を指定する。他環境では各変数を1に設定した場合に有効。AMD の既定値は2台の合成試験に基づく暫定選択で、c7a.8xlarge の実モデル生成は未測定。
