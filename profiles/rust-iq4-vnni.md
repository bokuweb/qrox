# IQ4_XS のスケールと符号補正

## 実モデルでの時間配分

M1 Pro 32 GiB、UD-Q4_K_M、[合成入力](m1-qwen4/forward6.ids)各12 ID、各32 ID生成。連続2回で生成 ID は全系列一致。初回トークンを除く31ステップの時間を集計した。

|実行順|生成時間|FFNと残差合成|Attentionと残差合成|合計 tok/s|
|---|---:|---:|---:|---:|
|1|9.412 s|5.057 s|2.408 s|19.76|
|2|5.175 s|2.022 s|1.688 s|35.94|

2回目でも FFN が39%。実行間の変動が大きく、ページフォールト数は未計測。ここには全量子化形式と共有 Expert を含む。以下の x86 専用変更は M1 の時間に影響しない。

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked
QROX_THREADS=4,4 QROX_PREDICT=32 target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/forward6.ids
```

## x86 合成ベンチ

Q4モデルの一部の gate/up で使う IQ4_XS が対象。UD-Q6_K の Q5_K / Q6_K には適用しない。
256要素ごとに8個の6ビット係数を可変シフトで展開し、VNNI の符号補正を Q8_K に格納済みの16要素ごとの和でまとめる。
重みの追加コピーはない。従来版、新版とも -128 を含む512通りをスカラー版と比較し、合成行列の全出力をビット比較する。
初回を除き各21試行、順序交替、1スレッド、中央値。2048列×512行が対象の Expert 1行列。残りは短い行と大きな作業集合のテスト。

|CPU・実行|列×行|従来 µs|変更後 µs|倍率|
|---|---:|---:|---:|---:|
|[Xeon 6975P-C](https://github.com/bokuweb/qrox/actions/runs/52220562332)|2048×512|35.217|31.799|1.11|
|同上|512×2048|35.452|32.032|1.11|
|同上|2048×65536|5171.903|4881.351|1.06|
|[EPYC 9V74](https://github.com/bokuweb/qrox/actions/runs/52220686647)|2048×512|52.909|42.373|1.25|
|同上|512×2048|41.252|37.206|1.11|
|同上|2048×65536|5296.551|4837.279|1.09|
|[Xeon 8573C](https://github.com/bokuweb/qrox/actions/runs/52220751188)|2048×512|66.627|51.486|1.29|
|[EPYC 9V45](https://github.com/bokuweb/qrox/actions/runs/52220927492)|2048×512|27.160|24.666|1.10|

Xeon 8573C で新版を既定にした後、1〜6入力のグループ投影と個別投影も一致した。Arm で同様に係数をまとめる試作は M1 Pro の2048×512行で24.8→26.8 µs（32ビット）、24.7→29.1 µs（16ビット）に遅くなったため採用していない。

```sh
rustc --edition 2021 -C target-cpu=native -O --test src/lib.rs -o /tmp/qrox-iq4
/tmp/qrox-iq4 iq4:: --include-ignored --nocapture
```

c7a.8xlarge の生成速度、6件の完了時間、抽出精度への効果は未測定。
