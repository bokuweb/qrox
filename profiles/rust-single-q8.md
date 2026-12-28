# 単独生成の Q8_0 行列積

Rust の単独入力投影と語彙層で同じ入力ブロックを R 行に共有する。
`QROX_SINGLE_Q8` は 2, 4, 8, 12, 16 を指定できる。macOS arm64 dotprod は2、他は4が既定。
6列同時計算には影響しない。重みの並べ替えやモデル用メモリの追加は不要。

## M1 Pro、4スレッド、実モデル UD-Q4_K_M

[固定入力](m1-qwen4/forward6.ids)の1行目（合成12 ID）。同一プロセスの先頭1回を除き、各4回の中央値。最初の生成トークンを除く decode。

|生成数|従来4行 tok/s|2行 tok/s|比率|
|---:|---:|---:|---:|
|24|16.89|17.79|1.053|
|48|15.89|17.23|1.084|

各試験内の全9回で生成 ID が一致。48生成時の2行は15.40〜18.04 tok/sでばらつく。
8行は24生成の別試験で14.65→10.69 tok/s、ビルドと一部重なったため参考値。
ここでの一致は Rust 内の比較。llama.cpp との差は[既存の照合記録](m1-qwen4/rust-gdn-fusion.md)を参照。

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked
head -1 profiles/m1-qwen4/forward6.ids > /tmp/qrox-single.ids
QROX_SINGLE_Q8=4,4,2,2,4,2,4,4,2 QROX_THREADS=4,4,4,4,4,4,4,4,4 \
QROX_PREDICT=48 target/release/qrox "$QROX_FIRST_SHARD" --generate /tmp/qrox-single.ids
```

## x86 VNNI、合成単一スレッド

[ベンチ](../benches/q8_zmm.rs)は5構成の順を巡回、初回を除き各10回の中央値。全行を4行版とビット比較。
[Xeon 6975P-C](https://github.com/bokuweb/qrox/actions/runs/52220062391) では幅256×8192行で4行が最速、幅8192×260行で16行が最速（61.3→52.2 µs）。
[同型の別ランナー](https://github.com/bokuweb/qrox/actions/runs/52220189196)では幅8192×260行で16行が再び最速（57.8→51.6 µs）。一方、幅256×8192行の最速が16行に変わり、幅4096×2048行は2行が最速だった。
[AMD EPYC 7763](https://github.com/bokuweb/qrox/actions/runs/52220019534) は AVX-512 VNNI 非対応で計測をスキップ。対象 EC2 の速度は未測定。
