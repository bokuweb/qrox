# 6系列の Expert 選択

## Rust 実モデル

M1 Pro、4スレッド、Qwen4-35B-A3B UD-Q4_K_M、コミット 02c3dfc。
各系列の入力は合成12 ID。各条件4回の中央値。最初の1回は除外した。
最初の出力を除く生成速度。全試行で生成 ID が一致した。

|系列|出力数/系列|既定 tok/s 合計|QROX_ROUTER_TILE=1 合計|
|---|---:|---:|---:|
|1|48|17.58|17.67|
|6|24|35.69|32.28|

6系列の decode 中央値は3868→4287 ms。GDN 30層の FFN は1109→1245 ms、attention も924→1028 msに変動した。ルーターだけで差を説明できない。両条件のプロセス共通ピークは13970 MiB。既定は維持した。

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked
export QROX_THREADS=4,4,4,4,4,4,4,4,4 QROX_ROUTER_TILE=0,0,1,1,0,1,0,0,1
head -1 profiles/m1-qwen4/forward6.ids >build/one.ids
QROX_PREDICT=24 target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/forward6.ids
QROX_PREDICT=48 target/release/qrox "$QROX_FIRST_SHARD" --generate build/one.ids
```

## 合成ルーター単体

FP32 256×2048 を40層、上位8件と確率を含む時間の中央値（µs）。
行並列は QROX_ROUTER_ROWS=1。タイル版は単独で4行、6系列で1行を6入力に共有する。
[EPYC 9V45 の CI](https://github.com/bokuweb/qrox/actions/runs/52226012560) は EC2 での測定とは環境が異なる。

|CPU|スレッド|入力|既定|行並列|タイル|
|---|---:|---:|---:|---:|---:|
|M1 Pro|1|1|2339|2372|2982|
|M1 Pro|1|6|13469|13435|21371|
|M1 Pro|4|1|2483|1069|1259|
|M1 Pro|4|6|5991|4098|6197|
|EPYC 9V45|1|1|1778|1790|1805|
|EPYC 9V45|1|6|7718|8223|12938|
|EPYC 9V45|4|1|1898|1397|1411|
|EPYC 9V45|4|6|4530|3810|6033|

```sh
RUSTFLAGS="-C target-cpu=native" cargo test --release --locked --bin qrox -- router_rows_preserve profile_router_tiles --include-ignored --test-threads=1 --nocapture
```

[Blood の単体試験](../../blood/README.md) は1層、1スレッドで softmax を含まない。Rust の6入力4スレッドで行並列により短縮した約1.9 ms が毎ステップそのまま効くと仮定すると、23ステップで約44 ms。実測3868 msの約1.1%に相当する。これは別試験からの概算で、実モデルでの短縮量は未確認。
