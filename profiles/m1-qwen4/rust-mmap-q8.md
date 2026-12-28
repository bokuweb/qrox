# Q8_0 行列を GGUF から直接参照する

Rust の `--generate` と `--generate6` に `QROX_MMAP_Q8=1` を指定すると、Expert 用に開いている先頭シャードの読み取り専用マッピングから Q8_0 行列も参照する。既定は 0。起動時に一度だけ指定する。実行中の GGUF は変更・切り詰め禁止。QSA の Q・K・V は結合した配列を作るので引き続きコピーする。追加のパネルを生成する場合はその分の領域が必要になる。

## コピーを省く量

Qwen4-35B-A3B の40層で32要素あたり34バイトとして計算。パネル変換前のヒープ上の重みの差で、物理メモリの削減量とは異なる。推論時にはマップしたファイルのページも RAM を使う。

|対象|MiB|
|---|---:|
|GDN 30層の入力・ゲート・出力|1023.98|
|QSA 10層の出力|85.00|
|共有 Expert 40層|127.50|
|各層と出力のストリーム混合|346.91|
|語彙への出力|515.31|
|合計|2098.70|

## 再現方法

M1 Pro、UD-Q4_K_M の実重み、合成入力12トークン×6件、各8トークン生成。同一プロセスで2回実行。macOS の `/usr/bin/time -l` の peak memory footprint と、qrox の load_ms、total_ms、usage の major を記録する。total_ms は読み込みを含まない。

```sh
for mode in 0 1; do
  QROX_MMAP_Q8=$mode QROX_THREADS=4,4 QROX_SHARE_Q45=1 QROX_SHARE_IQ4=1 \
    QROX_PREDICT=8 /usr/bin/time -l target/release/qrox "$QROX_FIRST_SHARD" \
    --generate6 profiles/m1-qwen4/forward6.ids
done
```

|方式|load_ms|peak memory footprint MiB|最大 RSS MiB|1回目 total 秒|2回目 total 秒|2回目 decode major|
|---|---:|---:|---:|---:|---:|---:|
|コピー|2318|3154|9679|34.20|32.72|256211|
|直接参照|1033|899|9217|29.18|66.37|583386|

4回とも生成した48個の ID は一致。各方式1プロセスだけの観測で、コピー方式は途中でテストのビルドと重なった。スワップ使用量が約21 GiB、1分間の負荷平均が250を超えたため追加試行を中止した。速度の優劣は判定できない。とくに直接参照の2回目は生成部分だけで49.48秒かかった。メモリが逼迫すると毎トークン読む重みまで再読み込みになるリスクがある。peak memory footprint の差をそのまま物理メモリの節約と見なさないこと。AMD EPYC、長文6件、正解率は未測定。
