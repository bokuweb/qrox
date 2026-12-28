# 単独生成の Q8_0 射影で16行をまとめて加算する

Rust の `Panel16::score` で、各行を8つの部分和から1つの値にまとめる。新しい実装では、最初に各行の上位4要素と下位4要素を足し、次に2要素、最後に1要素ずつ足す。16行をまとめてシャッフルし、行番号順に戻して書き込む。元の積和と加算順を維持し、パネルのサイズは変わらない。6列を同時に処理する `score6_tile` は変更していない。

## 再現方法

AVX-512 VNNI・VL、F16C、FMA が使える x86_64 で実行する。

```sh
rustc --edition 2021 -C target-cpu=native -O --test src/lib.rs -o build/compare-reduce
build/compare-reduce panel_reduce --include-ignored --nocapture --test-threads=1
```

同じパネルと合成入力に対して、旧・新・新・旧の順で1スレッドで実行した。各周で全出力のビット一致を検査し、最初の2周を除く中央値を示す。パネル作成、入力の量子化、その他の層、トークン生成は含まない。メモリ使用量の実測は行っていない。

## 1系列1位置の結果

[EPYC 9V74](https://github.com/bokuweb/qrox/actions/runs/52350424276) と [Xeon 6975P-C](https://github.com/bokuweb/qrox/actions/runs/52350304657) での時間。単位は µs で、旧版 → 16行版の順。全要素がビット一致した。

| 入力幅 × 出力行数 | 相当する射影 | EPYC | Xeon |
|---|---|---:|---:|
| 256 × 8192 | HC up | 33.279 → 29.764 | 48.620 → 46.565 |
| 512 × 2048 | 共有 FFN down | 15.263 → 14.161 | 12.121 → 10.550 |
| 2048 × 128 | 小規模比較 | 3.285 → 3.265 | 2.683 → 2.593 |
| 2048 × 12288 | GDN QKVZ | 773.617 → 747.938 | 940.433 → 921.517 |
| 4096 × 2048 | GDN 出力 | 110.884 → 110.364 | 299.623 → 297.845 |

別の [EPYC](https://github.com/bokuweb/qrox/actions/runs/52350222438) では GDN QKVZ が 805.321 → 794.100 µs、[Xeon](https://github.com/bokuweb/qrox/actions/runs/52349934234) では 925.779 → 928.456 µs。大きな行列では差が小さく、Xeonでは逆転した。EPYC で短縮が大きかったのは入力幅256と512で、それぞれ10.6%と7.2%。

既存のパネルを使う単独生成で適用する。HC は `QROX_HC16=1`、共有 FFN は `QROX_SHARED_PANEL6=1`、GDN は `QROX_GDN16=1 QROX_GDN_OUT16=1`。パネルの有効化条件は変えていない。EC2 c7a.8xlarge の実モデル推論や6並列の完了時間はここから算出できない。
