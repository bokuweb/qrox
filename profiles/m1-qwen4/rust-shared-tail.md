# 共有 Expert の端数処理

Rust の `QROX_SHARED_TAIL=1` は、`grouped_tail` に渡った位置数を 6 で割った余りがあるときだけ動く。従来はルーターが選んだ Expert と6位置単位の共有 Expert を終えてから、残る1〜5位置の共有 Expert を順番に計算していた。今回はこの部分も Rayon で並行して計算し、最後に元の位置順で加算する。追加の出力バッファは1位置あたり 8 KiB、最大 40 KiB。モデルの重みや KV キャッシュの量は変わらない。

入力長の異なる6系列で `QROX_POOL_TAILS=1` を使う場合や、120・240位置の入力処理で `QROX_PREFILL_TAIL=1` を使う場合に試せる。通常の単独生成と6位置ちょうどの生成には効果がない。既定は無効。

## 測定条件

M1 Pro、UD-Q4_K_M の第0・7層の実重み、合成入力。ルーター、選択された Expert、共有 Expert と加算を含む FFN を計測。Attention、キャッシュ更新、生成は含まない。位置数は同時リクエスト数とは異なる。1位置はこの関数を直接呼ぶ比較用。

各条件で入力を変えながら旧・新・新・旧の順を巡回し、各方式2回の平均時間を比較した。36組中最初の4組を除外。比は各組の新時間÷旧時間の中央値。1未満が短縮。全組で全要素が有限かつビット一致することを検査した。

```sh
QROX_FIRST_SHARD=/path/to/first.gguf cargo test --locked --release --bin qrox moe::profile_shared_tail -- --ignored --test-threads=1 --nocapture
```

| 位置数 | 第0層 4スレッド | 第7層 4スレッド | 第0層 8スレッド | 第7層 8スレッド |
|---:|---:|---:|---:|---:|
| 1 | 0.8577 | 0.8236 | 0.8066 | 0.8106 |
| 2 | 0.8029 | 0.7950 | 0.7541 | 0.7678 |
| 3 | 0.7852 | 0.7794 | 0.7695 | 0.7787 |
| 4 | 0.7715 | 0.7783 | 0.7608 | 0.7778 |
| 5 | 0.7889 | 0.7871 | 0.7572 | 0.7489 |
| 6 | 0.9981 | 1.0023 | 0.9964 | 0.9987 |
| 11 | 0.9025 | 0.9135 | 0.8603 | 0.8874 |
| 17 | 0.9231 | 0.9545 | 0.8853 | 0.8941 |
| 29 | 0.9528 | 0.9463 | 0.9149 | 0.9043 |

旧・新の時間はそれぞれの中央値（µs）。勝数は32組のうち新方式の方が速かった回数。

```text
layer=0 threads=4
n=1 old_us=443.5 new_us=368.3 ratio=0.8577 wins=27/32
n=2 old_us=789.2 new_us=628.5 ratio=0.8029 wins=31/32
n=3 old_us=1060.7 new_us=831.1 ratio=0.7852 wins=32/32
n=4 old_us=1395.5 new_us=1082.4 ratio=0.7715 wins=32/32
n=5 old_us=1707.2 new_us=1342.8 ratio=0.7889 wins=32/32
n=6 old_us=1436.2 new_us=1428.1 ratio=0.9981 wins=17/32
n=11 old_us=3039.4 new_us=2744.4 ratio=0.9025 wins=28/32
n=17 old_us=3890.1 new_us=3590.6 ratio=0.9231 wins=26/32
n=29 old_us=5817.5 new_us=5558.2 ratio=0.9528 wins=30/32
layer=7 threads=4
n=1 old_us=405.5 new_us=337.4 ratio=0.8236 wins=31/32
n=2 old_us=738.8 new_us=591.1 ratio=0.7950 wins=32/32
n=3 old_us=1065.6 new_us=835.9 ratio=0.7794 wins=32/32
n=4 old_us=1501.3 new_us=1182.8 ratio=0.7783 wins=31/32
n=5 old_us=1820.9 new_us=1396.6 ratio=0.7871 wins=32/32
n=6 old_us=1441.5 new_us=1437.9 ratio=1.0023 wins=16/32
n=11 old_us=3032.6 new_us=2772.2 ratio=0.9135 wins=30/32
n=17 old_us=4426.4 new_us=4194.3 ratio=0.9545 wins=22/32
n=29 old_us=6124.9 new_us=5802.3 ratio=0.9463 wins=28/32
layer=0 threads=8
n=1 old_us=441.2 new_us=351.2 ratio=0.8066 wins=32/32
n=2 old_us=703.5 new_us=534.2 ratio=0.7541 wins=32/32
n=3 old_us=950.3 new_us=731.1 ratio=0.7695 wins=32/32
n=4 old_us=1240.3 new_us=974.1 ratio=0.7608 wins=32/32
n=5 old_us=1595.2 new_us=1186.6 ratio=0.7572 wins=32/32
n=6 old_us=1046.3 new_us=1053.1 ratio=0.9964 wins=17/32
n=11 old_us=2270.5 new_us=1949.0 ratio=0.8603 wins=32/32
n=17 old_us=3116.9 new_us=2779.2 ratio=0.8853 wins=30/32
n=29 old_us=4448.6 new_us=4181.9 ratio=0.9149 wins=24/32
layer=7 threads=8
n=1 old_us=456.3 new_us=370.5 ratio=0.8106 wins=32/32
n=2 old_us=717.8 new_us=542.9 ratio=0.7678 wins=32/32
n=3 old_us=952.0 new_us=741.0 ratio=0.7787 wins=31/32
n=4 old_us=1185.2 new_us=933.3 ratio=0.7778 wins=32/32
n=5 old_us=1492.8 new_us=1132.1 ratio=0.7489 wins=32/32
n=6 old_us=1074.2 new_us=1067.7 ratio=0.9987 wins=16/32
n=11 old_us=2774.9 new_us=2416.0 ratio=0.8874 wins=28/32
n=17 old_us=3662.0 new_us=3278.3 ratio=0.8941 wins=24/32
n=29 old_us=5318.4 new_us=4845.5 ratio=0.9043 wins=22/32
```

## 2〜5位置で Q8 の重みを共有する

`QROX_SHARED_COLUMNS=1` は上の並列実行も有効にする。端数の gate・up・down で、各行の重みを2〜5個の入力にまとめて掛ける。各行列を走査する回数は端数の個数から1回になる。メモリ転送量の実測値ではない。1位置だけのときや、6列専用のパネルを使用する場合は従来の並列実行に戻る。全幅の6位置には変更なし。端数分の転置前の出力を最大40 KiB保持する。既定は無効。

```sh
QROX_PROFILE_COLUMNS=1 QROX_FIRST_SHARD=/path/to/first.gguf \
  cargo test --locked --release --bin qrox profile_shared_tail -- --ignored --nocapture
```

上記と同じ測定方法で、比較元は `QROX_SHARED_TAIL=1`。M1 Pro、実重み、合成入力での FFN 時間比。全要素が有限でビット一致した。

| 位置数 | 第0層 4スレッド | 第7層 4スレッド | 第0層 8スレッド | 第7層 8スレッド |
|---:|---:|---:|---:|---:|
| 2 | 0.9642 | 1.0120 | 0.9948 | 1.0031 |
| 3 | 0.9889 | 0.9615 | 0.9831 | 0.9899 |
| 4 | 1.0305 | 1.0031 | 0.9892 | 0.9929 |
| 5 | 0.9551 | 0.9920 | 0.9958 | 0.9944 |

3、5位置で短縮したが、予備測定では5位置で3.67%遅くなる条件もあった。入力全体での短縮は未確認。

x86_64、4スレッド、合成重みと合成入力。各巡で最初の4組を除き、32組の時間比の中央値を取った。[EPYC 7763](https://github.com/bokuweb/qrox/actions/runs/52408519731) は1巡完了後に時間切れ。測定対象を2〜5位置に限定した[再実行](https://github.com/bokuweb/qrox/actions/runs/52409378269)は Xeon 6973P-C が割り当てられ、3巡の中央値を記載。両CPUの値は混ぜていない。

| 位置数 | EPYC IQ4_XS/Q5_K | EPYC Q6_K | Xeon IQ4_XS/Q5_K | Xeon Q6_K |
|---:|---:|---:|---:|---:|
| 2 | 1.0123 | 0.9866 | 0.9701 | 0.9915 |
| 3 | 0.9883 | 0.9935 | 0.9798 | 0.9881 |
| 4 | 1.0293 | 1.0390 | 0.9733 | 0.9879 |
| 5 | 1.0249 | 1.0331 | 0.9878 | 0.9848 |

Xeon では0.85〜2.99%短縮したが EPYC では4〜5位置で悪化した。既定では無効のまま。どちらも c7a.8xlarge の測定ではない。
