# Q4_K・Q5_K の重みを最大6入力で共有

Rust 単体の生成で `QROX_SHARE_Q45=1` を指定すると、同じ Expert に割り当てられた入力を最大6個ずつ処理する。7個なら4+3に分ける。従来の2入力版との比較。Q8_K の部分和は出力行のループ外で計算し、AVX-512 VNNI では各ブロックの重みと係数の展開を共有する。永続的な重みの複製はない。1入力の経路は変わらない。

## 入力の重複

M1 Pro、4スレッド、Qwen4-35B-A3B UD-Q4_K_M の実重みと合成 ID。180トークンを30位置ずつ処理し、`QROX_TRACE_ROUTES=1` で routes=30 の各 bin に使用回数を掛けた。gate、up、down を別々に数える。

|形式|入力数|同じ行列を3回以上使用する入力数|2個ずつ処理した場合の行列走査数|最大6個の場合|
|---|---:|---:|---:|---:|
|Q4_K|69120|59886|38762|19408|
|Q5_K|66240|54912|37980|20317|

84.8% が3回以上。走査数は各行列の使用回数を処理幅で割り切り上げた推定で48.2%減。キャッシュやコンパイラによる再ロードを含むメモリ転送量は未測定。

## 実重みのプロファイル

同一プロセスの先頭1回を除外、A は従来、B は共有。初回応答は入力処理から最初の出力まで。FFN は GDN と QSA の各層の合成込み。生成 ID は各試行で照合した。

|テスト|順番|A 中央値|B 中央値|
|---|---|---:|---:|
|180 ID 入力 FFN|ABBA|2007.68 ms|1765.40 ms|
|180 ID 初回応答|ABBA|4648.84 ms|4380.04 ms|
|956 ID 入力 FFN|ABBA|10684.35 ms|9516.79 ms|
|956 ID 初回応答|ABBA|26740.84 ms|25430.07 ms|
|12 ID × 6、16個ずつ生成、合計 decode tok/s|ABBA|35.58|38.31|
|同じ6系列の再試験|BAABABBA|36.08|33.26|

956 ID では初回応答が4.9%短縮、FFN は10.9%短縮。除外した先頭は41181 ms、major fault 419590件。比較対象4回は順に3511、1、0、3件で、A の1回目はページ待ちの影響を含みうる。プロセス全体のピーク RSS は13018 MiB。macOS sample で従来と共有の実行中に各3秒、2 ms 間隔で採取。いずれも計算関数の先頭は Q8 の matvec6（787、929サンプル）。採取した位置は揃えていないため件数から速度比は算出しない。

6系列の再試験は decode 時の平均使用コア数が A 3.15〜3.37、B 2.93〜3.31。優劣が逆転したので既定では無効。最初の6系列のプロセス全体ピーク RSS は12598 MiB、再試験は12904 MiB。各設定単独の増分は分離できない。

## 単一コアの合成データ

[GitHub Actions 52229003115](https://github.com/bokuweb/qrox/actions/runs/52229003115)、AMD EPYC 9V45、native ビルド、ウォーム、各32回の中央値。個別の行列積とのビット一致を検査。従来の2入力版を必要回数呼んだ場合に対する倍率。

|形式|出力行数|2入力|6入力|
|---|---:|---:|---:|
|Q4_K|512|1.101|1.495|
|Q4_K|2048|1.010|1.372|
|Q5_K|512|1.062|1.351|
|Q5_K|2048|1.110|1.368|

この実行で共有版を測ったのは2・6入力のみ。4a0dd20 以降のベンチは2〜6入力をすべて測る。CI は c7a.8xlarge 上の実モデル試験とは条件が異なる。

[EPYC 9V74 での追試](https://github.com/bokuweb/qrox/actions/runs/52229522497) では2入力で1.065〜1.123倍、3〜5入力で1.280〜1.551倍、6入力で1.316〜1.485倍。全20条件で個別演算と一致。実モデルでの速度比は未確認。

## 再現手順

`QROX_FIRST_SHARD` に先頭 GGUF のパスを設定する。

```sh
mkdir -p build
rustc --edition 2021 -C target-cpu=native -O benches/q45_group.rs -o build/share
build/share
RUSTFLAGS='-C target-cpu=native' cargo build --release --locked
for n in 180 956; do
  awk -v n="$n" 'BEGIN{for(i=0;i<n;i++)printf "%d%s", (100+(i*7919)%32000),(i==n-1?"\n":" ")}' >build/share.ids
  QROX_THREADS=4,4,4,4,4 QROX_SHARE_Q45=0,0,1,1,0 QROX_PREDICT=2 QROX_FFN30=1 \
    target/release/qrox "$QROX_FIRST_SHARD" --generate build/share.ids
done
QROX_THREADS=4,4,4,4,4,4,4,4,4 QROX_SHARE_Q45=0,1,0,0,1,0,1,1,0 QROX_PREDICT=16 \
  target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/forward6.ids
```
