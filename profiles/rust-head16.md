# Rust 単独生成の Q8_0 重み再配置

幅 2048 の重みを 16 行ずつまとめ、32 要素ごとに 2 行分を 64 バイトに並べる。符号変換をロード後の一度にまとめ、AVX-512 VNNI の内積命令で 2 行ずつ処理する。係数は元の FP16 で保持する。比較対象は qrox 内の従来の Rust 経路。以下はすべて合成重みでの測定で、llama.cpp 比や実モデル全体の速度は未測定。

## 1 スレッドの行列ベクトル積

従来方式で同時に処理する行数を 2、4、8、12、16 から選び、最速のものと交互に実行した。初回を除く 10 回の中央値。全行で基準値とビット一致した。

| CPU | 対象 | 従来 ms | 再配置後 ms | 倍率 | 初回変換 ms |
|---|---|---:|---:|---:|---:|
| [EPYC 9V45](https://github.com/bokuweb/qrox/actions/runs/52244192187) | 語彙 248,320 行 | 32.11 | 20.88 | 1.54 | 258.22 |
| EPYC 9V45 | GDN 入力 12,288 行 | 1.44 | 0.86 | 1.67 | 13.24 |
| [Xeon 6975P-C](https://github.com/bokuweb/qrox/actions/runs/52244506356) | 語彙 | 46.21 | 32.62 | 1.42 | 244.27 |
| Xeon 6975P-C | GDN 入力 | 1.02 | 0.91 | 1.13 | 10.24 |

## 複数スレッド

語彙層は最大スコアの ID 選択まで含めた。実行順を交互に変え、14 回すべてで ID が一致した。最初の 2 回を除く中央値を示す。従来の行数は起動時の短い計測で選んだ。

| CPU | スレッド | 対象 | 従来 ms | 再配置後 ms | 倍率 | 初回変換 ms |
|---|---:|---|---:|---:|---:|---:|
| [Xeon 6975P-C](https://github.com/bokuweb/qrox/actions/runs/52244506356) | 4 | 語彙と ID 選択 | 19.50 | 14.02 | 1.39 | 91.74 |
| [Xeon 6975P-C 再測定](https://github.com/bokuweb/qrox/actions/runs/52244885325) | 4 | 語彙と ID 選択 | 19.53 | 13.96 | 1.40 | 91.79 |
| Xeon 6975P-C | 4 | GDN 1 層の step | 0.753 | 0.727 | 1.036 | 4.79 |

GDN は入力投影、畳み込み、再帰状態の更新、出力投影を含む。36 ステップで出力、畳み込み履歴、再帰状態が毎回一致した。最初の 4 回を除いた中央値。同じ層の反復なので全モデルを順に読む場合とはキャッシュ条件が異なる。語彙層は再測定で 1 回あたり約 5.57 ms の短縮となり、同条件で変換時間を回収する目安は 17 回。GDN は 1 層あたり約 26 µs の短縮にとどまり、実モデルでの再検証が必要。

## 使い方とメモリ

両方とも既定は無効。単独生成の 1 トークン処理だけを変更する。6 列まとめて処理する入力や 6 並列用に元の重みを保持する。追加の重み領域は語彙で 515.31 MiB、GDN 30 層で 765 MiB。切り替え時は変換済みデータをプロセス終了まで再利用する。初回変換は推論タイマーの外で別途表示するため、初回の所要時間には加算する。

AVX-512 VNNI、VL、F16C、FMA を備えた x86_64 で実行する。下の例では従来、語彙のみ、GDN のみ、両方の順で測る。実モデルの比較には先頭 GGUF と入力 ID ファイルを指定する。

```sh
export RUSTFLAGS='-C target-cpu=native'
mkdir -p build
rustc --edition 2021 -C target-cpu=native -O benches/q8_zmm.rs -o build/q8-zmm
build/q8-zmm
cargo test --release --locked --bin qrox -- profile_head16 profile_gdn16 --ignored --nocapture --test-threads=1
cargo build --release --locked
QROX_THREADS=4,4,4,4 QROX_PREDICT=64 QROX_TILED_HEAD=1 QROX_GDN_PIPELINE=0 \
  QROX_HEAD16=0,1,0,1 QROX_GDN16=0,0,1,1 \
  target/release/qrox "$GGUF" --generate "$IDS"
```
