# QSA の値ベクトルの集約

Qwen4-35B-A3B の QSA で、softmax 後の重みを値ベクトルに掛ける処理を変更した。`QROX_QSA_VALUES=1` で有効化できる。Rust の単独生成、6系列生成の両方で利用できる。既定は無効。

従来は各ヘッドが選択した行を順番に読み、256要素の出力を毎回更新していた。今回は32行ずつ値の参照を集め、4ヘッド × 16要素、2ヘッド × 16要素、または1ヘッド × 64要素をまとめて蓄積する。最後の端数、共有済みキャッシュと専用キャッシュの境界、疎な選択でも各要素の加算順序を保つ。4スレッドで長文を処理する場合は通常4ヘッド、32スレッドの場合は通常1ヘッドを1タスクが担当する。

## 第3層

M1 Pro 4スレッド、UD-Q4_K_M 実重み、合成隠れ状態。入力と出力の射影を含め、位置ごとに順番を入れ替えた。表は各位置までの直近21回の中央値。全4,127位置で出力2,048要素が有限で従来版と一致した。

| 位置数 | 参照行数 | 従来 µs | 変更後 µs | 速度比 |
|---:|---:|---:|---:|---:|
| 956 | 956 | 791.17 | 707.67 | 1.118 |
| 2051 | 2051 | 1103.17 | 976.79 | 1.129 |
| 2072 | 2048 | 1262.29 | 1130.75 | 1.116 |
| 4127 | 2051 | 1347.79 | 1179.46 | 1.143 |

## 単独生成

同じマシンと実重みで、合成入力956トークンから128トークンを貪欲生成。無効、有効、有効、無効の順に同じプロセスで実行。最初の1個は初回出力時間に含め、残り127個で生成速度を計算した。

| 値集約 | 初回出力 秒 | 生成 tok/s | 生成中の QSA Attention ms | プロセス最大 RSS MiB |
|---|---:|---:|---:|---:|
| 従来 | 30.615 | 18.194 | 1016.52 | 13561.5 |
| 変更後 | 25.473 | 18.446 | 917.29 | 13663.4 |
| 変更後 | 23.688 | 19.096 | 880.10 | 13672.8 |
| 従来 | 24.858 | 19.074 | 993.86 | 13672.8 |

各2回の平均は18.634→18.771 tok/s（+0.7%）、QSA Attention は1005.19→898.70 ms（−10.6%）。最適化前のバイナリを含め5回で128個の ID が一致した。1回目の初回出力までに major fault が158,199回、以降は2,718回、76回、0回。最大 RSS はプロセス内の累積値。全体の差は実行間のばらつきより小さく、安定した改善は未確認。

## 956入力・906出力

実際の依頼の長さの下限に合わせ、同じ合成入力で各1回ずつ測定。qrox は共有あり→なし、続いて別プロセスで固定版 llama-server を実行。すべて CPU、4スレッド、同じ GGUF、貪欲生成で先読みなし。モデル読み込みと HTTP 通信を除く。llama-server は返却された prompt_ms と predicted_ms を使った。

| 経路 | 初回出力 秒 | 生成 秒 | 生成 tok/s | 合計 秒 | 生成中の major faults |
|---|---:|---:|---:|---:|---:|
| qrox 変更後 | 40.74 | 59.47 | 15.22 | 100.22 | 44606 |
| qrox 従来 | 47.95 | 69.93 | 12.94 | 117.88 | 55485 |
| llama.cpp 525dba5 | 68.51 | 121.24 | 7.46 | 189.75 | 未測定 |

この1回の生成速度比は2.04倍、入力処理を含む時間比は1.89倍。llama.cpp は最初の100個で平均1.87 tok/s、501個の進捗ログから終了までの405個は約25.47秒（約15.90 tok/s）。後半だけの値と qrox 全体の平均は直接比較できない。

**出力が異なり、同等品質の速度比較には使えない。** qrox 同士は906個すべて一致した。先頭は `82, 1074, 13, 848, 14, 987, 9` で、以降は2個の繰り返し。llama.cpp は先頭から `25, 26` を繰り返した。今回の変更前のバイナリでも qrox の先頭は同じだった。[追加の先頭トークン照合](blood-quant.md)では、llama.cpp の CPU 再配置を無効にすると首位が25から82に変わり、qrox と一致した。906個すべての再配置なしでの一致は未検証。入力は合成 ID で抽出精度は評価できない。

qrox の生成中の QSA Attention は11.59→8.73秒、一方で GDN も42.81→36.91秒と別処理の変動が大きい。プロセス最大 RSS は両回とも13,570 MiB。サーバーの直近約3秒の速度は100個時点の1.89 tok/sから788個時点の17.49 tok/sまで変動した。システム全体で約26 GiB のスワップ使用も観測した。これらの測定から改善幅を推定したり、4倍達成と判定したりしない。

## 値の集約のみ

合成2,049行を1ワーカーで集約。32行ずつ処理し、最後の1行も含める。毎回順番を入れ替え、36回中最初の5回を除いた中央値。比較元は各ヘッドが連続する行を個別に読む。全出力の一致を確認した。

| CPU | ヘッド | 従来 µs | 変更後 µs | 速度比 |
|---|---:|---:|---:|---:|
| M1 Pro | 1 | 68.50 | 46.96 | 1.46 |
| M1 Pro | 2 | 106.12 | 61.88 | 1.72 |
| M1 Pro | 4 | 174.58 | 124.04 | 1.41 |
| EPYC 9V45 | 1 | 24.99 | 24.64 | 1.01 |
| EPYC 9V45 | 2 | 37.18 | 31.32 | 1.19 |
| EPYC 9V45 | 4 | 82.17 | 62.34 | 1.32 |

2ヘッド × 32要素の初版は M1 Pro で0.34倍、[Xeon 6973P-C](https://github.com/bokuweb/qrox/actions/runs/52235610541) で0.37倍と遅く、幅を16に変更した。[EPYC 9V45 の測定](https://github.com/bokuweb/qrox/actions/runs/52235742909)は GitHub Actions の合成試験。c7a.8xlarge の実モデル性能は未測定。[Blood の SIMD 試作](../../blood/README.md)は別の合成試験。

## 再現手順

Blood v0.0.25 を PATH に追加して実行する。Rust のみで実行する場合は QROX_BLOOD を外す。QROX_FIRST_SHARD は先頭の GGUF へのパス。

```sh
export RUSTFLAGS='-C target-cpu=native' QROX_BLOOD=1
cargo test --release --locked --bin qrox profile_qsa_values -- --ignored --nocapture
cargo build --release --locked
QROX_THREADS=4 QROX_QSA_VALUES=1 target/release/qrox "$QROX_FIRST_SHARD" --qsa-long 3
mkdir -p build
awk 'BEGIN {for(i=0;i<956;i++) printf "%d%s", 100+(7919*i)%32000, (i==955?"\n":" ")}' >build/956.ids
QROX_THREADS=4,4,4,4 QROX_QSA_VALUES=0,1,1,0 QROX_PREDICT=128 target/release/qrox "$QROX_FIRST_SHARD" --generate build/956.ids >build/values-real.log
```

906個の比較では qrox のプロセス終了後に固定版 llama.cpp (525dba5) の CPU サーバーを起動する。別の端末で最後のリクエストを実行する。

```sh
QROX_THREADS=4,4 QROX_QSA_VALUES=1,0 QROX_PREDICT=906 target/release/qrox "$QROX_FIRST_SHARD" --generate build/956.ids >build/values906.log
build/base/bin/llama-server -m "$QROX_FIRST_SHARD" -ngl 0 -t 4 -c 2048 -np 1 --no-warmup --host 127.0.0.1 --port 19646
```

```sh
jq -Rn '{prompt: [inputs | scan("[0-9]+") | tonumber], temperature:0, n_predict:906, ignore_eos:true, cache_prompt:false, return_tokens:true, n_probs:0}' <build/956.ids |
  curl -fsS -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:19646/completion >build/stock906.json
sed -n 's/^seq=0 ids=//p' build/values906.log | jq -s --slurpfile server build/stock906.json '
  .[0] as $ids | $server[0].tokens as $ref |
  {identical_qrox: (.[0]==.[1]), lengths: [($ids|length),($ref|length)],
   first_divergence_zero_based: (first(range(0;($ids|length)) | select($ids[.] != $ref[.])) // null),
   timings: $server[0].timings}'
```
