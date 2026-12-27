# Qwen4 UD-Q4_K_M の出力層を符号で絞る

M1 Pro 32 GB。重みは revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad` の output.weight。再生入力は [以前の比較](greedy-head.md) で保存した CPU 説明と index の各 128 個の F32 ベクトル。方式選定にも同じ入力を使った。準備と初回変換は計測外。

## 1 スレッドでの原型

`sign-head.cpp` を Apple Clang の `-O3 -mcpu=native -std=c++17` でコンパイルし、build/qrox/bin の ggml、ggml-cpu、ggml-base にリンク。引数はシャード名、出力行列の絶対バイト位置、入力ファイル名の順。入力なしで SIMD とスカラーの内積一致を 4,096 件確認できる。

符号と入力の 4 ビットで全語彙を採点し、16 語おきの標本の 1,024 位を下限に使った。下限と同じ値を含めて候補を集め、全体の上位 1,024 語を元の Q8 で再計算した。各入力で比較順を交替し、算術平均を表示。Q8 の基準は ggml の通常配置の vec_dot。

| 入力 | 通常 Q8 ms | 符号 ms | 選択と再計算 ms | 合計 ms | 首位一致 | 本来の首位の最低順位 |
|---|---:|---:|---:|---:|---:|---:|
| CPU 説明 | 13.487 | 3.965 | 0.777 | 4.743 | 128/128 | 196 |
| index | 13.533 | 3.975 | 0.785 | 4.760 | 128/128 | 505 |

## 推論用カーネルの再生

4 スレッド、CPU_REPACK、QROX_Q8=test-output、QROX_GREEDY_HEAD=sign。2 題を連結して交互に 256 回ずつ測定。build/head が残した全スコアを通常の packed Q8 と比較。各入力で 24,576 語のスコアが完全一致し、首位も 256/256 一致。中央値 16.002 → 2.797 ms（5.72 倍）。M1 の全計算側は移植性検証用スカラー経路で、AMD の VNNI 経路には換算できない。

## AMD の合成ベンチ

[GitHub Actions 52182202169](https://github.com/bokuweb/qrox/actions/runs/52182202169)、bf546e0、AMD EPYC 9V74、2 スレッド。乱数シード 42 の合成重み・入力、40 回の中央値。各配置で同じ入力を使用。全 24,576 語の保持スコアが対照と一致。実際の生成や c7a.8xlarge の測定は含まない。

| QROX_Q8_PAIR | 全語彙 ms | 符号選択込み ms | 比 | 首位一致 |
|---|---:|---:|---:|---:|
| 0 | 19.862 | 4.358 | 4.56× | 40/40 |
| 1 | 19.588 | 4.072 | 4.81× | 40/40 |

```sh
./build.sh --verify-only
for pair in 0 1; do
  QROX_Q8=1 QROX_Q8_PAIR=$pair QROX_GREEDY_HEAD=sign build/head 2 40
done
```

## 実モデルでの単独生成

[測定値と生成 ID の SHA-256](sign-head.jsonl)。M1 Pro、4 スレッド。方式調整に使っていない python-code.json で 49 トークン入力、128 トークン生成。README の手順で head-full → head-sign、次に `--modes head-sign head-full qrox base` として出力先を変更。各試行でサーバーを再起動し、起動時間を除く。出力層は QROX_TRACE=types の末尾 127 回の中央値。全試行で生成 ID のハッシュが一致。

| 順番 | モード | 出力層 ms | tok/s |
|---:|---|---:|---:|
| 1 | head-full | 15.145 | 8.076 |
| 2 | head-sign | 2.946 | 9.463 |
| 3 | head-sign | 3.048 | 9.085 |
| 4 | head-full | 15.288 | 8.434 |
| 5 | qrox | 5.519 | 9.955 |
| 6 | llama.cpp | 計測外 | 10.097 |

出力層を再配置した 2 方式では両順序で高速化した。通常の qrox と llama.cpp は各 1 回で、どちらも head-sign より速かった。入力処理も 5.53〜9.72 秒と変動し、メモリ 32 GB でモデルが収まらない影響を分離できていない。既定には採用しない。6 件同時実行および AMD の実モデルは未測定。
