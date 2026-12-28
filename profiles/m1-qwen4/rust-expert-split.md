# Rust の Expert 行分割とルーター並列化

## 実装

* `QROX_EXPERT_SPLIT=1` は単独生成で選択された8個の Expert それぞれの gate と up を256行ずつに分ける。量子化の単位も256要素なので、対応する2つの射影が終わればその場で SiLU と積、量子化まで実行できる。down は512行ずつ処理する。各段階で最大32個のタスクが独立する。既定の6系列のグループ処理には適用しない。
* `QROX_ROUTER_ROWS=1` はルーターの256行を分割し、各行を最大6入力で共有する。内積は既存の8レーンの加算順を保つ。上位8個の選択、同点の扱い、最終加算順は変えない。
* 重みのコピーや再配置は不要。ルーターの追加スコア配列は単独1 KiB、6系列6 KiB。ワーカースタックを含むプロセス全体のピーク RSS は未測定。どちらの設定も既定で無効。

## 8個の Expert の合成試験

M1 Pro、各42回の中央値。gate/up は入力2048、出力512、down は入力512、出力2048。重みは8個分を繰り返し使用。ルーター、共有 Expert、最終集計は含まない。分割前後の2048要素を8個すべてで比較した。

|スレッド|重み|従来 µs|分割 µs|倍率|
|---:|---|---:|---:|---:|
|4|Q4_K|253.2|248.5|1.019|
|4|Q6_K|346.9|345.4|1.004|
|8|Q4_K|307.8|302.3|1.018|
|8|Q6_K|334.0|304.2|1.098|

```sh
export RUSTFLAGS='-C target-cpu=native'
for n in 4 8; do
  RAYON_NUM_THREADS=$n cargo test --locked --release --bin qrox profile_expert_split -- --ignored --nocapture
done
```

## UD-Q4_K_M 実重み、合成トークン列

M1 Pro、32 GiB。単独は [forward6.ids](forward6.ids) の先頭行12個から48個、6系列は各12個から16個ずつ生成。同一プロセスで最初の1回を除外し各条件4回の中央値。生成速度と FFN 累計時間は最初の出力を除く。FFN は残差への加算も含む。各行で片方の変更だけを切り替えた。

|設定|スレッド|合計 tok/s|FFN ms|入力を含む総時間 ms|
|---|---:|---:|---:|---:|
|ルーター単独|4|17.51 → 17.59|714 → 724|2996 → 2987|
|ルーター6系列|4|35.90 → 37.11|963 → 930|4423 → 4173|
|Expert 分割単独|8|16.36 → 17.51|759 → 669|3133 → 2960|
|Expert 分割単独・逆順|8|16.90 → 17.31|759 → 686|3046 → 2991|

生成 ID は全試行で切り替え前後が一致。単独のルーター並列化は差が小さく、6系列も総時間のばらつきがある。8スレッドの Expert 分割では2回とも FFN が約10%短縮した。4スレッドの別プロセスを上回る証拠は得られていない。c7a.8xlarge の32スレッド、Q6 実重み、長文抽出、llama.cpp との比較はこの試験の対象外。

```sh
cargo build --locked --release
mkdir -p build
head -1 profiles/m1-qwen4/forward6.ids >build/one.ids
flags=1,0,1,1,0,0,1,1,0
export QROX_THREADS=4,4,4,4,4,4,4,4,4
QROX_ROUTER_ROWS=$flags QROX_PREDICT=48 target/release/qrox "$QROX_FIRST_SHARD" --generate build/one.ids
QROX_ROUTER_ROWS=$flags QROX_PREDICT=16 target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/forward6.ids
export QROX_THREADS=8,8,8,8,8,8,8,8,8
for order in "$flags" 0,1,0,0,1,1,0,0,1; do
  QROX_EXPERT_SPLIT=$order QROX_PREDICT=48 target/release/qrox "$QROX_FIRST_SHARD" --generate build/one.ids
done
```
