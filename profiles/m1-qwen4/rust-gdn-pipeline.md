# GDN の単独生成で投影から量子化までをまとめる

M1 Pro 32 GiB、UD-Q4_K_M 実重み。固定した合成入力12トークンから48個を greedy 生成。生成速度は初回を除く47個で計算。最初の1回を除外し、同一プロセス内で各条件4回の中央値を比較した。

既定経路では QKVZ の投影、畳み込み、再帰更新とゲート処理が別の並列ループ。試作は同じ Q/K を使う値ヘッド i と i+16 を1組として16組に分け、各ワーカーが Q8_0 投影から畳み込み、再帰更新、ゲート、出力量子化までを処理する。出力投影の直前に同期する。中間の QKVZ 全体を格納する Vec を省いた。QROX_GDN_FUSED=1 かつ複数ワーカーの単独ステップで利用可能。最大16組なので32コアでの利用効率は要測定。

| スレッド | 設定 | GDN Attention 合計 ms | 生成時間 ms | tok/s |
|---:|---|---:|---:|---:|
|4|既定|831.22|2741.05|17.15|
|4|試作|813.32|2733.45|17.20|
|8|既定|985.58|3347.51|14.05|
|8|試作|885.33|3279.18|14.34|

4スレッドで生成全体の差は0.3%、8スレッドで2.0%。各条件4回で、全体の改善を確定できる差とは判断せず既定はオフ。両設定の累積ピークRSSは4スレッドで約6672 MiB、8スレッドで約6727 MiB。各プロセス内の累積値なので増分は分離できない。生成時の major fault の中央値はいずれも0。全18回で変更前の48トークンと一致。

別途、実重みの層0、17、38に合成ベクトルを69ステップずつ入力。毎回の出力と最終的な再帰状態・畳み込み履歴が一致。4スレッドの層別速度比は順に1.060、1.027、0.957。対象の EC2 と Q6_K では未測定。

```sh
export RUSTFLAGS='-C target-cpu=native'
cargo build --release --locked
head -1 profiles/m1-qwen4/forward6.ids > build/one.ids
QROX_GDN_PIPELINE=0,0,1,1,0,1,0,0,1 QROX_THREADS=4,4,4,4,4,4,4,4,4 QROX_PREDICT=48 \
  target/release/qrox "$QROX_FIRST_SHARD" --generate build/one.ids
QROX_GDN_PIPELINE=0,1,0,0,1,0,1,1,0 QROX_THREADS=8,8,8,8,8,8,8,8,8 QROX_PREDICT=48 \
  target/release/qrox "$QROX_FIRST_SHARD" --generate build/one.ids
cargo test --release --locked --bin qrox profile_fusion -- --ignored --nocapture
```
