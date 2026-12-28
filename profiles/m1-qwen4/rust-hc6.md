# 6列の残差混合

`QROX_FUSE_GATE6=1` は6系列または入力の連続6位置で、上向きの Q8 射影、sigmoid、4ストリームの重み付き和を64列単位で処理する。加算順は維持。全体の中間配列は 8192×6 の FP32 から 2048×6 に縮小（192 → 48 KiB）。別に各ワーカーが 64×6 の一時領域 1.5 KiB を使う。常駐する重みの追加なし。ピーク RSS は未測定。単独の逐次生成には作用しない。既定は無効。

## 残差混合全体

4スレッド、合成残差。各組で入力を変え実行順を交互に入れ替え、8組の準備後100組の中央値を µs で示す。4本の注入係数と混合結果は全件ビット一致。M1 Pro は UD-Q4_K_M の blk.0 の Attention 前の実重み。[EPYC 9V74](https://github.com/bokuweb/qrox/actions/runs/52247373861) は GitHub Actions 上の合成重み。packed は入力の並べ替えを有効化した条件で、EPYC は AVX-512 VNNI を使用。

| CPU | 通常 → 一括 | packed 通常 → 一括 |
|---|---:|---:|
| M1 Pro 1 | 333.6 → 296.9 | 344.5 → 286.3 |
| M1 Pro 2 | 323.4 → 293.4 | 344.0 → 301.7 |
| M1 Pro 3 | 317.7 → 277.8 | 342.5 → 295.6 |
| EPYC 9V74 | 696.9 → 564.5 | 640.4 → 508.0 |

## Attention と Expert を含む層全体

M1 Pro 実重み、合成残差、4スレッド。GDN は残差混合だけを切り替え、QSA は [QKV の一括計算](rust-qkv.md) も同時に切り替えた。4組の準備後34組の中央値を µs で示す。各経路に独立したキャッシュを持たせ、38組すべてで層の出力をビット単位で照合した。

| 層 | 入力 | 1回目 | 2回目 | 3回目 |
|---|---|---:|---:|---:|
| GDN blk.0 | 連続6位置 | 20522 → 19281 | 7590 → 6635 | 21242 → 24497 |
| GDN blk.0 | 6系列 | 4910 → 4655 | 9875 → 9631 | 33151 → 29497 |
| QSA blk.3 | 連続6位置 | 4703 → 4910 | 14406 → 14624 | 121303 → 97684 |
| QSA blk.3 | 6系列 | 3787 → 3673 | 9898 → 9017 | 31648 → 38636 |

3回目の途中に別のビルドとテストが重なった。ホストのスワップ使用量は約15 GiB。層全体ではばらつきが大きく、変更の効果が安定しているとは判断できない。c7a.8xlarge の実モデルでの速度と抽出精度は未測定。

## 再現

```sh
export RUSTFLAGS="-C target-cpu=native"
export QROX_FIRST_SHARD=/path/to/first-shard.gguf
cargo test --release --locked --bin qrox profile_hc6 -- --ignored --nocapture
cargo test --release --locked --bin qrox profile_fused_layers -- --ignored --nocapture
```
