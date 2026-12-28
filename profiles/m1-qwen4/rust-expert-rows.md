# Rust の共有 Expert と重み付き和

M1 Pro、UD-Q4_K_M 実重み、合成入力。各条件は同一プロセスで初回を除き、無効・有効・有効・無効・有効・無効・無効・有効の順に測定した。各4回の中央値。生成速度は初回出力後の全系列合計。FFN は同じ区間の GDN と QSA の合計。各実験内で生成 ID は一致した。

| 設定 | 系列 | スレッド | 無効 → 有効 tok/s | FFN ms |
|---|---:|---:|---:|---:|
| QROX_SHARED_ROWS | 1 | 4 | 11.26 → 11.62 | 617.62 → 619.52 |
| QROX_SHARED_ROWS | 1 | 8 | 11.79 → 6.92 | 571.27 → 1054.86 |
| QROX_TILE_SUM | 6 | 4 | 26.13 → 21.75 | 976.62 → 1206.02 |

共有 Expert の gate/up と down を行ごとに分担する実験と、選ばれた8個の Expert の加算順を保って16要素ずつ集約する実験。どちらも既定は無効。他の処理が並行しており、6系列の無効時でも15.69〜31.67 tok/s と変動した。安定した改善は確認できなかった。

```sh
RUSTFLAGS='-C target-cpu=native' cargo build --release --locked
head -1 profiles/m1-qwen4/forward6.ids >build/one.ids
flags=0,0,1,1,0,1,0,0,1
for t in 8 4; do
  QROX_SHARED_ROWS=$flags QROX_PREDICT=24 QROX_THREADS=$t,$t,$t,$t,$t,$t,$t,$t,$t QROX_EXPERT_SPLIT=1 QROX_ROUTER_ROWS=1 target/release/qrox "$QROX_FIRST_SHARD" --generate build/one.ids
done
QROX_TILE_SUM=$flags QROX_PREDICT=12 QROX_THREADS=4,4,4,4,4,4,4,4,4 target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/forward6.ids
```
