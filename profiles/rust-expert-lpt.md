# Rust の Expert 配分と重みの読み出し順

`QROX_EXPERT_LPT=1` は7位置以上をまとめるとき、担当位置の多い Expert から、推定負荷が最も小さい組に割り当てる。推定値は n 位置につき n + 3 × ceil(n / 8) とした。8位置ごとに重みを読むコストを3位置分と仮定した実験値で、CPU の実測サイクルではない。組数は最大で Rayon のスレッド数。`local` はさらに組内を Expert 番号順にする。重みの複製やスレッド固定はない。既定値は 0。動的キューと同時指定した場合は LPT が優先される。6位置専用経路は変えていない。

## 記録した経路での比較

ledger.routes から240位置ずつ2区間を交互に使い、各位置の上位8 Expert を再生。入力ベクトルと係数は合成した。4スレッドで4方式の実行順を巡回し、最初の4周を除いた8周の中央値を層ごとに求めた。層 0, 3, 7, 12 の中央値の和を3回計測し、中央の値を掲載。全出力の有限性とビット一致を毎周検査した。単位は ms。モデル全体の生成時間ではない。

| CPU と重み | 分散配置 | 動的キュー | LPT | LPT 番号順 |
|---|---:|---:|---:|---:|
| M1 Pro・UD-Q4_K_M 実重み | 116.955 | 106.071 | 107.103 | 107.547 |
| [Xeon Platinum 8573C・合成重み](https://github.com/bokuweb/qrox/actions/runs/52417623107) | 279.755 | 274.711 | 273.561 | 272.504 |

M1 の gate/up は IQ4_XS が3層、Q4_K が1層で down は全て Q5_K。Xeon は gate/up/down の順に Q4/Q4/Q4、Q4/Q4/Q6、Q5/Q5/Q6、Q6/Q6/Q6（すべて K 量子化）。重みの構成が異なるので、機種間の速度比較には使えない。番号順と動的キューの差は M1 で +1.4%、Xeon で −0.8%。Xeon でも3回中1回はキューが速く、既定は変更しなかった。

再現には以下を使う。実重みのときだけ QROX_FIRST_SHARD に最初の GGUF を指定する。

```sh
for i in 1 2 3; do
  QROX_PROFILE_LPT=1 cargo test --locked --release --bin qrox profile_ledger_queue -- --ignored --nocapture
done
```

## M1 Pro 32 GiB での全層実行（中断）

parcel-long.ids の入力125、出力79、4スレッド、単一系列。分散配置、動的キュー、LPT の順で折り返す予定だったが、ホストの負荷が急増し3回目で中止した。完走した2回とも参照の79 ID と一致。生成中の major fault が140,448と434,421、生成時間が6.433秒と16.648秒で、LPT の全層結果は得られなかった。どちらの速度も採否の根拠にはしていない。

```sh
QROX_MMAP_Q8=1 QROX_THREADS=4,4,4,4,4,4 QROX_PREDICT=79 \
QROX_EXAMPLE=1 QROX_RECORDS=1 QROX_DRAFT_ADAPTIVE=1 QROX_DRAFT72=1 \
QROX_PREFILL120=1 QROX_EXPERT_SPREAD=1 QROX_EXPERT8=1 \
QROX_EXPERT_QUEUE=0,1,0,0,1,0 QROX_EXPERT_LPT=0,0,1,1,0,0 \
cargo run --release --locked --bin qrox -- "$QROX_FIRST_SHARD" --generate profiles/m1-qwen4/parcel-long.ids
```
