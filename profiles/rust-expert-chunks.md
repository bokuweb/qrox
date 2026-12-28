# Expert の入力を最大 6 位置ずつに分割する実験

Rust の生成で `QROX_EXPERT_CHUNKS=1` を指定すると、`QROX_FFN30=1` の入力処理と `QROX_FFN36=1` の 6 系列の先読み検証で、同じ Expert への 7 個以上の入力を複数のタスクに分ける。残りが 7 個の場合は 4+3 にする。出力領域は元の順で分割し、ルーター順に加算する。重みの追加コピーはない。既定は無効。通常の単独生成や 6 位置だけの処理には適用しない。

## 合成プロファイル

Qwen4 の 30 位置のルーター記録から、1 層分の利用回数の分布を再現した。65 Expert、240 選択、最多 15 位置。分割後は 75 タスク。重み、入力、各位置への割り当ては合成。gate と up は Q4_K または Q6_K、down は Q6_K。4 スレッド、Q4_K は最大 6 入力で共有。タスク作成から down 出力までを測定した。ルーター、共有 Expert、最終加算は含まない。毎回 240 × 2048 個の有限な出力を分割前とビット単位で比較した。

各実行で両条件を 1 回ずつウォームアップし、順序を入れ替えながら各 10 回の中央値を測った。M1 Pro は 4 実行の中央値を掲載。両形式とも 4 実行中 1 実行で遅くなった。

| CPU | gate / up | 従来 ms | 分割 ms |
|---|---|---:|---:|
| M1 Pro | Q4_K | 6.553 | 5.549 |
| M1 Pro | Q6_K | 7.076 | 6.564 |
| [EPYC 7763](https://github.com/bokuweb/qrox/actions/runs/52261029502) | Q4_K | 196.779 | 181.923 |
| EPYC 7763 | Q6_K | 317.386 | 296.290 |
| [Xeon Platinum 8573C](https://github.com/bokuweb/qrox/actions/runs/52261207486) | Q4_K | 11.322 | 11.626 |
| Xeon Platinum 8573C | Q6_K | 11.272 | 11.836 |

GitHub Actions では各 CPU で 1 実行。EPYC 7763 は AVX-512 非対応で 7.5%、6.6% 短縮。AVX-512 VNNI が有効な Xeon は 2.7%、5.0% 延びた。CPU、メモリ、実行環境が異なるため命令セットだけで差は説明できない。c7a.8xlarge、実モデルの生成速度、長文 6 件の完了時間はこの試験では評価できない。

```sh
RUSTFLAGS="-C target-cpu=native" cargo test --release --locked --bin qrox profile_expert_chunks -- --ignored --nocapture
```

## 選択が集中した Expert だけを分割する

`QROX_EXPERT_BALANCE=1` は、入力位置数を N、スレッド数を T とすると、1タスクの上限を `6 × max(2, ceil(8N / (36T)))` とする。4スレッドでは30位置で12、120位置で42。上限以内のグループはそのまま同一ワーカーで処理する。上限を1個だけ超えた場合は末尾を3個とし、6入力共有時の4+3の処理順を維持する。6位置以下では無効。`QROX_EXPERT_CHUNKS`、8入力や16入力のカーネルを指定した場合はそれらを優先する。重みの追加コピーはない。既定では無効。

### 合成重みでの比較

M1 Pro、4スレッド。実際の選択回数の分布から、30位置の2例と120位置の1例を使った。120位置の例は全960選択を含む記録78件を最大選択数で昇順に並べた40件目。重み、入力、選択先の割り当ては合成。gate/up の形式を変え、down は Q6_K に固定した。上記と同じ計測範囲で、各回すべての出力が有限かつビット一致。各条件10回の中央値を4実行分集め、その中央値を示す。全24組で短縮した。

| 位置数 | Expert 数 | 最多選択数 | gate/up | 従来 ms | 分割 ms | 短縮率 |
|---:|---:|---:|---|---:|---:|---:|
| 30 | 48 | 30 | Q4_K | 6.014 | 3.947 | 34.4% |
| 30 | 48 | 30 | Q6_K | 7.401 | 4.923 | 33.5% |
| 30 | 65 | 15 | Q4_K | 4.454 | 4.231 | 5.0% |
| 30 | 65 | 15 | Q6_K | 5.483 | 5.227 | 4.7% |
| 120 | 107 | 82 | Q4_K | 30.886 | 28.123 | 8.9% |
| 120 | 107 | 82 | Q6_K | 38.406 | 34.876 | 9.2% |

```sh
RUSTFLAGS="-C target-cpu=native" cargo test --release --locked --bin qrox profile_expert_balance -- --ignored --nocapture
```

### 実モデルでの確認

M1 Pro、4スレッド、Qwen4 UD-Q4_K_M。合成入力20トークンを6件まとめて処理し、各2個生成した。予備試験3回と本試験9回の全12回で、6件分の生成 ID がすべて一致した。本試験の初回を除き、無効・有効・有効・無効・有効・無効・無効・有効の各4回の中央値を示す。

| 指標 | 無効 | 有効 |
|---|---:|---:|
| 入力処理の FFN 合計 | 1348.74 ms | 1207.06 ms |
| 最初の出力まで | 3301.12 ms | 3283.91 ms |
| 完了まで | 3548.99 ms | 3689.87 ms |
| FFN の major faults | 2623 | 365.5 |

FFN は10.5%短縮した一方、全体は4.0%延びた。ページ読み込み量の差が大きく、全体の改善は確認できない。出力が短いので連続生成や長文6件の比較には使えない。

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked --bin qrox
awk '{print $0, $1,$2,$3,$4,$5,$6,$7,$8}' profiles/m1-qwen4/forward6.ids >target/balance.ids
QROX_THREADS=4,4,4,4,4,4,4,4,4 QROX_FFN_FAULTS=1 QROX_FFN30=1 QROX_PREFILL120=1 \
  QROX_EXPERT_BALANCE=0,0,1,1,0,1,0,0,1 QROX_PREDICT=2 QROX_SHARE_IQ4=1 QROX_SHARE_Q45=1 \
  target/release/qrox "$QROX_FIRST_SHARD" --generate6 target/balance.ids
```

### x86_64 の合成ベンチ

[GitHub Actions の Xeon Platinum 8573C](https://github.com/bokuweb/qrox/actions/runs/52303259121) で同じ合成ベンチを3実行し、各条件の中央値を比較した。最多30位置では Q4_K が15.8%、Q6_K が14.9%短縮。最多82位置では5.2%、5.5%短縮。最多15位置は逆に1.2%、1.2%延びた。実モデル、単独生成、c7a.8xlarge での速度はこの試験からは分からない。
