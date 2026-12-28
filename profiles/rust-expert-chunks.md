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
