# IQ4_XS の Expert を複数系列で共有する

Rust の生成で `QROX_SHARE_IQ4=1` を指定すると、同じ Expert を使う入力を最大6個まとめる。計測当時の既定は無効。[現在の既定値と Arm DotProd の測定結果](rust-six-routes.md) も参照。AVX-512 BW と VNNI を有効にしたビルドでは、256要素ごとの重みの展開とスケールの復元を共有する。この計測時点ではその他の CPU で各入力の内積を個別に計算する。重みの永続コピーは追加しない。RSS の差は未測定。

Qwen4-35B-A3B UD-Q4_K_M の MTP を除く Expert 行列120個のうち、対象は gate 8個と up 8個。UD-Q6_K には対象がない。30位置をまとめたローカルの経路記録では、同一 Expert の利用数を n として ceil(n/2) の合計は14,090回、ceil(n/6) は8,806回だった。これはループ上の行列走査回数の推計で、DRAM 転送量や生成速度の比には換算できない。

## 合成入力での比較

1スレッドで 2048 × 512 の IQ4_XS 行列と Q8_K 入力を使用。従来の2入力ずつの処理と交互に実行し、出力をビット単位で照合した。同じ行列では8組のウォームアップ後100組、別々の128行列（計68 MiB）では2組の後20組を測った。後者の幅1〜6の行列数は上記の記録に合わせて 51, 23, 18, 13, 6, 17 とした。表は各条件の中央値の比。1を超えると短縮。

| CPU | 2入力 | 3入力 | 4入力 | 5入力 | 6入力 | 128行列の合計時間 |
|---|---:|---:|---:|---:|---:|---:|
| [Xeon 8573C](https://github.com/bokuweb/qrox/actions/runs/52247922806) | 0.998 | 1.110 | 1.148 | 1.336 | 1.334 | 未測定 |
| [EPYC 7763](https://github.com/bokuweb/qrox/actions/runs/52248109115) | 1.000 | 1.011 | 1.020 | 1.008 | 1.006 | 114309 → 113414 µs (1.008倍) |
| M1 Pro | 1.003 | 1.429 | 1.420 | 1.524 | 1.189 | 7600 → 6569 µs (1.157倍) |
| [EPYC 9V45](https://github.com/bokuweb/qrox/actions/runs/52248322796) | 0.992 | 1.154 | 1.129 | 1.326 | 1.312 | 5716 → 4997 µs (1.144倍) |

Xeon と EPYC 9V45 は AVX-512 VNNI が有効。2入力の差は1%未満で改善は確認できなかった。EPYC 7763 と M1 Pro は別経路。6入力の列は全入力が同じ Expert を選んだ場合のみを測る。実際の6並列リクエストの完了時間、実モデルの出力品質、c7a.8xlarge での効果は未測定。

```sh
RUSTFLAGS="-C target-cpu=native" cargo test --release --locked --bin qrox -- \
  grouped_projections_match_individual_experts profile_shared_iq4 \
  --include-ignored --nocapture --test-threads=1
```
