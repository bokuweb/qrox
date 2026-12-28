# 単独生成の Q8_0 射影を2行ずつまとめる

`QROX_SINGLE_PAIRS=1` は Rust の `parallel::matvec` に渡る262,144ブロック以上の行列が対象。AVX-512 VNNI・VL、F16C、FMA が有効な x86_64 ビルドで選択できる。6位置の行列積と専用パネルは対象外。既定は無効。

GGUF 行をそのまま使う。入力を事前変換して符号補正を共有し、重みを行ごとに32バイトずつ読み出す。Zen 4 向けアセンブリでは8行×32要素に対し VINSERTI64X4、VPDPBUSD、VFMADD231PS が各4命令。行ごとの8個の部分和と最終加算順は従来の256ビット版と同じ。端数は4行版に渡す。重みの追加メモリなし。入力用の配列は従来の事前変換と共通で、幅2048で4,352バイト、4096で8,704バイト。RSS は未測定。

## 測定方法

```sh
export RUSTFLAGS="-C target-cpu=native"
cargo test --release --locked --lib pairs_match_raw_rows
cargo test --release --locked --bin qrox profile_single_pairs -- --ignored --nocapture
```

`QROX_FIRST_SHARD` 未指定時は合成重みと合成入力。4ワーカー、GDN の Attention 1層で各方式に独立したキャッシュを用意し、順序を毎回ずらして40ステップ実行。最初の5回を除いた35回の中央値を µs で示す。各ステップの出力をビット単位で比較し、最終状態と畳み込み履歴の一致も検査する。

| CPU | 通常4行 | 通常8行 | 通常16行 | 入力変換4行 | 入力変換8行 | 入力変換16行 | 新方式 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Xeon 6975P-C 1](https://github.com/bokuweb/qrox/actions/runs/52273000522) | 788 | 755 | — | 791 | 756 | — | 752 |
| [Xeon 6975P-C 2](https://github.com/bokuweb/qrox/actions/runs/52273269774) | 730 | 728 | — | 735 | 733 | — | 727 |
| [EPYC 9V45](https://github.com/bokuweb/qrox/actions/runs/52273388788) | — | 662 | 629 | — | 643 | 653 | 613 |

最初の2回は 883f1b9 で4・8行と比較。別途実行した自動選択で16行が選ばれたため、412c20d で8・16行に変更した。全回で出力・状態の検査に合格した。EPYC で同じ回の従来最速629 µsから613 µsへ2.5%短縮。Xeon では8行版との差は0.4%以下。CPUごとの再現性と実モデル全体の改善は未確認のため既定を維持する。GitHub Actions での合成測定であり、c7a.8xlarge の速度や llama.cpp 比は未測定。
