# Rust 生成時のページフォルトと CPU 時間

M1 Pro 32 GiB、UD-Q4_K_M、4 スレッド、6 件各 12 入力。固定 ID は forward6.ids。生成した ID はラウンド間で全件比較する。最初の 1 トークンを含む時間は first、以降は decode。速度は decode の 6 件合計。

Unix の getrusage(RUSAGE_SELF) から各区間の minor、major、CPU 時間、CPU 時間を実時間で割った平均使用コア数を表示する。process_peak_mib はプロセス開始以来の最大 RSS。メジャーフォルトの数とディスクの読み取りバイト数は対応しない。OS キャッシュは消去していない。負荷やメモリ圧迫も固定していないため、異なるラウンドの速度比を最適化の倍率として使わない。

```sh
RUSTFLAGS='-C target-cpu=native' cargo build --release --locked
QROX_THREADS=4,4,4,4 QROX_PREDICT=12 QROX_RANDOM_MAP=0,1,1,0 \
  target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/forward6.ids
QROX_THREADS=4,4,4,4 QROX_PREDICT=32 QROX_PREFETCH_EXPERTS=0,1,1,0 \
  target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/forward6.ids
```

QROX_RANDOM_MAP は Expert 用マッピングに MADV_RANDOM または MADV_NORMAL を指定する。未設定の場合は OS の初期設定を維持する。QROX_PREFETCH_EXPERTS はルーターが選んだ Expert の範囲に限って MADV_WILLNEED を送る。同じグループで重複する Expert は一度だけ処理する。助言の適用は OS に依存し、失敗時も通常の読み出しを続ける。既定は無効。

| 出力長 | 設定 | decode major | 平均コア | 最大 RSS MiB | 合計 tok/s |
|---:|---|---:|---:|---:|---:|
| 12 | random_map=false | 119660 | 1.42 | 11674.7 | 10.713 |
| 12 | random_map=true | 29542 | 2.21 | 12018.1 | 21.059 |
| 12 | random_map=true | 49 | 3.10 | 12046.4 | 33.273 |
| 12 | random_map=false | 0 | 3.27 | 12172.6 | 34.738 |
| 32 | prefetch_experts=false | 255420 | 1.45 | 14473.9 | 11.889 |
| 32 | prefetch_experts=true | 2073 | 2.97 | 14728.3 | 30.229 |
| 32 | prefetch_experts=true | 455421 | 1.46 | 14760.0 | 8.421 |
| 32 | prefetch_experts=false | 721880 | 1.04 | 14760.0 | 4.773 |

12 出力の初回と最終回は同じ設定。FFN の合計時間は 4717 ms から 737 ms、Attention は 829 ms から 649 ms。生成中のメジャーフォルトがほぼ消えたときに速度が回復した。32 出力の最終回は終盤で別のビルドも開始したため、特に負荷の影響があり得る。先読みの安定した改善は未確認。各出力長で全 4 回の生成 ID が一致した。c7a.8xlarge で同じ現象が再現するかは未確認。
