# Q6_K の4ブロックの係数を一度に変換

1入力の Expert で、既存の `matvec_blocks4` が返す4個の整数内積をまとめて FP32 に変換する。同じ4ブロックから取り出した FP16 係数を F16C で変換し、入力係数と内積を順に掛ける。gate と up は1行を4ブロックずつ2回、down は2行を一度に処理する。行ごとの加算順と奇数行の端数処理を維持する。重みの再配置や新しい常駐バッファは不要。RSS は未測定。

Rust 1.100.1、最適化あり、`-C target-cpu=znver4` で入出力スライスを受ける関数のアセンブリを比較した。4ブロックのループで gate/up は VCVTPH2PS が2命令から1命令、VMULPS は2命令のまま。down は VCVTPH2PS が2命令から1命令、VCVTDQ2PS が2命令から1命令、VMULPS が4命令から2命令。実行時間は命令数だけからは判断できない。

```sh
export RUSTFLAGS="-C target-cpu=native" QROX_PROFILE_Q6_SCALES=1
cargo test --release --locked --lib -- q6::blocks4_matches_single q6::profile_q6_aligned --include-ignored --nocapture --test-threads=1
cargo test --release --locked --bin qrox profile_full_ffn -- --ignored --nocapture
```

## 合成測定

1スレッドで行列を32回計算し、順序を交替して準備4回を除いた21回を集計した。表は従来時間 / 係数一括変換時間の中央値。1枚は同じ行列を反復、32枚は毎回別の行列を読む。

| CPU | gate/up 1枚 | gate/up 32枚 | down 1枚 | down 32枚 |
|---|---:|---:|---:|---:|
| [Xeon 8573C](https://github.com/bokuweb/qrox/actions/runs/52468607745) | 1.0186 | 0.9988 | 1.0452 | 1.0068 |

[再測定](https://github.com/bokuweb/qrox/actions/runs/52469121251)では同じCPU型番で全出力を照合した。
4スレッド、実ルーティング96組、重みと入力は合成。Expert処理時間のペア比（新 / 旧）は単独0.9987（50勝）、6位置で共有処理に追加した場合0.9926（52勝）。
効果が小さいので既定経路は維持。生成速度の測定ではない。
