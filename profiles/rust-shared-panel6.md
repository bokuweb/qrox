# 共有 Expert の Q8_0 重みを16行ずつ配置

Rust 版は `QROX_SHARED_PANEL6=1` で有効になる。AVX-512 VNNI、VL、F16C、FMA を有効にしたビルドが必要。既定は無効で、有効時は `QROX_SHARED_ROWS` より優先する。

gate と up は幅2048の各512行を順にパネル化する。1024行を一度に射影し、同じ入力を2回パックする処理を省く。SiLU と積を計算してから幅512の down 2048行を射影する。単独と6位置の両方で重みを共有する。ルーターや選択される Expert の重みは変えない。

1層のパネルは3,342,336バイトで、40層で127.5 MiB。最終ラウンドで有効なら各層の変換後に元の配列を解放し、重みの正味増分はゼロ。途中で切り替える場合は元の配列も保持する。`shared_panel_bytes` と `shared_panel_released_bytes` はそのラウンドで新規に確保したパネルと解放した元の重みのバイト数。ピーク RSS は未測定。

## 合成ベンチマーク

[EPYC 9V74 の実行ログ](https://github.com/bokuweb/qrox/actions/runs/52347631705) で4スレッドを使用。左は既定の重み配置、右はパネル化した場合の中央値。単位は µs。単独の既定経路では共有 Expert 自体は直列で、パネル化すると行方向の並列化も加わる。

| 対象 | 位置数 | 既定 | パネル | 時間短縮率 |
| --- | ---: | ---: | ---: | ---: |
| 共有 Expert | 1 | 101.9 | 51.0 | 50.0% |
| 共有 Expert | 6 | 253.6 | 239.8 | 5.5% |
| FFN 全体 | 1 | 750.2 | 655.8 | 12.6% |
| FFN 全体 | 6 | 3461.4 | 3440.2 | 0.6% |

[別の EPYC 9V74 での再測定](https://github.com/bokuweb/qrox/actions/runs/52347925141) では単独の FFN が733.9→644.0 µs。既存の行並列化も有効にして比較すると、共有 Expert 単体は55.2→38.4 µs、単独の FFN は683.2→662.2 µs（3.1%短縮）だった。6位置の FFN は3351.6→3331.1 µs と3416.7→3444.2 µs。行並列化フラグは6位置には影響しないため、同じ処理で差の符号が変わった。6位置の FFN 全体では安定した改善を確認できない。

共有 Expert 単体は同一入力で80組、FFN は入力を変えながら32組。各組で実行順を交替し、先頭4組は集計から除いた。全出力が有限でビット一致すること、共有 Expert は元の重みを解放した後も出力が一致することを確認した。FFN は合成ルーターと256個の合成 Q6_K Expert を含む1層。6位置ではルーターが選んだ延べ48個の処理と共有 Expert を並行して実行する。変換時間は含まない。Qwen4 実モデル、c7a.8xlarge、llama.cpp との比較は未測定。

```sh
export RUSTFLAGS="-C target-cpu=native"
cargo test --locked --release --bin qrox profile_shared_panels -- --ignored --nocapture --test-threads=1
QROX_PROFILE_SHARED_ROWS=1 cargo test --locked --release --bin qrox profile_shared_panels -- --ignored --nocapture --test-threads=1
```
