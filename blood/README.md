# Blood SIMD 試作

[anomalyco/blood v0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25) の macOS arm64 版で測定した独立パッケージ。Rust や ggml の呼び出しはない。

```sh
cd blood
blood test
blood test --release
blood bench --samples 21
```

M1 Pro、合成入力、-O3、21サンプル。表は中央値と p95（ns）。

| 処理 | 比較元 | SIMD 版 | 倍率 |
|---|---:|---:|---:|
| GDN 128要素の1行を128回更新 | スカラー 19003 / 19396 | f32x4 7014.9 / 7104.7 | 2.71 |
| Q8 内積 2048列×1行×6系列 | SIMD 個別 1765.4 / 1832.6 | SIMD 共有 971.2 / 1068.0 | 1.82 |

[gdn.blood](gdn.blood) は減衰、予測、差分更新、読み出しを行う。クエリはスケール適用済みとして扱う。毎回の状態全要素と読み出しをスカラー実装と照合し、絶対誤差が 1e-6 未満であることを検査する。

[q8.blood](q8.blood) は i8x32.sdot を使う。各ブロックの整数内積をスカラーと照合し、6出力それぞれで個別版・共有版・スカラー版の一致を検査する。個別版は各系列が連続、共有版は同一ブロックの6系列が連続。スケールは f32 に展開済み。配置変換と GGUF の読み込みは計測外で、同じ1行を繰り返す。

両方とも Blood 内の比較。Rust、llama.cpp、EPYC、実モデルの生成速度との比較は未実施。
