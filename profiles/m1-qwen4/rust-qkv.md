# Rust QSA の Q・K・V 一括計算

`QROX_QSA_QKV=1` で入力の Q8_0 量子化と Rayon への作業分配を1回にまとめる。重みはロード時に Q、K、V の順に連結し、キャッシュ更新だけの場合は先頭の Q を飛ばす。保持する重みの要素数は変わらない。既定値は0。比較の両側で連結済みの重みと出力バッファ1個を使い、分割側では行範囲ごとに量子化と作業分配を行う。

4スレッド、合成入力、各条件で実行順を交互に入れ替え、最初の4組を除く40組の中央値を掲載。単位は µs。各行の左が分割、右が一括。N=6 は6列をまとめた行列積であり、6リクエストの所要時間には変換できない。

| CPU と重み | QKV N=1 | QKV N=6 | KV N=1 | KV N=6 |
|---|---:|---:|---:|---:|
| M1 Pro 実重み 1 | 403.5 → 342.3 | 733.4 → 610.5 | 32.0 → 23.5 | 144.7 → 114.4 |
| M1 Pro 実重み 2 | 269.9 → 238.5 | 661.4 → 568.0 | 31.6 → 21.4 | 134.5 → 107.4 |
| M1 Pro 実重み 3 | 258.6 → 238.6 | 656.9 → 569.3 | 19.5 → 15.3 | 149.5 → 105.5 |
| [EPYC 9V45 合成](https://github.com/bokuweb/qrox/actions/runs/52246713692) | 210.8 → 202.5 | 602.6 → 530.9 | 31.5 → 25.3 | 126.4 → 91.0 |
| [Xeon 8573C 合成](https://github.com/bokuweb/qrox/actions/runs/52246864212) | 461.7 → 425.6 | 1373.5 → 1210.5 | 64.8 → 52.0 | 306.8 → 231.4 |
| M1 Pro 実重み 全QSAテスト中 | 364.8 → 342.3 | 3298.9 → 2863.4 | 29.1 → 21.6 | 235.9 → 218.9 |

M1 Pro は Qwen4-35B-A3B UD-Q4_K_M の blk.3。全QSAテスト実行中は単体実行より大きく遅くなったため、別の行に示した。各測定で投影出力は全要素ビット一致。実重みでは層の出力も照合した。別途、分割で通常計算した場合と一括で KV のみ追加した場合で、2,064位置のキャッシュと次の位置の出力が一致した。

EPYC では投影テストに成功したが、実重みが必要な profile_dense_index が失敗した。合成 CI から同テストを外し、Xeon で10件、実重みを使える手元で13件すべて成功。両 x86 測定は GitHub Actions 上で、c7a.8xlarge の実測、全モデルの生成速度、抽出精度はいずれも未確認。

## 再現

```sh
export RUSTFLAGS="-C target-cpu=native"
# 合成の場合は QROX_FIRST_SHARD を設定しない
export QROX_FIRST_SHARD=/path/to/first-shard.gguf
cargo test --release --locked --bin qrox profile_qkv -- --ignored --nocapture
cargo test --release --locked --bin qrox qsa:: -- --include-ignored --nocapture --test-threads=1
```
