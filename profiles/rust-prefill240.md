# 240位置の入力処理

Rust の `--generate` で `QROX_GROUPED=1 QROX_PREFILL240=1` を指定すると、単独または共有接頭辞は最大240トークン、独立した6系列は各40トークンをまとめる。120位置指定より優先する。残りは120、30、6位置、単独の順で処理する。生成時の検証幅は変えない。

重みは複製しない。120位置と比べ、1回の FFN で Expert 出力バッファは7.5から15 MiB、残差と埋め込みの合計は約4.69から9.38 MiBに増える。これらは配列の容量で、プロセス全体のピーク RSS は未計測。

## 実モデルで記録した経路

[合成台帳の Expert 選択](m1-qwen4/ledger.routes) を39層それぞれ512位置に区切った。各タイル内で Expert ごとの入力数を n とし、6入力ずつ処理するときの走査回数を ceil(n/6) の総和で見積もった。gate、up、down の各行列につき以下の回数になる。CPU キャッシュを考慮した DRAM 転送量の実測値ではない。

| 最大位置数 | Expert グループ数 | 6入力ごとの推定走査回数 |
|---:|---:|---:|
| 6 | 96985 | 96985 |
| 30 | 48931 | 57359 |
| 120 | 21781 | 38701 |
| 240 | 14626 | 34536 |

## FFN 単体

4ワーカーで相関のある合成入力240位置を処理し、実行順を回転させて6回のウォームアップ後に18回の中央2値のうち大きい方を記録。全491,520要素について毎回有限値とビット一致を検査。単位は ms。

| M1 Pro の gate/up、down | 6 | 30 | 120 | 240 |
|---|---:|---:|---:|---:|
| 合成 IQ4_XS、Q5_K | 53.043 | 43.039 | 39.131 | 37.654 |
| 合成 Q4_K、Q6_K | 55.132 | 45.913 | 42.199 | 41.914 |
| 合成 Q5_K、Q6_K | 62.630 | 48.959 | 43.372 | 42.665 |
| 合成 Q6_K、Q6_K | 70.035 | 54.422 | 49.795 | 48.957 |
| UD-Q4_K_M 第0層 IQ4_XS、Q5_K | 54.108 | 42.994 | 39.884 | 39.994 |

第0層の実重みでは120位置とほぼ同じで、メモリ使用量も増えるため既定では無効。実モデルの全層での処理時間や生成速度はこの表から推定できない。

GitHub Actions の EPYC 7763 では AVX-512 VNNI がなく、[初回計測](https://github.com/bokuweb/qrox/actions/runs/52293703950) は5分でタイムアウトした。[再試行](https://github.com/bokuweb/qrox/actions/runs/52294644993) では CPU 判定により計測をスキップ。c7a.8xlarge での結果は未取得。

## 再現と一致確認

`QROX_FIRST_SHARD` に UD-Q4_K_M の第1ファイルを指定する。第0層と第3層で単独入力、6系列各40位置とその次の1位置を逐次実行と比較し、残差が一致した。6件の長文を最後まで生成する試験は含まない。

```sh
QROX_PROFILE_WIDTH=1 cargo test --locked --release --bin qrox profile_full_ffn -- --ignored --nocapture
QROX_PROFILE_WIDTH=1 cargo test --locked --release --bin qrox profile_real_ffn -- --ignored --nocapture
cargo test --locked --release --bin qrox prefill_preserves_residuals -- --ignored
```
