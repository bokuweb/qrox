# IQ4_XS の単独入力で4ブロックをまとめて加算

[6並列の記録](m1-qwen4/six.routes) を48個ずつ区切り、層ごとに同じ Expert を選んだ入力数を数えた。延べ34,717組のうち10,392組（29.9%）が1入力だけ。選択回数では93,984回中10,392回（11.1%）に相当する。処理時間の割合はこの集計からは分からない。

Rust の `QROX_IQ4_PLANES=1 QROX_IQ4_BLOCKS4=1` で IQ4_XS の gate/up の入力が1件のときに、2048要素を構成する8ブロックを4個ずつまとめて水平加算する。AVX-512 VNNI、BW、AVX2 を使用。整数の部分和をまとめ、浮動小数点の加算順は維持する。モデルの重みの複製や再配置は不要。Q6_K は別経路。

## 比較方法

[実行記録](https://github.com/bokuweb/qrox/actions/runs/52338903145)。4スレッド。単独と6並列でそれぞれ記録から96サンプルを抽出し、合成した入力と重みで Expert 選択後の処理を測定。6回のウォームアップ後、順番を入れ替えて各方式を比較し、有限性と出力のビット一致を検査する。単独は mode 0 と 1、6並列は複数入力の加算を有効にした mode 1 と 2 の比較。各回の時間比は同じサンプルでの変更後÷変更前の中央値。モデル全体の生成速度、長文処理、メモリ使用量は測定対象外。

```sh
RUSTFLAGS="-C target-cpu=native" QROX_ROUTES_ONLY=1 QROX_PROFILE_IQFOLD=1 \
  cargo test --locked --release --bin qrox profile_full_ffn -- --ignored --nocapture
```

## 結果

| CPU | 入力数 | 1回目 | 2回目 | 3回目 | 短縮した件数 / 288 |
|---|---:|---:|---:|---:|---:|
| Xeon Platinum 8370C | 1 | 0.9907 | 0.9830 | 1.0079 | 151 |
| Xeon Platinum 8370C | 6 | 0.9987 | 0.9827 | 0.9973 | 153 |

全出力がビット一致した。Xeon では単独で短縮と悪化が混在し、6並列も短縮は最大1.73%にとどまる。追加の2回は [EPYC 7763](https://github.com/bokuweb/qrox/actions/runs/52339203886) が VNNI 非対応、[Xeon](https://github.com/bokuweb/qrox/actions/runs/52339261597) が AMD 限定条件から外れ、いずれも測定なし。Zen 4 での効果は未確認のため既定では無効。
