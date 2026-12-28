# Qwen4 の再帰型 Attention を Rust で処理する

M1 Pro 32 GiB、1スレッド。UD-Q4_K_M 第1シャードの実重みと、トークンごとに変わる合成入力を使った。[各層の計測値](gdn.csv) は再帰型の30層を個別に測ったもの。各層の畳み込み履歴と再帰状態はゼロから始め、同じ層の次トークンに引き継ぐ。層の間で出力は渡さない。

## 状態更新の比較

固定版 llama.cpp の ggml CPU グラフと Rust に、Rust が作った同一の Q、K、V、ゲート、beta を渡した。各層130トークンの全時点で、4096個の出力と524288個の次状態を照合した。状態は両実装で独立に引き継いだ。出力の最大絶対誤差は 1.7e-8、状態は 2.38e-7。入力投影、畳み込み、正規化、出力投影の実重みによる ggml 照合は含まない。

| 1トークンの状態更新 | 30層の中央値の合計 |
|---|---:|
| ggml CPU グラフ | 6.257 ms |
| Rust インプレース更新 | 3.482 ms |

合計時間比は **1.797倍**。各層で最初の2回を除く128回の中央値。順番は交互に変更。ggml は事前構築した演算1個のグラフを実行し、計画作成を含む。入力の転送、次トークン用の状態コピー、照合は計測外。Rust は状態をその場で更新する。両者の呼び出し費用とメモリアクセスも差に含む。

## Rust 内の時間配分

別の計測で各層66トークンのうち最初の2回を除き、64回の各区間の中央値を合計した。スカラー版と高速版は実行順を交互に変更し、両方に同一の投影済み入力を渡した。

| 処理 | 合計 |
|---|---:|
| 入力の量子化、QKV・出力ゲート・beta・alpha の投影、畳み込み、正規化など | 19.635 ms |
| 状態更新のスカラー版 | 18.779 ms |
| 状態更新の高速版 | 3.504 ms |
| RMS 正規化、sigmoid ゲート、量子化と出力投影 | 13.328 ms |

状態行の減衰と予測、更新と読み出しをそれぞれ一度の走査で行う。16要素ずつ独立に積和し、最後に加算する。初版で第0層の状態更新は3回の中央値 617.35 µs。16要素ごとに内側のループを分けた後は約116 µs。高速版の時間の約90%は入力準備と出力投影に残る。

1層・1系列あたりの保持データは FP32 状態 2 MiB と畳み込み履歴 96 KiB。30層で約62.8 MiB、6系列なら約376.9 MiB の計算値。作業領域、重み、他の層のキャッシュ、アロケータ分を除く。

## 再現

SHARD を第1シャードに設定する。Rust CLI は Qwen4 の結合済み Q8_0 投影と F32 補助重みを想定し、RMS epsilon は対象モデルの 1e-6 に固定。4層に一度の非再帰層や MTP は対象外。

```sh
RUSTFLAGS='-C target-cpu=native' cargo build --release --locked
target/release/qrox "$SHARD" --gdn 0
```

照合には build/base に固定版 525dba5653262812d0a607e9ef1d81a9c74a2fee の ggml を用意する。引数なしの照合は重みを使わず合成 QKV を入力する。

```sh
rustc --edition 2021 -C panic=abort -C target-cpu=native -O benches/gdn.rs \
  --extern qrox=target/release/libqrox.rlib -L native=build/base/bin \
  -l dylib=ggml-cpu -l dylib=ggml-base -C link-arg=-Wl,-rpath,"$PWD/build/base/bin" -o build/check-gdn
build/check-gdn
for i in {0..39}; do
  if (( i % 4 != 3 )); then
    build/check-gdn "$SHARD" "$i"
    target/release/qrox "$SHARD" --gdn "$i"
  fi
done
```

これらは Rust 単体の部分計測。サーバーの推論速度や長文6件の完了時間は未測定。

## AMD EPYC 9V74 の合成計測

[GitHub Actions での実行](https://github.com/bokuweb/qrox/actions/runs/52201242735) は重みなし、合成 QKV、1スレッド、130トークン。ggml 211.84 µs、Rust 148.38 µs で 1.428 倍。出力の最大絶対誤差は 1.7e-8、状態は 4.77e-7。c7a.8xlarge での結果は未取得。
