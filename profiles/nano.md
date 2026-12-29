# NemoChonk Nano 95B A7B Preview MXFP4

[固定した GGUF](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b) は 53,382,640,032 bytes。ヘッダー上の全 40 層のうち 28 層で up/down の計 56 テンソルが MXFP4。Rust でアーキテクチャ、Expert の形状と型、ペア、ファイル範囲を確認してから、固定版 llama-server を exec する。グラフ、生成、組み込み Jinja とツール解析は llama.cpp が担当する。Unix 用。

## 実行

リポジトリ直下で実行する。CPU のみ、ループバック限定、1 枠あたり 8192 トークン。下のサーバーは一度に一つ起動し、起動ごとに別端末でプローブを走らせる。

```sh
./build.sh
cargo build --release --locked --bin qrox
export QROX_THREADS=2
target/release/qrox "$MODEL" --nano-server 8
QROX_LLAMA_SERVER=build/base/bin/llama-server target/release/qrox "$MODEL" --nano-server 8
```

`QROX_NANO_MXFP4=1` を両方の起動に付けると両者とも再配置を無効にし、qrox だけが該当形状の連続 MXFP4 行と Q8_0 入力に Rust を使う。初回に `Rust MXFP4 expert tiles active` を出力する。通常の再配置込みでの優位性は未確認のため既定はオフ。AArch64 dotprod、x86_64 AVX2、その他はスカラーにコンパイル時分岐する。入力の係数を最大 16 行で共有し、重みは元の 17 bytes/32 要素のまま読む。

```sh
cargo run --locked --example nano_probe
```

`QROX_PORT` は両端で共通に指定する。既定は 8080。各並列度で同一プロンプトを同時送信し、通常応答と lookup の引数を別々に検査する。temperature 0、seed 42、上限 512、プロンプトキャッシュなし。合計 tok/s は完了トークン数の合計を入力処理と通信を含む経過時間で割る。first_delta_ms は推論文を含む最初の空でない SSE 差分、visible_ms は本文・関数名・引数のいずれかが届いた時刻。curl 起動や解析待ちを含み、内部の初回トークン生成時刻とは異なる。

## 部分データでの再現

```sh
url='https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf'
mkdir -p build
curl -fsSL --max-filesize 1671168 -r 2116769600-2118440767 "$url?sample=down" > build/nano.down
curl -fsSL --max-filesize 1671168 -r 2997109568-2998780735 "$url?sample=up" > build/nano.up
curl -fsSL --max-filesize 16777216 -r 0-16777215 "$url?part=0" > build/nano.header
curl -fsSL --max-filesize 16777216 -r 16777216-33554431 "$url?part=1" >> build/nano.header
cargo test --locked --bin qrox make_nano_fixture -- --ignored
```

生成先の `build/nano-fixture.gguf` は上書きしない。元の語彙とテンプレート、層 3 の Expert 0 の up/down を使い、4 層、16 Experts に縮小した。残りの多くはゼロで出力は固定。MODEL にこのファイルを指定し、プローブに限り `QROX_NANO_FIXTURE=1` を設定する。通常応答時にトークン 9 を抑制するため、モデルの自律的なツール判断や正答率は評価できない。

## 内積の測定

```sh
rustc --edition 2021 --crate-type rlib --crate-name qrox -C opt-level=3 -C target-cpu=native src/lib.rs -o build/libqrox_nano.rlib
rustc --edition 2021 -C opt-level=3 -C target-cpu=native benches/nano_ggml.rs --extern qrox=build/libqrox_nano.rlib -L native=build/base/bin -C link-arg=-Wl,-rpath,"$PWD/build/base/bin" -o build/nano-ggml
build/nano-ggml
```

M1 Pro、実重み 1 Expert、合成 Q8_0 入力、キャッシュが温まった単一スレッド。標準の ggml_vec_dot_mxfp4_q8_0 と交互に実行し、先頭 2 回を除く 31 組の中央値。初版の 1 行ずつの Rust 内積は up 0.62 倍、down 0.59 倍。係数の共有と 4 ブロック展開後は次の通り。時間は行列全体、倍率は各組の比の中央値。

| 行列 | Rust の行数/呼出 | 標準 µs | Rust µs | 倍率 | 最大絶対誤差 |
|---|---:|---:|---:|---:|---:|
| up | 4096 | 112.21 | 91.92 | 1.220 | 2.39e-7 |
| up | 16 | 112.67 | 95.88 | 1.178 | 2.39e-7 |
| down | 768 | 106.96 | 93.71 | 1.140 | 7.16e-7 |
| down | 16 | 111.58 | 100.21 | 1.110 | 7.16e-7 |

## 縮小モデルの通信試験

M1 Pro、2 スレッド、8 枠、双方で再配置なし、qrox で Rust 経路のログを確認。各セルは qrox / 標準。通常は Hello、ツールは lookup に整数 id 7。双方 30/30 で期待した形式と内容を確認。最初の差分と可視出力の時刻は全件同じだった。

| 並列 | 通常 合計 tok/s | ツール 合計 tok/s | 通常 可視中央値 ms | ツール 可視中央値 ms |
|---:|---:|---:|---:|---:|
| 1 | 3.48 / 3.67 | 12.56 / 12.45 | 547 / 512 | 559 / 567 |
| 2 | 3.97 / 3.94 | 14.02 / 13.13 | 947 / 956 | 1087.5 / 1098.5 |
| 4 | 4.18 / 3.88 | 14.78 / 14.56 | 1828 / 1971 | 2024 / 2110.5 |
| 8 | 4.15 / 3.93 | 14.99 / 15.21 | 3777.5 / 3967.5 | 4157.5 / 4096 |

サーバーのピーク RSS は macOS の wait4 で 2.53 / 2.44 GiB。起動から終了までを含む。ホストの他負荷が高く、各条件 1 回の短い固定出力なので速度差の結論は出せない。再配置ありの事前試験でも両者 30/30。95B 全体での生成、AMD での性能・メモリとタスク精度は未検証。
