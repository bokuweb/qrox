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

## 標準版と qrox の連続計測

Linux と macOS ではモデルを引数にすると、標準版、qrox の順にループバックの空きポートで起動し、各サーバー終了時に wait4 でピーク RSS を取得する。両者を同時に常駐させない。サーバーログは標準エラー、計測結果は標準出力の JSON Lines に分ける。

```sh
cargo build --locked --release --bin qrox --example nano_probe
QROX_NANO_MMAP=1 QROX_NANO_MXFP4=1 QROX_NANO_HEAD=1 QROX_THREADS=4 \
  target/release/examples/nano_probe "$MODEL" > build/nano.jsonl 2> build/nano.log
```

- `QROX_PROBE_MAX_N` は 1、2、4、8 のいずれか。既定は 8。連続計測ではこの数の枠で起動し、この並列度までを順に測る。起動待ちは最大 600 秒。
- `ttft_ms` は固定版の llama-server が最初のトークン生成時に送る assistant ロールの受信時刻。進捗イベントは要求しない。時刻は全てリクエスト開始からの経過時間。本文やツール名を待つときは `visible_ms` を使う。
- `QROX_NANO_MMAP=1` では両者とも mmap を指定し、再配置、ウォームアップ、RAM プロンプトキャッシュを無効にする。初回リクエストにはページ読み込みも入る。後のサーバーは OS キャッシュの影響を受ける。ピーク RSS はプロセス起動から終了までの値。
- `QROX_TRACE=types QROX_TRACE_IO=1` で qrox 側の出力行列、MXFP4 の up/down、重み配置を区別する。`QROX_READAHEAD=down` は up と同じルーター出力から選んだ最大 10 Experts/トークンの down の内側ページに読み込みを予告する。常駐時の改善は未確認。既定は無効。

## Q8_0 出力行列

`QROX_NANO_HEAD=1` は両サーバーの再配置を無効にし、qrox で 3072 × 262144 の 2〜8 列のみ Rust のカーネルを使う。1 列は従来経路。語彙の行をスレッドで分割し、同じ重みを複数の入力に使い、出力を列ごとに直接書く。追加の重みコピーは不要。起動後の初回適用時に `Rust Nano Q8 head active` を記録する。

```sh
rustc --edition 2021 --crate-type rlib --crate-name qrox -C opt-level=3 -C target-cpu=native src/lib.rs -o build/libqrox_nano.rlib
rustc --edition 2021 -C opt-level=3 -C target-cpu=native benches/nano_head.rs \
  --extern qrox=build/libqrox_nano.rlib -L native=build/base/bin \
  -C link-arg=-Wl,-rpath,"$PWD/build/base/bin" -o build/nano-head
build/nano-head "$MODEL"
```

上記の固定版 GGUF 専用。ファイルの先頭から 19,266,336 bytes の位置にある 816 MiB の実重みと合成入力を使った単一スレッド試験。M1 Pro で標準の ggml_vec_dot_q8_0_q8_0 と順序を交互に変えて 9 組実行し、最初を除いた 8 組の時間比の中央値を求めた。下表は 8 列の分割を導入する前の 4 回分の範囲。全行で最大絶対誤差 0。

| 入力列数 | 標準時間 / Rust 時間 |
|---:|---:|
| 1 | 0.73〜1.00 |
| 2 | 1.25〜1.40 |
| 4 | 1.41〜1.52 |
| 8 | 0.89〜1.48 |

縮小モデルで Rust 出力行列の有効・無効とも 30/30。ホスト負荷の変動が大きく、従来経路のままの 1 列でもトレースの中央値に 3 倍以上の差が出た。行列単体の結果からサーバー全体の倍率は推定できない。既定は無効。

### Attention と FFN の Q8_0 行列

`QROX_NANO_DENSE=1` は 3072 列の重みを使う行列のうち、出力幅 768、1536、3072、4096、4608、9216 で入力が 2〜8 件のときだけ Rust の共有処理を使う。既定は無効。両サーバーで再配置が無効になる。出力層と同様に 8 入力を 4 入力ずつに分け、重み 4 行ごとに前半と後半を続けて処理する。重みの再配置や追加の常駐コピーは不要。

`build/nano-head "$MODEL" attn_k` で層 1 の attn_k 実重み（3072 × 9216、オフセット 1881574560）を使う。M1 Pro 単一スレッド、合成入力、上記と同じ 8 組の時間比を 3 回測った中央値。標準 ggml 内積比で 2 入力 1.26 倍、4 入力 1.39 倍、8 入力 1.38 倍。分割前の 8 入力は 0.99 倍。最大絶対誤差 0。ほかの形状とサーバー全体の速度は未検証。

## Nano の MTP

[同じリビジョンの MTP 補助モデル](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf) は 3,530,462,432 bytes。Rust 側で主要テンソルとサイズを検査し、両サーバーで llama.cpp の draft-mtp を CPU 上で実行する。既定では使わない。ファイルの SHA256 は本体が `ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347`、補助モデルが `36ce093d088dd22895b633231b15a126de621ebe18b4b9d68d5d222734b51b19`。

```sh
cargo build --release --locked --bin qrox --example nano_probe
export QROX_NANO_MXFP4=1 QROX_NANO_HEAD=1 QROX_PROBE_MAX_N=8
unset QROX_NANO_MTP QROX_NANO_FIXTURE
target/release/examples/nano_probe "$MODEL" > no-mtp.jsonl
export QROX_NANO_MTP="$DRAFT_MODEL"
cargo test --locked --bin qrox nano_mtp_file -- --ignored
for depth in 1 2 3 4; do
  QROX_NANO_DRAFT=$depth target/release/examples/nano_probe "$MODEL" > "mtp-$depth.jsonl"
done
```

`QROX_NANO_DRAFT` は候補数の上限（既定 1）。起動順を逆にするには `QROX_PROBE_ORDER=qrox-first` を指定する。各入力の `prompt_ms` と `decode_tok_s` はサーバー報告値。候補の採用率は `draft_n_accepted` の合計を `draft_n` の合計で割る。未報告は null。採用率が高くても、候補生成・検証と追加のメモリ使用で遅くなる場合がある。正答数、合計スループット、最初の本文・ツールまでの時間、RSS も比較する。

## MXFP4 の入力共有

[RustingStrata の MXFP4 実装](https://github.com/RustingStudio/RustingStrata/blob/29d5097ca2722f511c42cdb5714675a544079539/src/cpu_moe/mxfp4.rs#L73-L113) を参考に、1 入力では 4 行を同時に処理する。幅を 24 または 128 ブロックに固定し、AVX512VL と AVX512VNNI が有効なビルドでは 256 bit の vpdpbusd を使う。同じ Expert に 2〜4 入力が集まると重みを共有し、元の出力位置に書き戻す。入力を集めるための待機は行わない。

上の build/nano.up と build/nano.down を用意してから、出力行列の手順で作った rlib を使う。

```sh
rustc --edition 2021 -C opt-level=3 -C target-cpu=native benches/nano_batch.rs \
  --extern qrox=build/libqrox_nano.rlib \
  -L native=build/base/bin -C link-arg=-Wl,-rpath,"$PWD/build/base/bin" -o build/nano-batch
build/nano-batch
```

M1 Pro 単一スレッド、層 3 の Expert 0 の実重みと合成入力。16 行単位で 4 個の内積の加算を SIMD でまとめる。1 入力は 4 行、2 入力は 2 行、3〜4 入力は 1 行ずつ処理する。5 回の中央値。複数入力では標準 ggml、Rust 個別、Rust 共有の順序を交代し、最初の 3 回を除外した。

| 同一 Expert の入力数 | 標準 ggml 比 up | 標準 ggml 比 down | Rust 個別比 up | Rust 個別比 down |
|---:|---:|---:|---:|---:|
| 1 | 1.47 倍 | 1.39 倍 | — | — |
| 2 | 1.68 倍 | 1.58 倍 | 1.12 倍 | 1.13 倍 |
| 3 | 1.75 倍 | 1.65 倍 | 1.16 倍 | 1.18 倍 |
| 4 | 2.36 倍 | 2.25 倍 | 1.57 倍 | 1.61 倍 |

Rust 個別と共有の出力はビット単位で一致。標準 ggml の直接内積との最大絶対誤差は up 2.39e-7 以下、down 1.20e-6 以下。再配置を含むサーバー処理や AMD での倍率は別途測定が必要。

## 95B 実モデルの CPU 動作確認

以下は SIMD 加算の変更前の結果。

M1 Pro、32 GiB、4 スレッド。上記 SHA256 に一致した本体・補助モデルを使用。再配置と起動時のウォームアップを無効にして mmap で実行した。53.38 GB の本体が物理メモリに収まらず、ホスト負荷も変動した。いずれも各条件 1 回。常駐時の性能や AMD の速度を示す値ではない。

```sh
export QROX_THREADS=4 QROX_NANO_MMAP=1 QROX_NANO_MXFP4=1 QROX_NANO_HEAD=1
unset QROX_NANO_FIXTURE QROX_NANO_MTP QROX_READAHEAD
export QROX_PROBE_MAX_N=1
target/release/examples/nano_probe "$MODEL" > single.jsonl
QROX_PROBE_ORDER=qrox-first QROX_NANO_MTP="$DRAFT_MODEL" QROX_NANO_DRAFT=1 \
  target/release/examples/nano_probe "$MODEL" > single-mtp.jsonl
QROX_PROBE_MAX_N=8 QROX_PROBE_ORDER=qrox-first QROX_READAHEAD=down \
  QROX_TRACE=types QROX_TRACE_IO=1 target/release/examples/nano_probe "$MODEL" > eight.jsonl
```

実測時の Rust 起動・計測ツールは debug ビルド、計算用 Rust オブジェクトは opt-level=3、target-cpu=native。通常応答はツールを呼ばず Hello と回答し、ツール指定時は lookup に整数 id 7 を渡した。同じ 2 問を各並列度で繰り返した。推論を含む出力はそれぞれ 30、27 トークン。各行の速度は出力トークン総数を 2 問のリクエスト所要時間の和で割った値。起動時間は除外。

| 1 枠 | 採用 / 候補 | 2 問合計 秒 | 合計 tok/s | ピーク RSS GiB |
|---|---:|---:|---:|---:|
| 標準 | — | 329.5 | 0.173 | 8.68 |
| qrox | — | 331.9 | 0.172 | 8.42 |
| 標準 MTP | 23 / 32 | 283.4 | 0.201 | 9.19 |
| qrox MTP | 24 / 31 | 380.1 | 0.150 | 9.93 |

全条件で 2/2。qrox の採用率は 77.4% だが、MTP を使った方が 14.5% 長くかかった。両サーバーで起動順を入れ替えたため、キャッシュと負荷の影響を分離するには反復が必要。

8 枠固定の別試行では両者 30/30。MTP は無効。qrox のみ down の先読みとプロファイルを有効にした。ピーク RSS は標準 9.48 GiB、qrox 10.18 GiB。TTFT は最初のロール通知、本文とツールはそれぞれ最初の表示可能な差分までの時間。時刻は各グループの中央値。

| サーバー | 並列 | 合計 tok/s | TTFT 通常 / ツール 秒 | 本文 / ツール開始 秒 |
|---|---:|---:|---:|---:|
| 標準 | 1 | 0.360 | 53.8 / 48.2 | 81.3 / 69.2 |
| qrox | 1 | 0.357 | 51.3 / 53.7 | 76.5 / 74.2 |
| 標準 | 2 | 0.569 | 55.0 / 59.9 | 91.5 / 92.3 |
| qrox | 2 | 0.555 | 88.6 / 52.5 | 121.4 / 74.5 |
| 標準 | 4 | 0.510 | 109.2 / 95.9 | 250.8 / 175.1 |
| qrox | 4 | 0.426 | 67.6 / 156.4 | 117.7 / 300.1 |
| 標準 | 8 | 0.869 | 126.4 / 127.0 | 171.4 / 231.2 |
| qrox | 8 | 0.842 | 166.8 / 137.9 | 284.5 / 232.7 |

8 並列の通常応答だけでは標準 1.391、qrox 0.827 tok/s、ツールだけでは標準 0.613、qrox 0.860 tok/s。どの並列度でも 2 問合算での改善は確認できなかった。

この 8 枠試行で qrox の 1 列処理 57 回の中央値は、グラフ内で計測した演算時間の和が 876 ms、MXFP4 up が 548 ms、down が 50 ms、出力以外の Q8 が 220 ms。プロセスの読み込みは約 440 MiB/回。追加で up も先読みする試作は、別試行で 1 問目が 600 秒でタイムアウトした。読み込みが 1 回あたり約 5 GiB に増え、負荷の違いもあるので効果を切り分けられず、採用を見送った。

## 演算別の集計

```sh
cargo run --locked --example nano_profile < eight.log
```

`QROX_TRACE=types QROX_TRACE_IO=1` の標準エラーを保存して渡す。幅は Q8_OTHER の入力数で、サーバーの並列枠数とは異なる。B7_PLUS は長いプロンプト処理も含む。mean_ms はグラフごとの演算時間合計の平均、各割合は時間の総和から計算する。読み込み量はプロセス全体の値。expert_only_ceiling は up と down を合わせた時間だけをゼロにしたときの演算時間の短縮倍率で、ほかの時間が変わらないと仮定した上限。

上記 8 枠試行の B1 は 57 グラフ、平均 971.7 ms。up 54.1%、down 5.8%、出力以外の Q8 27.7%、出力層 1.6%。Expert のみの上限は 2.49 倍。B4 は 57 グラフで出力以外の Q8 が 41.8%、Expert のみの上限は 1.43 倍。メモリに収まる環境では再測定が必要。

## SIMD 加算変更後の 1 枠再測定

6d1a414、M1 Pro、32 GiB、4 スレッド。上の 8 枠試行と同じ設定で QROX_PROBE_MAX_N=1。MTP 無効、qrox 先行。後続の Q8 本体の共有処理は含まない。両者とも通常応答とツールの名前・引数に正答し、生成数は 30 / 27 トークンだった。

| 実装 | 生成中 tok/s 通常 / ツール | TTFT 秒 | 本文 / ツール開始 秒 | 2 問の合計秒 | ピーク RSS GiB |
|---|---:|---:|---:|---:|---:|
| qrox | 0.446 / 0.285 | 67.1 / 76.4 | 129.5 / 152.6 | 299.8 | 9.89 |
| 標準 | 0.101 / 0.060 | 78.8 / 110.7 | 351.4 / 477.3 | 911.6 | 7.56 |

生成中の比は 4.40 / 4.77 倍、入力込みの合計時間比は 3.04 倍。各 1 回で、別のビルドや小型検証との重複があり、物理メモリ不足と負荷の変動が大きい。前の標準版の合計 329.5 秒から大きく変動しており、最適化による 4 倍の根拠には使えない。qrox の B1 は 55 グラフ、読み込み平均 734 MiB、演算時間のうち up 28.9%、down 5.6%、出力以外の Q8 34.0%。同じマシンでも前の試行とは時間配分が異なる。

## MTP の履歴更新を KV と indexer の書き込みに限定する実験

`QROX_NANO_MTP_CACHE=1` は NemoChonk の単層 MTP で出力を要求しない履歴更新に限り、Q、attention、Expert の実行を省く。既定は無効。出力が必要な場合、回転またはスケール付き KV、学習時は元の経路を通る。

```sh
QROX_NANO_MTP=/path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  cargo test --locked --example nano_probe nano_mtp_cache -- --ignored --nocapture
```

M1 Pro、2 スレッド、合成本体 `build/nano-fixture.gguf` と実物の MTP、起動ごとに通常応答とツール呼び出しを 1 件ずつ実行。演算トレース有効。計測順は表の通り。

| 履歴更新の短縮 | 履歴更新 13 回合計 ms | 2 問合計 秒 |
|---|---:|---:|
| 無効 | 379.0 | 1.826 |
| 有効 | 40.4 | 1.480 |
| 有効 | 39.1 | 1.470 |
| 無効 | 381.5 | 1.790 |

履歴更新の平均時間比は 9.57 倍、2 問全体では 1.23 倍。3 件の SET_ROWS を維持し、短縮時には FLASH_ATTN_EXT と MXFP4 が消えた。通常応答とツール名・引数は全試行で正答。候補 ID、ログ精度での確率、採否が一致した。合成本体は固定出力で毎回 9 候補すべてを棄却するため、採用時の挙動と 95B 全体の速度はこの試験からは分からない。

### e20dbff の 95B 実測

M1 Pro 32 GiB、4 スレッド、1 枠、上記 2 問を各 1 回。両者とも MTP 深さ 1、mmap、repack 無効。qrox 先行で `QROX_NANO_HEAD=1 QROX_NANO_MXFP4=1 QROX_NANO_MTP_CACHE=1 QROX_MTP_TIMING=1 QROX_MTP_TRACE=1`。標準版は qrox の計測コードを含まない。両者とも通常応答とツール名・引数に正答。

| 実装 | 採用 / 候補 | 生成中 tok/s 通常 / ツール | TTFT 秒 | 本文 / ツール開始 秒 | 2 問合計秒 | ピーク RSS GiB |
|---|---:|---:|---:|---:|---:|---:|
| qrox | 24 / 31 | 0.198 / 0.462 | 100.5 / 60.5 | 247.2 / 98.5 | 364.0 | 9.65 |
| 標準 | 23 / 32 | 0.457 / 0.574 | 53.1 / 59.6 | 111.3 / 93.8 | 221.3 | 9.95 |

標準版の所要時間を qrox の所要時間で割ると 0.61 倍。qrox の履歴更新 35 回は計 0.991 秒、候補生成 31 回は計 19.37 秒。履歴更新の残りは全体の 0.3% 未満。モデルが RAM を超え、両者の差の大半は最初の通常応答に集中した。起動順とページキャッシュの影響が残り、MTP 履歴更新単独の効果はこの比較からは算出できない。

## Q8 の 2 行同時計算

入力が 2〜4 件のときは 2 行分の重みに同じ入力ブロックを使う。8 件は既存の 4 件ずつの分割と組み合わせる。5〜7 件と端数の 1 行には従来の行単位の処理を使う。出力層と本体のどちらも 2〜8 件で有効にできる。単独生成の 1 件には適用しない。Zen 4 向けには符号補正を重みごとに計算し、複数入力で共有する。クロスコンパイルで vpdpbusd を確認。AMD 実機の速度は未測定。

上記の nano-head を使用。M1 Pro、1 スレッド、95B の実重みと合成入力。attn_k は変更前後の実行順を交互にして 7 組の中央値、出力層は変更後の 1 試行。各試行内で標準 ggml 内積と 9 組、最初の 1 組を除外。最大絶対誤差は全条件で 0。

| 入力件数 | attn_k 旧 Rust / 新 Rust | attn_k 標準内積 / 新 Rust | 出力層 標準内積 / 新 Rust |
|---:|---:|---:|---:|
| 2 | 1.13 | 1.42 | 1.39 |
| 3 | 1.06 | 1.51 | 1.49 |
| 4 | 1.07 | 1.54 | 1.56 |
| 5 | 0.99 | 1.41 | 1.42 |
| 6 | 1.01 | 1.46 | 1.45 |
| 7 | 1.00 | 1.44 | 1.44 |
| 8 | 1.09 | 1.49 | 1.49 |

縮小モデル、2 スレッド、8 枠、mmap、MXFP4・HEAD・DENSE 有効。標準版と qrox ともに 1・2・4・8 並列の合計 30/30 正答。8 並列の入力込み合計 tok/s は通常応答で 3.89 → 4.44、ツールで 13.94 → 16.33。各 1 回で複数の変更を含む。95B 本体の結果は次節を参照。

### 45e7e55 の 95B 実測

e20dbff の比較条件に `QROX_NANO_DENSE=1` を追加。まず標準版から実行し、次は起動順を逆にした。どちらの試行も 1 枠で MTP 検証中に 2 入力の Q8 本体と出力層の経路が有効になった。全条件で通常応答とツールの名前・引数に正答、採用は通常 11/18、ツール 12/14。

| 試行 | 実装 | 生成中 tok/s 通常 / ツール | TTFT 秒 | 本文 / ツール開始 秒 | 2 問合計秒 | ピーク RSS GiB |
|---|---|---:|---:|---:|---:|---:|
| 1 | 標準 | 0.449 / 0.663 | 60.0 / 58.7 | 121.7 / 90.6 | 222.4 | 9.90 |
| 1 | qrox | 0.662 / 0.745 | 49.0 / 49.0 | 90.3 / 75.5 | 176.7 | 10.37 |
| 2 | qrox | 0.686 / 0.739 | 54.7 / 49.1 | 95.6 / 73.8 | 181.3 | 10.20 |
| 2 | 標準 | 0.777 / 0.779 | 53.4 / 50.4 | 89.1 / 75.7 | 174.5 | 10.40 |

標準版の所要時間 / qrox は 1.26 倍と 0.96 倍。2 試行合算で 1.11 倍。両試行で後から起動した側が速く、改善の再現性は未確認。qrox の MTP 履歴更新は 0.70 / 0.38 秒、候補生成は 5.28 / 4.76 秒。入力処理は 97.95 / 103.77 秒で、それぞれ全体の 55% / 57% を占めた。

### MXFP4 の Expert 間で仕事を分ける実験

`QROX_NANO_MXFP4=1 QROX_NANO_QUEUE=1` で有効。対象は 768 → 4096 と 4096 → 768、2〜256 スレッド、最大 512 Expert。従来は Expert ごとに各スレッドが行の範囲を取りに行く。新方式は射影全体で 1 個のカウンタを使い、Rust 側で各 Expert のトークン数に比例して連続した行を割り当てる。16 行未満に分けず、同じ行を使う入力を同じスレッドに渡す。追加領域はスレッドごとに最大 2 KiB のスタック。重みの複製はない。`QROX_NANO_QUEUE_TRACE=1` で出力行数、入力トークン数、仕事の総数を記録できる。

次の単一演算ベンチは冒頭の固定版 GGUF のファイルサイズとオフセットを前提とする。Mac での実行例。

```sh
rustc --edition 2021 -C opt-level=3 -C target-cpu=native benches/nano_queue.rs \
  -L native=build/qrox/bin -C link-arg=-Wl,-rpath,"$PWD/build/qrox/bin" -o build/nano-queue
build/nano-queue "$MODEL"
```

M1 Pro、4 スレッド。第 3 ブロック（blk.3）の実重みをメモリに置き、合成入力を 512 Expert のうち各 10 個に渡す。うち 1 個は全入力で共有。両経路とも qrox の Rust MXFP4 カーネルを使う。各 1 回ウォームアップし、順番を交互に変えた各 7 回の中央値。全出力を毎回ビット単位で照合し、一致した。

| 射影 | 入力数 | 従来 ms | 新方式 ms | 倍率 |
|---|---:|---:|---:|---:|
| up | 1 | 0.484 | 0.338 | 1.43 |
| up | 8 | 3.206 | 1.918 | 1.67 |
| up | 76 | 35.293 | 14.579 | 2.42 |
| down | 1 | 0.455 | 0.399 | 1.14 |
| down | 8 | 2.254 | 1.907 | 1.18 |
| down | 76 | 20.927 | 18.716 | 1.12 |

この倍率は qrox 内の仕事の分け方だけの比較。縮小モデルのサーバー試験では標準版、qrox ともに 1・2・4・8 並列で計 30/30 正答。

### ce9d850 の 95B 実測

45e7e55 と同じ M1 Pro 32 GiB、4 スレッド、1 枠、両者 MTP 1 候補。qrox で追加の `QROX_NANO_QUEUE=1 QROX_NANO_QUEUE_TRACE=1` を有効にして先に実行。実際の 76 / 79 入力の up は 28 層平均でそれぞれ 178 / 182 タスク。通常応答とツール名・引数は両者正解。MTP 採用は両者とも 11/18 と 12/14。

| 実装 | 生成中 tok/s 通常 / ツール | TTFT 秒 | 本文 / ツール開始 秒 | 2 問合計秒 | ピーク RSS GiB |
|---|---:|---:|---:|---:|---:|
| qrox | 0.640 / 0.510 | 49.2 / 50.0 | 91.8 / 90.1 | 195.5 | 10.15 |
| 標準 | 0.427 / 0.235 | 68.1 / 63.4 | 128.4 / 146.6 | 310.2 | 9.38 |

合計時間比は 1.59 倍。qrox は入力処理 99.17 秒、候補生成 4.82 秒、履歴更新 0.42 秒。前節の 2 回より両者とも遅く、特に標準版の時間が伸びた。モデルが物理メモリを超える環境の単発比較で、新方式による実モデルの改善は未確認。既定は無効のまま。

### 95B の入力処理と先読み

`QROX_NANO_PIPELINE=1` で、up の先頭行を担当するワーカーが同じ Expert の down を先読みする。ルーティングが共通の射影だけを対象にし、マップされた重みの内側のページに限り MADV_WILLNEED を発行する。9 トークン以上のバッチで `QROX_NANO_MXFP4=1 QROX_NANO_QUEUE=1 QROX_NANO_MMAP=1` と併用する。小さいバッチ向けの `QROX_READAHEAD=down` は独立した設定。

M1 Pro 32 GiB、4 スレッド、1 枠、MTP 無効。qrox の HEAD・DENSE・MXFP4・QUEUE・MMAP と QUEUE_TRACE・TRACE_IO を有効にし、`QROX_TRACE=types` を指定。毎回サーバーを起動し直し、nano_probe の通常質問で max_tokens だけを 1 に変更。入力 81 トークンのうち先頭 77 トークンが大きなグラフ。生成速度や精度はこの試験では評価できない。

| 先読み（実行順） | prompt 秒 | 先頭グラフ秒 | うち down | 読み込み MiB |
|---|---:|---:|---:|---:|
| 無効 | 56.47 | 46.04 | 36.4% | 19278 |
| 有効 | 38.75 | 27.07 | 3.7% | 17769 |
| 有効 | 52.58 | 31.98 | 4.2% | 18448 |
| 無効 | 74.39 | 52.99 | 36.5% | 19261 |

入力全体の平均は 65.43 → 45.66 秒（1.43 倍）。先頭グラフは平均 49.52 → 29.52 秒。先読みの指示は各 4851 回、システムコールの失敗は 0。実行ごとの差が大きく、重みが RAM に収まる環境では再検証が必要。

### MTP の候補数と検証コスト

同じ Mac で ce9d850 の条件を 4 候補に変更。qrox を先に実行し、qrox 側だけ詳細トレース。両者とも通常応答とツール呼び出しに正解。

| 実装 | 生成中 tok/s 通常 / ツール | TTFT 秒 | 本文 / ツール開始 秒 | 2 問合計秒 | ピーク RSS GiB | 採用 |
|---|---:|---:|---:|---:|---:|---:|
| qrox | 0.196 / 0.337 | 59.6 / 52.4 | 207.6 / 116.4 | 337.1 | 9.56 | 35/80 |
| 標準 | 0.421 / 0.613 | 55.7 / 56.4 | 124.6 / 90.3 | 223.4 | 10.01 | 34/84 |

qrox の本体による 5 トークン検証は 20 回、平均 10.40 秒、読み込み平均 4109 MiB。時間の 46.4% が Expert、38.5% が Q8_OTHER、6.8% が出力層。採用された候補を位置別に数えると 16、9、6、4 個。後半ほど検証に対する採用数が減る。

`QROX_TRACE=types QROX_TRACE_IO=1` の標準エラーを `cargo run --locked --example nano_profile` の標準入力へ渡すと、入力幅に加えて up 射影回数別に集計する。この構成では 28 が本体、1 が候補生成、0 が履歴更新。cpu_cores はプロセス CPU 時間を演算の経過時間合計で割った概算で、スピン待ちも含む。

4 候補の比較から同じ 2 問で調整した `QROX_MTP_LATER_MIN=0.60` と `QROX_NANO_PIPELINE=1` を qrox に追加した試行。2 個目以降で確信度が基準を下回ればその候補を除いて打ち切る。両者とも 2/2 正答。

| 実装 | 生成中 tok/s 通常 / ツール | TTFT 秒 | 本文 / ツール開始 秒 | 2 問合計秒 | ピーク RSS GiB | 採用 |
|---|---:|---:|---:|---:|---:|---:|
| qrox | 0.244 / 0.467 | 51.1 / 84.7 | 170.0 / 135.1 | 310.4 | 9.85 | 36/53 |
| 標準 | 0.434 / 0.802 | 53.5 / 51.6 | 120.2 / 78.8 | 204.3 | 10.84 | 34/84 |

合計で標準の 0.66 倍。qrox の検証は 20 回から 22 回に増えた。入力の大きなグラフでは平均 19042 MiB 読み込み、CPU 使用は約 0.73 コア分。後半の候補削減だけでは高速化を確認できなかった。異なる設定を同時に変更しており、各設定の独立した効果や未使用の質問への汎化は未確認。

### 次層の Q8 重みの先読み

`QROX_NANO_HINT_DENSE=1` で、ルーティングされた up の実行開始時に、次の up までに使うマップ済み Q8_0 行列の先読みを指示する。既定は無効。

上記 81 トークンの通常質問で PIPELINE を有効に固定し、max_tokens を 6 に変更。MTP 無効。試作版では 1 トークンの処理でも先読みを発行した。全試行のストリームで観測した出力断片は同じ。短い区間の速度試験で、回答完了までは測っていない。

| Q8 先読み（実行順） | prompt 秒 | 生成 5 ステップ秒 | 生成 1 ステップの読み込み MiB |
|---|---:|---:|---:|
| 無効 | 36.78 | 3.92 | 365 |
| 有効 | 35.21 | 5.57 | 459 |
| 有効 | 31.64 | 4.56 | 444 |
| 無効 | 38.11 | 3.92 | 364 |

入力は平均 37.44 → 33.42 秒。生成は平均 3.92 → 5.06 秒に悪化したため、実装では入力幅 1 を対象外にした。並列生成と MTP 検証では入力幅が 2 以上になることがあり、適用の効果は別途確認が必要。

修正後の 95B 再試行は入力 31.48 秒、生成 5 ステップ 4.97 秒。Q8 先読みが発生したグラフは 8 → 3 に減り、幅 1 の読み込みは平均 425 MiB。生成の遅れは残った。縮小モデルで両方の先読みを有効にして標準版と比較し、1・2・4・8 並列で両者 30/30 正答。

### 生成時に選択した Expert の up と down を並行して先読み

`QROX_NANO_HINT_PAIR=1` は幅 1〜8 でルーターの選択が確定した後、Rust のタスク表にある使用中の Expert をワーカーに順番に割り当て、up と down 両方の先読みを指示する。追加の同期は行わない。連続した CPU_Mapped の MXFP4 でルーティングが共通の組だけを処理する。幅 9 以上は従来の PIPELINE が独立して制御する。既定は無効。`QROX_READAHEAD=down` と併用すると down の指示が重複するため、この比較では無効。

M1 Pro 32 GiB、4 スレッド、1 枠。前節の通常質問を max_tokens=13、MTP と HINT_DENSE は無効、QUEUE・MXFP4・MMAP・DENSE・HEAD・PIPELINE 有効で実行。各回サーバーを再起動し、HINT_PAIR だけを切り替えた。最初のトークンに続く 12 ステップの時間をサーバーの predicted_ms から集計。4 試行でストリームの delta 列は一致。

| HINT_PAIR（実行順） | prompt 秒 | 生成 12 ステップ秒 | 生成 tok/s | 1 ステップの読み込み MiB | うち down の時間比率 |
|---|---:|---:|---:|---:|---:|
| 無効 | 36.41 | 10.91 | 1.10 | 380 | 39.3% |
| 有効 | 36.73 | 8.99 | 1.33 | 557 | 4.7% |
| 有効 | 33.59 | 4.56 | 2.63 | 362 | 6.9% |
| 無効 | 37.58 | 9.69 | 1.24 | 371 | 41.7% |

生成時間の平均は 10.30 → 6.78 秒、qrox 内の時間比 1.52 倍。先読みの指示は各 4851 → 13865 回、失敗 0。読み込み量は増える場合もあり、常駐環境での効果は未確認。縮小モデルの 1・2・4・8 並列試験では標準版と qrox が各 30/30 正答。

### 95B 単独生成の比較（起動順を反転）

上記と同じ機材で MTP 無効、通常応答とツールの 2 問を最後まで生成。サーバー起動時間は合計から除く。どちらも 2 回とも通常応答・ツール名・引数は正解。標準版には qrox の詳細トレースがない。

```sh
for order in qrox-first base-first; do
  QROX_THREADS=4 QROX_PROBE_ORDER="$order" QROX_PROBE_MAX_N=1 \
  QROX_NANO_MMAP=1 QROX_NANO_HEAD=1 QROX_NANO_MXFP4=1 QROX_NANO_DENSE=1 \
  QROX_NANO_QUEUE=1 QROX_NANO_QUEUE_TRACE=1 QROX_NANO_PIPELINE=1 \
  QROX_NANO_HINT_PAIR=1 QROX_TRACE=types QROX_TRACE_IO=1 \
  target/release/examples/nano_probe "$MODEL" > "build/pair-$order.jsonl" 2> "build/pair-$order.log"
done
```

| 試行順 | 生成中 tok/s 通常 / ツール | TTFT 秒 | 本文 / ツール開始 秒 | 2 問合計秒 | ピーク RSS GiB |
|---|---:|---:|---:|---:|---:|
| qrox | 0.989 / 1.244 | 37.9 / 39.0 | 66.5 / 52.7 | 127.2 | 9.54 |
| 標準 | 1.296 / 0.794 | 49.6 / 54.1 | 71.3 / 74.7 | 158.8 | 10.53 |
| 標準 | 0.970 / 0.828 | 51.2 / 48.7 | 80.5 / 71.1 | 161.2 | 10.00 |
| qrox | 2.032 / 1.697 | 40.3 / 35.9 | 54.2 / 46.0 | 105.8 | 10.16 |

各実装 110 生成ステップ（各応答の先頭トークンを除く）の合計時間から計算すると標準 0.945、qrox 1.378 tok/s（1.46 倍）。入力込みは 320.0 → 233.0 秒（1.37 倍）。qrox の生成時読み込みは 607 / 428 MiB 毎ステップ。出力以外の Q8 が 51% / 45% を占めた。最初の通常応答では標準の方が生成中の速度が高く、この Mac で常に高速とは言えない。

### 95B 8 並列

上の設定で `QROX_PROBE_MIN_N=8 QROX_PROBE_MAX_N=8` を指定し、qrox → 標準の順で各 1 回。MIN_N は測る並列度の下限（既定 1）。通常質問を 8 件同時に送信し、その全件完了後にツール質問を 8 件同時に送信。両者とも 16/16 正答。同じ 2 問を繰り返すため、多様な入力の評価には使えない。

| 実装 | 入力込み tok/s 通常 / ツール | TTFT 中央値 秒 | 本文 / ツール開始中央値 秒 | 16 件合計秒 | ピーク RSS GiB |
|---|---:|---:|---:|---:|---:|
| qrox | 2.006 / 1.474 | 91.8 / 89.7 | 119.3 / 129.7 | 266.2 | 10.36 |
| 標準 | 1.110 / 1.048 | 153.5 / 150.0 | 215.8 / 211.8 | 445.4 | 9.12 |

入力込みの合計は qrox 456 トークンで 1.713 tok/s、標準 480 トークンで 1.078 tok/s（1.59 倍）。通常は全件 30 トークン。ツールは qrox 全件 27 トークン、標準 6 件が 31、2 件が 27 トークンとなったため、完了時間比（1.67 倍）と異なる。ピーク RSS は qrox が 1.24 GiB 大きい。単独・8 並列とも目標の 4 倍は未達。
