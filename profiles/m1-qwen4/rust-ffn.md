# Rust 単体での FFN 計測

M1 Pro 32 GiB、UD-Q4_K_M の第1シャード、MTP を除く全40層。各層に同じ合成入力を与え、実重みで上位8 Expert と共有 Expert を計算した。ルーターの倍率は 1 と仮定した。前層の出力は次層に渡していない。正規化、残差、Attention、再帰状態、生成は計測外。

共有 Expert は選択結果に依存しないため、ルーターの開始直前に既存のワーカーへ投入した。どちらもメインを含む4スレッドで、選択された8個を2個ずつ分担した。共有分は最後に同じ順序で加算した。

| 回 | ルーター→選択分→共有分 | 共有分を並行実行 | 倍率 | 短縮した層 |
|---|---:|---:|---:|---:|
| 1 | 19.243 ms | 16.703 ms | 1.152 | 38/40 |
| 2 | 18.555 ms | 15.483 ms | 1.198 | 40/40 |
| 3 | 18.222 ms | 15.825 ms | 1.151 | 39/40 |

[層別の記録](ffn.csv)。各層で2回ウォームアップ後、順番を交互に変えて21回ずつ測定した。表は各層の中央値を合計したもの。重みは選択分を事前に読み込み、同じデータを繰り返し使う。ファイル読み込みとワーカー生成は時間外。追加の重み複製はなく、共有分の受け渡しには 8 KiB のバッファを再利用する。プロセス全体の RSS は未計測。

- `load_ms` は索引解析後の初回選択と重み読み込みを含む。`bytes` は読み込む重みのバイト数。
- `route_us` はルーター単独。`experts_us` と `four_threads_us` は選択後の1スレッドと4スレッドで、共有分を含む。
- `total_us` と `overlap_us` が表の比較対象で、どちらもルーターを含む。

各実行で並列版と Rust 逐次版の全出力が一致した。独立した f64 の選択計算と上位8個の ID が全層で一致。固定版 ggml の量子化・内積を使った参照計算に対し、各層2048要素の最大絶対誤差は全層で最大 1.67e-6、相対 L2 誤差は最大 7.3e-7。

## 再現

SHARD に UD-Q4_K_M の第1ファイルを指定する。最初の2行だけで Rust 単体の時間を取得できる。精度照合には build/base に構築済みの固定版 llama.cpp（525dba5653262812d0a607e9ef1d81a9c74a2fee）を使う。

```sh
RUSTFLAGS='-C target-cpu=native' cargo build --release
target/release/qrox "$SHARD" --ffn all
rustc --edition 2021 -C panic=abort -C target-cpu=native -O benches/ffn.rs \
  --extern qrox=target/release/libqrox.rlib -L native=build/base/bin \
  -l dylib=ggml-cpu -l dylib=ggml-base -C link-arg=-Wl,-rpath,"$PWD/build/base/bin" -o build/check-ffn
build/check-ffn "$SHARD"
```

## IQ4_XS 内積の合成ベンチ

[AMD EPYC 9V45 での実行](https://github.com/bokuweb/qrox/actions/runs/52200342193)。通常配置、1スレッド、合成重みと合成入力。速度比は固定版 ggml の時間を Rust の時間で割った値。

| 形状 | EPYC ggml µs | EPYC Rust µs | EPYC 倍率 | M1 Pro 倍率 |
|---|---:|---:|---:|---:|
| 512×2048 | 31.42 | 21.01 | 1.495 | 1.374 |
| 2048×512 | 28.76 | 20.55 | 1.400 | 1.306 |
| 512×16384 | 251.68 | 168.99 | 1.489 | 1.359 |
| 2048×4096 | 232.21 | 166.10 | 1.398 | 1.301 |

[初回の比較](https://github.com/bokuweb/qrox/actions/runs/52199989899)では合成 Q8_K 入力に -128 が含まれ、x86 の符号反転で差が出た。速度比較の IQ4_XS 入力は参照量子化の範囲 -127〜127 に修正し、Rust 単体の境界値試験では -128 も維持した。修正後の内積の最大絶対誤差は 7.2e-7。別の6列グラフ試験では 7.63e-6。

サーバーでは `QROX_RUST_EXPERT=1` で通常配置の IQ4_XS も対象になる。対象は1〜8列。上記の共有分の並行処理は Rust 単体の CLI に実装した。c7a.8xlarge の単独生成、長文6件、UD-Q6_K の実重みはこの測定に含まない。
