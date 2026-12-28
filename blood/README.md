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

## Q6_K Expert を Rust と照合

[q6.blood](q6.blood) で Q6_K の下位4ビットと上位2ビットの復元、符号付きスケールの適用、Q8_K との内積、FP16 スケールの変換を実行する。Rust は比較対象と入力ファイルの作成に使う。Blood の計測区間に FFI はない。

M1 Pro、Qwen4 UD-Q4_K_M の第32層の down Expert、512列×2048行、1スレッド、固定シードの合成入力。2回のウォームアップ後に21回計測した中央値（µs）。展開のみの列は初回1回のメモリ確保込み。

| Expert | Rust 圧縮 | Blood 圧縮 | Blood 展開済み | Blood 符号補正 | 展開のみ |
|---|---:|---:|---:|---:|---:|
| 0 |44.500|44.917|46.375|79.625|162.708|
| 127 |43.208|46.625|47.625|83.458|167.291|
| 255 |42.708|46.708|48.333|80.584|141.583|

3方式とも毎回2048出力が Rust スカラー版と一致した。Blood の圧縮版はグループを順番に処理する初版の107.584 µs（Expert 0）から、8グループ単位のループ展開と処理分岐の移動で短縮した。展開済み版は元の860,160バイトをスケール参照用に保持し、別に1,048,576バイトを追加する。この条件では事前展開の利点は見られなかった。モデル全体の速度や UD-Q6_K の実測は含まない。

リポジトリ直下で実行する。SHARD に先頭 GGUF のパスを設定する。合成重みを使う場合は引数 "$SHARD" を --synthetic に変更する。生成する build/q6.bin はローカルの検証専用で、実重みを含む場合がある。

```sh
mkdir -p build
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked
rustc --edition 2021 -C panic=abort -C target-cpu=native -O benches/blood_fixture.rs --extern qrox=target/release/libqrox.rlib -o build/blood_fixture
for id in 0 127 255; do
    build/blood_fixture "$SHARD" "$id" && (cd blood && blood run --release qrox_gdn.main) || exit 1
done
```

mode=0 が圧縮版、mode=1 が展開済み版、mode=2 が符号補正版。符号補正版では Q6 を 0〜63 のまま扱い、16要素の内積から入力の合計の32倍を引く。Q8_K に含まれる入力合計の準備は計測外。ログの時間単位は ns。

### x86_64 合成データ

[GitHub Actions の AMD EPYC 9V45](https://github.com/bokuweb/qrox/actions/runs/52203224960) で上記と同じ形状・反復数の合成 Q6_K を測った。各行は同じ入力を使用。単位は µs。

| シード引数 | Rust 圧縮 | Blood 圧縮 | Blood 展開済み | Blood 符号補正 |
|---|---:|---:|---:|---:|
|0|14.432|139.029|110.786|131.087|
|127|14.362|188.693|111.287|132.048|
|255|16.775|142.784|113.020|132.239|

[別の Xeon 6975P-C の実行](https://github.com/bokuweb/qrox/actions/runs/52203056054) でも Rust 24.36〜24.37 µs、Blood 圧縮版 196.48〜198.16 µs。Rust は target-cpu=native、Blood は 0.0.25 の release 設定。現状の x86_64 向けには Rust の Q6_K を維持する。いずれも c7a.8xlarge の生成速度は測っていない。

[Xeon Platinum 8370C で両方を逆アセンブルした結果](https://github.com/bokuweb/qrox/actions/runs/52203406412)、Rust の `qrox::q6::matvec::<false>` に VNNI の `vpdpbusd` が4命令、`vpdpwssd` が2命令あった。Blood 版の Q6_K 実行ファイル全体でこれらの命令は見つからなかった。これは静的な命令数で、EPYC 上の命令列と速度差への寄与は未確認。

### 投機的デコード

[lookup.blood](lookup.blood) は履歴の末尾6〜16トークンと一致する過去の位置を探し、続く5トークンを予測する。検証結果との先頭一致数を返し、呼び出し側はその直後の検証トークンまでを確定する。周期が5未満でも重複を許す。テストは短い一致の除外、全採用、途中棄却、全棄却を検査する。

Blood 版は候補作成と照合の独立試作。40層の検証、状態復元と再計算を含めた[生成計測](../profiles/m1-qwen4/rust-lookup.md)は Rust 版で行った。

M1 Pro、Blood 0.0.25 で `blood bench -k lookup --samples 21` を実行。重複のない4096個の合成 ID を最後まで探索した時間は中央値 5.57 µs、p95 5.91 µs。モデルの検証時間は含まない。

## PLE の6系列射影

[ple.blood](ple.blood) は2048列の FP32 重み1行と、6系列の合成入力を使う。各系列に8個の累積値を持ち、f32x4 を2本ずつ使う。スカラー版と厳密に比較できるよう、テスト値は128分の1刻みにした。

M1 Pro、`blood bench -k ple_ --samples 21`。6系列分の中央値（p95）は系列別 SIMD が1455.4 ns（1595.2 ns）、重み共有 SIMD が864.7 ns（884.5 ns）で1.68倍。キャッシュに収まる1行の合成試験で、Blood は生成ループには未接続。[Rust の実モデル測定](../profiles/m1-qwen4/rust-mix-ple.md)では80 MiBの全行を処理している。

## QSA のキー共有

[qsa.blood](qsa.blood) で RoPE 適用後の256要素のキーと8クエリヘッドの内積を計算し、16で割る。Rust と同じ8レーンの加算順を f32x4 2本で実装した。2つのKVヘッドの各オフセットで、合成入力のスカラー参照と一致することをテストした。

M1 Pro、`blood bench -k qsa --samples 21`、合成32行 × 8ヘッドあたりの中央値はヘッド別のループで8.170 µs、キーを一度読み8ヘッドを更新するループで4.713 µs（1.73倍）。両方とも Blood SIMD。連続する行を用い、softmax、値の集約、疎な行選択は含まない。Rust 生成経路には未接続。
