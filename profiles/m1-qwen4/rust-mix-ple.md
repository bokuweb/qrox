# 6系列の残差混合と入力埋め込みの並列化

Apple M1 Pro 32 GiB、4スレッド。Qwen4-35B-A3B UD-Q4_K_M の実重みと[合成の6系列](forward6.ids)を使用。各12トークンから16トークンずつ生成した。履歴からの予測は無効。各試行で系列ごとの状態を初期化した。

## 分割した処理

* HC（残差混合）では、6位置 × 4ストリームの各2048要素を正規化して即座に Q8 に量子化する。射影を終えた後は6位置のゲートを並列計算する。ストリーム内の総和と残差の加算順序は固定した。通常の単独デコードは従来のまま。
* PLE（入力埋め込み）では、FP32 に展開したキーと値の重み合計80 MiBを64行ずつに分割する。行ごとに最大6個の内積を取り、畳み込みは系列ごとに元の順で適用する。単独の入力処理も連続する6位置をまとめられる。1位置でも行分割は有効。
* 新しい常駐重みはない。PLE 6位置の射影結果は従来と同じ240 KiB。転置用に32 KiBのキーと8 KiBの値を追加した。単独入力の6位置をまとめるときには埋め込み48 KiBも複製する。作業配列からの計算でありプロセス全体のピーク RSS は未測定。

## 変更ごとの計測

同一プロセスで最初の1回を除き、無効・有効・有効・無効・無効・有効・有効・無効の各4回の中央値。生成速度は最初の1個を除いた90トークン合計。総時間は入力と全96トークンを含み、モデル読み込みとキャッシュ初期化を除く。各項目は個別の中央値。

|変更|対象の生成中の累計 ms|合計 tok/s|初回トークン ms|総時間 ms|
|---|---:|---:|---:|---:|
|HC のみ|574.62 → 417.22|30.15 → 32.51|2130 → 1975|5218 → 4863|
|HC 有効のまま PLE を変更|212.57 → 70.75|33.26 → 35.89|2079 → 1814|4785 → 4322|

HC は GDN 層と QSA 層の mix_ms の合計、PLE は埋め込みの読み込みなども含む input_ms。変更ごとに別プロセスで測ったため、表の2行を掛け合わせて総合倍率にはできない。

```sh
RUSTFLAGS='-C target-cpu=native' cargo build --release --locked
export QROX_THREADS=4,4,4,4,4,4,4,4,4 QROX_PREDICT=16 QROX_GROUPED=1
flags=1,0,1,1,0,0,1,1,0
QROX_MIX_PARALLEL=$flags QROX_PLE_PARALLEL=0 target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/forward6.ids
QROX_MIX_PARALLEL=1 QROX_PLE_PARALLEL=$flags target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/forward6.ids
```

## 両方を一緒に切り替えた結果

既定で両方有効。単独は [85トークンの入力](lookup-format.ids) から32個生成。最初は各条件2回、別プロセスで各4回再測定した。いずれも最初のウォームアップを除く。再測定の手順は下記。

```sh
export QROX_MIX_PARALLEL=$flags QROX_PLE_PARALLEL=$flags QROX_LOOKUP=0
QROX_PREDICT=16 target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/forward6.ids
QROX_PREDICT=32 target/release/qrox "$QROX_FIRST_SHARD" --generate profiles/m1-qwen4/lookup-format.ids
```

|入力|各条件の回数|合計 tok/s|初回トークン ms|総時間 ms|
|---|---:|---:|---:|---:|
|6系列|2|30.37 → 31.05|2192 → 2000|5156 → 4905|
|6系列|4|29.15 → 30.73|2217 → 2006|5402 → 4877|
|単独|2|14.42 → 13.34|3042 → 2795|5194 → 5156|
|単独|4|14.13 → 15.59|2680 → 2336|4943 → 4310|

Rust の生成 ID は切り替え前後ですべて一致。実重みを使ったテストでは、PLE の履歴と残差、連続位置のブロック出力も検証した。単独の生成速度は測定によって優劣が変わる。6系列の再測定では生成中の HC が582 → 498 ms、入力処理が217 → 69 ms。変更後も FFN が1066 ms、Attention が1027 ms（いずれも残差の合成を含む）かかっている。

## 標準 llama.cpp との参考比較

[525dba5](https://github.com/ggml-org/llama.cpp/commit/525dba5653262812d0a607e9ef1d81a9c74a2fee) の llama-server を `-ngl 0 -t 4 -tb 4 -np 6 -c 3072 --no-warmup` で起動。`/completion` に6系列の ID 配列を一括送信し、temperature=0、n_predict=16、ignore_eos=true、cache_prompt=false、return_tokens=true、n_probs=0。全系列で入力12個、生成16個を確認。標準版はローカル HTTP の往復を含み、Rust はエンジン内部の時間。どちらも最初の1回を除く。

|方式|ウォームアップ後の秒数|中央値 秒|Rust と先頭から一致した生成 ID 数（系列順）|
|---|---|---:|---|
|標準|12.253, 6.276, 6.864|6.864|16,16,16,16,16,10|
|標準 --no-repack|5.868, 5.459, 5.346|5.459|16,0,16,16,16,10|
|Rust 両方有効|4.779, 5.212, 4.939, 4.815|4.877|16,16,16,16,16,16|

標準の測定中にシステム全体で約25 GiBのスワップ使用を観測した。メモリ圧迫と実行順の影響を切り分けていない。速い方の標準設定と比較した所要時間の比は約1.12倍。出力が異なり、実行される Expert も変わり得る。長文の抽出精度、EPYC 上の速度、Q6_K はこの試験では評価していない。
