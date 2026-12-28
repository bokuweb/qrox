# 生成済みの1件目から書式を推定する

`QROX_EXAMPLE_ONLINE=1` は `QROX_EXAMPLE=1` を含む。入力末尾に記入例がなければ、各系列で最初の128出力まで、確定済みの各位置を最大1回調べる。検証が6位置進んだ場合も途中で完成した書式を拾う。転記元は入力に限定する。出力済みの値と区切りを先頭に付け、すでに確定した後続のトークンとも一致した場合に限り、既存の転記処理に渡す。後続候補は本体の全語彙で検証する。探索は通常 Rust、`QROX_BLOOD=1` でビルドすると既存の Blood の探索を呼ぶ。候補の管理と本体の検証は Rust。

単独生成で DFlash2 と併用する際、最初の値を正しく先読みできても、入力中の改行を出力の区切りとしてコピーすると検証に失敗する。このため書式を探している間は DFlash2 の候補を5個で止める。入力からフィールドの計画が得られた場合や、レコード、列、テンプレートの推定を併用した場合は従来の連結設定を使う。既定では新機能は無効。

## 再現

[可変長の番号を転記する合成入力](variable.ids) から末尾の記入例9トークンを外す。[補助モデルの準備](dflash.md) を済ませ、リポジトリ直下で実行する。

```sh
mkdir -p build
awk '{NF-=9;print}' profiles/m1-qwen4/variable.ids >build/unfilled.ids
QROX_BLOOD=1 cargo build --locked --release --bin qrox
QROX_DFLASH=build/dflash/model.safetensors QROX_DFLASH_VOCAB=8192 \
QROX_DRAFT_TRACE=1 QROX_DFLASH_BACKOFF=0 QROX_PREDICT=37 QROX_MMAP_Q8=1 \
QROX_THREADS=4,4,4,4,4,4,4 QROX_DFLASH_ENABLE=1,1,1,1,1,1,0 \
QROX_EXAMPLE=1,1,1,1,1,1,0 QROX_DRAFT_ADAPTIVE=1,1,1,1,1,1,0 \
QROX_DRAFT_BRIDGE=1,0,1,1,0,1,0 QROX_EXAMPLE_ONLINE=0,0,1,1,0,0,0 \
target/release/qrox "$QROX_FIRST_SHARD" --generate build/unfilled.ids
```

## 単独生成の測定

M1 Pro 32 GiB、CPU 4スレッド、Qwen4-35B-A3B UD-Q4_K_M の実重み、合成入力88、出力37。Blood ビルドの同一プロセスで A B C C B A D の順。生成時間は先頭を除く36トークン、合計は入力から出力完了まで。時間は秒で実行順に記載。

|方式|生成|合計|補助モデル呼び出し|本体検証回数|検証位置数|採用候補数|
|---|---:|---:|---:|---:|---:|---:|
|A 従来の連結あり|11.00 / 8.92|29.10 / 22.39|6|6|66|28/60|
|B 連結なし|7.96 / 11.64|19.65 / 28.00|6|6|36|28/30|
|C 確定後に書式推定、連結あり|7.21 / 7.48|23.98 / 20.77|2|3|36|33/33|
|D 通常生成|10.13|24.63|0|0|0|—|

全7回の出力IDは一致。C は最初の2回で各6位置、その後は一度に24位置を検証した。A 比で平均生成時間は26%減、入力込みで13%減。B と比べると検証位置数は同じで呼び出し回数が減っている。生成中の major fault は各回約16万〜22万回あり、B の1回目は C より入力込みで速かった。短い転記例での観測値であり、長文や EPYC での速度予測には使えない。全方式が同じ Blood ビルドなので言語間の比較でもない。

## 6並列

同じ実重みとビルドで補助モデルを外し、各88入力・21出力で比較。通常のコピー候補による影響を避けるため両方で `QROX_TEMPLATE_ONLY=1` を指定した。

```sh
awk '{NF-=9;print}' profiles/m1-qwen4/parcel6.ids >build/unfilled6.ids
awk '{for(i=0;i<6;i++){$80=19+i;print}}' build/unfilled.ids >build/variable-six.ids
unset QROX_DFLASH
for input in build/unfilled6.ids build/variable-six.ids; do
  QROX_THREADS=4,4 QROX_PREDICT=21 QROX_MMAP_Q8=1 QROX_TEMPLATE_ONLY=1 \
  QROX_EXAMPLE_ONLINE=0,1 target/release/qrox "$QROX_FIRST_SHARD" --generate6 "$input"
done
```

- `unfilled6` は共通部分25トークンで、出力の区切り方が系列ごとに異なった。推定成功は0/6、検証なし。全126トークンが無効時と一致。生成11.13→10.91秒、入力込み39.41→41.94秒。候補がないため速度差は推定機能の効果とは扱えない。
- `variable-six` は共通部分79トークン。80番目の数字のみ変更したため6件中5件の出力は同一で、1件は区切りが異なる。上記コマンドに加えて別プロセスで `QROX_EXAMPLE_ONLINE=1,0` も実行した。両順で6/6系列の推定に成功し、各回30/30候補を採用。全4回で系列ごとに出力IDが一致した。

|実行順|生成・無効|生成・有効|入力込み・無効|入力込み・有効|
|---|---:|---:|---:|---:|
|無効→有効|11.02秒|9.30秒|32.60秒|23.18秒|
|有効→無効|11.56秒|9.09秒|22.44秒|24.02秒|

平均生成時間は11.29→9.19秒で約19%減。生成時のプロセスCPU時間は平均14.27→13.48秒で約6%減。入力込みでは順序で優劣が逆転した。いずれも qrox 内の切り替えで、llama.cpp との比較や独立した長文6件の測定は含まない。
