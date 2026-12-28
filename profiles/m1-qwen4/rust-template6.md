# Blood での先読みと6系列の Expert 処理

M1 Pro 32 GiB、4スレッド、Qwen4-35B-A3B UD-Q4_K_M の実重み。入力は[合成の小包番号6件](parcel6.ids)。各97トークン、先頭25トークンを共有する。番号の数字を系列ごとにずらした。各36トークンの greedy 生成で、JSON Schema、EOS 打ち切り、抽出正解の採点は使っていない。速度は各系列の先頭1個を除いた合計210トークンから計算した。

## 候補を選ぶ条件

6桁の番号が揃うと、履歴探索は入力中の同じ番号に続く改行を提案する。JSON ではこの位置で記号が必要になる。`QROX_TEMPLATE_ONLY=1` は、繰り返しの出力形式と入力行の両方を確認できた場合にだけ候補を出す。単独生成でも指定でき、`QROX_TEMPLATE` と `QROX_LOOKUP` より優先する。Blood で候補を作るにはビルド時の `QROX_BLOOD=1` が必要。指定しなければ同じ処理を Rust で行う。生成と検証は Rust。

## 36位置の共有

`QROX_FFN36=1` で6系列が各6位置を検証するとき、層内で各位置の Attention を順番に計算した後、288個の Expert 選択をまとめて並べ替える。同じ Expert の入力をまとめて処理してから、元の順に加算する。既定の6位置に比べて Expert の中間出力バッファは384 KiB から2.25 MiB に増える。重みの永続コピーは追加しない。通常のデコードやプロンプト処理の設定は変えない。

## 再現

Blood 0.0.25 を PATH に置き、最初の GGUF ファイルを QROX_FIRST_SHARD に設定する。

```sh
export RUSTFLAGS='-C target-cpu=native' QROX_BLOOD=1
cargo build --release --locked
QROX_THREADS=4,4,4,4,4 QROX_TEMPLATE=0,0,1,1,0 QROX_PREDICT=36 \
  target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/parcel6.ids
QROX_THREADS=4,4,4,4,4 QROX_TEMPLATE_ONLY=1 QROX_FFN36=0,0,1,1,0 \
  QROX_TRACE_FFN30=1 QROX_PREDICT=36 target/release/qrox "$QROX_FIRST_SHARD" \
  --generate6 profiles/m1-qwen4/parcel6.ids
cargo test --release --locked --test forward template_six -- --ignored --test-threads=1
```

## 実測結果

各プロセスの初回を除いた実行順。A は 9f6f317、B は今回の変更を含むビルドで処理回数の記録も有効にした。完了時間にプロンプト処理を含む。FFN は先頭トークン以降の GDN 層と QSA 層の FFN と残差合成を合計した時間。

| 実行 | 候補の選び方 | FFN 位置数 | 採用数 | 合計 tok/s | 完了秒 | FFN 秒 |
|---|---|---:|---:|---:|---:|---:|
| A1 | 通常生成 | 6 | — | 33.94 | 25.60 | 2.23 |
| A2 | 形式と履歴 | 6 | 60/90 | 31.00 | 17.80 | 2.45 |
| A3 | 形式と履歴 | 6 | 60/90 | 15.86 | 32.12 | 4.73 |
| A4 | 通常生成 | 6 | — | 29.56 | 21.18 | 2.55 |
| B1 | 形式のみ | 6 | 90/90 | 31.67 | 20.87 | 2.27 |
| B2 | 形式のみ | 36 | 90/90 | 33.57 | 18.03 | 2.14 |
| B3 | 形式のみ | 36 | 90/90 | 27.51 | 19.53 | 2.63 |
| B4 | 形式のみ | 6 | 90/90 | 34.27 | 18.59 | 2.10 |

全試行で通常生成と216個の出力 ID が一致した。A の後半にはビルド作業が重なり、ページフォールト数にも差がある。A と B の所要時間から候補選択の効果は断定できない。

B2 と B3 では検証3回 × 40層で同じルーターの選択を使い、各 Expert の入力を2個ずつ処理すると仮定して回数を集計した。6位置ずつなら21,418回、36位置なら19,258回で10.1%減った。Q6_K には3入力処理もあるため、実際のカーネル呼び出し数やメモリ転送量とは異なる。36位置の平均生成速度は30.54 tok/s、6位置は32.97 tok/s。速度改善を確認できず、両機能とも既定では無効にした。
