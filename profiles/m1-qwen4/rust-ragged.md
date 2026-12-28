# 長さの異なる6件の入力処理

Rust の `--generate6` は1行1系列のトークン ID を6行受け取る。各行について入力長と `QROX_PREDICT` の合計を32768以下にする。出力数は全系列で同一。EOS による途中終了や JSON Schema 制約は未対応。

最短の系列にも採点用の最後の1位置を残し、6件で一致する先頭部分を既存の共通入力経路で処理する。次に最短の系列との差分だけ、長い系列の入力を先に進める。各系列の差分を最大30位置のタイルにまとめ、連続6位置の演算で重みを再利用する。残った入力の長さが揃ったら6系列を一括処理する。埋め草のトークンは追加しない。PLE の履歴参照と QSA の位置は系列ごとに独立している。

`prompt_lengths` は各入力長、`extra_tokens` と `extra_ms` は長い系列だけを進めた位置数と時間。`threads=...` の `prompt` は最短の入力長。`serial_six` の行には6件の総入力長とモデル読み込み後の経過時間を記録する。`QROX_SERIAL_SIX=1` は同じモデルを保持して6件を1件ずつ生成する比較用の設定。

## M1 Pro、4スレッド、UD-Q4_K_M

実重み、合成 ID 列。入力長は14、16、18、20、22、12で共通部分なし。各16個の生成 ID は全試行で一致した。最初の一括処理はウォームアップとして除外。逐次処理の初回と生成時間は各6件の累計。総時間にはキャッシュの確保と解放も含む。

| 実行順 | 処理 | 初回まで ms | 初回以降 ms | 総時間 ms |
|---|---|---:|---:|---:|
| 1 | 逐次 | 5452 | 8261 | 13720 |
| 2 | 一括 | 3916 | 2709 | 6627 |
| 3 | 一括 | 3420 | 2883 | 6311 |
| 4 | 逐次 | 3289 | 6250 | 9547 |

一括処理は初回以降の合計で31.22〜33.23 tok/s。差分30位置の処理に1198〜1901 ms かかり、初回出力までの時間は逐次処理より長い試行もあった。比較対象は Rust 単体の逐次処理。llama.cpp の並列処理との差は未測定。

## 再現手順

```sh
RUSTFLAGS='-C target-cpu=native' cargo build --release --locked
QROX_THREADS=4,4,4,4,4 QROX_SERIAL_SIX=0,1,0,0,1 QROX_PREDICT=16 target/release/qrox "$QROX_FIRST_SHARD" --generate6 profiles/m1-qwen4/ragged6.ids
mkdir -p build
awk '{for(i=0;i<944;i++) printf "%d ",100+(i*7919)%32000;printf "%s",$0;for(i=0;i<(NR%6)*13;i++) printf " %d",100+i;print ""}' profiles/m1-qwen4/forward6.ids > build/ragged-long.ids
QROX_THREADS=4 QROX_PREDICT=8 /usr/bin/time -l target/release/qrox "$QROX_FIRST_SHARD" --generate6 build/ragged-long.ids
RUSTFLAGS='-C target-cpu=native' cargo test --locked --release --test forward unequal_prompts -- --ignored
```

テストでは短い6件を2組使う。共通部分がない場合と、先頭6個が一致し最短の系列に採点位置が1個だけ残る場合について、6件の単独実行、共通部分を共有しない一括実行、共有する一括実行の各8個の生成 ID を比較する。

## 長い共通入力を含む6件

入力長は969、982、995、1008、1021、956で合計5931個。先頭944個がすべて共通なので、重複を除いた処理位置は1211個。各8個生成した1回の測定で、読み込み後の総時間59.48秒、初回出力まで57.02秒、初回後の合計17.09 tok/s。共通部分の処理に45.40秒（分岐83 msを含む）、長さの差195個に8.71秒。macOS の time -l で最大 RSS 14.64 GiB。重みにはメモリマップを使用しており、必要な物理メモリの上限を示すものではない。

入力処理中の FFN と残差合成は GDN 層21.20秒、QSA 層6.10秒、合わせて初回出力までの約48%。長い入力での独立実行との出力照合、長い生成、抽出精度、EPYC での効果は未確認。
