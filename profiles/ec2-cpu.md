# CPU 比較手順（M9g / C8a）

既に使える Linux ホストで実行する。インスタンスの作成・課金 API は使わない。
M9g.8xlarge は 32 vCPU / 128 GiB、C8a.8xlarge は 32 vCPU / 64 GiB。
[Spare Cores M9g](https://sparecores.com/server/aws/m9g.8xlarge) と
[C8a](https://sparecores.com/server/aws/c8a.8xlarge) の sc-membench 1.2.2、
bandwidth_read、131072 KiB/thread の公開測定は順に 171651、212694 MB/s。
8xlarge での観測値で、チップ全体の仕様値や qrox の推論実測とは異なる。

## 計測

同一コミット、同じ Linux ディストリビューションとコンパイラ、他の負荷なしで比較する。
NANO と QWEN はそれぞれ MXFP4 と UD-Q6_K の先頭 GGUF の絶対パス。
分割ファイル全体の SHA256 とモデル revision も両ホストで照合する。
USD は同一リージョン・購入条件での当該ホストの時間単価。curl が必要。

```sh
set -eu
: "${NANO:?}" "${QWEN:?}" "${USD:?}"
bash build.sh
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked --example nano_probe --example read_bandwidth
bin="${CARGO_TARGET_DIR:-target}/release/examples"
(git rev-parse HEAD; git -C build/upstream rev-parse HEAD; uname -a; lscpu; rustc -Vv; cc --version) >host.txt
"$bin/read_bandwidth" 8192 9 1 4 8 16 32 >read.jsonl
"$bin/nano_probe" --cpu-pair nano "$NANO" "$USD" 32 3 >nano.jsonl 2>nano.log
"$bin/nano_probe" --cpu-pair qwen "$QWEN" "$USD" 32 3 >qwen.jsonl 2>qwen.log
```

- 読み出しは合計 8 GiB を各スレッドが分担し、初期化と初回読み出し後に 9 回走査。同期込みの中央値と全サンプルを GB/s で記録する。DRAM の物理転送量は測らない。
- 標準版と qrox は逐次起動し、ラウンドごとに順番を反転する。8 枠・合計 49152 context・mmap・CPU のみ。8 系列 × 16 トークンでウォームアップする。
- 1/2/4/8 系列の固定プロンプトを一括投入し各 128 トークンを生成する。EOS を無視し件数・長さが違えば失敗。wall_tok_s は curl 起動、入力処理、全系列完了までを含む合計。decode_tok_s は単独のみサーバーの生成速度。各条件の中央値と範囲を比較する。
- usd_per_million_generated は時間単価 × 100万 ÷ 3600 ÷ wall_tok_s。連続稼働時の出力単価で、起動や待機は含まない。rss_bytes はサーバーのピーク RSS。
- correct は別リクエストの簡易抽出 8 問の完全一致数。生の completion で、チャットやツールの精度は別途同じ評価セットで確認する。
- observed_markers は全フェーズで検出した実行ログ。空なら専用経路の利用は未確認。Qwen の通常配置用 Q5_K/Q6_K は再配置時に迂回され得る。Nano の DOT16 は AVX-512 専用。ARM は NEON dotprod に対応するが SVE2 の専用実装と同等の性能は仮定しない。結果ファイルとログはローカルに保管する。

Linux では各 runs 要素の server に、その並列数のリクエスト前後の差を記録する。
起動・ウォームアップ・正解判定は含めない。mean_cpu_cores はユーザーと
システムの CPU 秒の和を経過秒で割った平均使用コア数。major_faults と
minor_faults はサーバープロセスのページフォルト数。
[storage_read_bytes](https://docs.kernel.org/filesystems/proc.html#read-bytes)
はストレージ読み出しの目安で、DRAM の転送量は分からない。
取得できない値は null。8 枠で遅くなった場合は同じ並列数の標準版と比較し、
読み出しと major_faults が急増した試行を区別する。

## AMD の Nano Expert 配置の切り分け

```sh
QROX_PROBE_GGML_EXPERT=1 "$bin/nano_probe" --cpu-pair nano "$NANO" "$USD" 32 3 >nano-experts.jsonl 2>nano-experts.log
```

標準版、通常の qrox、Q8 設定を維持して MXFP4 のみ ggml の
再配置を許す qrox-ggml を順番を変えて実行する。qrox の 2 条件では
Rust と ggml の Expert 実行ログが想定どおり排他的に出た場合のみ記録する。
QROX_PROBE_QUANT_RANGE と併用不可。比較時は observed_markers の
Q8 経路も確認する。再配置で起動時間、常駐量、ページキャッシュの使われ方も
変わり得る。8 枠の wall_tok_s と server の差を合わせて見る。
qrox-ggml のサーバー設定は QROX_NANO_GGML_EXPERT=1。通常は無効。
PACK16 を同時指定すると PACK16 が優先される。

## AMD の Nano 入力量子化の比較

```sh
QROX_PROBE_QUANT_RANGE=1 "$bin/nano_probe" --cpu-pair nano "$NANO" "$USD" 32 3 >nano-range.jsonl 2>nano-range.log
```

標準版、qrox、同じ qrox に `QROX_NANO_QUANT_RANGE=1` を設定した
`qrox-range` の 3 条件で、各条件が各順番に 1 回ずつ来るように 3 周する。
6 周指定では後半に逆順も含める。qrox-range は up と down 両方の発動ログが
なければエラーにする。Qwen の測定と未指定時の順番は変わらない。

## ARM MXFP4 の部分計測

```sh
rustc --edition 2021 -C target-cpu=native -O --test src/lib.rs -o build/arm-pair-test
build/arm-pair-test --test-threads=1
build/arm-pair-test profile_arm_pairs --ignored --nocapture
```

AArch64 dotprod の 4 行演算で偶奇をペア化する。モデルと同じ形状の合成データを
使い、元のループと交互に 16 回走らせ、初回を除いた中央値を比較する。出力は毎回
ビット単位で照合する。Apple Silicon 高負荷時の再試行 9 回では倍率の中央値が
K=24 で 1.32 倍（0.88〜2.74）、K=128 で 1.51 倍（0.43〜8.54）。
K は 32 要素ブロック数。スケジューリングの影響が大きく、Graviton5 や実モデルの
速度見積もりには使わない。ARM の同一条件で再確認する。

## ARM MXFP4 の出力直書き

`build/arm-pair-test profile_direct_rows --ignored --nocapture` で測る。
AArch64 dotprod で `QROX_NANO_MXFP4=1` のとき、連続した F32 の出力行を
担当範囲ごとに書き、16 行ごとの入力スケール変換と一時出力のコピーを省く。
2〜4 列は SDOT のループを 2 ブロックずつ処理する。5〜8 列を一度に処理する試作は
4 列＋残りに分割した場合の 0.36〜0.59 倍だったため、分割を採用した。
`QROX_NANO_JOB=0` で従来のタイル単位に戻せる。

Apple Silicon で旧 qrox との比較。単独 K=128 の直書きは重みを順次読む条件で
5 回の中央値 0.95 倍だったため、単独 K=128 は従来経路を維持する。
下表はこの変更後。各 Expert の重みを別領域に置き、32 ワーカー用に分割した
行を 1 スレッドで順番に処理した。49 Expert は [実モデルの平均 49.25](nano.md)
に合わせた合成分布。69 Expert は共有が少ない場合。各方式を交互に 8 回実行し、
初回を除く 7 回のスレッド CPU 時間の中央値を比較した。Linux では経過時間を使う。
5 試行の倍率の中央値と範囲を示す。キュー同期、Attention、サーバー処理は含まない。

| 選択分布 | K=24（up） | K=128（down） |
|---|---:|---:|
| 単独 10 Expert | 1.052（1.015〜1.074） | 1.001（0.956〜1.111、同一経路） |
| 8 系列 49 Expert | 1.192（1.124〜1.300） | 1.132（1.103〜1.218） |
| 8 系列 69 Expert | 1.021（0.982〜1.141） | 1.059（0.956〜1.115） |

単独 K=128 の対照でもばらつきがあり、数％の差から改善は断定できない。
Graviton5 の実効性能は冒頭の手順で別途測る。

## Qwen4 Q6 のサーバー比較

```sh
QROX_PROBE_Q6_PANEL=1 "$bin/nano_probe" --cpu-pair qwen "$QWEN" "$USD" 32 3 >q6-panel.jsonl 2>q6-panel.log
```

標準、qrox の 56、56-panel を順番を変えて比較する。56-panel は Q6_K の
down で 2 行をまとめる。gate/up と Q5_K は 56 と共通。
非対応 CPU では既存経路に戻る。通常配置が再配置で迂回されることもあるため、
比較実行では gate/up と down の実行ログがそろわなければエラーにする。
ログは全フェーズを通した発動確認。短い正解確認 8 件と Agent 100 件は別評価。

[重複 Expert の共有](qwen-q6-pair.md) は次のコマンドで標準、56、56-pair を比較する。
上記の PANEL 指定とは併用しない。gate/up と down のログに加えて
`QROX_Q6_PAIR active` が出なければ失敗する。これはサーバー内で少なくとも
一度ペア処理を使ったことを示す。各並列数での使用率は示さない。

```sh
QROX_PROBE_Q6_PAIR=1 "$bin/nano_probe" --cpu-pair qwen "$QWEN" "$USD" 32 3 >q6-pair.jsonl 2>q6-pair.log
```

Q5_K もまとめる場合は同じコマンドで `QROX_PROBE_Q6_PAIR=all` を指定する。
比較対象は標準、56、56-pair-all（記録名 `qrox-pair-all`）。
Q6_K の確認に加えて `QROX_Q5_PAIR active` も必須。Q5_K のないモデルには使わない。

Q6_K の補正を先に計算する版は同じコマンドで `QROX_PROBE_Q6_PAIR=fold` を指定する。
標準、56、56-pair-fold（記録名 `qrox-pair-fold`）を比較する。
通常のペア版のログだけでは成功扱いにせず、`QROX_Q6_PAIR_FOLD active` を必須とする。
このログは測定中に一度以上ペア処理を実行したことを示す。単独入力には適用されない。

down だけを変更する場合は `QROX_PROBE_Q6_PAIR=down` を指定する。
`qrox-pair-down` は gate/up の `QROX_Q6_PAIR active` と down の
`QROX_Q6_PAIR_FOLD active` の両方が記録された場合だけ計測成功とする。

down で同じ Expert を使う最大 4 入力をまとめる実験は `QROX_PROBE_Q6_PAIR=group`。
`qrox-group-down` は gate/up の `QROX_Q6_PAIR active` と down の
`QROX_Q6_GROUP active down` の両方を確認する。2 入力版に戻すには
`QROX_PROBE_Q6_PAIR=down` を使う。既定の比較ではこの変数を解除する。

公開可能な合成入力を使い、通常配置の qrox サーバーを `QROX_ROUTES=eight` 付きで
別途起動すると、8 位置分の Expert 番号が標準エラーに記録される。記録はタイミング測定と分ける。
8 位置には入力処理も含み得るので、同時リクエスト数を意味しない。
次の再生には最低 8 レコード必要。重みと入力値は合成し、記録の選択順だけを使う。

```sh
python3 capture_six.py build/eight.log build/eight.routes --width 8
PROFILE_EIGHT=build/eight.routes PROFILE_PAIR_DOWN=1 bash benches/q6_pair.sh 4 96
```
