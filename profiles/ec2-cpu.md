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
