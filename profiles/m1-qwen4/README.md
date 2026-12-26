# Apple M1 Pro の実重み測定

32 GiB、CPU のみ。対象は [UD-Q4_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M) の両分割ファイル。入力は `smoke_cases.py` が作る日本語の合成例で、ユーザーの長文 6 件とは異なる。各条件 1 回、温度 0、ウォームアップと再配置なし。モデル約 35.2 GB は搭載メモリより大きく、ページ読み込みと実行順の影響がある。AVX-512 は動作しない。

## 4 スレッド、55 トークン入力、128 トークン生成

| モード | 生成 tok/s | 採用 / 提案 | 出力 ID の SHA-256 先頭 12 文字 |
|---|---:|---:|---|
| llama.cpp | 8.15 | — | a81028c562b9 |
| qrox | 8.72 | — | a81028c562b9 |
| adaptive | 7.82 | 7 / 24 | 60103bb2e682 |
| mtp2 | 6.71 | 65 / 123 | 182adc4b183b |
| adaptive-mtp | 5.14 | 65 / 130 | b97e3318ba21 |

投機実行の 3 モードは生成 ID 列が異なり、速度比較の候補から除外した。別に `QROX_TRACE=1` で測った qrox は 8.65 tok/s で同じ ID 列。[生成 127 ステップの内訳](decode.txt) は gate/up 32.35%、down 21.92%、出力層 5.34%。この構成で Expert 演算時間だけを仮にゼロにしても、他が同じなら全体は 2.19 倍が上限。AMD の時間配分は別途計測が必要。

## 6 スレッド、単独と 6 件同時抽出

単独の入力と生成長は上と同じ。6 件は各 18 行の台帳から 5 項目ずつを抽出する。入力処理時間はサーバー計測で処理時間が最大のリクエストの prompt_ms。完了時間はクライアントで測った 6 件の経過時間。

| モード | 単独生成 tok/s | 6 件の入力処理 | 6 件の完了 | 抽出正解 |
|---|---:|---:|---:|---:|
| llama.cpp | 6.885 | 272.09 秒 | 297.94 秒 | 30/30 |
| qrox | 6.281 | 212.57 秒 | 232.51 秒 | 30/30 |

両モードの単独生成は 4 スレッドの通常経路と同じ ID 列。6 件は両モードとも入力合計 5,041、出力合計 297 トークン。30 項目は一致した。回答全文の一致は未検証。単独は 0.91 倍、6 件は 1.28 倍。各 1 回のため改善の再現性は未確認。

## 再現コマンド

```sh
python3 smoke_cases.py >build/synthetic.json
python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 --single-only --low-memory --modes base qrox adaptive mtp2 adaptive-mtp --runs 1 --out build/check-solo
python3 workload.py "$model" build/synthetic.json --threads 6 --ctx 2048 --limit 128 --low-memory --modes base qrox --runs 1 --out build/check-six
QROX_TRACE=1 python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 --single-only --low-memory --modes qrox --runs 1 --out build/check-trace
awk '/^QROX_OP ADD /{n++}n>3' build/check-trace/qrox-0-1.log | python3 trace.py
```

末尾の抽出はこの入力の先頭 3 グラフを除外する。Q8_OUTPUT_B1 が 127 回であることを確認する。

## 履歴コピーと再帰層の巻き戻し

同じ単独入力、4 スレッド、各 1 回。通常生成の最初の 128 ID と照合した。先頭一致 22 は 23 トークン目で初めて異なることを示す。base 測定中に別バイナリのビルドが一部重なったため、速度差は参考値。

| モード | 生成 tok/s | 採用 / 提案 | 先頭一致 | ID 列の SHA-256 先頭 12 文字 |
|---|---:|---:|---:|---|
| llama.cpp | 9.134 | — | 128 | a81028c562b9 |
| adaptive | 8.627 | 7 / 24 | 22 | 60103bb2e682 |
| replay | 8.538 | 7 / 23 | 22 | e65b3fd3f4e8 |

起動ログで `QROX_COPY_REPLAY 4` を確認した。巻き戻しバッファの利用で速度向上は確認できず、どちらも出力不一致で除外した。別の試行で MTP 1 段と 2 段も先頭 22 トークンが一致した。分岐の原因は未特定。

固定上限 16 の copy16 では照合長 4、6、10 の順に先頭一致 43、22、22、採用数 7/16、5/16、1/16。いずれも全体一致には至らなかった。照合長 4 の測定と MTP 2 段の測定は一部同時実行のため、この試行の速度は比較しない。

```sh
python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 --single-only --low-memory --modes base adaptive replay --runs 1 --out build/check-replay
for n in 4 6 10; do
    python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 --single-only --low-memory --modes base copy16 --copy-key-size "$n" --runs 1 --out "build/check-key-$n"
done
```
