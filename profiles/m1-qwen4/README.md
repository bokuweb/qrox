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

## 6 件同時の入力処理内訳

同じ合成台帳 6 件を qrox で再実行した。入力合計 5,041 トークン、出力合計 297 トークンで 30/30 正解。計測ログを有効にした 1 回の所要時間は 186.68 秒、最も時間のかかった入力処理は 171.77 秒。比較対象を同時に再測定しておらず、以前の測定に対する改善率には使えない。

[7 トークン以上のグラフ 13 回の内訳](prefill.txt) は Expert gate/up が 29.93%、down が 24.45%、その他の MUL_MAT が 16.97%。ワーカー 0 での待機時間も含む。6 並列で入力と生成が混ざるため、これは入力処理主体の区間の近似。500 トークン以上の 9 グラフで記録された down の 351 行では、256 個中有効な Expert 数が最小 95、中央値 143、最大 182。均等に全 Expert へ送る合成テストだけではこの偏りを捉えられない。

再測定時は次の 6 件同時部分を使用する。今回の計測では単独生成部分を省略した。

```sh
QROX_TRACE=1 QROX_ROUTES=1 python3 workload.py "$model" build/synthetic.json \
  --threads 6 --ctx 2048 --limit 128 --low-memory --modes qrox --runs 1 --out build/check-timing
awk '/^QROX_OP ADD /{n++} /^QROX_OP /{g[n]=g[n] $0 ORS} /^QROX_OP Q8_QKV_GATE_B7_PLUS /{ok[n]=1} END{for(i in ok) printf "%s",g[i]}' \
  build/check-timing/qrox-0-6.log | python3 trace.py
```

### Expert ごとの入力の偏り

別途、README の `build/routes.txt` を使う単一台帳の計測で、各 Expert に 12 件以上集まった部分を数えた。対象は down で記録できた各 39 層分。全量子化形式を合わせた集計で、AVX-512 の実行率や処理時間ではない。

| 入力長 | 使用 Expert 延べ数 | 12 件以上 | その Expert への割り当て / 全割り当て | 比率 |
|---:|---:|---:|---:|---:|
| 512 | 6,713 | 2,968 | 144,266 / 159,744 | 90.31% |
| 329 | 5,344 | 2,153 | 89,235 / 102,648 | 86.93% |

`QROX_ROUTES=1` の各行で `tiled` が 12 件以上の Expert 数、`routed` がそれらへの割り当て数。分母は入力長 × 8 × 記録行数。

同じ入力で 24 件以上の Expert も集計した。`tiled24` と `routed24` は 512 入力で 1,866 個・125,827 件（78.77%）、329 入力で 1,275 個・74,334 件（72.42%）。この台帳では 24 件に上げても 7 割以上の割り当てが残る。UD-Q6_K でも同じ比率になるかは未確認。

## 行列形状ごとの追加計測

6 スレッド、QROX_TRACE=1、再配置とウォームアップ無効。単一の合成文書に対する [先頭の 2 グラフ](mm-prompt.txt) では Expert の gate/up と down が計 68.83%、BF16 の 4 形状が計 4,726.76 ms（10.55%）。[末尾の 8 グラフ](mm-decode.txt) では BF16 が 47.56 ms（4.36%）。間の B=1 グラフは除外した。割合の分母は記録した演算の時間の合計。llama-completion の報告は入力 841 トークンで 44.94 秒、生成 8 回で 7.13 tok/s。

別途、同じモデルで入力 Hello、温度 0、生成 3 トークンで QROX_BF16=test-scalar と --no-repack を比較。前者では ple_key、ple_value、indexer の q_proj と k_proj が計 22 個再配置され、どちらも表示は `The user`。これは重み読み込みと短い出力の確認に限る。AVX-512 の生成結果は未確認。

## 選択順を保存した合成台帳

`ledger.routes` は合成受注台帳 1 件の先頭 512 入力について、UD-Q4_K_M の 39 層で観測した Expert 番号を層、トークン、選択順に 1 バイトずつ並べたもの。最終層は出力位置に絞られるため含まない。取得時は前述の 6 スレッド、温度 0、再配置なし。再取得にはモデルのほか次の操作が必要。capture は経路をログに残すので公開用の合成入力だけに使う。通常の QROX_ROUTES=1 は集計値だけを出す。

```sh
python3 -c "from smoke_cases import document; print(document(0)['prompt'],end='')" > build/routes.txt
QROX_ROUTES=capture build/qrox/bin/llama-completion -m "$model4" -t 6 -tb 6 -c 2048 \
  -b 512 -ub 512 -ngl 0 --no-repack --no-warmup -f build/routes.txt -n 1 --temp 0 >build/ledger.log 2>&1
python3 routes.py build/ledger.routes --from-log build/ledger.log
python3 routes.py profiles/m1-qwen4/ledger.routes
```

各層で選択された回数を数え、指定回数以上の Expert に向かった割り当ての割合を集計した。128 入力は各層の先頭 128 個だけを取った。128 入力で別途モデルを動かした結果とは異なり得る。

| 層数 | 入力数 | 最大選択回数 | 12 回以上 | 32 回以上 | 64 回以上 |
|---:|---:|---:|---:|---:|---:|
| 39 | 128 | 115 | 60.00% | 31.17% | 15.10% |
| 39 | 512 | 491 | 90.31% | 71.48% | 48.52% |
| 13 | 128 | 115 | 60.40% | 30.99% | 15.37% |
| 13 | 512 | 431 | 90.14% | 70.82% | 46.66% |

13 層は 0 起点で 1、4、7、…、37 層目。各形式の比較で同じ 13 層を使う。Q6 でもこの Q4 の選択順を使い、重みと活性値は合成する。形式と層の対応や Q6 の実際の選択分布は再現していない。

## 単独生成の Expert 再利用

[選択 ID](single.routes) は同じ日本語の合成質問を llama-completion に渡した別試行。チャット形式を含めて入力 63 トークン、生成の評価 127 回。各層の down 演算の直前に選択 ID を記録し、末尾 127 × 40 層分を集計した。各層で 8 個の ID を 1 バイトずつ保存している。

| 同時に検証する候補数 | 論理重み MB/token | Expert 部分の削減率 | 単独の読取量 ÷ まとめた読取量 |
|---:|---:|---:|---:|
| 1 | 3190.0 | 0% | 1.00 |
| 2 | 1740.9 | 26.83% | 1.83 |
| 4 | 984.9 | 45.23% | 3.24 |
| 6 | 718.5 | 53.66% | 4.44 |
| 8 | 579.7 | 58.77% | 5.50 |

各連続区間で同一層・同一 Expert を一度だけ読み、共通部分の 2560.4 MB も一度で済むと仮定した全区間の平均。候補を事前に用意でき、全て採用できる場合の試算。実際には候補生成・棄却、演算、キャッシュ、同期などの影響がある。DRAM 実測値や速度倍率への換算はできない。独立した 6 件の同時処理も別条件。

```sh
python3 smoke_cases.py | python3 -c "import json,sys; print(json.load(sys.stdin)['single'], end='')" >build/decode-prompt.txt
QROX_ROUTES=decode build/qrox/bin/llama-completion -m "$model" -t 4 -tb 4 -c 512 -ngl 0 --no-repack --no-warmup -f build/decode-prompt.txt -n 128 --temp 0 >build/step.log 2>&1
python3 decode_routes.py build/single.routes /path/to/UD-Q4_K_M/*.gguf --from-log build/step.log
python3 decode_routes.py profiles/m1-qwen4/single.routes /path/to/UD-Q4_K_M/*.gguf
```

## 投機検証の演算経路と出力の一致

最初の 30 トークンについて、選んだトークンの対数確率を qrox 通常生成と比較した。既存の adaptive は 9 番目、mtp2 は 2 番目から差が 10⁻⁵ を超えた。ID が一致した最初の 22 個の最大差はそれぞれ 0.19927、0.04965。23 番目で通常の「の本」と両モードの「の」に分かれた。

小さい行列すべてに単独生成用の内積を適用する試行では、両モードと通常生成の最初の 30 ID は一致したが、入力末尾の 4 トークンにも影響し、元の通常生成と 19 番目から異なった。そこで、Qwen4 の単一系列で 2〜17 トークン全てのロジットを返すグラフだけを対象にした。MTP の候補生成グラフは対象外。

`QROX_VERIFY_DOT=1` は対象グラフの通常の CPU MUL_MAT で llamafile SGEMM と複数行の内積を避ける。個々の変更の寄与は分離していない。専用の再配置カーネル、タイル演算、Expert の演算は変更しない。全位置でロジットを要求する短い入力も条件を満たす可能性がある。

| 4 スレッド、各 1 試行 | 生成 tok/s | 採用 / 提案 | 通常と一致した先頭 ID 数 |
|---|---:|---:|---:|
| llama.cpp | 8.496 | — | 128 |
| adaptive | 8.407 | 7 / 21 | 128 |
| mtp2 | 6.254 | 56 / 140 | 128 |

3 本の生成 ID 列の SHA-256 先頭は全て `a81028c562b9`。この入力では投機実行による速度向上は確認できなかった。別の入力や AMD のカーネルでの一致は再検証が必要。

別試行の `--probe-scores` でも 3 本とも同じ 128 ID になった。選択された各トークンの対数確率を llama.cpp と比較すると、絶対差の最大値は adaptive が 0、mtp2 が 4.78×10⁻⁷。全語彙のロジットは比較していない。この試行の速度は表に含めていない。

```sh
QROX_VERIFY_DOT=1 python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 --single-only --low-memory --modes base adaptive mtp2 --runs 1 --out build/vdot
QROX_VERIFY_DOT=1 python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 --single-only --low-memory --modes base adaptive mtp2 --runs 1 --probe-scores --out build/vdot-scores
```

## MTP の候補継続とキャッシュ更新

上と同じ 55 トークンの入力、4 スレッド、128 トークン生成。`QROX_VERIFY_DOT=1` と `QROX_MTP_TRACE=1` を設定した。各 1 回。

| 条件 | tok/s | 採用 / 提案 |
|---|---:|---:|
| llama.cpp（最初の試行） | 9.205 | — |
| mtp2 | 6.229 | 56 / 140 |
| llama.cpp（再試行） | 9.193 | — |
| mtp2、継続しきい値 0.5 | 5.365 | 56 / 127 |
| mtp1 | 6.248 | 48 / 79 |
| mtp2、キャッシュ更新短縮 | 5.190 | 56 / 140 |
| mtp1、キャッシュ更新短縮 | 6.987 | 48 / 79 |

全試行の生成 ID 列の SHA-256 先頭は `a81028c562b9`。mtp2 は 70 回中、1 個目の採用が 38 回、2 個目まで採用が 18 回。しきい値 0.5 は[最初のログ](mtp2.trace)を見て選んだ。2 個目の提案が 13 件減り、2 個目の採用数は 18 件のまま。サーバーが報告したグラフ再利用回数は 69 から 51 に減った。速度低下の原因は未分離。

キャッシュ更新短縮を有効にすると、mtp2 では 3 行の更新用グラフを 70 回構築した。mtp1 と mtp2 のそれぞれで、短縮前後の候補の先頭確率（小数点以下 8 桁）と採用数のログが全行一致。候補の ID 自体は記録していない。

```sh
python3 mtp_profile.py profiles/m1-qwen4/mtp2.trace
export QROX_VERIFY_DOT=1 QROX_MTP_TRACE=1
profile_mtp() {
    python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 --single-only --low-memory --runs 1 "$@"
}
profile_mtp --modes base mtp2 --out build/conf0
QROX_MTP_CONTINUE=0.5 profile_mtp --modes base mtp2 mtp1 --out build/conf50
QROX_MTP_CACHE_ONLY=1 profile_mtp --modes mtp2 mtp1 --out build/cache1
unset QROX_MTP_TRACE
```

詳細ログを切った mtp1 の追試は、短縮無効 → 有効 → 有効 → 無効の順で 5.815、6.219、7.013、6.909 tok/s。各 2 試行の算術平均は無効 6.362、有効 6.616 tok/s（+4.0%）。全て同じ生成 ID 列、採用 48 / 79。試行間の変動が平均の差より大きく、効果の再現性は未確定。通常生成の速度には届いていない。

```sh
i=0
for flag in 0 1 1 0; do
    i=$((i+1))
    QROX_MTP_CACHE_ONLY=$flag profile_mtp --modes mtp1 --out "build/abmtp$i"
done
unset QROX_VERIFY_DOT
```

## 入力の分割と 6 件の待ち時間

[リクエスト別の記録](six-prefill.jsonl)。上の合成台帳を実モデルで再測定。各設定で qrox → llama.cpp の順に各 1 回。全条件で入力 5,041、生成 297 トークン、30/30 正解。6 件の回答全文の SHA-256 は 4 試行すべて同一。

| ubatch | チェックポイント | モード | 全件が生成に入るまでの推定 | 全件完了 |
|---:|---|---|---:|---:|
| 2048 | 既定 | qrox | 280.47 秒 | 299.05 秒 |
| 2048 | 既定 | llama.cpp | 268.98 秒 | 287.07 秒 |
| 512 | 無効 | qrox | 325.04 秒 | 345.16 秒 |
| 512 | 無効 | llama.cpp | 345.72 秒 | 369.07 秒 |

推定値は各回答の受信完了までの時間から predicted_ms を引いた最大値で、待ち時間を含む。今回は最後に受信した回答の prompt_ms を critical_prompt_ms として記録。例えば 512・無効の qrox ではこの回答の prompt_ms は約 74 秒で、先行リクエストを待つ時間は含まれない。

2048 の qrox 開始から約 280 秒後に macOS sample で 3 秒間、5 ms 間隔で取得。スタック先頭に現れた量子化内積は Q5_K が 1,293、Q6_K が 741、Q4_K が 118 サンプル。待機スレッドを含み、全期間の CPU 時間比率には換算できない。この試行のみサンプリング負荷がある。いずれの設定も以前の 512・既定での qrox 232.51 秒を超えた。実行順、ページ読み込み、投入順による分割位置の違いがあるため、既定設定を変更する根拠にはしない。

```sh
python3 workload.py "$model" build/synthetic.json --threads 6 --ctx 2048 --limit 128 \
    --low-memory --six-only --modes qrox base --runs 1 --ubatch 2048 --out build/check-2048
python3 workload.py "$model" build/synthetic.json --threads 6 --ctx 2048 --limit 128 \
    --low-memory --six-only --modes qrox base --runs 1 --ubatch 512 --no-checkpoints --out build/check-512nc
```

### コピー候補を最大 7 個に制限した単独生成

M1 Pro 4 スレッド、UD-Q4_K_M、合成ケースの単独生成 55 入力、128 出力。各 1 回を表の順で測定。速度はプロンプト処理を除く。

| モード | tok/s | 採用 / 提示 | 一致した出力 ID 数 |
|---|---:|---:|---:|
| base | 9.004 | — | 128 |
| adaptive7 | 8.762 | 7 / 20 | 128 |
| adaptive | 8.782 | 7 / 21 | 128 |

出力 ID 列の SHA-256 先頭はすべて `a81028c562b9`。この入力では検証する候補が 1 個しか減らず、速度向上を確認できなかった。AVX-512 の効果はこの環境では測れない。

```sh
QROX_VERIFY_DOT=1 python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 \
    --single-only --low-memory --modes base adaptive7 adaptive --runs 1 --out build/limit7
```

## MTP の連続不採用時に候補生成を休む

同じ 55 トークン入力と 128 トークン生成、4 スレッド、低メモリ設定で [結果](backoff.jsonl) を取得した。最初に llama.cpp を 1 回測り、次に 2 トークンの MTP を無効・有効・有効・無効の順で比較した。ここでの切り替え対象は候補生成の休止機能。各試行でサーバーを起動し直す。下記コマンドの出力先は毎回新しいディレクトリを使う。

```sh
export QROX_VERIFY_DOT=1 QROX_MTP_CACHE_ONLY=1 QROX_MTP_TRACE=1
for run in 0a 1a 1b 0b; do
    modes=mtp2
    if [ "$run" = 0a ]; then modes="base mtp2"; fi
    QROX_MTP_BACKOFF=${run%?} python3 workload.py "$model" build/synthetic.json \
        --threads 4 --ctx 1024 --single-only --low-memory --modes $modes \
        --runs 1 --out "build/backoff-$run"
done
python3 mtp_profile.py build/backoff-1a/mtp2-0-1.log
```

| 方式 | 各回の tok/s | 平均 tok/s | 採用数 / 候補数（各回） | 休止回数（各回） |
| --- | --- | ---: | ---: | ---: |
| llama.cpp 通常生成 | 8.933 | 8.933 | — | — |
| MTP2 休止なし | 5.919, 5.996 | 5.957 | 56 / 140 | 0 |
| MTP2 休止あり | 6.577, 6.334 | 6.455 | 50 / 114 | 20 |

M1 Pro で UD-Q4_K_M の実重みと合成入力を使用。全 5 試行で greedy 出力 128 トークンの ID 列の SHA-256 が一致した。休止によって MTP2 の平均速度は 8.35% 改善したが、通常生成を下回ったため既定では無効。単一入力での少数試行であり、EPYC や長文 6 件での効果は未測定。

## MTP2 の出力行を絞った実重み測定

M1 Pro で UD-Q4_K_M の実重みを使用。合成した日本語の質問 55 トークンに対して greedy で 128 トークン生成した。4 スレッド、ウォームアップと再配置なし。各条件 1 回でサーバーを起動し直した。[測定値](vocab.jsonl)の順に実行。最初の 3 条件の測定後に `ja` を追加してサーバーを再ビルドした。語彙 ID の先頭に限る方式では、かなを含む多数のトークンが抜ける。そこで `ja` は記号や数字を含む先頭、漢字の一部、かなを多く含む後半を残した。語彙の選び方はこの GGUF に合わせた実験用の設定。

```sh
export QROX_VERIFY_DOT=1 QROX_MTP_CACHE_ONLY=1 QROX_MTP_TRACE=1 QROX_MTP_BACKOFF=1
for limit in 65536 131072 0 ja; do
    modes=mtp2
    if [ "$limit" = 0 ]; then modes="base mtp2"; fi
    QROX_MTP_VOCAB=$limit python3 workload.py "$model" build/synthetic.json \
        --threads 4 --ctx 1024 --single-only --low-memory --modes $modes \
        --runs 1 --out "build/vocab-${limit}a"
    python3 mtp_profile.py --q8-passes "build/vocab-${limit}a/mtp2-0-1.log"
done
```

| 方式 | 採用 / 候補 | 本体ラウンド | 候補出力層 GB | 本体 Q8 と候補出力層の合計 GB | tok/s |
|---|---:|---:|---:|---:|---:|
| 先頭 65,536 | 28 / 102 | 99 | 14.55 | 252.26 | 3.04 |
| 先頭 131,072 | 35 / 104 | 92 | 29.66 | 250.57 | 3.57 |
| llama.cpp 通常生成 | — | — | — | — | 6.43 |
| 全語彙 MTP2 | 50 / 114 | 77 | 61.60 | 246.49 | 2.89 |
| ja 125,440 | 44 / 116 | 82 | 31.66 | 228.56 | 3.17 |

全 5 試行の出力 ID 列の SHA-256 は一致。論理量はトレース上の休止を含むラウンド数 × 2,401,189,888 バイトに、候補数 × 出力行数 × 2,176 バイトを加算した。1 GB は 10 億バイト。各ラウンドで本体の Q8 重みを 1 回読み、候補ごとに出力層を 1 回読むと仮定。実際のメモリ転送量は未測定で、他の重みやキャッシュの影響は含まない。

先頭だけを残すと、本体のラウンド増によって合計が増えた。ja は全語彙 MTP2 より合計を 7.27% 削減。入力処理だけでも試行ごとに 16.05〜25.87 秒とばらついた。単発の速度差から優劣は確定できず、全条件で通常生成より遅かったため既定では無効。EPYC と長文 6 件の効果は未検証。

### MTP の候補列を確信度で打ち切る

同じ UD-Q4_K_M、台帳の単独プロンプト 55 トークン、貪欲生成 128 トークン。最大 4 件、最大 2 件、base、最大 4 件の積 0.5、0.95 の順で測った。再測定は base、積 0.5、0.95 の順。元の最大 4 件では 51 回の提案のうち 1 件目から順に 31、14、7、4 回採用された。20 回は連続不採用による休止。2 秒間の macOS sample（5 ms 間隔）でスタック先頭の内積は Q5_K 395、Q8_0 338、Q4_K 274、IQ4_XS 125、Q6_K 40 サンプル。最大 4 件の対照試行にだけサンプリングとビルドの負荷がある。

対照の最終提案は 4 件のうち 2 件が検証前にサーバーで切り捨てられた。出力層の費用は実際に候補を計算した 204 回で数える。変更後は残り枠までで生成を止める。元の検証区間を固定し、積が 0.5 未満になった時点で次の提案を止めると、66 回分の候補を省き、採用済みの候補はすべて残る計算。0.95 では 118 回省き、採用済みの 8 件を失う。この集計には次ラウンド以降の開始位置や休止の変化が入らない。

```sh
export QROX_MTP_CACHE_ONLY=1 QROX_MTP_TRACE=1 QROX_VERIFY_DOT=1 QROX_MTP_BACKOFF=1
for t in 0 0.5 0.95; do
  QROX_MTP_PREFIX=$t python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 \
    --single-only --low-memory --modes mtp4 --runs 1 --out "build/width-$t"
  python3 mtp_profile.py --generated 128 --q8-passes "build/width-$t/mtp4-0-1.log"
done
```

[全試行の集計](width.jsonl) と [最大 4 件の対照トレース](mtp4.trace)。本体の回数は先頭トークンを出す入力処理を除く。論理 GB は本体の Q8_0 を検証ごとに 1 回、MTP 出力層を計算した候補ごとに 1 回読む仮定。実測の転送量ではない。base も同じ仮定で 127 回分を示す。

| 設定 | 候補計算 | 採用 | 本体回数 | 論理 GB | 初回 tok/s | 再測定 tok/s |
|---|---:|---:|---:|---:|---:|---:|
| llama.cpp | 0 | 0 | 127 | 304.95 | 3.81 | 6.41 |
| 最大 2 件 | 114 | 50 | 77 | 246.49 | 3.19 | — |
| 最大 4 件 | 204 | 56 | 71 | 280.71 | 2.74 | — |
| 最大 4 件、積 0.5 | 137 | 56 | 71 | 244.51 | 3.89 | 4.22 |
| 最大 4 件、積 0.95 | 93 | 52 | 75 | 230.34 | 4.67 | 5.57 |

全 8 試行の 128 個の出力 ID の SHA-256 が一致。積 0.95 では最大 4 件の対照に比べて候補計算が 54.4% 減り、検証は 4 回増えた。両閾値で候補計算・採用・本体回数は再現した。base の速度が 3.81 から 6.41 tok/s に変動し、積 0.95 と base の順位が逆転した。32 GiB の M1 Pro で低メモリ設定を使った少数試行で、安定した速度向上は未確認。閾値は既定で無効。AMD への速度換算は行わない。

### 候補専用の出力層

実重み UD-Q4_K_M、合成台帳の単独プロンプト 55 トークン、貪欲生成 128 トークン。M1 Pro、4 スレッド、各設定 1 回。試行順と生の計時値は [head.jsonl](head.jsonl) に記録。通常生成は同じ固定版の llama.cpp。MTP は最大 4 件、累積確信度 0.95、連続失敗時の休止あり。全語彙の Q4_0、Q5_0 とも、候補用の出力層だけを変換した。

```sh
export QROX_MTP_CACHE_ONLY=1 QROX_MTP_TRACE=1 QROX_VERIFY_DOT=1 QROX_MTP_BACKOFF=1 QROX_MTP_PREFIX=0.95
for vocab in 0 ja; do
  for head in q4_0 q5_0 0; do
    if [ "$vocab" = ja ] && [ "$head" = 0 ]; then continue; fi
    out=build/head-$vocab-$head
    QROX_MTP_HEAD=$head QROX_MTP_VOCAB=$vocab python3 workload.py "$model" build/synthetic.json \
      --threads 4 --ctx 1024 --single-only --low-memory --modes mtp4 --runs 1 --out "$out"
    python3 mtp_profile.py --generated 128 --q8-passes "$out/mtp4-0-1.log"
  done
done
python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 --single-only \
  --low-memory --modes base --runs 1 --out build/head-base
```

論理 GB は本体の Q8_0 を検証ごとに 1 回、候補用の出力層を計算した候補ごとに 1 回読む仮定。Expert や MTP ブロックの他の演算を含まず、DRAM 転送量の実測とは異なる。追加 MB は候補専用に保持する重みだけを 10⁶ バイト単位で表示。

| 候補用出力層 | 採用 / 計算 | 本体回数 | 論理 GB | 追加 MB | tok/s |
|---|---:|---:|---:|---:|---:|
| llama.cpp 通常生成 | — | 127 | 304.95 | 0 | 9.06 |
| 全語彙 Q8_0 | 52 / 93 | 75 | 230.34 | 0 | 6.46 |
| 全語彙 Q4_0 | 50 / 95 | 77 | 212.07 | 286.1 | 6.13 |
| 全語彙 Q5_0 | 52 / 94 | 75 | 212.95 | 349.6 | 6.33 |
| ja Q4_0 全行を保持した対照 | 44 / 95 | 83 | 213.03 | 286.1 | 6.41 |
| ja Q4_0 | 44 / 95 | 83 | 213.03 | 144.5 | 6.65 |
| ja Q5_0 | 42 / 90 | 85 | 220.00 | 176.6 | 6.74 |

7 試行すべてで 128 個の出力 ID の SHA-256 が一致。ja Q4_0 の対照は行を間引く前の実装で計測した。間引き後も STEP、ACCEPT、SKIP のログの SHA-256 が一致し、追加の重みは 49.5% 減った。ja Q5_0 は間引き後だけを計測した。

全語彙 Q4_0 は全語彙 Q8_0 に比べて論理量を 7.9% 減らした一方、生成速度は 5.2% 低かった。最速の ja Q5_0 も通常生成の 0.74 倍。起動時の変換時間は含まない。実行間のばらつきが大きく、候補用の型による安定した高速化は確認できなかった。長文 6 件や AMD の速度はこの試行から推定しない。

### トークナイザーから選んだ候補語彙

[実モデルの集計](shortlist.jsonl)。M1 Pro 32 GB、UD-Q4_K_M、上節と同じ 55 トークンの日本語入力で 128 トークンを生成。全条件で温度 0、各 1 試行。候補側の型を変更しても本体の出力重みは Q8_0 のまま。表は実行順。論理 GB は上節の計算方法に従う。

| 候補用出力層 | 採用 / 計算 | 本体回数 | 論理 GB | tok/s |
|---|---:|---:|---:|---:|
| ja32 Q8_0 | 53 / 98 | 74 | 184.68 | 6.41 |
| ja32 Q5_0 | 53 / 98 | 74 | 182.21 | 6.28 |
| ja32 Q4_0 | 52 / 100 | 75 | 183.86 | 5.48 |
| ja Q5_0 | 42 / 90 | 85 | 220.00 | 5.98 |
| llama.cpp 通常生成 | — | 127 | 304.95 | 7.99 |

Q5_0 同士で比べると候補用の重みは 176.62 MB から 46.14 MB に減った。ja32 は ID 配列に別途 0.13 MB 使用。出力 ID の SHA-256 は 5 試行で一致した。採用数と本体回数の改善には、候補の分布が変わることで信頼度に基づく候補の打ち切りと休止の判断が変わる影響も含む。最も速かった ja32 Q8_0 も通常生成の 0.80 倍にとどまる。実行時間にはページの読み込みやメモリ不足の影響があり、他のプロンプトや EPYC の性能は判断できない。

```sh
export QROX_MTP_CACHE_ONLY=1 QROX_MTP_TRACE=1 QROX_VERIFY_DOT=1 QROX_MTP_BACKOFF=1 QROX_MTP_PREFIX=0.95
for config in ja32-0 ja32-q5_0 ja32-q4_0 ja-q5_0; do
  out=build/short-mtp4-$config
  QROX_MTP_VOCAB=${config%-*} QROX_MTP_HEAD=${config#*-} python3 workload.py "$model" build/synthetic.json \
    --threads 4 --ctx 1024 --single-only --low-memory --modes mtp4 --runs 1 --out "$out"
  python3 mtp_profile.py --generated 128 --q8-passes "$out/mtp4-0-1.log"
done
python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 --single-only \
  --low-memory --modes base --runs 1 --out build/short-base-0-0
```

語彙選択とスコア復元をテストと共有するヘッダーへ移した後、ja32 Q8_0 を再測定した（集計の final-mtp4-ja32-0）。6.03 tok/s。初回と出力 ID および STEP・ACCEPT・SKIP のハッシュが一致した。この試行間の変動幅は ja32 と ja の Q5_0 同士の速度差より大きい。

### 検証前の候補除外

M1 Pro、4 スレッド、UD-Q4_K_M 実モデル、合成プロンプト 55 トークン、生成 128。ja32 Q8_0 と累積しきい値 0.95 を固定し、候補単体の最低確率を 0 → 0.5 → 0.8 → 0.8 → 0.5 → 0 の順に変更。最後に通常生成を 1 回測定した。[全 7 試行の集計](mtp-min.jsonl) で出力 ID の SHA-256 は一致した。速度は先頭を除いた 127 トークンを生成時間で割った値。

| 最低確率 | 候補計算 | 検証前破棄 | 採用 | 本体回数 | 本体処理行 | tok/s 順・逆 | EPYC 投影のみの試算 |
|---|---:|---:|---:|---:|---:|---|---:|
| 0 | 98 | 0 | 53 | 74 | 172 | 6.63、6.23 | 1.675× |
| 0.5 | 106 | 22 | 53 | 74 | 158 | 7.16、6.33 | 1.681× |
| 0.8 | 119 | 51 | 51 | 76 | 144 | 8.07、8.29 | 1.644× |
| llama.cpp 通常生成 | 0 | 0 | 0 | 127 | 127 | 8.23 | 1.000× |

0.8 の平均は 8.18 tok/s。0 の平均から 27% 改善したが、通常生成と同程度。0.8 の候補計算は 903、931 ms、CPU 側取得は 0.80、0.71 ms。この合計のうち検証前に破棄した分は 345、425 ms。最初の候補以降のドラフトキャッシュ更新は別に 377、440 ms。候補を破棄すると次の開始位置や休止条件も変わる。同期計測の負荷、試行間のメモリ状態の変動、入力が 1 件という制約がある。

右端は [EPYC 9V74、2 スレッドの合成計測](../widths-51983369715.txt) の Q8_0 行列 413 個の時間を、各検証の行数に応じて合算し、1 行 × 127 回の時間をその合計で割ったもの。1 行 64.715 ms、2 行 65.266 ms と差が小さく、0.8 では本体回数増加が響いた。Expert、Attention のスコア計算、ドラフトなどは含まない。c7a.8xlarge の生成速度には換算できないため既定値は変更していない。

```sh
export QROX_MTP_CACHE_ONLY=1 QROX_MTP_TRACE=1 QROX_VERIFY_DOT=1 QROX_MTP_BACKOFF=1
export QROX_MTP_PREFIX=0.95 QROX_MTP_TIMING=1 QROX_MTP_VOCAB=ja32
for entry in 0a 0.5a 0.8a 0.8b 0.5b 0b; do
  python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 --single-only \
    --low-memory --modes mtp4 --mtp-min "${entry%?}" --runs 1 --out "build/min-$entry"
  python3 mtp_profile.py "build/min-$entry/mtp4-0-1.log" --generated 128 --timing \
    --q8-passes --widths profiles/widths-51983369715.txt
done
unset QROX_MTP_CACHE_ONLY QROX_MTP_TRACE QROX_VERIFY_DOT QROX_MTP_BACKOFF QROX_MTP_PREFIX QROX_MTP_TIMING QROX_MTP_VOCAB
python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 --single-only \
  --low-memory --modes base --runs 1 --out build/min-base
```

### 信頼度とドラフトの休止

上と同じ 55 トークンのプロンプトを使い、最低確率と休止を組み合わせて比較した。`python3 mtp_profile.py LOG --confidence` は検証に送った候補を先頭確率の 0.1 刻みで集計する。左端を含み、1.0 は最後の区間に含める。各区間の 3 列は採用、最初の不一致、その後の候補。先行候補が外れた後の候補は正誤を判定できないため、不一致とは別に数える。検証前の破棄も含めない。

最低確率 0.8、休止ありでは [0.8, 0.9) が採用 4、不一致 5、後続 0。0.9 以上が採用 47、不一致 9、後続 3。休止なしで 0.8 → 0.5 → 0.5 → 0.8 と測定し、続いて休止ありで 0.9 を 2 回測った。上のコマンドで `QROX_MTP_BACKOFF` を休止なしでは 0、ありでは 1 とし、出力ディレクトリを変えて再現できる。

| 最低確率 | 休止 | 計算 | 検証前破棄 | 採用 | 本体回数 | 本体処理行 | tok/s 2 試行 | EPYC 投影のみの試算 |
|---|---|---:|---:|---:|---:|---:|---|---:|
| 0.5 | なし | 118 | 26 | 56 | 71 | 163 | 6.53、6.66 | 1.747× |
| 0.8 | なし | 123 | 53 | 52 | 75 | 145 | 6.89、6.92 | 1.665× |
| 0.9 | あり | 122 | 63 | 47 | 80 | 139 | 6.39、6.79 | 1.567× |

[休止なし](mtp-norest.jsonl) と [最低確率 0.9](mtp-min9.jsonl) は全試行で通常生成と出力 ID のハッシュが一致した。休止なしの 0.5 は休止ありから本体の呼び出しが 3 回減る一方、処理行は 5 行増えた。最低確率 0.9 は 0.8 より 5 行減ったが本体回数は 4 回増え、破棄した候補の計算・取得に 576、566 ms を使った。どちらも手元で高速化を確認できなかった。比較は別の時間帯で行い、入力長と出力長は固定したが、プロンプト処理時間やメモリの状態にはばらつきがある。

### 日本語の候補語彙を縮小した場合

M1 Pro 32 GB で UD-Q4_K_M の実モデルを使用。合成した日本語の入力 55 トークンから greedy で 128 トークン生成した。4 スレッド、低メモリ設定で、サーバーは試行ごとに起動した。既存の 32,768 語から 16,384 語、8,192 語に減らし、本体は全 248,320 語で検証した。候補の確率は選択した語彙で正規化されるため、最低確率を固定しても検証に進む候補数が変わる。

```sh
for entry in base-a ja32-a ja16-a ja8-a ja8-b ja16-b ja32-b base-b; do
  vocab=${entry%-*}
  out="build/ja-small-$entry"
  if [ "$vocab" = base ]; then
    python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 \
      --single-only --low-memory --modes base --runs 1 --out "$out"
  else
    QROX_MTP_CACHE_ONLY=1 QROX_MTP_TRACE=1 QROX_VERIFY_DOT=1 QROX_MTP_BACKOFF=1 \
    QROX_MTP_PREFIX=0.95 QROX_MTP_TIMING=1 QROX_MTP_VOCAB="$vocab" \
      python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 \
      --single-only --low-memory --modes mtp4 --mtp-min 0.8 --runs 1 --out "$out"
    python3 mtp_profile.py "$out/mtp4-0-1.log" --generated 128 --timing \
      --q8-passes --widths profiles/widths-51983369715.txt
  fi
done
```

| 設定 | tok/s 2 試行 | 採用 / 検証に送った候補 | 本体回数 | 候補生成 ms 2 試行 | 論理 GB | EPYC 投影のみの試算 |
|---|---|---:|---:|---|---:|---:|
| llama.cpp | 9.257、9.515 | — | 127 | — | 304.95 | — |
| ja32 | 8.074、7.700 | 51 / 68 | 76 | 812、899 | 190.98 | 1.644× |
| ja16 | 7.867、7.135 | 48 / 69 | 79 | 800、847 | 194.08 | 1.583× |
| ja8 | 7.483、7.109 | 41 / 71 | 86 | 773、790 | 208.64 | 1.456× |

[全 8 試行](mtp-indexed.jsonl) で出力トークン ID 列の SHA-256 が一致した。入力は 1 種類で、長文抽出の正解率はこの比較では測っていない。候補生成は破棄分を含む draft の合計で、キャッシュ更新とサンプリングを除く。論理 GB は本体の検証ごとに Q8_0 行列を 1 回、候補ごとに候補用出力重みを 1 回読む仮定。ja32 から ja8 にすると候補用重みは 68 MiB から 17 MiB になるが、検証が 10 回増え、合計は約 17.66 GB 増えた。

右端は [EPYC 9V74 の合成測定](../widths-51983369715.txt) で再配置した Q8_0 行列の 1 行処理 127 回分を、トレースの各検証幅に対応する処理時間の合計で割った値。候補生成などの時間を含まず、実機の生成速度比には使えない。手元では 2 巡とも通常生成が最速だったため、候補の絞り込みは明示指定時のみ有効にする。

## 入力語を優先する 8,192 語の候補生成

549edb5、M1 Pro 32 GiB、CPU 4 スレッド。実モデル UD-Q4_K_M と合成の日本語入力 1 件で 55 → 128 トークンを生成した。[全 6 試行](mtp-context.jsonl) で出力 ID 列の SHA-256 が一致。単独速度は最初の 1 語を除く 127 語をデコード秒数で割った。サーバー起動、候補語彙の構築、入力処理は含まない。

| 設定 | 前半 tok/s | 逆順 tok/s | 採用 / 提案 | 本体呼び出し | 論理 GB |
|---|---:|---:|---:|---:|---:|
| ctx8 | 1.374 | 7.278 | 45 / 70 | 82 | 199.00 |
| ja8 | 1.903 | 6.254 | 41 / 71 | 86 | 208.64 |
| base | 6.626 | 4.249 | — | 127 | 304.95 |

両候補とも重み 17 MiB と ID 32 KiB を追加する。上と同じ計算で本体 Q8_0 と候補出力の合計は ja8 比 9.64 GB（4.62%）減った。Expert やキャッシュは含まず、DRAM の実測値ではない。別試行の ja32 は 190.98 GB だった。

35.18 GB のモデルは物理メモリより大きく、初回にシステム全体で約 4,856 MiB のスワップ使用を観測。順序で速度の順位が逆転しており、高速化は未確認。長文 6 件と EPYC は今回未測定。

```sh
for entry in ctx8-a ja8-a base-a base-b ja8-b ctx8-b; do
  vocab=${entry%-*}
  out="build/prompt-$entry"
  if [ "$vocab" = base ]; then
    python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 \
      --single-only --low-memory --modes base --runs 1 --out "$out"
  else
    QROX_MTP_CACHE_ONLY=1 QROX_MTP_TRACE=1 QROX_VERIFY_DOT=1 QROX_MTP_BACKOFF=1 \
    QROX_MTP_PREFIX=0.95 QROX_MTP_TIMING=1 QROX_MTP_VOCAB="$vocab" \
      python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 \
      --single-only --low-memory --modes mtp4 --mtp-min 0.8 --runs 1 --out "$out"
    python3 mtp_profile.py "$out/mtp4-0-1.log" --generated 128 --timing \
      --q8-passes
  fi
done
```

## 先頭候補の破棄も休止判定に含める実験

M1 Pro 32 GiB、UD-Q4_K_M 実重み、合成の日本語入力 55 トークン、貪欲生成 128 トークン。ja32 で最低確率 0.8 とし、2 回連続して候補が外れたら 4 回休止する。追加設定が有効な場合、先頭候補の確率不足と本体による全候補棄却の組み合わせでも休止する。休止中もキャッシュを更新する。

```sh
for entry in 1-a 0-a 0-b 1-b; do
  out="build/cool-$entry"
  QROX_MTP_BACKOFF_DROP=${entry%-*} QROX_MTP_BACKOFF=1 QROX_MTP_VOCAB=ja32 \
  QROX_MTP_CACHE_ONLY=1 QROX_MTP_TRACE=1 QROX_VERIFY_DOT=1 QROX_MTP_PREFIX=0.95 \
  QROX_MTP_TIMING=1 python3 workload.py "$model" build/synthetic.json --threads 4 \
    --ctx 1024 --single-only --low-memory --modes mtp4 --mtp-min 0.8 --runs 1 --out "$out"
  python3 mtp_profile.py "$out/mtp4-0-1.log" --generated 128 --timing --q8-passes
done
```

| 先頭破棄を数える | tok/s 順・逆 | 休止 | 候補計算 | 採用 / 提案 | 本体呼び出し | 本体処理行 | 論理 GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 無効 | 7.623、7.474 | 4 | 119 | 51 / 68 | 76 | 144 | 190.98 |
| 有効 | 7.822、5.643 | 28 | 94 | 42 / 54 | 85 | 139 | 210.80 |

[全 4 試行](mtp-backoff-drop.jsonl) で先の base と出力 ID 列の SHA-256 が一致した。休止回数はログの SKIP を数え、先頭破棄と検証結果から求めた休止位置とも照合した。候補計算は検証前の破棄を含む。本体処理行は呼び出し数と提案数の和。計算行は減ったが、本体 Q8_0 と候補出力の論理読み出しは 10.4% 増えた。DRAM 転送量は未測定。速度は順序により優劣が変わり、各 2 回、入力 1 件のため高速化は確認できない。EPYC と長文 6 件はこの実験の対象外。

## 休止なしの比較と検証時の Expert 重複

M1 Pro、実重み UD-Q4_K_M、単独の合成入力 55 トークン。上と同じ ja32、候補長 4、最低確率 0.8 で休止の有無を比較した。先頭破棄は休止に数えない。計時 4 回と Expert 集計 2 回を分けた。[6 試行の結果](mtp-verify-traffic.jsonl) には各段階の時間と生成 ID 列の SHA-256 を記録した。

```sh
for entry in 0-a 1-a 1-b 0-b 0-t 1-t; do
  out="build/rest-$entry"
  unset QROX_ROUTES
  if [ "${entry#*-}" = t ]; then export QROX_ROUTES=verify; fi
  QROX_MTP_BACKOFF=${entry%-*} QROX_MTP_BACKOFF_DROP=0 QROX_MTP_VOCAB=ja32 \
  QROX_MTP_CACHE_ONLY=1 QROX_MTP_TRACE=1 QROX_VERIFY_DOT=1 QROX_MTP_PREFIX=0.95 \
  QROX_MTP_TIMING=1 python3 workload.py "$model" build/synthetic.json --threads 4 \
    --ctx 1024 --single-only --low-memory --modes mtp4 --mtp-min 0.8 --runs 1 --out "$out"
  if [ "${entry#*-}" = t ]; then
    python3 verify_traffic.py "$out/mtp4-0-1.log" "${model%-00001-of-00002.gguf}"-*.gguf --generated 128
  fi
done
unset QROX_ROUTES
```

| 休止 | tok/s 順・逆 | 採用 / 提案 | 本体回数 | 本体行 | Expert 共有なし GB | Expert 重複除外 GB | 重複除外後の合計 GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| なし | 6.608、7.548 | 52 / 70 | 75 | 145 | 91.30 | 65.41 | 266.20 |
| あり | 7.114、7.478 | 51 / 68 | 76 | 144 | 90.67 | 65.52 | 268.60 |

全試行で通常生成の 128 語と ID 列が一致した。休止なしで平均 7.08 tok/s、ありで 7.30 tok/s。各 2 回の速度差は小さく、実行順でも順位が変わる。既定は変更しない。

検証時の 40 層で、棄却される行も含め、各層の選択 Expert 数を実際に数えた。各 Expert の gate、up、down の重みサイズは GGUF から層別に取得。共有なしは全行で 8 個ずつ、重複除外は同じ検証の同一層で選択された各 Expert を 1 回だけ読む仮定。合計は重複除外後の Expert、本体の共通重み（検証ごとに 1 回）、候補出力重み（破棄分を含む候補ごとに 1 回）。通常生成の 127 回分は 405.13 GB。休止なしで約 34.3% 減だが、休止ありとの差は約 0.9% に留まる。候補生成の出力層以外、埋め込み、KV キャッシュ、再読み込みは含まない。DRAM の計測値や EPYC の速度予測には使えない。

## 入力語と漢字の複合語を残す ctx16

[553c8ef](https://github.com/bokuweb/qrox/commit/553c8ef) の M1 Pro 32 GiB 実測。UD-Q4_K_M の実重み、同じ合成日本語入力 55 トークン、貪欲生成 128 トークン。単独生成は最初の 1 語を除く 127 語をデコード秒数で割った。[全 4 試行](mtp-ctx16.jsonl) で通常生成の ID 列の SHA-256 と一致した。

| 候補語彙 | 順・逆 tok/s | 採用 / 提案 | 本体呼び出し | 候補出力 GB | 本体 Q8 と候補出力の合計 GB |
|---|---:|---:|---:|---:|---:|
| ja32 | 2.004、5.046 | 52 / 70 | 75 | 8.77 | 188.86 |
| ctx16 | 1.955、2.490 | 51 / 74 | 76 | 4.53 | 187.02 |

候補出力用の Q8_0 重みは 68 → 34 MiB、ID 配列は 128 → 64 KiB。確率不足で破棄した各 53 語も含めて計算すると、候補出力の読み出しは 48.4% 減る。本体の呼び出しが 1 回増えるため表の合計は 0.98% 減にとどまる。Expert、MTP の中間層、KV キャッシュなどを除いた論理値。両巡とも ctx16 の生成速度は低く、同じ設定の試行間でも速度差が大きい。既定は変更しない。

```sh
for entry in ja32-a ctx16-a ctx16-b ja32-b; do
  out="build/short-$entry"
  QROX_MTP_BACKOFF=0 QROX_MTP_BACKOFF_DROP=0 QROX_MTP_VOCAB=${entry%-*} \
  QROX_MTP_CACHE_ONLY=1 QROX_MTP_TRACE=1 QROX_VERIFY_DOT=1 QROX_MTP_PREFIX=0.95 \
  QROX_MTP_TIMING=1 python3 workload.py "$model" build/synthetic.json --threads 4 \
    --ctx 1024 --single-only --low-memory --modes mtp4 --mtp-min 0.8 --runs 1 --out "$out"
  python3 mtp_profile.py "$out/mtp4-0-1.log" --generated 128 --timing --q8-passes >"$out/stats"
  head -3 "$out/stats"
done
```

## 生成 127 ステップの内訳

[演算別の全測定値](decode-steps.txt)。実モデル UD-Q4_K_M、合成日本語入力 55 トークン、貪欲生成 128 トークン。入力処理と初期化を除外。qrox、CPU のみ、`--low-memory` で再配置なし。各 1 回。全試行で基準の llama.cpp と生成 ID 列の SHA-256 が一致した。

| スレッド数 | 計測 | tok/s | Expert 合計 | 出力層 |
|---:|---|---:|---:|---:|
| 4 | 通常 | 7.56 | 52.66% | 4.92% |
| 6 | 通常 | 6.16 | 48.05% | 3.80% |
| 4 | 型別 | 7.59 | 52.45% | 4.95% |

型別では Q4_K gate/up が 17.79%、Q5_K down が 17.18%。両者で計 34.97% を占める。1 ステップあたりの中央値と第 95 百分位はそれぞれ 20.75 / 49.20 ms と 19.88 / 43.52 ms。Q6_K down は 4.00%。同期やメモリ待ちも含み、32 GiB のメモリに全重みが収まらない。スレッド数の優劣や EPYC での時間配分はこの結果から判断できない。

## MTP 先頭行の再利用

UD-Q4_K_M、M1 Pro 32 GiB、4 スレッド、同じ合成日本語入力 55 トークン、貪欲生成 128 トークン。計測順は無効 → 有効 → 有効 → 無効。[各試行の集計](mtp-keep.jsonl) の hash は生成 ID 列、trace_hash は STEP・DROP・ACCEPT 行を改行で連結した文字列の SHA-256。全試行で両者がそれぞれ一致し、生成 ID は通常の llama.cpp の記録とも一致した。74 候補中 51 採用。入力処理後、候補計算開始以降の MTP キャッシュ更新だけを集計した。

| KEEP_FIRST | 更新回数 | 更新行数 | 再利用行数 | 更新 ms | 単独生成 tok/s |
|---|---:|---:|---:|---:|---:|
| 0 | 76 | 150 | 0 | 461.75 | 6.753 |
| 1 | 46 | 120 | 30 | 378.64 | 6.549 |
| 1 | 46 | 120 | 30 | 362.50 | 6.100 |
| 0 | 76 | 150 | 0 | 558.96 | 6.050 |

更新時間の平均は 510.35 → 370.57 ms。デコード全体は 19.90 → 20.11 秒で、速度向上は確認できなかった。通常生成との速度比較は今回の 4 試行には含まない。計測の同期とメモリ不足によるページングの影響を含む。

```sh
for entry in 0-a 1-a 1-b 0-b; do
  out="build/keep-$entry"
  QROX_MTP_BACKOFF=0 QROX_MTP_BACKOFF_DROP=0 QROX_MTP_VOCAB=ctx16 QROX_MTP_KEEP_FIRST=${entry%-*} \
  QROX_MTP_CACHE_ONLY=1 QROX_MTP_TRACE=1 QROX_VERIFY_DOT=1 QROX_MTP_PREFIX=0.95 \
  QROX_MTP_TIMING=1 python3 workload.py "$model" build/synthetic.json --threads 4 \
    --ctx 1024 --single-only --low-memory --modes mtp4 --mtp-min 0.8 --runs 1 --out "$out"
  python3 mtp_profile.py "$out/mtp4-0-1.log" --generated 128 --timing --q8-passes >"$out/stats"
  head -3 "$out/stats"
  if [[ "$entry" == 1-* ]]; then grep -c "^QROX_MTP_KEPT" "$out/mtp4-0-1.log"; fi
done
```

### 短い候補検証で Q8_0 の重みを行単位で再利用

5146b13、上記と同じ実モデル・入力・生成設定。上記スクリプトの出力先を `build/vrows-$entry` に変更し、`QROX_MTP_KEEP_FIRST=1 QROX_VERIFY_ROWS=${entry%-*}` として再測定。[全試行](verify-rows.jsonl) で生成 ID 列と候補の採否履歴はそれぞれ一致。通常の llama.cpp とも生成 ID 列が一致した。各回とも 74 候補中 51 採用、本体呼び出し 76 回。

| VERIFY_ROWS | 入力 秒 | デコード 秒 | 候補生成 秒 | キャッシュ更新 秒 | 単独生成 tok/s |
|---|---:|---:|---:|---:|---:|
| 0 | 20.10 | 28.99 | 2.10 | 0.52 | 4.380 |
| 1 | 20.35 | 35.66 | 1.71 | 0.58 | 3.561 |
| 1 | 20.98 | 37.27 | 2.04 | 0.60 | 3.408 |
| 0 | 25.73 | 52.80 | 3.25 | 0.94 | 2.405 |

各 2 回の平均デコード時間は 40.90 → 36.46 秒。単独生成は 3.39 → 3.48 tok/s。候補生成とキャッシュ更新はデコードの内数。メモリ 32 GiB の端末で重みが約 35 GB あり、ページングや測定順の影響を切り離せない。

## Dense 行列だけを再量子化する実験

元の UD-Q4_K_M を使う llama.cpp と、Q8_0 の 413 行列を Q4_0 に変換して使う qrox を比較した。両方とも CPU で入力は同一。重みと実行系の両方が異なるので、同一モデルの高速化評価から除外する。元の重みのまま使う設定が既定。

```sh
python3 requant_dense.py "$model" build/light4
python3 requant_dense.py "$model" build/light4 --verify-only
python3 weights.py build/light4/*.gguf
python3 smoke_cases.py > build/key-source.json
python3 workload.py "$model" build/key-source.json --candidate-model build/light4/*00001-of-00002.gguf \
    --modes base qrox --threads 4 --ctx 1024 --low-memory --runs 1 --single-only --out build/light4-test
python3 workload.py "$model" build/key-source.json --candidate-model build/light4/*00001-of-00002.gguf \
    --modes base qrox --threads 6 --ctx 2048 --low-memory --runs 1 --six-only --out build/light4-six
```

`model` は元の第1分割ファイル。変換にはビルド済みの libggml-base を使う。新しいディレクトリに第1分割を作成するため約23 GBの空きが必要。第2分割は元ファイルへのシンボリックリンク。GGUFのモデル名などのメタデータは元と同じなので、ディレクトリ名で区別する。`--verify-only` は再変換した全バイトを照合し、第2分割の参照先も検査する。実測に使ったファイルで照合成功。`--type q5_0` も選べるが実モデルでは未測定。

論理読み出し量は1トークンあたり3,190,034,944バイトから2,060,063,232バイトに減った。DRAMから実際に転送した量は未測定。各条件1回、元モデルを先に実行。システムのスワップ使用量が約11.7 GBあり、別の試行と絶対時間を比較する際は注意が必要。

[結果とハッシュ](dense-requant.jsonl)

| 実行系と使用重み | 単独生成 tok/s | 先頭一致 | 6件完了 | 正解 |
|---|---:|---:|---:|---:|
| llama.cpp、元の重み | 3.467 | 128/128 | 446.24 秒 | 30/30 |
| qrox、Dense Q4_0 | 3.139 | 18/128 | 227.49 秒 | 30/30 |

単独は0.91倍で19番目のトークンが変わった。台帳は全文のまま双方5,041トークン入力、297トークン出力。6件すべての出力テキストのハッシュが一致し、完了時間の比は1.96倍。別試行の通常重みの qrox でも232.51秒を記録しており、再量子化の効果をこの1組から特定できない。

6件実行時のサーバーを macOS sample で各3秒間、5 ms間隔で計測。元の重みはプロセス開始後約340秒で Q5_K の内積が1,277、Q6_K が835サンプル。軽量版は約210秒で Q5_K が1,045、Q4_K が806サンプル。軽量版は240秒で終了し、同じ経過時間での採取はできなかった。入力処理中の異なる層での短い観測で、全期間の演算比率や EPYC での比率は推定できない。

## 入力処理で使う Expert 数の実験

`--prompt-experts 4` または `6` は Qwen4exp の 256 Expert から標準で 8 個を選ぶ層で、選択数を減らし重みを再正規化する。既定と base は 8 個。通常の生成（1〜6 トークン）と全位置で logits を出す検証は従来通り。対象は先頭 40 層のうち FFN が 32 トークン以上で出力位置数がそれより少ない場合で、入力と生成が同居するバッチでは生成側も対象になる。短い入力で発動しない場合も含め、4 と 6 は近似設定として同条件ランキングから除外する。サーバー単体の環境変数は `QROX_PROMPT_EXPERTS`。workload.py では CLI が優先される。

```sh
python3 smoke_cases.py >build/synthetic.json
for run in k4 k8 k6 r6 r8; do
  k=${run#?}
  QROX_TRACE=types python3 workload.py "$MODEL" build/synthetic.json \
    --threads 6 --ctx 2048 --limit 128 --six-only --low-memory \
    --modes qrox --runs 1 --prompt-experts "$k" --out "build/route-$run"
  python3 trace.py --prompt-batches build/route-"$run"/qrox-0-6.log
done
```

M1 Pro 32 GiB、UD-Q4_K_M 実重み、合成台帳 6 件、入力合計 5,041 トークン。実行順は 4 → 8 → 6 → 6 → 8。最初の 2 回は同じ設定を環境変数経由で指定した。スワップ使用量はマシン全体で約 17 GiB。バッチ分割と出力長も変動する。[計測値と回答 SHA-256](prompt-experts.jsonl) の Expert 時間は 7 トークン以上のバッチにおける worker 0 の待機込み合計。32 未満で近似が発動しない部分も含む。全文一致は同じ qrox の初回の 8 個設定との比較。利用者の 6 件と EC2 の速度は未検証。

| Expert 数 | 完了秒 | Expert 秒 | 出力トークン | 抽出 | 全文一致 |
|---:|---:|---:|---:|---:|---:|
| 4 | 134.10 | 36.67 | 310 | 30/30 | 5/6 |
| 8 | 161.86 | 58.28 | 297 | 30/30 | 6/6 |
| 6 | 137.93 | 42.95 | 297 | 30/30 | 6/6 |
| 6 | 157.62 | 48.66 | 297 | 30/30 | 6/6 |
| 8 | 178.76 | 62.36 | 297 | 30/30 | 6/6 |

2 回平均で 8 個は 170.31 秒、6 個は 147.78 秒（1.15 倍）。Expert 部分は 60.32 秒から 45.81 秒。6 個では 2 回とも 6 件の全文が一致した。台帳以外の正解率や全文一致は保証できない。単独生成の速度は今回の比較対象外。

## 生成時の Expert 選択

M1 Pro 32 GiB、UD-Q4_K_M 実重み、合成の日本語説明課題 1 件で 128 トークン生成。最初のトークンは入力処理で得る。残り 127 ステップ × 40 層の [標準設定の重み分布](route-mass.txt) から、各しきい値で残す個数の平均を推定した。近似を有効にすると途中からトークンや経路が変わるため、実行中の個数とは異なり得る。

| 残す重み | 推定個数 | base tok/s | qrox tok/s | qrox の Expert 中央値 ms/step | 先頭一致 |
|---:|---:|---:|---:|---:|---:|
| 90% | 7.06 | 6.09 | 9.76 | 46.24 | 22/128 |
| 80% | 5.96 | 8.74 | 11.44 | 30.81 | 18/128 |
| 100% | 8.00 | 8.51 | 9.79 | 48.37 | 128/128 |

[計測順の記録](decode-mass.jsonl)。各ペアで base → qrox の順に各 1 回。Expert は各ステップの EXPERT_ 演算の待機込み合計。重みの調整と ID マスクの合計は中央値 0.05 ms 前後。スワップ使用量が約 17 GiB あり、base 自体の速度が大きく変動した。各設定の速度差にはメモリ状態や生成内容の差も含まれる。先頭一致は同じペアの base との比較で、抽出正解率や AMD での速度は未測定。

対象は CPU の Qwen4exp で全入力位置に出力を要求する 1〜6 トークンのバッチ。短い入力や入力末尾がこの条件を満たす場合も対象になり得る。重みのログ出力は測定と分離する。

```bash
python3 smoke_cases.py >build/synthetic.json
common=("$model" build/synthetic.json --threads 4 --ctx 2048 --limit 128 --single-only --low-memory --runs 1)
QROX_ROUTE_MASS=1 QROX_TRACE=types python3 workload.py "${common[@]}" --modes qrox --out build/mass
python3 route_mass.py build/mass/qrox-0-1.log
for m in 90 80 100; do
  QROX_TRACE=types python3 workload.py "${common[@]}" --modes base qrox --decode-mass "$m" --out "build/adapt$m"
done
```

標準 qrox の 127 ステップの演算合計 12.814 秒のうち、Expert は 6.497 秒（50.7%）、Q8_ は 3.840 秒（30.0%）。他の演算時間が一定と仮定すると、Expert の時間をすべて取り除いても 12.814 / (12.814 − 6.497) ≈ 2.03 倍がこのプロファイルでの上限になる。これは M1 Pro の qrox に対する試算で、c7a の llama.cpp 比ではない。

再ビルド後、同じ条件で `--modes qrox` のみを 90%、95% の順に追加測定した。どちらもマスクと再正規化は生成 127 ステップの各 40 層に限定された。90% は 9.69 tok/s で初回の 90% と出力ハッシュが一致。95% は 9.13 tok/s で 128 トークンの SHA-256 は `f84e69ec78e84c65b0a70a97abeab83ccd7115c559f2e4ddfe931ad63025a91e`。標準とは異なった。追加測定は base を同時に走らせていないため 95% の先頭一致長は未計測。

## 通常の CPU 経路での PLE 再利用

M1 Pro 32 GiB、UD-Q4_K_M、6 スレッド、合成台帳 6 件。入力合計 5,041 トークン。各層の Expert 数は 8 のまま。標準は先の `route-k8` と `route-r8`。再利用は `--ple-reuse` を指定し、重みは再配置しない。`QROX_PLE_NATIVE` の 3 列は出力次元、入力列数、実際に計算した列数。key と value それぞれに同じ列数の削減があった。表の PLE 秒は 7 トークン以上のバッチの 2048×8192 と 2048×2048 の BF16 行列積の合計。全文一致は最初の標準実行と比べた。

```sh
python3 smoke_cases.py >build/synthetic.json
for ctx in 8192 2048; do
  limit=512
  if [ "$ctx" = 2048 ]; then limit=128; fi
  QROX_TRACE=types python3 workload.py "$MODEL" build/synthetic.json \
    --threads 6 --ctx "$ctx" --limit "$limit" --six-only --low-memory \
    --modes qrox --runs 1 --ple-reuse --out "build/ple-$ctx"
  python3 trace.py --prompt-batches "build/ple-$ctx/qrox-0-6.log"
done
```

[各実行の集計と回答ハッシュ](ple-native.jsonl)。標準の eligible と projected の 0 は計測なしを表す。

| ctx | 再利用 | 計算列 / 対象列 | PLE 秒 | 全体秒 | 抽出 | 全文一致 |
|---:|---|---:|---:|---:|---:|---:|
| 2048 | 無効 | — | 18.23 | 161.86 | 30/30 | 6/6 |
| 2048 | 無効 | — | 18.13 | 178.76 | 30/30 | 6/6 |
| 8192 | 有効 | 2129 / 5033 | 7.63 | 159.47 | 30/30 | 6/6 |
| 2048 | 有効 | 2394 / 5021 | 8.28 | 142.65 | 30/30 | 6/6 |

ctx 2048 では標準 2 回の平均に対し PLE が約 2.20 倍、全体は約 1.19 倍。再利用は各 1 回、全体のスワップ使用量は約 16 GiB。実行時期やバッチ構成も違い、全体の差のすべてをこの変更には帰属できない。いずれも生成合計 297 トークン。全列が同じ場合の 2 列へのパディングを追加する前の測定で、対象バッチの最小計算列数は 12 だった。実ユーザーの抽出課題と EC2 での速度は未検証。

### 入力処理の FFN 省略実験

M1 Pro 32 GiB、実モデル UD-Q4_K_M、合成問題。単独生成用の日本語説明課題で [各層の残差の変化](ffn-change.txt) を測り、相対 L2 が小さい 6 層を選んだ。入力 55 トークンのうち対象バッチは 51 トークン。診断ありの生成 128 トークンは診断追加前の 4 スレッドと同じハッシュだった。速度評価には診断を外し、別の台帳抽出 6 件を同時投入した。合計入力 5041 トークン。[集計と回答ハッシュ](ffn-six.jsonl) の matched は以前の route-k8 との全文一致数。

```sh
python3 smoke_cases.py >build/synthetic.json
QROX_FFN_PROFILE=1 python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 2048 --single-only --low-memory --modes qrox --runs 1 --out build/ffn-prof
python3 trace.py --ffn-change build/ffn-prof/qrox-0-1.log
run_six() {
    name=$1
    shift
    QROX_TRACE=types python3 workload.py "$model" build/synthetic.json --threads 6 --ctx 2048 --limit 128 --six-only --low-memory --modes qrox --runs 1 --ple-reuse --out "build/$name" "$@"
}
run_six ple-k4 --prompt-experts 4
run_six ffn-six --prompt-skip-ffn 8,27,28,29,30,33
run_six ffn-control
```

| PLE 再利用あり | 入力バッチの Expert 秒 | 入力バッチ全演算 秒 | 6 件完了 秒 | 生成数 | 抽出 | 全文一致 |
|---|---:|---:|---:|---:|---:|---:|
| 以前の 8 Expert | 62.25 | 126.54 | 142.65 | 297 | 30/30 | 6/6 |
| 4 Expert | 60.64 | 170.33 | 219.55 | 310 | 30/30 | 5/6 |
| 8 Expert、FFN 6 層省略 | 58.86 | 142.06 | 168.89 | 297 | 30/30 | 6/6 |
| 8 Expert、同ビルドの対照 | 86.12 | 153.73 | 174.44 | 297 | 30/30 | 6/6 |

入力バッチは trace.py の 7 トークン以上の集計で、生成との混在を含む。省略実験では 15 バッチ中 13 バッチで down が 40 回から 34 回に減り、残り 2 バッチは 40 回。全体で対照より 3.2% 短縮したが、各 1 回でマシン全体のスワップ使用量は約 16 GiB。同設定の以前の記録との差は今回の短縮幅より大きい。速度改善の再現性と他の入力での正解率は未確認。両近似とも既定では無効。

### 線形 Attention の 60 行列だけを再量子化

`requant_dense.py --scope linear` は 30 層の attn_qkv_gate と ssm_out を変換する。出力ヘッドと通常の Attention は元のまま。その他の選択肢は qkv（attn_qkv_gate のみ）、head（output.weight のみ）、body（output.weight 以外）、all（従来の既定）。いずれも変換対象は従来の 413 行列の範囲内。実モデルで今回検証したのは linear の Q4_0 と Q5_0。両方で再構築バイト照合に成功した。

```sh
python3 smoke_cases.py >build/synthetic.json
linear_run() {
    QROX_TRACE=types python3 workload.py "$model" build/synthetic.json --single-only --threads 4 --ctx 2048 --low-memory --runs 1 "$@"
}
for bits in 4 5; do
    dst=build/linear$bits
    python3 requant_dense.py "$model" "$dst" --scope linear --type "q${bits}_0"
    linear_run --modes base qrox --candidate-model "$dst"/*00001*.gguf --out "$dst-single"
    python3 trace.py --decode-steps 127 "$dst-single/qrox-0-1.log"
    python3 requant_dense.py "$model" "$dst" --scope linear --type "q${bits}_0" --verify-only
    if [ "$bits" = 4 ]; then linear_run --modes qrox --out build/linear-original; fi
done
```

M1 Pro、UD-Q4_K_M、合成の日本語説明課題、入力 55、生成 128。各 1 回。[計測値と生成トークンのハッシュ](linear-requant.jsonl)。QKV は gate 込み、出力投影は ssm_out と通常の attn_output の合計で語彙ヘッドは含めない。時間は生成の 127 ステップ合計。

| 実行順 | 単独 tok/s | 先頭一致 | QKV 秒 | 出力投影 秒 | Expert 秒 |
|---|---:|---:|---:|---:|---:|
| llama.cpp 元の重み | 9.490 | 128 | — | — | — |
| qrox linear Q4_0 | 9.939 | 18 | 0.849 | 0.385 | 7.172 |
| qrox 元の重み | 10.098 | 128 | 1.069 | 0.456 | 6.733 |
| llama.cpp 元の重み | 10.017 | 128 | — | — | — |
| qrox linear Q5_0 | 9.618 | 24 | 1.195 | 0.499 | 6.996 |

元の qrox のトークンハッシュは両方の llama.cpp と一致。Q4_0 は論理読み出しが 480 MiB/token 減り、Q5_0 は 360 MiB/token 減った。最初の 18 ステップは入力トークン列が揃い、QKV と出力投影の合計は元の 219.53 ms に対し Q4_0 が 173.50 ms、Q5_0 が 258.27 ms。内部状態や Expert の選択は既に変わり得る。全体では元の qrox を超えず、システムのスワップ使用量は約 16 GiB。先頭一致数は正解率を表さない。既定のモデルは変更しない。

## PLE 再利用と入力時の Expert 削減の併用

M1 Pro 32 GiB、UD-Q4_K_M 実モデル、合成台帳 6 件、入力合計 5,041 トークン。[各回の時間と回答ハッシュ](combined-ple.jsonl)。比較用の単独設定は過去の測定。下表は 2 回の平均で、Expert と PLE は入力を含むグラフの演算時間の合計。

| 入力設定 | 完了時間 1 回目 / 2 回目 (秒) | 平均 (秒) | Expert (秒) | PLE key + value (秒) |
|---|---:|---:|---:|---:|
| 8 個 | 161.86 / 178.76 | 170.31 | 60.32 | 18.18 |
| 6 個 | 137.93 / 157.62 | 147.78 | 45.81 | 17.84 |
| 6 個 + PLE 再利用 | 120.39 / 175.44 | 147.92 | 57.74 | 7.75 |

併用時は両回とも出力 297 トークン、30/30 正解、8 個の初回と全文ハッシュ 6/6 一致。近似を含むため他の入力では回答が変わり得る。2 回目はシステム全体でスワップ使用量が約 16 GiB、入力グラフの分割も異なった。PLE の投影時間は減ったが、6 個のみと比べた完了時間の短縮は確認できなかった。EC2 の速度や llama.cpp 比を示す測定ではない。

```sh
QROX_TRACE=types python3 workload.py "$model" build/synthetic.json --threads 6 --ctx 2048 --limit 128 --six-only --low-memory --modes qrox --runs 1 --ple-reuse --prompt-experts 6 --out build/six-ple-k6
```

## 6 件を同時に投入する実験

`--joint-six` は独立した 6 文書を配列にして一度に /completion に送る。論理バッチ上限の指定を 2048 から 8192 に引き上げ、物理バッチ上限は 512 のまま。サーバーが返す index で入力順に復元して採点する。全件の応答をまとめて受け取るため、個別の受信時刻と最終入力完了推定は記録しない。単独生成には影響しない。通常の 6 リクエストと一括投入は別々に集計する。

[実測と回答ハッシュ](joint-six.jsonl)。上の実験と同じ M1 Pro、実モデル UD-Q4_K_M、合成台帳、PLE 再利用、入力時 Expert 6 個の近似設定。個別投入は前回の 2 試行。一括投入は各 1 試行。すべて 5,041 入力、297 出力、30/30 正解、通常 8 個の初回と全文ハッシュ 6/6 一致。

| 投入 | チェックポイント | スロット開始時刻の幅 | 入力を含むグラフの演算合計 | 全件完了 |
|---|---|---:|---:|---:|
| 個別 1 | 有効 | 33 µs | 107.30 秒 | 120.39 秒 |
| 個別 2 | 有効 | 15.61 秒 | 142.18 秒 | 175.44 秒 |
| 一括 | 有効 | 29 µs | 209.31 秒 | 234.65 秒 |
| 一括 | 無効 | 27 µs | 180.39 秒 | 192.94 秒 |

開始時刻の幅はサーバー側のスロット起動ログの差。各文書の入力処理の完了差は表さない。一括で開始は揃ったが、完了時間は改善しなかった。チェックポイントなしでも先頭 2 グラフに計 89.08 秒を費やし、その後は同じ 510 列でも約 9 秒のグラフがあった。投入方法と論理バッチ上限を同時に変えており、メモリ状態も揃っていないため、個々の要因の効果は分離できない。既定は個別投入を維持。

```sh
QROX_TRACE=types python3 workload.py "$model" build/synthetic.json --threads 6 --ctx 2048 --limit 128 --six-only --low-memory --modes qrox --runs 1 --ple-reuse --prompt-experts 6 --joint-six --no-checkpoints --out build/joint-nc
python3 trace.py --six-launch build/joint-nc/qrox-0-6.log
```

### プロセス単位の読み込みと入力バッチ上限

M1 Pro 32 GiB、実モデル UD-Q4_K_M、合成台帳 6 件。上の一括投入、チェックポイント無効、PLE 再利用、入力時の近似ルーティング 6 Expert。入力 5041、出力 297 トークン。全 4 回とも 30/30 正解で、8 Expert の比較用出力と 6 件の全文ハッシュが一致した。[実行別の結果](io.jsonl) と [グラフ別のカウンタ](io-graphs.txt) を参照。入力を含むグラフは B7+ とし、サーバー起動時のグラフ 0 を除外。GB は十進。

| 実行順 | 上限 | 先読み呼び出し | 入力中の読み込み GB | 入力中の Expert 秒 | 入力中の PLE 投影 秒 | 入力グラフ 秒 | 6 件完了 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| io-control | 512 | 0 | 12.53 | 48.36 | 7.47 | 114.74 | 131.68 |
| io-read | 512 | 0 | 12.06 | 45.21 | 7.27 | 106.81 | 121.25 |
| io-mapped | 512 | 1160 | 132.30 | 143.51 | 7.41 | 216.06 | 228.69 |
| io-1024 | 1024 | 0 | 12.82 | 45.84 | 5.97 | 107.58 | 119.52 |

io-read は試作時のバッファ型判定で CPU_Mapped が対象外になり、先読みが一度も発行されなかった。修正した io-mapped では失敗 0 件でも読み込みが急増。先読みは既定で無効。バッチ上限を倍にすると PLE の投影は短くなったが、入力時間の差は対照 2 回のばらつきより小さい。OS キャッシュ状態は固定していない。AMD の速度や、利用者の実際の長文 6 件の処理時間は推定できない。

```sh
for cfg in 512:0 512:1 1024:0; do
  out="build/io-${cfg%:*}-${cfg#*:}"
  QROX_READAHEAD="${cfg#*:}" python3 workload.py "$model" build/synthetic.json \
    --threads 6 --ctx 2048 --limit 128 --six-only --low-memory --modes qrox --runs 1 \
    --ple-reuse --prompt-experts 6 --joint-six --no-checkpoints --trace-io \
    --ubatch "${cfg%:*}" --out "$out"
  python3 trace.py --io "$out/qrox-0-6.log"
done
```

### 層ごとに入力時の Expert 数を変えた結果

M1 Pro 32 GiB、UD-Q4_K_M、6 スレッド、台帳 6 件計 5041 トークン、入力上限 512。前節と同じ一括投入、PLE 再利用、チェックポイントと先読みは無効。[別の日本語説明課題での残差変化](ffn-change.txt) から 2 種類の設定を作った。[実行順の測定値と出力ハッシュ](layer-plan.jsonl) の B7+ は入力を含むグラフの集計。全文は 8 Expert の比較用出力と照合した。

| 設定 | 入力中の読み込み GB | 入力中の Expert 秒 | 入力グラフ 秒 | 6 件完了 秒 | 出力トークン | 正解 | 全文一致 |
|---|---:|---:|---:|---:|---:|---:|---:|
| aggressive | 14.60 | 40.63 | 111.49 | 168.10 | 460 | 10/30 | 1/6 |
| 一律 6 | 24.84 | 75.23 | 212.87 | 242.24 | 297 | 30/30 | 6/6 |
| balanced | 13.52 | 42.48 | 138.62 | 156.87 | 288 | 30/30 | 5/6 |

初回の aggressive は CLI 追加前に QROX_PROMPT_PLAN で直接指定した。グラフ構築ログから両設定とも幅 510 の層 0〜38 の選択数を照合した。最終層は 8 のまま。一律 6 の今回の対照は前節の 121.25〜131.68 秒よりかなり遅く、読み込みも約 2 倍に増えた。各 1 回のため balanced で全体が速くなったとは判断できない。aggressive では出力が長くなり、精度が低下した。いずれも既定には採用しない。
