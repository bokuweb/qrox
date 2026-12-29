# 6系列 × 12位置の語彙層を1回で走査する

`QROX_VERIFY72=1` は `--generate6` で `QROX_SIX12=1` により全系列が12位置まで延長されたときだけ効く。単独生成で `QROX_DRAFT72=1` を使う場合も `QROX_VERIFY72=1` で一括走査に切り替わる。既定の2分割は前半で候補が外れれば後半を省ける。

従来は3系列分の36位置を採点した後、残り3系列のために同じ語彙重みをもう一度走査した。新経路は語彙を行単位で分割し、各タイルを12組の6列積で共有する。全語彙の採点と各位置の積和順序を維持する。通常の Q8_0 では 248320 行 × 64 ブロック × 34 バイトの範囲を1回分まとめられる。これはキャッシュ再利用の機会で、実際のDRAM転送量は未測定。入力バッファは36位置分の76.5 KiB増える。

## 合成ベンチ

4スレッド、乱数の Q8_0 重みと入力で、36位置を2回と72位置を1回の勝者IDを毎回全列照合した。順番を交互に8組計測し、初回を除く7組の中央値を使用する。stream は AVX-512 VNNI を含む対応ビルドのみ。

```sh
export RUSTFLAGS="-C target-cpu=native" QROX_PROFILE_VERIFY72=1
cargo test --release --locked --bin qrox profile_direct_verification -- --ignored --nocapture
QROX_PROFILE_STREAM=1 cargo test --release --locked --bin qrox profile_direct_verification -- --ignored --nocapture
```

[AMD EPYC 9V45 の実行記録](https://github.com/bokuweb/qrox/actions/runs/52420496350)。表の各列は独立に3回の中央値を取った。倍率は各回の従来時間を新時間で割ったもの。全72位置で選択IDが一致した。

|カーネル|行数|36位置 × 2 (ms)|72位置 (ms)|倍率|
|---|---:|---:|---:|---:|
|packed|64|358.337|348.925|1.027×|
|packed|48|352.017|341.328|1.025×|
|packed|96|348.224|342.208|1.017×|
|stream|64|223.376|205.176|1.090×|
|stream|48|220.395|201.814|1.092×|
|stream|96|220.814|202.414|1.096×|

測定は語彙層のみ。モデルの他の層、候補の生成、検証の成功率は含まない。M1 Pro の合成測定は他のビルドと重なり、行数ごとに0.822〜1.259倍に振れたため採用判断には使わなかった。

## 実モデルの比較手順

[転記用の合成入力](m1-qwen4/online-example.md)を使用する。ログの `long_attempts` が正であること、4回とも全系列で生成IDが一致することを確認する。対応する x86 ビルドでは `QROX_VERIFY36=stream` に変更できる。

```sh
unset QROX_DFLASH
QROX_THREADS=4,4,4,4 QROX_TRACE_ROUTES=1 QROX_PREDICT=29 \
QROX_MMAP_Q8=1 QROX_TEMPLATE_ONLY=1 QROX_EXAMPLE_ONLINE=1 \
QROX_VERIFY36=1 QROX_FFN36=1 QROX_SIX12=1 QROX_VERIFY72=0,1,1,0 \
target/release/qrox "$QROX_FIRST_SHARD" --generate6 build/variable-six.ids
```

## 単独生成での早期終了

`QROX_VERIFY_PROBE=1` は、単独生成で12〜36位置（6の倍数）、または一括走査の72位置を検証する際に使える。対象は先頭から最大36位置までで、最後の6位置は除く。対象にIDが3072未満の候補があれば先頭3072語だけを採点する。候補がその範囲で負けた最初の位置を含む6位置単位の区間まで、全248320語を採点し直す。先頭2位置のどちらかで負けたときは2位置だけを採点し直す。全語彙で不一致を確認できた場合のみ、そこで確定して後続位置の語彙計算を省く。確認できなければ従来の全位置検証に戻る。Transformer本体の計算は既に終わっている。

`probe_saved_positions` は省いた全語彙計算の位置数。`probe_fallback` は短縮した全語彙走査で不一致が確認できず再実行した回数。候補がすべて当たる場合は事前採点の分だけ仕事が増えるため既定では無効。

```sh
export RUSTFLAGS="-C target-cpu=native" QROX_PROFILE_PROBE=1
cargo test --release --locked --bin qrox profile_direct_verification -- --ignored --nocapture
QROX_PROFILE_STREAM=1 cargo test --release --locked --bin qrox profile_direct_verification -- --ignored --nocapture
```

[AMD EPYC 9V45、4スレッドの合成測定](https://github.com/bokuweb/qrox/actions/runs/52422865562)。36位置のうち35個が候補。乱数重みの先頭3072語のスケールを大きくし、全位置の勝者がその中に入るようにした。1件だけ候補を変更する場合と全候補一致を比較した。交互に8組走らせて初回を除いた7組の中央値。採点した全位置の勝者IDは通常の36位置検証と一致した。

|方式|最初の不一致|通常 ms|事前採点あり ms|倍率|
|---|---|---:|---:|---:|
|raw|1番目|127.535|27.843|4.581|
|raw|14番目|128.392|69.204|1.855|
|raw|なし|129.179|131.397|0.983|
|stream|1番目|79.732|27.611|2.888|
|stream|14番目|79.750|47.973|1.662|
|stream|なし|79.728|80.838|0.986|

語彙層のみの比較で、実際の日本語入力でどれだけ候補の不一致を検知できるかは未測定。6並列や実モデル生成全体、llama.cpp比の倍率には換算できない。

### 候補IDを集める方式

`QROX_VERIFY_PROBE=compact` は、通常配置では先頭128語と、先読み中に現れる全候補の重みを連続した領域にコピーして採点する。重複は除き、同点の優先順位を保つためID順に並べる。36位置では最大163語（Q8_0の重み346.375 KiB）、72位置では最大199語（422.875 KiB）。全語彙による確認と復帰は同じ。正しい次トークンがこの集合にないと不一致を見逃し得るが、その場合も通常の検証まで実行する。

再現には上の合成測定の環境変数に `QROX_PROFILE_COMPACT=1` を加える。勝者をID 100000〜103071に限定し、誤候補を置いた位置の正解IDを後続の35番目に入れて集合内に競合があるケースを作る。実際の日本語でこの条件が何割成立するかを示す測定ではない。

実モデルでは以下の順で切り替え、全出力ID、生成時間、短縮できた位置数を比較する。

```sh
unset QROX_DFLASH
QROX_MMAP_Q8=1 QROX_THREADS=4,4,4,4 QROX_PREDICT=79 \
QROX_EXAMPLE=1 QROX_RECORDS=1 QROX_DRAFT_ADAPTIVE=1 \
QROX_DRAFT72=1 QROX_VERIFY72=1 QROX_VERIFY_PROBE=0,compact,compact,0 \
target/release/qrox "$QROX_FIRST_SHARD" --generate profiles/m1-qwen4/parcel-long.ids
```

[AMD EPYC 9V45、4スレッドの compact 合成測定](https://github.com/bokuweb/qrox/actions/runs/52423283503)。上記と同じ交互8組、初回除外の中央値。採点した全位置で通常版と勝者IDが一致した。低ID版とは候補と重みが異なるため、各行の通常版と比較する。

|方式|最初の不一致|通常 ms|compact ms|倍率|
|---|---|---:|---:|---:|
|raw|1番目|128.737|25.977|4.956|
|raw|14番目|135.163|70.685|1.912|
|raw|なし|130.590|130.577|1.000|
|stream|1番目|81.144|27.060|2.999|
|stream|14番目|80.998|47.547|1.704|
|stream|なし|81.194|81.647|0.994|

## 再配置した語彙重みを使う場合

AVX-512 VNNI 向けの `QROX_HEAD_PANEL6=1` と `QROX_VERIFY_PROBE=compact` を併用すると、先頭128語と候補IDを含む16行単位のパネルを直接採点する。36位置で最大43パネル（688語）、72位置で最大79パネル（1264語）。元の Q8_0 行列を解放した後も使える。重みの複製は不要で、従来の再配置に対する追加の常駐メモリ削減はない。通常配置より多くの語を比較するため、早期終了の判断は変わり得る。事前採点だけで出力IDを決めることはない。

`QROX_VERIFY_PROBE=1` では先頭3072語の192パネルを使う。いずれの方式も6位置ずつ事前採点し、不一致の兆候が出た時点で全語彙の確認に移る。本体40層の計算はこの段階では既に完了している。6並列の生成と入力処理には適用しない。

[GitHub Actions / Xeon Platinum 8573C](https://github.com/bokuweb/qrox/actions/runs/52429136693) での合成測定。248320語 × 2048次元、4スレッド、36位置で35個の先読み候補を検証。通常の全走査と compact を交互に8回ずつ実行し、初回を除く7回の中央値を示す。再配置の時間は除外。各セルは全走査 → 事前採点込みの時間（ms）。

| 重みと計算方式 | 1番目で外れ | 14番目で外れ | 全候補一致 |
| --- | ---: | ---: | ---: |
| 16行パネル | 113.802 → 24.179 | 113.938 → 64.249 | 113.662 → 113.767 |
| 通常配置、stream | 122.651 → 23.783 | 122.678 → 66.427 | 122.894 → 123.350 |
| 通常配置、非stream | 187.566 → 23.901 | 186.744 → 94.848 | 186.978 → 187.101 |

[同型の Xeon 8573C で再測定](https://github.com/bokuweb/qrox/actions/runs/52429435323)すると、16行パネルは1番目で外れる場合に136.066 → 24.469 ms、14番目では134.159 → 74.079 ms、全候補一致では135.104 → 135.359 ms。基準時間は変動したが、早く外れる場合ほど短縮幅が大きい傾向は再現した。

正解IDが100000〜103071に入るよう合成し、外れるケースでは正解IDを後続候補にも含めて事前採点で必ず検出できるようにした。全走査の先頭2、18、36位置とそれぞれID一致を確認。実際の検出率や生成全体での速度比は測っていない。比較対象は同じ qrox の事前採点なし。

実モデルでは `QROX_DRAFT_TRACE=1` を指定すると、先読みを延長した単独生成で `extended_calls`（検証回数）、`extended_positions`（短縮前の合計位置数）、`extended_head_ms`（事前採点、全語彙の確認、必要時の再実行と確定を含む合計）、`probe_ms`（そのうち事前採点のみ）を表示する。入力の量子化は計時に含めない。事前採点なしでも記録するため、同じ入力・出力IDで有効時と比較できる。

## 単独生成の6位置検証

通常の先読み5候補にも `QROX_VERIFY_PROBE=compact` を適用できる。単独の `--generate` でタイル化した語彙層を使う場合が対象。6並列の測定とは別。先頭か2番目の不一致を少数の語彙から予測し、先頭2位置を全語彙で照合する。不一致を確認できたときだけ残り4位置の採点を省く。予測が外れた場合は6位置を再計算する。既に FFN を2位置に絞った場合は `QROX_DRAFT_HEAD2=1` が優先される。既定では事前採点は無効。

合成 Q8_0（248320行 × 2048列）、4スレッド。各セルは同じ qrox の通常処理 → compact の中央値（ms）。各方式を交互に先に実行し、10組のうち最初の1組を除外。入力の量子化後からID選択までを測り、各回で通常処理の対応位置とID一致を確認した。不一致の条件では正解IDを5番目の候補に置き、確実に検出できるようにした。

| 環境と重み配置 | 1番目で外れ | 2番目で外れ | 全5候補一致 |
| --- | ---: | ---: | ---: |
| M1 Pro 通常配置 | 11.780 → 5.402 | 11.633 → 5.491 | 11.848 → 11.963 |
| [EPYC 9V74](https://github.com/bokuweb/qrox/actions/runs/52433493036) 通常配置 | 30.210 → 15.356 | 30.181 → 15.359 | 30.197 → 30.171 |
| 同上 16行パネル | 27.035 → 18.132 | 26.761 → 18.454 | 27.143 → 26.929 |

[過去の M1 Pro の短文反復](m1-qwen4/dflash.md#検証に必要な先頭2位置だけを採点する)で、既に2位置に絞られた28回を除いた34回はすべて先頭で外れた。合計14866.67 ms のうち target_ms が12710.73 ms（85.5%）、logits_ms が796.13 ms（5.36%）。この区間では仮に logits_ms を半減できても時間短縮は約2.7%にとどまる。初回の読み込み等の影響を含み、今回の変更後の実モデル速度や検出率を示すものではない。

実モデルでは `QROX_DRAFT_TRACE=1` で、対象回数 `probe6_calls`、省略位置数 `probe6_saved_positions`、再計算回数 `probe6_fallback`、事前採点時間 `probe6_ms`、混合・量子化を含む語彙層の合計時間 `probe6_head_ms` を確認できる。

合成測定の再現コマンド（x86 の CI では追加で `RUSTFLAGS="-C target-cpu=native"` を設定）。

```sh
QROX_PROFILE_PROBE6=1 QROX_PROFILE_PROBE=1 QROX_PROFILE_COMPACT=1 \
  cargo test --locked --release --bin qrox -- probe_ trimmed_head_matches_six \
  profile_direct_verification --nocapture --include-ignored --test-threads=1
```
