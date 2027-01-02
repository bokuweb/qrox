# Qwen4 UD-Q6_K single-stream CPU checks

M1 Pro, 32 GiB, four CPU threads, external SSD. Both GGUF shards
from unsloth/Qwen4-35B-A3B-GGUF at
`3260a77d6f04ad2a5b227b1915b6a1d148140fad` were SHA-256 checked.
Use layer 40 of the same file as the MTP drafter, a two-bit proposal
shortlist and the unchanged target head. Greedy decoding throughout.
Rates here count 63 timed decode steps after the first of 64 outputs.
These runs cannot establish an EPYC throughput ratio.

## Fixed depth

Before enabling the end-of-request optimization, warm up once with
[story.ids](story.ids) (9 prompt IDs), then launch a fresh process for
each row in order. All outputs matched the Rust greedy reference exactly.
The warmup ran at 6.32 tok/s with 90,984 major faults.

| Draft depth | tok/s | Major faults | Accepted / proposed | Draft ms | Target ms | Logits ms | Recovery ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Off | 12.60 | 2350 | | | | | |
| 1 | 12.22 | 10511 | 25/34 | 400 | 3849 | 613 | 15 |
| 2 | 11.83 | 11352 | 34/52 | 393 | 4180 | 447 | 31 |
| 2 | 13.85 | 212 | 34/52 | 314 | 3524 | 461 | 29 |
| 1 | 12.51 | 83 | 25/34 | 219 | 3808 | 621 | 19 |
| Off | 10.75 | 6566 | | | | | |

The draft column uses `mtp_draft_ms` and excludes context catch-up.
The last four or three steps used ordinary decode at depths one and two
respectively. Target verification dominates. The spread in page faults
makes a claim based on the best rate unreliable.

## Varying depth

Run from the repository root with a native release build and clean
environment. Set MODEL to the first shard.

```sh
export QROX_THREADS=4 QROX_PREDICT=64
bash benches/mtp_depth.sh "$MODEL" profiles/m1-qwen4/story.ids
QROX_COMPARE_TAIL_PAUSE=1 bash benches/mtp_depth.sh "$MODEL" profiles/m1-qwen4/story.ids
```

The first command warms once then runs depths 0, 1, 2, 5 and the reverse
in one process. It enables live prefixes and end handling. Depth 5 uses
40% first-token and 80% cumulative shortlist confidence thresholds.
All nine story outputs matched. Depth 1 accepted 27/36, depth 2 accepted
36/54, and the confidence policy accepted 30/34 across 29 verification
passes with three bypasses. It discarded 19 scored tails before verification.
These are different sets of proposals. Acceptance alone cannot rank them.

The second command compares the confidence policy with and without
`QROX_MTP_TAIL_PAUSE=1` in ABBA BAAB order after one greedy reference.
After two discarded second guesses it skips two opportunities to extend
the chain. History copies retain priority. The feature is opt-in and
only active with a nonzero prefix threshold. With `QROX_DRAFT_TRACE=1`,
`mtp_depth` groups the costs by actual proposal count, excluding padded
positions. Per-depth times exclude bypasses and ordinary decode. Use
the full decode timer for speed comparisons.

Two story comparisons (median of four trials per setting) yielded:

| Run | Draft ms off → on | Decode tok/s off → on |
|---|---:|---:|
| 1 | 242.58 → 215.18 | 19.91 → 20.13 |
| 2 | 330.64 → 285.25 | 16.36 → 16.21 |

Both passed the 64-ID greedy check. Pausing avoided six extensions but
lost one accepted guess (30 → 29) and needed one extra draft call.
The draft savings did not give a repeatable end-to-end gain. Keep off.

On [parcel.ids](parcel.ids), 97 input IDs, the greedy, depth-2 and
confidence-limited depth-5 outputs also matched for 64 IDs. The latter
two accepted 42/42 and 52/52. Verification calls fell from 21 to 11,
but their total target time was 16.64 and 17.07 s respectively. This
was a single pass with swap pressure and concurrent compilation.
Use it for acceptance and correctness checks only.

## Reference mismatch

CPU llama-server 525dba5, four threads, one slot, context 512, GPU off,
`--no-repack --no-warmup`. Default repacking was stopped during startup
under heavy swap pressure. Three uncached /completion calls using the
same story ID array, greedy sampling, seed 42, ignore_eos and return_tokens
gave 5.50, 14.96 and 15.64 tok/s. All three agreed with the Rust path
for six IDs and differed on the seventh. No speedup at equal quality
can be inferred from this comparison.

Replaying the common prefix in one prefill reproduced the difference.
Append the six IDs `303 6535 11 1017 557 264` to the story input on a
single line. Use the [residual reference procedure](blood-quant.md)
with repacking off. The reference ranked 3777 (18.308361) above 1546
(17.894703). Rust selected 1546 with either grouped or ungrouped input.
Final residual relative L2 was 6.82% by default and 6.11% with
`QROX_Q8_EVEN=1`. Neither change fixed the mismatch. The first layer
had relative error 0.00000032, rising to 0.01082 at zero-based layer 2
and 0.04667 at layer 11. This test does not identify the root cause.

## DFlash2

With the real drafter, `QROX_COMPARE_DFLASH_TRIM=1` and
[the DFlash bench](../../benches/dflash_single.sh), both six-trial
story runs passed the Rust greedy check. Trimming reduced target
positions from 150 to 75 but raised verification calls from 25 to 32
for 58 committed tokens. In the repeat run, plain measured 11.59 and
12.09 tok/s, rejection-only 4.89 and 8.60, and trim 10.94 and 13.29.
The first run drifted from 1.59 to 19.22 tok/s between greedy controls.
There is no stable advantage over ordinary Rust decode in these tests.

## Flash Attention 入力精度の比較

同じ story.ids の先頭9 ID と標準版の生成先頭6 ID を連結して再入力した。
標準版の7個目は3777、次点1546。qrox の通常経路では1546だった。
`benches/llama-residual.c` と qrox 双方に `QROX_ISOLATE_LAYERS=1` を設定し、
標準版の各層の残差を全位置で記録して次層の入力に使った。
単一タイルの短い入力、単独、`QROX_REFERENCE` 指定、`QROX_PREDICT=1` 専用。
最後の層で標準版が省略した位置はゼロ埋めし、評価は最後の位置のみ。
この診断の出力は生成性能・精度の集計から除外する。

各層単独の相対 L2 誤差が最大だったのは23層目 (0始まり、0.00439)。
以前の KV 型の比較は保存済みの残差とログの対応が不明なため撤回。
`QROX_QSA_FLASH_INPUTS=1` は qrox の正規化・回転後の Q/K と V を
半精度へ丸め、保持と集計は引き続き F32 で行う。通常の累積誤差は
最終層で 0.06822 → 0.06480。23層単独では 0.00566 に増えた。
既定値は変更しない。

残差注入を無効にして story.ids から64個を greedy 生成。
半精度入力では通常、MTP 1段ともに標準版の64 IDと全て一致した。
MTP は2回とも35回中27回採択。1入力での結果であり、他の入力や
AMD での一致は未確認。4スレッド、後半の major fault がゼロの回でも
平均 CPU 使用は0.65 / 0.73コア相当、通常4.17、MTP 4.55 tok/s。
同居処理の影響が大きく、速度の判定には使わない。

### 同一プロセスでの再測定

`story-q6-greedy.ids` は上記の CPU llama-server 3回で一致した出力。
他の環境や入力に対する期待値には使わない。

```sh
QROX_THREADS=4 QROX_PREDICT=64 QROX_QSA_FLASH_INPUTS=1 \
QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy.ids \
bash benches/mtp_depth.sh "$MODEL" profiles/m1-qwen4/story.ids
```

2巡ともウォームアップを含む9試行がそれぞれ標準版の64 IDと一致。
1巡目は固定2段で major fault が36,043回あり、12.18 / 19.00 tok/s。
次表は全試行で major fault がゼロだった2巡目。時間は往復平均 ms。
下書きは mtp_draft_ms、本体は mtp_target_ms。通常生成との倍率は
同じプロセスの qrox 同士で計算した。

|MTP|往路 tok/s|復路 tok/s|通常比|下書き|本体|出力層|復元|
|---|---:|---:|---:|---:|---:|---:|---:|
|なし|20.020|20.034|1.000| | | | |
|1段|20.644|20.934|1.038|151|2245|557|11|
|2段|18.731|18.797|0.937|232|2564|460|33|
|最大5段、40% / 80%|21.561|21.502|1.075|229|2007|461|8|

可変設定で実際に検証したのは1段23回、2段5回、3段1回。
採択はそれぞれ17/23、10/10、3/3。固定2段の33/58よりも
本体の検証と棄却時の復元が短くなった。

同じコマンドに `QROX_COMPARE_PREFIX_PCT=1` を追加し、最初の閾値を
40%に固定して累積閾値を80、60、70、90%の順と逆順で測定。
各平均は21.20、21.20、21.24、21.28 tok/s。60%では呼び出しが
32回から31回に減るが下書きと復元が増える。差は小さく既定値は維持。
再試行の各平均は21.73、21.42、21.23、21.68 tok/s。両巡とも全ID一致。

### Apple Silicon の出力層で未使用列を省略

上記の story、4スレッド、64生成、最大5段、閾値40/80%。
同じコマンドに `QROX_COMPARE_HEAD_COLUMNS=1` を追加すると、早期棄却を切り、
6列固定と必要列のみの比較を ABBA BAAB で実行できる。
両設定とも標準版の全64 IDと一致。最初の比較は各4回平均で
21.32 → 22.79 tok/s、語彙460.50 → 187.76 ms。
再計測は先頭ペアにページフォルトがあったため、残る3ペアで
21.52 → 23.87 tok/s。macOS arm64 の MTP で既定化した。
`QROX_DRAFT_HEAD_COLUMNS=0` で従来設定に戻る。AMD VNNI は既に有効。

既定値変更後の往復試行は通常19.61/19.72、1段22.06/23.70、
2段17.99/20.86、可変22.93/22.29 tok/s。往路の1・2段はページフォルトあり。
全試行で標準版と同一ID。速度比較の相手は同じRust実装。

### story を256生成まで延長した場合

同じ9入力、M1 Pro CPU 4スレッド。先に標準 llama-server
（-ngl 0 --no-repack -t 4 -tb 4 -np 1 -c 512、greedy、ignore_eos、
cache_prompt=false）、次にRust実装（QROX_QSA_FLASH_INPUTS=1）。
別プロセスで実行。各初回はそれぞれ7.21、12.80 tok/sで集計外。
Rustの測定順は通常→1段→可変→可変→1段→通常。

| 実装 | tok/s 2回 | 平均 | 初回除外後のメジャーページフォルト |
|---|---|---:|---|
| llama.cpp | 15.94 / 16.09 | 16.01 | 未集計 |
| qrox 通常 | 17.47 / 19.50 | 18.49 | 9624 / 28 |
| qrox MTP 1段 | 22.18 / 20.62 | 21.40 | 80 / 13 |
| qrox MTP 40/80% | 21.40 / 22.37 | 21.89 | 6336 / 349 |

1段は149回、106トークン採択。可変は135回、120トークン採択。
可変2回目の内訳は下書き981、本体8989、語彙832、復元66 ms。
標準3回は相互に全ID一致、Rust7回も相互に全ID一致。
標準とRustは72番目で分岐（321 と 13）。別途標準を72生成で
再実行し同じ列を確認。最終位置の上位2件の対数確率差は0.206。
QROX_Q8_EVEN=1 併用の通常生成では81番目で分岐。
出力とページフォルトが違うため、同一出力での高速化判定には使わない。

QROX_Q8_EVEN=1 の偶数丸めをNEON化。上記256生成は同設定の
スカラー版と全ID一致。32要素あたりスカラー10.12 / 10.62 ns、
NEON 8.33 / 6.66 ns。単体測定であり、生成速度比ではない。

### 既存の回答から修正版を生成する場合

`04f30cc`。上と同じ story 9入力、256出力、4スレッド、
`QROX_QSA_FLASH_INPUTS=1`。次の測定は手元に前回の回答がある場合の
decode のみ。前回の生成費用は含まない。各条件の初回を除外。

| 下書き | 検証 | tok/s |
|---|---|---|
| 同じRust出力 | 6位置 | 36.83 / 36.40 |
| 同じRust出力 | 自動で最大36位置 | 34.57 / 35.57 |
| 3か所編集 | 6位置 | 33.58 / 32.99 |
| 3か所編集 | 自動で最大36位置 | 31.83 / 31.72 |
| 3か所編集 | 6位置、候補なしでMTP | 34.10 / 34.29 |
| 全要素42 | 同上 | 20.60 / 22.54 |
| 別途生成した標準llama.cppの回答 | 同上 | 23.41 / 22.44 |

編集は元の0始まり30の前に3 IDを挿入、90〜93を削除、170を置換。
編集後の6位置では191/195採択、最終試行の復元9.39 ms。
全要素42の場合はMTP 104/146採択、最終試行で提案585、検証9509、
語彙847、復元56 ms。標準版を下書きにした場合、MTPは68/100採択。
固定36位置の追加試行を含む23試行でRust通常生成の256 IDと一致。
72番目以降は標準版とは異なる。汎用生成の速度向上や精度の証明には使えない。

`QROX_LOOKUP=1 QROX_PRIOR_IDS=previous.ids` を単独の `--generate` に付ける。
ファイルは前回の出力のみ、空白区切りのIDを1行。下書きの候補は
必ず本体で検証。MTP併用時は `QROX_MTP="$model" QROX_MTP_COARSE=2 QROX_MTP_DRAFT=1`。
簡易再現用の `bash benches/prior.sh "$model" prompt.ids` は生成数に比例した位置で
人工的に編集する。完全一致する下書きは上限を調べるための診断用。

#### 再同期するときの誤採択候補を減らす

先頭5候補のうち採択が3未満の下書き検証が2回続いたら、
再同期に必要な一致長を4から8に延長。3以上採択で4に戻す。
MTP併用で標準版の回答を与えた場合、下書き検証は18回から14回、
MTPは100回から104回。合計の採択数は132を保ち、候補数は190から174。
ウォーム時24.14 / 24.36 tok/s。編集3か所では候補・採択数に変化なし、
33.92 / 31.76 tok/s。変更後の全6試行でRust通常生成と全ID一致。
測定順序やページフォルトの差があるため、速度差は参考値。

### 4スレッドでのExpertの分割

M1 Pro、UD-Q6_K、story.ids 9入力、64出力、MTP 1候補、2ビット検索。
`QROX_QSA_FLASH_INPUTS=1`、全層で実際の位置数に合わせて計算。
A は分割なし、B は `QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4`。
各プロセス3試行の初回を除外。全24試行で標準版の64 IDと一致、27/35採択。
時間はウォーム時の累積msの平均。

| 順序 | 方式 | tok/s | ドラフト | 本体検証 | 語彙出力 | 復元 |
|---|---|---:|---:|---:|---:|---:|
| ABBA | A | 22.756 | 146 | 2347 | 210 | 11.3 |
| ABBA | B | 24.346 | 138 | 2176 | 199 | 10.9 |
| BAAB | A | 22.450 | 150 | 2371 | 212 | 13.6 |
| BAAB | B | 23.489 | 145 | 2255 | 205 | 12.8 |

平均22.60→23.92 tok/s。分割対象以外の時間にも差がある。
Mac arm64とAMD VNNIではQ6_K埋め込み、4スレッド、固定1候補、
2ビット検索、バックオフなしの場合に分割を自動選択。
`QROX_MTP_SPLIT=0` で解除できる。32スレッドには適用しない。

同じ入力を256出力まで伸ばし、QSAのキー・値の共有を
なし、キー、値、両方の順と逆順で比較した。2回平均で順に
23.21、22.80、23.02、22.97 tok/s。初回ウォームアップを含む9試行で
Rust基準と256 ID一致。標準版とは72トークン目に差があり、
長文での標準版との精度同等性は未確認。共有は既定にしない。

### 1a7bffd の自動分割と標準版の再比較

M1 Pro、CPU 4スレッド、UD-Q6_K、story.ids 9入力、greedy 64出力。
標準 llama-server 525dba5（-ngl 0 --no-repack --no-warmup -c 512 -np 1、
プロンプトキャッシュなし）→Rust CLI→Rust CLI→標準の順。
各プロセス3回、初回除外。全12回で story-q6-greedy.ids と一致。
初回応答やモデル読み込みを除く各実装の生成速度。HTTPの往復は含めない。

| 実装 | 1巡目 tok/s | 2巡目 tok/s | 平均 |
|---|---|---|---:|
| 標準 | 16.792 / 17.007 | 15.963 / 17.004 | 16.691 |
| Rust MTP | 21.303 / 20.564 | 23.486 / 24.161 | 22.379 |

速度比1.34倍。Rustの各回で27/35採択。平均ドラフト169 ms、本体検証2366 ms、
語彙210 ms、復元11 ms。集計対象4回のdecode中のmajor faultは3307、6、0、0。
Macでの単一短文の結果に限る。AMDでの参考倍率には使わない。

```sh
QROX_THREADS=4,4,4 QROX_PREDICT=64 QROX_MMAP_Q8=1 QROX_QSA_FLASH_INPUTS=1 \
QROX_MTP="$model" QROX_MTP_COARSE=2 QROX_MTP_DRAFT=1 QROX_MTP_END=1 \
QROX_PROFILE_GDN_PAIR=1 QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_REJECT_HEAD=0 \
QROX_LIVE_MIX=1 QROX_LIVE_COLUMNS=1 QROX_LIVE_GDN=1 QROX_LIVE_QSA=1 \
QROX_LIVE_ROUTER=1 QROX_LIVE_PLE=1 QROX_BORROW_PAIR=1 QROX_FUSE_GATE2=1 \
QROX_GDN_PREFIX=1 target/release/qrox "$model" --generate profiles/m1-qwen4/story.ids
```

別試行でQSAの値を逐次加算し、最大値更新時に累積値も正規化し直す方式を試作。
256出力で標準版との差は通常丸め・偶数丸めとも72番目から。QSA attention時間は
通常丸めの2回平均で907→959 ms。試作を外して再ビルドし、従来方式を維持した。

### Flash Attention の参照条件を固定した再検証

M1 Pro、4スレッド、KV は両方 F16、repack 無効。標準版で15位置をまとめて処理。
qrox の層別誤差はどちらも QROX_QSA_FLASH_INPUTS=1 で各層の入力を標準版に固定した。

|標準版の設定|1位 ID 3777|2位 ID 1546|23層 相対L2|39層 相対L2|
|---|---:|---:|---:|---:|
|auto (有効)|18.308361|17.894703|0.00566424|0.00258770|
|off|18.309231|18.033367|0.00407800|0.00137762|

標準版の残差は0始まりの11層から異なる。同じ設定での再取得はそれぞれバイト単位で一致。
この診断から長文の一致や速度は判断できない。新しい出力先に両条件を取得し、
ログと残差の組を SHA256SUMS で確認する。

```sh
p=profiles/m1-qwen4
{ cat "$p/story.ids"; cut -d' ' -f1-6 "$p/story-q6-greedy.ids"; } > replay.ids
benches/compare-residual.sh "$LLAMA_RESIDUAL" "$QROX" "$MODEL" replay.ids capture
(cd capture && shasum -c SHA256SUMS)
```

### 採点済み候補の検証と追加の下書きを別々に判断

M1 Pro、4スレッド、同じ9入力の単独生成。通常生成1回のあと ABBA BAAB の各4回の中央値。
初手40%、最大5候補、粗い語彙探索2ビット。2個目以降は累積確率が
`QROX_MTP_KEEP_PCT` 未満なら捨て、以上なら本体で検証する。
次の候補を作る条件は初手から `QROX_MTP_PREFIX_PCT` 以上。
KEEPの省略時は従来通りPREFIXと同じ値を使う。全候補を本体で照合する。

|64出力の比較|保持/延長 (%)|tok/s|呼出回数|検証前に破棄|下書き ms|本体検証 ms|logits ms|復元 ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|保持を変更 A|80/80|24.19|32|19|228|1972|182|8|
|保持を変更 B|40/80|22.45|31|8|219|2102|203|22|
|延長を変更 A|80/80|22.57|32|19|240|2153|178|8|
|延長を変更 B|80/95|24.20|33|11|192|2012|175|8|

両比較とも通常生成を含む全9回で標準版の64 IDと一致。
保持を緩めると検証と復元の負担が増えた。延長条件を厳しくすると下書きが短縮したが、
A側にはメジャーページフォルト1965件の回もあり、効果量は不確か。別プロセス間の行は直接比較しない。

```sh
p=profiles/m1-qwen4
for trial in 1 2; do
    QROX_QSA_FLASH_INPUTS=1 QROX_MTP_REJECT_HEAD=0 QROX_THREADS=4 QROX_PREDICT=64 \
    QROX_EXPECT_IDS="$p/story-q6-greedy.ids" QROX_COMPARE_KEEP_PCT=$trial \
    bash benches/mtp_depth.sh "$MODEL" "$p/story.ids"
done
```

同じ比較2を256出力で2セット実施（QROX_EXPECT_IDSを外す）。
いずれも同一プロセスのRust通常生成と全ID一致。初回は標準版と72個目で分岐するため標準版比には使わない。

|セット|保持/延長 (%)|tok/s|採択数|呼出回数|検証前に破棄|下書き ms|本体検証 ms|logits ms|復元 ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|初回、詳細計時あり|80/80|22.14|120|135|73|994|9099|807|64|
|初回、詳細計時あり|80/95|22.95|117|138|42|835|8853|790|61|
|再試験|80/80|22.85|120|135|73|986|8785|806|66|
|再試験|80/95|22.07|117|138|42|858|9241|809|62|

初回はGDNペアとExpertの詳細計時も有効。各セット先頭のAにメジャーページフォルトが集中。
95%は下書きの時間を両セットで短縮したが、採択数が3個減り、再試験では本体検証の増加が短縮分を超えた。
生成全体の改善は再現せず、既定値は変更しない。

`QROX_COMPARE_KEEP_PCT=3` は双方でExpertの行分割を有効化し、
1候補固定と最大5候補（初手40%、保持80%、延長95%）を比較する。
64出力で2セットとも全9回が標準版と一致。中央値は24.28対24.63、再測定は24.61対24.57 tok/s。
再測定は全8回メジャーページフォルトなし。本体検証は2147から1968 msに減ったが、
下書きは137から194 msに増え、初手を見送った3回の通常生成も約150 ms必要だった。
固定1候補を上回る安定した効果は確認できない。

### 初手を必ず検証して2候補目だけ選別

`QROX_COMPARE_KEEP_PCT=4` は分割ありの1候補固定と、初手0%、保持80%、延長95%、最大2候補を比較。
2候補側の単独設定は `QROX_MTP_DRAFT=2 QROX_MTP_FIRST_PCT=0 QROX_MTP_KEEP_PCT=80 QROX_MTP_PREFIX_PCT=95 QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4`。
同じstory.idsで標準版との比較も再実施。M1 Pro、CPU 4スレッド、9入力64出力、
greedy、プロンプトキャッシュ無効。標準版は上記のllama-server（repack無効）、
RustはCLIでGDNペアとExpertの詳細計時あり。ABBAの各プロセス3回中初回を除く4回ずつの生成速度平均。
起動と入力処理を含まない。12試行全てで64 IDが一致。

|実装|各回 tok/s|平均 tok/s|標準比|
|---|---|---:|---:|
|llama.cpp|16.73, 17.16, 17.00, 17.25|17.04|1.00|
|Rust 最大2候補|22.37, 23.68, 24.09, 24.13|23.57|1.38|

Rustのメジャーページフォルトは5512、177、0、0件。32回の検証で37候補中30個採択（初手25、次5）。
各生成あたり平均で下書き179 ms、本体検証2225 ms、語彙出力193 ms、復元9.7 ms。
1種類の短い入力に限る。AMDや長文の速度比には換算しない。

固定1候補と最大2候補の同一プロセス比較は64出力、ABBA BAABの中央値で
24.49対25.13 tok/s、再試験は23.81対24.20 tok/s。全18回が標準版の64 IDと一致。
初回の計測8回はメジャーページフォルトなし。再試験は先頭2回に12338、1603件を含む。
採択は27/35から30/37、検証回数は35から32に減った。小幅な差のため自動選択は見送る。

### 単独位置に使う Expert の down 行分割

1aaeac8、上記の最大2候補、4スレッド、9入力。追加設定は
`QROX_PROFILE_MTP_EXPERTS=1 QROX_PROFILE_GDN_PAIR=1 QROX_MTP_REJECT_HEAD=0`。
A は `QROX_MTP_DOWN8=0`（512行 × 4）、B は 1（256行 × 8）。
初回Aを除き ABBA BAAB、再試験は BAAB ABBA。各4回の中央値。
dispatch は位置数ごとの合計経過時間で、本体検証に含まれる。

|出力|試行|tok/s A→B|本体検証 ms|2位置 dispatch ms|3位置 dispatch ms|
|---:|---:|---:|---:|---:|---:|
|64|1|25.03→25.33|2082→2053|526→512|139→136|
|64|2|24.83→25.03|2096→2075|529→516|140→135|
|256|1|22.82→23.39|9384→9132|2356→2204|684→652|
|256|2|22.67→23.33|9498→9203|2320→2219|674→651|

64出力は予熱込み全18回で標準の64 IDと一致。256出力は全18回で通常のRust生成に一致し、
標準とは72番目から異なる。後者はRust内の比較だけに用いた。256出力は139検証で
116/163採択、復元は各条件の中央値64〜65 ms。計測対象のメジャーページフォルトは
初回セットの先頭のみ64出力で159件、256出力で4287件。逆順セットでは全回0件。
256出力は2回とも約2.5〜2.9%改善したが各試行の範囲は重なる。既定は4分割を維持。

### 初手を見送ったときの正解数と通常生成の費用

`QROX_DRAFT_TRACE=1` と初手または延長の確率判定を使うと、
`mtp_first_score` に粗い探索の候補集合内で求めた初手確率、見送りの有無、
本体との一致、確定数、経過時間を出す。確率は語彙全体での値ではない。
見送り時も通常生成した次のIDと候補を照合する。見送った正解を採択数に含めない。
後続の検証開始位置も変わるため、正解数から速度を外挿しない。

```sh
QROX_THREADS=4 QROX_PREDICT=64 QROX_QSA_FLASH_INPUTS=1 \
QROX_COMPARE_KEEP_PCT=5 QROX_MTP_REJECT_HEAD=0 \
QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy.ids \
bash benches/mtp_depth.sh "$model" profiles/m1-qwen4/story.ids
```

M1 Pro、実モデル、9入力、最大2候補、保持80%、延長95%。通常生成で予熱後、
初手0% (A) と40% (B) を ABBA BAAB で比較。4回ずつの中央値。
下書きが1個で止まるときは推測したKVが存在しないため、保存と巻き戻しを省ける。
変更前後は別プロセス。各セット内の A と B を比較する。

|KV保存|初手|tok/s|下書き ms|検証 ms|通常生成への切替 ms|語彙 ms|復元 ms|
|---|---|---:|---:|---:|---:|---:|---:|
|常時|A|24.21|185|2150|0|191|9.5|
|常時|B|24.25|181|2006|149|180|8.3|
|必要時|A|23.00|187|2270|0|191|9.7|
|必要時|B|24.46|178|1996|148|177|8.2|
|必要時・再試験|A|24.77|178|2097|0|192|9.4|
|必要時・再試験|B|24.57|181|1972|149|179|8.2|

全27回が標準版の64 IDと一致。検証に進んだ初手の正解は A が25/32、B が24/30。
B は見送った3個のうち1個が正解。必要時のみ保存する初回はA先頭1089件、B先頭300件の
メジャーページフォルトあり。他の計測回は0件。再試験で B は検証を125 ms短縮したが、
通常生成への切替に149 msかかった。初手40%の優位は再現せず、既定は0%を維持。
KV保存削減単体の速度差はこの試験では判定できない。

### 2候補の本体検証で3位置だけを並べ替える試験

M1 Pro、実モデル UD-Q6_K、4スレッド、story 9入力・64生成。
`QROX_MTP_DRAFT=2 QROX_MTP_COARSE=2 QROX_MTP_END=1 QROX_MTP_REJECT_HEAD=0`、
初手・保持・延長の閾値はすべて0。Expert分割4、live経路、QSAのflash入力を有効化。
`QROX_PROFILE_GDN_PAIR=1` で3位置の入力準備と畳み込みをまとめて計時。
`QROX_GDN_INPUT_PAIR=0,0,1,1,0,1,0,0,1` の先頭をウォームアップとして除き各4回の中央値。

|GDN入力|畳み込み等 870回 ms|本体検証 ms|下書き ms|出力層 ms|復元 ms|tok/s|
|---|---:|---:|---:|---:|---:|---:|
|6位置を確保|62.38|2444|231|253|32.5|20.79|
|3位置を確保|51.00|2501|233|256|32.7|20.38|

9回とも標準版の64 IDと一致。29回の検証で初手22個、次の候補11個を採択。
初回計測でメジャーフォルト15件、新経路の2回目で1件、残り0件。
入力準備を含む畳み込みは18%短縮したが全体の約2%で、生成速度の改善は確認できなかった。
入力バッファの要素数は層あたり36,864個の f32（144 KiB）削減。
同一プロセスのピークは12,129 MiB。プロセス単位のメモリ差は未測定。既定は無効のまま。

### DFlash2 の検証上限

同じ M1 Pro、4スレッド、Q6、story 9入力・64出力。
RadixArk DFlash2 の下書きは6位置のまま、信頼度で絞った本体の検証と確定を
さらに最大3位置に制限する。各試行は通常生成、A、B、B、A、通常生成の順。
表は各2回の平均。初回の試行はメジャーフォルトが多いため分けて記載。

|試行|A 信頼度のみ tok/s|B 最大3位置 tok/s|
|---|---:|---:|
|初回|17.43|19.35|
|再測定|18.16|18.92|
|外部ID照合あり|18.83|19.01|

最終試行は全6回で標準 llama.cpp の64 IDと一致。A→B で検証は32→34回、
処理位置は85→78、検証経由の確定はともに58個。平均の本体時間は2496→2439 ms、
下書き353→374 ms、語彙203→215 ms、復元25→24 ms。通常生成は17.76と20.24 tok/s。
全体の差は小さく、MTP の先行測定を下回るため既定は変更しない。

```sh
QROX_THREADS=4 QROX_PREDICT=64 QROX_QSA_FLASH_INPUTS=1 QROX_MMAP_Q8=1 \
QROX_DFLASH_VOCAB=8192 QROX_DFLASH_SPARSE=1 QROX_DFLASH_MTP_EXPERTS=1 \
QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_PROFILE_MTP_EXPERTS=1 \
QROX_GDN_INPUT_PAIR=1 QROX_GDN_PREFIX=1 QROX_FUSE_GATE2=1 QROX_BORROW_PAIR=1 \
QROX_PROFILE_GDN_PAIR=1 QROX_COMPARE_DFLASH_CAP3=1 \
QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy.ids \
bash benches/dflash_single.sh "$model" "$draft" profiles/m1-qwen4/story.ids
```

### 信頼度に応じた2候補での残差ゲート融合

同じ story の64出力、4スレッド、最大2候補、keep 80、prefix 95、
分割4、GATE2 有効。QROX_FUSE_GATE34 を 0,0,1,1,0,1,0,0,1 と切り替え、
最初の1回を除く各4回の中央値。9回とも標準の出力IDに一致。
追加融合は1回の生成につき400回。GDNとQSAの mix 合計391.58→378.17 ms、
本体検証2096→2074 ms、生成24.88→25.08 tok/s。
融合ありの最終回のみメジャーフォルト1件。測定のばらつきが全体差より大きいため既定は維持。

### 固定1候補の自動設定と入力の省略

Mac M1 Pro・4スレッド・Q6 の単独生成。story の9入力・64出力。
以前の Mac では MTP を1候補に固定しても6位置を計算していた。
自動選択時に2位置だけを計算し、未使用4位置の入力を省く。
1位置につきトークン埋め込み1行と、2-gram / 3-gram の合計16行を読まなくて済む。
読み出し要求数であり、物理ディスクの読み出し回数ではない。
並列 PLE、状態再利用、射影キャッシュなしが必要。AMD の Q6 自動設定では
従来から2〜3位置の計算を行っており、今回の追加は入力省略のみ。

```sh
QROX_THREADS=4,4,4,4,4,4,4,4,4 QROX_PREDICT=64 QROX_QSA_FLASH_INPUTS=1 \
QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2 QROX_MTP_DRAFT=1 \
target/release/qrox "$model" --generate profiles/m1-qwen4/story.ids
```

旧設定の再現には `QROX_LIVE_GDN=0` を追加する。
入力だけを比較する場合は次のコマンドで通常生成の後に ABBA BAAB の順で測る。
固定1候補で各回の検証数の4倍の入力が省略されたこともチェックする。

```sh
QROX_THREADS=4 QROX_PREDICT=64 QROX_QSA_FLASH_INPUTS=1 QROX_COMPARE_MTP_INPUTS=1 \
QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy.ids \
bash benches/mtp_depth.sh "$model" profiles/m1-qwen4/story.ids
```

各プロセスの先頭を除く8回の中央値。時間は ms。新旧でプロセスを分けた。
旧設定では入力省略の指定を交互に変えたが、PLE が全位置を使うため省略数は全回0。
新設定は毎回132位置を省略。全18回とも標準版の64 IDと一致し、各33回検証、25個採択。
ウォームアップを除くメジャーフォルトはどちらも0。

|Mac 固定1候補|tok/s|下書き|本体|語彙|復元|入力|
|---|---:|---:|---:|---:|---:|---:|
|旧自動設定|13.97|131|3862|187|63|141|
|新自動設定|24.02|137|2019|193|11|56|

同じ Rust エンジンの設定差は1.72倍。手動で2位置を有効にした従来の速度と同程度。
入力だけの比較は先行試験で23.90→23.75 tok/s、入力59.10→55.37 ms。
上記ベンチ（末尾まで検証、35回、27採択）では21.82→23.66 tok/s、入力63.02→55.27 ms。
後者の省略なしの初回だけメジャーフォルト1259件。省略ありの4回は毎回140位置を省き、
通常生成を含む全9回で標準の64 IDと一致。入力時間は短縮したが、単独の生成速度への効果は不確か。

最大2候補（keep 80、prefix 95、末尾まで検証）でも story の256出力を再検証。
入力省略の有無で全256 ID、139検証、初手97個・次の候補19個の採択が一致し、532位置を省略。
省略前のメジャーフォルト0の試行では全体10,992 msのうち本体9,259 ms。
途中で棄却した46回の本体は3,027 msで、正しい補正トークンを求める時間を含む。
256 IDの照合先は従来のRust出力。標準版とは既報の72トークン目の相違がある。

### 語彙射影の直前で未使用位置を省く

`QROX_MTP_HEAD_MIX=1` で、語彙スコアを求める位置に限って出力用の
残差ストリームを合成する。既に列数を制限している MTP 検証が対象。
6列用のパネルしか残っていない場合は元の計算を使う。
`QROX_DRAFT_TRACE=1` の `head_mix_calls` 行で呼出数、省略位置数、
合成時間を確認できる。合成時間は `mtp_logits_ms` に含まれる。

```bash
QROX_THREADS=4 QROX_PREDICT=64 QROX_QSA_FLASH_INPUTS=1 \
QROX_COMPARE_HEAD_COLUMNS=2 QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy.ids \
bash benches/mtp_depth.sh "$model" profiles/m1-qwen4/story.ids
```

Mac M1 Pro、実モデル Q6、story 9入力、64出力。通常生成で1回起動後、
固定1候補の ABBA BAAB を2セット。全18回で標準版の64 IDに一致。
初回セットは最初のAでメジャーフォルト24,166件。以下は測定8回の
decodeでメジャーフォルトが全て0だった2セット目の各4回の中央値。

|条件|合成 ms|語彙全体 ms|下書き ms|本体検証 ms|復元 ms|tok/s|
|---|---:|---:|---:|---:|---:|---:|
|6位置|14.26|198.01|141.69|2167.59|10.76|24.34|
|2位置|4.39|188.04|140.60|2141.43|10.82|24.74|

35回の検証で27候補採択、62トークン確定。140位置の合成を省き、
合成自体は約9.9 ms短縮。生成速度差には本体検証の変動も含む。
別途、入力の2つのGGUFを直接メモリマップして行を読む試作では
64出力の入力時間55.02→55.37 ms、23.77→22.73 tok/sで採用を見送った。

### 先読みの延長とルーターの処理位置数

M1 Pro、4スレッド、同じ9入力、256出力。延長95%、保持80%、
初手の棄却なしで先読み上限を2、3、4、5と変更。
検証回数は139、137、136、136。上限5でも位置別の採択は96、19、3、1、0。
9試行でRustの256出力IDが一致し、先頭64は標準版と一致。
後半の試行にビルド負荷が重なったため、この比較は採択数の分析に限る。

先読みを3または4に固定し、全6位置でのExpert選択と、
有効な4または5位置だけでの選択を比較する。先頭は投機なし。
後続8試行はABBA BAAB。各試行で標準版64出力のIDとの一致を確認する。

```sh
p=profiles/m1-qwen4
for d in 3 4; do
    QROX_THREADS=4 QROX_PREDICT=64 QROX_QSA_FLASH_INPUTS=1 \
    QROX_COMPARE_MTP_ROUTER=$d QROX_EXPECT_IDS="$p/story-q6-greedy.ids" \
    bash benches/mtp_depth.sh "$model" "$p/story.ids"
done
```

各行は6位置→有効位置。decodeのmajor faultがゼロだった試行の中央値。

| 先読み | 試行数 | tok/s | ドラフト ms | 本体 ms | 語彙 ms | 復元 ms |
|---|---|---|---|---|---|---|
| 3 | 3→3 | 16.51→17.31 | 340→330 | 2986→2838 | 373→361 | 47→46 |
| 3 再測定 | 2→1 | 16.43→16.79 | 342→331 | 2939→2866 | 440→442 | 45→45 |
| 4 | 2→3 | 14.75→14.93 | 423→424 | 3372→3319 | 360→360 | 47→47 |

ページ読み込みを含む各4試行の中央値は順に16.09→17.21、
15.97→16.38、14.37→14.92 tok/s。全27試行のIDが一致。
先読み3で28回検証、19+10+5採択。先読み4で27回、17+9+5+4採択。
試行数が少なく、ルーター以外の時間も変動する。短い先読みを上回る
根拠は得られず、既定の先読み数は維持。AMDでの速度差は未測定。

### Attention後の残差更新だけを短縮

`QROX_MTP_TRIM_RESIDUAL=1` は単一系列の短い時間方向の検証で、
使用しない末尾の残差更新を省く。従来の `QROX_TRIM_SUFFIX=1`
でも同じ処理が有効になる。入力省略は両条件とも有効にした。

```sh
p=profiles/m1-qwen4
QROX_THREADS=4 QROX_PREDICT=64 QROX_QSA_FLASH_INPUTS=1 \
QROX_COMPARE_MTP_INPUTS=2 QROX_EXPECT_IDS="$p/story-q6-greedy.ids" \
bash benches/mtp_depth.sh "$model" "$p/story.ids"
```

M1 Pro、9入力、先読み1、ABBA BAAB。投機なしの先頭を含む全9試行で
標準版と64出力IDが一致。35回検証、27採択、62確定。40層×4位置×35回で
5,600位置分（各4×2,048要素）の更新を省略。各4試行の中央値。

| 残差更新 | ドラフト ms | 本体 ms | 語彙 ms | 復元 ms | tok/s |
|---|---:|---:|---:|---:|---:|
| 6位置 | 139.44 | 2185.20 | 198.90 | 10.75 | 24.19 |
| 2位置 | 138.29 | 2157.16 | 200.15 | 10.98 | 24.47 |

一部の試行にmajor faultがあり、約1%の差は再現性未確認。

同じ先読み1で入力、残差、出力混合の3つを同時に切り替えた。
`QROX_COMPARE_HEAD_COLUMNS=2 QROX_TRIM_SUFFIX=0` に加え
`QROX_MTP_TRIM_INPUTS` と `QROX_MTP_TRIM_RESIDUAL` を両方
`0,0,1,1,0,1,0,0,1` とした。全9試行で同じ標準版64 IDと一致。
各4試行の中央値は24.06→24.48 tok/s、ドラフト141→139 ms、本体
2,196→2,170 ms、語彙199→187 ms、復元11.05→10.83 ms。
語彙処理に含まれる混合は14.42→4.38 ms。
個別の改善率を足し合わせず、実験設定として扱う。

### 2 bit の下書き語彙を制限する

`QROX_MTP_COARSE=2 QROX_MTP_COARSE_ROWS=32768` で先頭32,768行と、
そこに含まれない確定済み履歴（入力を含む）の16行タイルを重複なく探索する。
両者を合わせた上位128候補をQ8で再評価する。128以上248,320以下の16の倍数を指定。
デフォルトでは全行を見る。下書き用の全タイルは保持するため、常駐量の削減は狙っていない。
本体の語彙は制限しない。探索範囲を変えると下書きの確信度も変わり得る。

M1 Pro、4スレッド、story 9入力、先読み1。64出力の探索幅を全行、
8,192、32,768、65,536の順と逆順で比較。ウォームアップ込み9回とも標準版の
64 IDと一致。8,192行は25採択/37検証、他は27採択/35検証。
履歴込み32,768行の試行では合計1,147,872行を評価した（全行は8,691,200行）。

256出力は全行のウォームアップ後にABBAで測定。全5回のRust出力が相互に一致。
標準版の64 IDとの照合を256 IDの同等性に拡大解釈しないこと。

|先頭行数|採択/検証|下書き語彙 ms|本体 ms|major fault|tok/s|
|---:|---:|---:|---:|---:|---:|
|248320|106/149|414|10092|1592|21.71|
|32768|105/150|92|9772|321|23.02|
|32768|105/150|92|9543|1|23.57|
|248320|106/149|388|9346|0|23.40|

全行の初回にページフォールトが偏った。下書き語彙の短縮がそのまま全体の差にはならない。

64出力の再測定は次のコマンド。通常Rustの後にABBA BAAB、全9回で
標準版64 IDと一致。中央値は下書き語彙93.29→20.78 ms、下書き全体
140.46→67.53 ms、本体2,184→2,237 ms、24.17→24.40 tok/s。
制限側の1試行に819 major faultsがあり、総速度差は小さい。

```sh
p=profiles/m1-qwen4
QROX_THREADS=4 QROX_PREDICT=64 QROX_QSA_FLASH_INPUTS=1 \
QROX_COMPARE_MTP_ROWS=32768 QROX_EXPECT_IDS="$p/story-q6-greedy.ids" \
bash benches/mtp_depth.sh "$model" "$p/story.ids"
```

## 可変長の番号をJSONに転記する場合

同じM1 Proと実モデルで、公開の合成入力 `variable.ids` 97 IDを与え、
64 IDを生成した。標準CPU版のウォームアップ後は16.59、17.08 tok/s。
標準版3回の全出力を `variable-q6-greedy.ids` に保存した1列と照合した。
入力末尾の例から次の番号とJSON区切りを推定できる課題で、
一般文やAgentの正解率を示す測定ではない。

候補探索を32,768行＋履歴に設定。固定深さ1、2、3、5と逆順の
実測はそれぞれ27.68/27.84、29.17/29.93、26.96/29.40、
33.45/34.03 tok/s。一部の試行でページフォルトあり。
MTPなしの入力例による転記予測も、可変幅で35.98/35.78 tok/sだった。

深さ5で最初のMTP候補から履歴を検索する従来の方式では、入力の改行と
出力の区切りが異なり、転記部分は8/20採択、検証13回、中央値27.11 tok/s。
入力例の区切りを使い、確定済み出力とMTPの候補が両方一致する場合に
限って転記したところ、41/41採択、検証11回になった。
両方式とも転記した部分を含む全候補を本体で検証する。

同一プロセスの深さ5でウォームアップ後、ABBA BAABの各4回の中央値。
全9回で標準版と64 ID一致。時間は各項目の独立した中央値で、
本体検証と出力層の時間は別々に計測した。

| 処理 | MTPのみ | MTP＋区切りを復元した転記 |
|---|---:|---:|
| 生成 tok/s | 32.81 | 34.61 |
| 初回トークン ms | 2500 | 2478 |
| MTP候補生成 ms | 104.18 | 22.58 |
| 本体検証 ms | 1630.66 | 1614.79 |
| 出力層 ms | 167.25 | 165.63 |
| 復元 ms | 0.38 | 0.37 |

再現用の比較では最初に投機なしでウォームアップし、全試行の出力を照合する。

```sh
p=profiles/m1-qwen4
QROX_THREADS=4 QROX_PREDICT=64 QROX_QSA_FLASH_INPUTS=1 \
QROX_COMPARE_MTP_COPY=1 QROX_MTP_COARSE_ROWS=32768 \
QROX_EXPECT_IDS="$p/variable-q6-greedy.ids" \
bash benches/mtp_depth.sh "$model" "$p/variable.ids"
```

このコマンドでの再測定も全9回が一致し、中央値は32.14→33.96 tok/s、
転記の採択は各回41/41。標準版とは別プロセス・別時刻の実行であり、
AMDでの同条件比較には使えない。

### 検証時にワーカーの待ち行列を使って Expert の分割を決める

M1 Pro の実モデル、CPU 4スレッド、story.ids 9入力、64生成。固定1候補。
各行は投機なしのウォームアップ後、ABBA BAAB 各4回の中央値。
A は従来の4分割。B は Rayon ワーカー自身の待ち行列に仕事がある場合、
1位置だけの Expert (1)、または連続2位置までの Expert (2) をその場で処理する。
2位置では両方の入力に対して同じ重みを使う。待ち行列が空なら従来通り分割する。
時間は ms。dispatch は本体検証に含まれる。

|比較|tok/s A → B|下書き|本体検証|うち dispatch|語彙|復元|
|---|---:|---:|---:|---:|---:|---:|
|1|23.53 → 23.96|144 → 139|2246 → 2204|711 → 698|202 → 201|10.89 → 11.03|
|2|23.34 → 24.43|153 → 139|2262 → 2165|706 → 684|208 → 199|10.95 → 10.74|

全18試行で標準 llama.cpp の保存済み64 IDに一致。投機時はいずれも35回中27採択。
各検証系列で16,752グループ中11,104が1位置。2の試行で本体が97 ms短くなったが、
dispatch の差は21 msであり、改善のすべてを分割方法には帰せない。
既定は無効。標準版を同時に再計測した倍率ではない。

```sh
for q in 1 2; do
  QROX_COMPARE_MTP_QUEUE="$q" QROX_THREADS=4 QROX_PREDICT=64 QROX_QSA_FLASH_INPUTS=1 \
    QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy.ids \
    bash benches/mtp_depth.sh "$model_q6" profiles/m1-qwen4/story.ids
done
```

分割を省いた回数を記録する最終版で2を再測定した。1位置は7,042〜7,071件、
2位置は3,511〜3,545件。9試行すべてで標準の64 IDと一致した。
速度中央値24.546 → 24.566 tok/s、dispatch 688 → 692 ms、
本体2,153 → 2,151 ms。分割を省く効果は再現せず、速度向上とは判定しない。

### 直近の確定出力に応じて下書き語彙を広げる

M1 Pro、4スレッド、story 9入力・64出力、Q6 実モデル。
全語彙を A、先頭8,192行＋既出トークンの16行単位のブロックを B とし、
通常生成で予熱後、ABBA BAAB の各4回の中央値を比較した。
自動切り替えでは、直近16個の確定出力で先頭範囲外のブロックが2つ以上
初出なら、その回の下書きを全248,320行に戻す。入力にあるブロックは既出扱い。
本体は常に全語彙を使う。下書き、本体、語彙、復元の単位は ms。

|候補上限・Bの方式|A→B tok/s|採択数/呼出数 A→B|Bの全語彙回数|下書き A→B|本体 A→B|語彙 A→B|復元 A→B|
|---|---:|---:|---:|---:|---:|---:|---:|
|1 固定範囲|24.19→23.60|27/35→25/37|0|140→62|2188→2310|199→210|10.7→15.5|
|1 固定範囲の再測|24.06→23.27|27/35→25/37|0|140→64|2192→2341|200→218|10.9→15.7|
|1 自動|22.29→22.85|27/35→26/37|21|149→116|2391→2390|203→219|11.0→14.5|
|1 自動の再測|23.26→23.76|27/35→26/37|21|146→112|2271→2299|207→210|10.9→14.3|
|1 自動の再測2|23.47→23.86|27/35→26/37|21|142→110|2254→2290|204→209|10.9→14.3|
|2 自動|24.38→24.06|30/32→29/33|26|177→138|2135→2205|194→196|10.0→13.1|

各比較で9回とも標準 CPU の64 IDと一致。2候補目は延長95%、保持80%。
全語彙回数は棄却前の下書きステップ数で、1回の呼出で最大2回を数える。
自動でも1候補では検証が2回増え、最大2候補では本体時間が増えた。
既定は全語彙のまま。以下の比較で 0 は固定範囲、1 と 2 は自動で候補上限を指定する。

```sh
for mode in 0 1 2; do
  QROX_COMPARE_MTP_ROWS=8192 QROX_COMPARE_ADAPT_ROWS=$mode \
  QROX_THREADS=4 QROX_PREDICT=64 QROX_QSA_FLASH_INPUTS=1 \
  QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy.ids \
  bash benches/mtp_depth.sh "$model" profiles/m1-qwen4/story.ids
done
```

### 最大2候補の自動設定

Apple Silicon の Q6・4スレッドで `QROX_MTP_DRAFT=2`、
`QROX_MTP_COARSE=2` のとき、検証を6位置から実際に使う2〜3位置に絞る。
従来も手動設定すれば使えた処理を自動化した。AMD 側の設定は変更していない。

M1 Pro、story 9入力・64出力、保持80%、延長95%。新→旧→旧→新の順に
プロセスを起動し、各9回のうち最初を除いた各設定16回の中央値。
旧設定は `QROX_LIVE_GDN=0` により自動選択を解除。全36回が標準 CPU の
64 ID と一致し、32回の検証で初手25、2候補目5を採択。時間の単位は ms。

|設定|tok/s|下書き|本体|語彙|復元|
|---|---:|---:|---:|---:|---:|
|旧設定|15.41|179.4|3584.7|191.5|67.9|
|自動|24.72|175.0|2111.5|186.7|9.5|

速度は旧設定比1.60倍。順方向は15.39→24.12、逆方向は15.46→24.87。
標準 llama.cpp との同時比較や長文での一致検証は含まない。
再現用の [比較スクリプト](../../benches/mtp_mac_two.sh) は旧→新→新→旧で測る。

```sh
bash benches/mtp_mac_two.sh "$model"
```

#### 自動設定と標準 llama.cpp の再比較

2eb7faf。別途、標準→自動→自動→標準で同じ story を再測。
標準は CPU 版 llama-server、`-ngl 0 --no-repack --no-warmup -t 4 -tb 4 -c 512 -np 1`、
プロンプトキャッシュ無効。Rust は上記の自動設定に GDN ペアと Expert の詳細計時を追加。
各プロセス3回の初回を除外し、起動と入力を除いた生成速度を比較。全12回で64 IDが一致。

|実装|各回 tok/s|平均|中央値|
|---|---|---:|---:|
|標準|14.34, 16.90, 17.02, 17.12|16.35|16.96|
|自動|23.74, 24.87, 22.88, 22.08|23.39|23.31|

平均比1.43倍、中央値比1.37倍。標準の最初の計測が低く、平均比は上振れしている。
Rust のメジャーページフォルトは1596、0、0、0件。平均で下書き185.0 ms、
本体2232.3 ms、出力層201.3 ms、復元10.2 ms。過去の手動設定の平均23.57 tok/sと
同程度。今回の比較はこの短い入力に限定する。

### 2位置の正規化とQ8入力の作業領域を再利用

ebd86d8。M1 Pro CPU 4スレッド、story 9入力、64生成。
`QROX_REUSE_MIX=1` は各ワーカーで2位置分の正規化出力と量子化入力を
保持する。追加で保持する要素はワーカーあたり65,536 + 17,408バイト。
Rayonの入れ子の呼び出しには別領域を渡す。
初回を除き各条件4回の中央値。MixはGDNとQSAの合計。
全27回で標準版の64 IDと一致した。

| MTP | 順序（Aは再利用なし） | 再利用回数/生成 | Mix ms A→B | tok/s A→B |
|---|---|---:|---:|---:|
| 固定1候補 | ABBA BAAB | 2799 | 413.33→400.22 | 23.53→23.43 |
| 最大2候補 | ABBA BAAB | 2159 | 420.70→387.55 | 23.15→24.33 |
| 最大2候補 | BAAB ABBA | 2159 | 397.62→392.13 | 24.68→24.42 |

固定1候補は35回中27採択、最大2候補は32回で初手25、2手目5採択。
最大2候補の改善は順序を逆にすると再現しなかった。既定はオフ。

```sh
QROX_THREADS=4 QROX_PREDICT=64 QROX_QSA_FLASH_INPUTS=1 QROX_COMPARE_REUSE_MIX=1 \
QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy.ids \
bash benches/mtp_depth.sh "$model" profiles/m1-qwen4/story.ids
```

### 256生成で2候補目の採点・保持条件を変える

M1 Pro CPU 4スレッド、同じstory 9入力。各プロセスの最初に通常生成し、
4設定を往復、別プロセスで逆順に往復。全18回でRust通常生成の256 IDと一致。
標準版とは長文で出力が異なるため、ここではRust内の比較に限定する。
採点は初手の確信度、保持は2手分の累積確信度の下限（%）。
初手は常に検証する。時間は生成ごとの累積ms、時間と速度は各4回の中央値。

| 採点/保持 | 本体検証回数 | 初手/2手目採択 | 下書き | 本体検証 | 語彙出力 | 復元 | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 95/80 | 139 | 97/19 | 786 | 9335 | 822 | 63.7 | 23.02 |
| 90/70 | 137 | 97/21 | 814 | 9386 | 820 | 63.2 | 22.88 |
| 85/60 | 134 | 96/25 | 867 | 9847 | 854 | 70.6 | 21.76 |
| 80/50 | 132 | 92/31 | 820 | 9388 | 812 | 84.5 | 22.83 |

80/50で検証が7回減っても、本体検証の累積時間は短くならなかった。
95/80の試行内でも19.61〜23.65 tok/sと幅があり、小差で設定は変更しない。

```sh
for reverse in 0 1; do
  QROX_THREADS=4 QROX_QSA_FLASH_INPUTS=1 QROX_REVERSE_CONFIDENCE=$reverse \
  bash benches/mtp_confidence.sh "$model" profiles/m1-qwen4/story.ids
done
```

### 2候補目の保持条件を90%以上にした場合

M1 Pro、4スレッド、実モデル9入力256生成。2プロセスで各条件を順逆に計4回。
通常生成を含む18試行でRustの256 IDが一致。比較用の外部IDも以前のRust通常生成から取得。
標準llama.cppとは既報の72トークン目の差があり、倍率判定には含めない。

| 採点/保持 | 1候補/2候補の検証回数 | 初手/2手目採択 | 本体検証 ms/回（1候補/2候補） | 本体検証合計 ms | 語彙出力 ms | 復元 ms | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 95/80 | 115/24 | 97/19 | 66.40/90.94 | 9818 | 863 | 65.6 | 21.93 |
| 99/95 | 139/8 | 101/7 | 65.33/86.34 | 9770 | 853 | 62.2 | 22.20 |
| 99/90 | 137/9 | 101/8 | 62.97/82.49 | 9368 | 841 | 60.6 | 23.06 |
| 95/90 | 122/20 | 97/16 | 62.39/83.71 | 9286 | 829 | 67.3 | 23.07 |

時間・速度は中央値。95/90の下書き（文脈更新込み）は1候補5.54 ms、2候補8.53 ms/回。
本体検証だけで確定255トークンあたり9.29秒かかり、それ以外をゼロにしても約27.5 tok/s。
候補数ごとに対象位置が異なるため、同じ位置での追加コストはこの表からは確定できない。
95/80は今回18.76〜22.25 tok/s、前回中央値23.02 tok/s。既定設定は維持する。

```sh
for reverse in 0 1; do
  QROX_THREADS=4 QROX_QSA_FLASH_INPUTS=1 QROX_REVERSE_CONFIDENCE=$reverse \
  QROX_STRICT_CONFIDENCE=1 bash benches/mtp_confidence.sh "$model" profiles/m1-qwen4/story.ids
done
```

### 共有Expertの出力を並べ替えずに加算する試験

`QROX_MTP_DIRECT_ADD=1` で2・3位置用の共有Expertのdown出力を
ルーター順に合算済みの配列に直接加算する。1層の一時配列16/24 KiBを省く。
2位置1,080回、3位置200回の合計で21.56 MiBの配列確保を省いた。
この値は累積の配列サイズで、ピークRSSやDRAM転送の減少量とは異なる。

M1 Pro、4スレッド、9入力64生成、最大2候補、延長95%、保持80%。
2プロセスとも先頭の通常経路をウォームアップとし、各8試行をABBA BAABとその逆で計測。
標準llama.cppの64 IDと全18試行が一致。32検証、初手25と2手目5を採択。
各列は8試行の中央値。共有処理と並列区間の時間は本体検証に含む。

|直接加算|共有処理 ms|共有・選択Expertの並列区間 ms|本体検証 ms|tok/s|
|---|---:|---:|---:|---:|
|無効|705.25|821.78|2148.82|24.21|
|有効|717.19|844.66|2193.76|23.78|

一時配列を削減しても全体は約1.8%低下。既定では無効。

### DFlash2で検証を2位置に制限した場合

M1 Pro、4スレッド、実機UD-Q6_K、9入力64生成。ウォーム状態の同一プロセスで
通常生成・A・B・B・A・通常生成。全6試行で標準版の64 IDと一致。
初回プロセスは通常生成が5.89→20.15 tok/sと変動し、以下の集計から除外した。

| 方式 | 検証回数 | 計算位置 | 確定 | 無駄 | 切り捨て | 下書き ms | 本体 ms | 語彙 ms | 復元 ms | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A 可変 | 32 | 85 | 58 | 27 | 7 | 357 | 2513 | 209 | 25 | 18.69 |
| B 最大2 | 37 | 74 | 58 | 16 | 16 | 394 | 2371 | 207 | 20 | 19.38 |

時間と速度は各2試行の平均。生成後に各提案の先頭から実際の出力と照合し、
最初の不一致を訂正する位置または全一致時の追加位置を含めて、確定できた位置数を数えた。
実際の検証幅を超えた分が切り捨て、届かなかった分が無駄。隣接する提案の範囲は
重複し得るため、切り捨てを合計して速度の上限にはできない。
Aでは32回中13回が初手で不一致。5候補が全て一致したのは1回。
最大2位置で本体検証時間が短くなったが、回数増で下書き時間が増えた。
MTPを上回る結果は得られず、既定値は維持。

```sh
QROX_THREADS=4 QROX_PREDICT=64 QROX_MMAP_Q8=1 QROX_QSA_FLASH_INPUTS=1 \
QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy.ids QROX_DFLASH_SPARSE=1 \
QROX_DFLASH_VOCAB=8192 QROX_COMPARE_DFLASH_CAP2=1 QROX_GDN_INPUT_PAIR=1 \
QROX_DFLASH_MTP_EXPERTS=1 QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 \
QROX_PROFILE_MTP_EXPERTS=1 QROX_BORROW_PAIR=1 QROX_FUSE_GATE2=1 QROX_GDN_PREFIX=1 \
bash benches/dflash_single.sh "$model" "$drafter" profiles/m1-qwen4/story.ids
```

### MTPの2位置でルーターの重みを共有

68122c6。M1 Proの4スレッド、実モデルQ6、9入力64生成。2プロセスでウォームアップ後に
ABBA BAABとBAAB ABBA。全18試行で標準版の64 IDと一致。ウォームアップを除く各8試行の中央値。

| QROX_ROUTER_TILE | 本体検証 ms | tok/s |
|---|---:|---:|
| 0 | 2068.22 | 25.15 |
| 1 | 2143.08 | 24.32 |

両設定とも32回検証、初手25採択、2手目5採択、62確定。2位置では4行単位で
同一のFP32重みを両方の入力に掛け、各内積の加算順を維持する。既存のフラグは
通常生成などのルーターにも作用する。全体では約3.3%低下したため既定を変えない。

```sh
for schedule in 0,0,1,1,0,1,0,0,1 0,1,0,0,1,0,1,1,0; do
  QROX_THREADS=4,4,4,4,4,4,4,4,4 QROX_ROUTER_TILE=$schedule QROX_PREDICT=64 \
  QROX_QSA_FLASH_INPUTS=1 QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2 \
  QROX_MTP_DRAFT=2 QROX_MTP_PREFIX_PCT=95 QROX_MTP_KEEP_PCT=80 QROX_MTP_SPLIT=1 \
  QROX_MTP_GROUP_SPLIT=4 QROX_MTP_END=1 QROX_PROFILE_GDN_PAIR=1 \
  QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_REJECT_HEAD=0 \
  target/release/qrox "$model" --generate profiles/m1-qwen4/story.ids
done
```

### 256生成で3候補目を検証する効果

上と同じ実モデル、入力とスレッドで、ルーターのタイル化を無効にし、
`QROX_MTP_DRAFT=2,2,3,3,2,3,2,2,3`、`QROX_PREDICT=256`、`QROX_DRAFT_TRACE=1`。
LIVE_MIX、LIVE_COLUMNS、LIVE_GDN、LIVE_QSA、LIVE_ROUTER、LIVE_PLE、
BORROW_PAIR、FUSE_GATE2、GDN_PREFIXを全試行で有効化。採点95%、保持80%。
最初の1試行を除き各4試行の中央値。9試行ともRust通常生成と256 ID一致。
標準版とは72トークン目から異なるため、標準版比に使わない。

| 最大候補 | 採点位置 | 検証回数 | 採択数 | 下書き ms | 本体 ms | 語彙 ms | 復元 ms | tok/s |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| 2 | 193 | 139 | 97 / 19 | 777 | 9298 | 831 | 64 | 23.10 |
| 3 | 205 | 137 | 96 / 19 / 3 | 830 | 9179 | 846 | 64 | 23.20 |

3候補目まで検証したのは4回。追加採点の負担が本体時間の短縮を一部相殺し、
速度差は約0.4%。下書きとは別に文脈更新が両方とも約52 ms。既定は変更しない。

ルーターの試験は[EPYCの合成試験](../q6-c8a-budget.md)でも遅く、実装を撤回した。
4行×2位置の比較を再現する場合は68122c6を使用する。

### 棄却した位置だけが使うExpert重みの集計

単独のMTPで `QROX_PROFILE_MTP_EXPERTS=1` を指定すると、2〜5位置の検証で
`mtp_expert_traffic_calls` と以下の値を出す。各層でExpertを最初に使う位置に
gate/up/downのバイト数を計上し、検証で確定した位置数と突き合わせる。

- `unique_bytes` は各検証の各層で重複を除いた重みの合計。
- `suffix_bytes` はそのうち2位置目以降で初めて使った分。
- `discarded_bytes` はそのうち確定した位置で一度も使わなかった分。

キャッシュやカーネル内の再読を含むDRAM転送量は測っていない。通常生成、1位置の
見送り、6位置の検証は集計外。`benches/mtp_depth.sh` は既存の幅別集計と
バイト数および層数（40層×検証回数）の一致を確認する。

M1 Pro、UD-Q6_K、4スレッド、story 9入力、最大2候補、延長95%、保持80%。
初手の信頼度が閾値未満の場合は下書き後に通常生成する。全語彙で256生成。
初手0%の予熱を除きABBA BAAB各4回の中央値。時間はms、容量は10進GB。
全9回でRust通常生成の256 IDに一致。標準llama.cppとは72番目から異なる。

|初手|検証/見送り|合計GB|2位置目以降GB|棄却のみGB|本体検証|見送り後の通常生成|下書き|語彙|復元|tok/s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|0%|139/0|171.61|61.79|18.36|9296|0|780|829|63|23.10|
|60%|111/35|138.72|51.02|10.93|7530|1775|813|673|40|23.43|

見送った35候補中11候補は正解。通常生成35回にも約27.65 GBのExpert重みが
必要なので、合計の削減は約5.24 GB（3.1%）。初手0%で棄却だけに使った18.36 GBは
Expert全体の10.7%。共通行列を検証ごとに2.557 GB読むと仮定すると、
18.36 / (171.61 + 139 × 2.557) ≈ 3.5%で、ここだけの削減で4倍には届かない。

次に64生成で初手と下書きの探索範囲を分離した。各行は別プロセスで通常生成後、
ABBA BAABの中央値。全語彙は248,320行、縮小は先頭32,768行と履歴のタイル。
語彙範囲を変更するのはMTPの下書きのみ。本体は全行で照合。

|A → B|下書き ms|検証 ms|見送り後の通常生成 ms|tok/s|
|---|---:|---:|---:|---:|
|全語彙で初手0→60%|182→193|2132→1834|0→423|24.34→23.30|
|全語彙0%→縮小60%|174→91|2086→1798|0→348|24.95→25.43|
|縮小で初手0→60%|86→89|2075→1767|0→348|25.96→25.83|
|全語彙0%→縮小60% 再測定|185→92|2099→1796|0→365|24.59→25.26|
|初手0%で全語彙→縮小|176→84|2067→2136|0→0|25.13→25.22|

全45試行で標準CPUの64 IDと一致。初手0%ではどちらも32回検証して25/5採択。
探索を10,926,080行から1,443,024行に減らしても、全体の中央値の差は0.4%。
初手60%と縮小を同時に使う場合は全語彙0%より2回とも速かったが、
縮小だけの試行と比べ、初手を見送る効果が一貫していない。既定値は維持した。

```sh
export QROX_THREADS=4 QROX_PREDICT=64 QROX_QSA_FLASH_INPUTS=1
export QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_REJECT_HEAD=0
export QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy.ids
for rows in 248320 248320,248320,32768,32768,248320,32768,248320,248320,32768 32768; do
  QROX_COMPARE_KEEP_PCT=5 QROX_COMPARE_FIRST_PCT=60 QROX_MTP_COARSE_ROWS="$rows" \
  bash benches/mtp_depth.sh "$model" profiles/m1-qwen4/story.ids
done
QROX_COMPARE_MTP_ROWS=32768 QROX_COMPARE_ROWS_DEPTH=2 \
bash benches/mtp_depth.sh "$model" profiles/m1-qwen4/story.ids
```

最後の語彙だけを変える比較を `unset QROX_EXPECT_IDS` と `QROX_PREDICT=256` でも実施。
各回のIDは同じプロセスのRust通常生成と一致。CPU時間はプロセス全体の積算、
RSSは両設定を含むプロセスの最大値。時間はms。

|生成数|初手/2手目採択|下書き語彙|本体検証|CPU時間|decode実時間|最大RSS MiB|tok/s|
|---|---:|---:|---:|---:|---:|---:|---:|
|64|25/5→25/5|116→26|2067→2136|8566→8300|2507→2501|11616|25.13→25.22|
|256|97/19→97/18|518→118|9384→9254|37575→35932|11149→10601|15066|22.87→24.06|

256生成では検証が139→140回、棄却位置だけが使う重みは18.36→18.97 GB。
下書き語彙の時間が400 ms減り、生成速度の中央値は5.2%上がった。
全語彙20.35〜23.35、縮小22.44〜24.21 tok/s。各群に最大158、594件の
major faultがあり、本体時間の変動も含む。短い英語入力1件での結果で、
AMD実機や日本語での改善、標準版との256 ID一致は未確認。

### 逐次生成の参照と2段目の採択条件

M1 Pro、CPU 4スレッド、同じQ6、英語の9入力。標準版の256生成の先頭80件を
`story-q6-greedy80.ids` に保存した。先頭64件は従来の参照と一致。
以前の比較で通常生成が分岐した72番目と、偶数丸めでも分岐した81番目のうち、
今回は前者を含む80件までを検査した。

```bash
p=profiles/m1-qwen4
export QROX_EXPECT_IDS="$p/story-q6-greedy80.ids"
export QROX_THREADS=4 QROX_PREDICT=80 QROX_QSA_FLASH_INPUTS=1 QROX_Q8_EVEN=1
export QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_REJECT_HEAD=0
QROX_COMPARE_MTP_ROWS=32768 QROX_COMPARE_ROWS_DEPTH=2 \
  bash benches/mtp_depth.sh "$model" "$p/story.ids"
QROX_MTP_COARSE_ROWS=32768 QROX_COMPARE_KEEP_PCT=6 \
  bash benches/mtp_depth.sh "$model" "$p/story.ids"
```

各比較は通常生成1回と2段MTPをABBA BAABの順で実行し、全9回で標準版の80 IDと一致。
各群4回の中央値。延長は初手から次の候補を計算する閾値、保持は2手目を検証に回す
累積確率の閾値。いずれも下書き側のみで適用し、本体の語彙は全件を維持した。
時間はms。各比較内で速度を比べる。

|比較|下書き先頭行数|延長/保持 %|検証回数|初手/2手目採択|下書き|本体検証|語彙|復元|tok/s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|語彙|248320|95/80|41|31/7|232|2676|243|13|24.78|
|語彙|32768|95/80|41|31/7|114|2684|245|14|25.65|
|閾値|32768|95/80|41|31/7|125|3003|267|14|22.91|
|閾値|32768|80/60|40|30/9|120|2748|256|13|24.99|
|低閾値|32768|95/80|41|31/7|115|2693|243|13|25.59|
|低閾値|32768|60/40|38|28/13|123|2767|240|18|24.91|

低閾値は2本目のコマンドに `QROX_COMPARE_SECOND_EXTEND=60 QROX_COMPARE_SECOND_KEEP=40`
を加えた。検証3回を省けても、棄却位置専用の重みは3.88→5.72 GB、
検証用Expert全体は50.35→51.44 GBに増えて速度も低下した。

延長80%・保持60%では、検証用Expertの論理読み出しは50.35→50.30 GB、
棄却位置でしか使わない重みは3.88→3.90 GB。実際のDRAM転送量は未測定。
95/80の4回が18.60〜25.76 tok/s、80/60が24.12〜25.75 tok/sで範囲は重なる。
この1入力から既定値は変更しない。AMDの速度やAgent精度は未確認。

#### 72番目の出力を層別に追跡

```bash
{ cat "$p/story.ids"; cut -d' ' -f1-71 "$p/story-q6-greedy80.ids"; } | paste -sd' ' - > step80.ids
QROX_REFERENCE_PREFILL=9 QROX_REFERENCE_FLASH=auto QROX_ISOLATE_LAYERS=1 \
  "$LLAMA_RESIDUAL" "$model" step80.bin 0 < step80.ids
for even in 0 1; do
  QROX_Q8_EVEN=$even QROX_PREFILL120=1 QROX_PREDICT=1 QROX_MMAP_Q8=1 \
    QROX_ISOLATE_LAYERS=1 QROX_REFERENCE=step80.bin \
    "$QROX" "$model" --generate step80.ids
done
```

標準版は9入力を一括で処理してから、既知の71トークンを1件ずつ入力した。
9入力だけの従来形式と明示的に9を指定した参照はバイト単位で一致し、
80位置の先頭9件とも全40層で一致。標準版の次候補は321と13、logit差0.205695。
Rust側は80位置を一括処理し、各層に標準版の中間値を渡すと両設定で321になった。
最終層は標準版が出力した72位置を比較し、Rustの未採点行の省略は診断時のみ解除した。
全位置の相対L2はどちらも層23が最大で、通常0.007861、偶数丸め0.010642。
最終層は両方0.002121。偶数丸めで一致する出力が伸びても層別誤差が一律に縮む
わけではない。逐次処理と一括処理の差も含むため、単一の演算への原因特定は保留。

## MTPの2・3位置をまとめたGDN投影

`QROX_PACK_PREFIX=1` で大きなQ8投影の入力をブロック順に並べ、
スケール変換を全出力行で共有する。未使用の列は書き換えない。
M1 Proで同じプロセス内のABBAとBAABを2回、2回目は順序を反転。
各プロセスの初回を除き各8回の平均。9入力、80出力、全18回で
標準llama.cppのgreedy IDに一致。各41回の検証で第1候補31、第2候補7を採択。

| qrox | tok/s | draft ms | 本体 ms | logits ms | 復元 ms | 2位置GDN入力＋出力 ms |
|---|---:|---:|---:|---:|---:|---:|
| 既存 | 24.387 | 114.25 | 2845.20 | 243.91 | 13.36 | 457.66 |
| 入力変換を共有 | 24.592 | 112.97 | 2820.51 | 242.74 | 13.35 | 458.39 |

GDN時間は本体の内数。生成の差は0.84%で、既存側にページフォルトが偏り、
対象のGDN自体は短縮せず。既定は無効のまま。AMDの性能判断には使わない。

```bash
for order in 0 1; do
  QROX_THREADS=4 QROX_REVERSE=$order QROX_QSA_FLASH_INPUTS=1 QROX_Q8_EVEN=1 \
  QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy80.ids \
  bash benches/mtp_pack_prefix.sh "$model" profiles/m1-qwen4/story.ids
done
```

## 浅いMTPから検証付き転記を延ばす

`QROX_MTP_COPY_WIDE=1` で、MTPの候補生成を1個または2個に抑えたまま、
入力例から末尾を補い、本体で最大5候補まで検証する。
`QROX_MTP_COPY_MIN` は必要な転記長（1〜4）。出力予算の最後の1枠は
本体の補正用に残す。候補の棄却や不一致があれば本体の出力を優先する。
既定は無効。6位置のExpert計測は本体検証中だけ有効にし、入力処理を除外した。

M1 Proの実モデル、4スレッド、単独。投機なしのウォームアップ後、
MTP深さ2（延長95%、保持80%）と同じ設定に転記を加えたものを
ABBA BAABで各4回。各列は中央値。生成速度は初回トークンを除く。
外付けSSD上でページ読み込みの影響がある。標準llama.cppとは保存済みの
greedy IDを照合した。速度比はqrox内の比較で、AMDの実測ではない。

| 入力・設定 | tok/s | 本体検証回数 | 下書き ms | 本体 ms | 出力層 ms | 復元 ms |
|---|---:|---:|---:|---:|---:|---:|
| 自由生成 | 23.15 | 41 | 120.81 | 2996.67 | 254.68 | 13.88 |
| 自由生成＋転記 | 24.83 | 41 | 116.00 | 2782.82 | 244.82 | 13.55 |
| 書式変換 | 28.02 | 16 | 66.50 | 1474.14 | 115.52 | 0.64 |
| 書式変換＋短い履歴で転記 | 24.22 | 17 | 53.14 | 1721.78 | 137.47 | 9.06 |
| JSON転記 | 28.70 | 21 | 82.65 | 1856.34 | 180.00 | 0.81 |
| JSON転記＋候補延長 | 34.95 | 11 | 22.50 | 1590.87 | 167.14 | 0.36 |

JSON転記は全9試行で標準版の64 IDに一致。転記41/41採択。
各層・各検証内で重複を除いたExpert重みの合計は37.49→30.75 GB。
これは論理量で、DRAMの実測値とは異なる。深さ5＋転記でも以前に
同程度の速度が出ている。今回の改善は深さ2で転記長を確保できた点にある。
自由生成は全9試行で標準版の80 IDに一致。転記ゼロ、MTP採択31＋7、
Expert重み50.35 GBで共通だったため、速度差を転記による改善とは扱わない。

書式変換は各試行でqrox投機なしの48 IDと一致。
`QROX_MTP_SHORT_KEY=1` では転記4/14採択、4回の棄却で4.63 GB分の
Expert重みが無駄になった。この設定は既定で無効。
通常の履歴照合でも転記0/7採択で28.92→25.11 tok/sと低下した。
このため候補延長時の履歴照合は別途 `QROX_MTP_COPY_HISTORY=1` を指定した
実験に限る。上の自由生成と書式変換は履歴照合を許した試験。
入力例を必須にした再試験では、書式変換の転記候補がゼロになった。
MTPのみ29.81、候補延長あり29.90 tok/sで、どちらも検証16回、30.90 GB。
同じ制限でJSON転記も再試験し、29.98→34.96 tok/s、41/41採択、
全9試行で64 ID一致。初回トークンは2454→2456 msで差は小さい。

```bash
export QROX_THREADS=4 QROX_QSA_FLASH_INPUTS=1 QROX_MTP_COARSE_ROWS=32768
export QROX_COMPARE_MTP_COPY=2 QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_REJECT_HEAD=0
p=profiles/m1-qwen4
QROX_PREDICT=64 QROX_EXPECT_IDS=$p/variable-q6-greedy.ids \
  bash benches/mtp_depth.sh "$model" "$p/variable.ids"
QROX_MTP_COPY_HISTORY=1 QROX_Q8_EVEN=1 QROX_PREDICT=80 QROX_EXPECT_IDS=$p/story-q6-greedy80.ids \
  bash benches/mtp_depth.sh "$model" "$p/story.ids"
QROX_PREDICT=48 bash benches/mtp_depth.sh "$model" "$p/lookup-format.ids"
for short in 0 1; do
  QROX_MTP_COPY_HISTORY=1 QROX_MTP_SHORT_KEY=$short QROX_PREDICT=48 \
    bash benches/mtp_depth.sh "$model" "$p/lookup-format.ids"
done
```

## 自由生成で3候補目から保持条件を強める

M1 Pro、4スレッド、Q6実モデル、story 9入力・80出力。下書き先頭の
累積確率が80%以上なら2候補目を採点し、60%以上なら保持する。
3候補目以降は `QROX_MTP_DEEP_KEEP_PCT=90` とし、累積確率が90%を
割ると次を採点しない。0なら従来通り。標準設定は変更していない。

ABBA BAABとその逆順を別プロセスで実施。各プロセスの通常生成を含めて
18回とも標準llama.cppのgreedy 80 IDと一致した。通常生成を除いた各8回の中央値。
速度は初回を除く79トークンで算出。プロセス全体の最大RSSは12,377.6 MiB。

| 最大候補 | 検証回数 | 位置別の採択数 | 下書き ms | 本体 ms | 語彙 ms | 復元 ms | tok/s |
|---|---:|---|---:|---:|---:|---:|---:|
| 2（採点95%、保持80%） | 41 | 31/7 | 113.03 | 2678.78 | 248.23 | 13.29 | 25.62 |
| 5（80%、60%、深部90%） | 39 | 28/9/2/1/0 | 137.72 | 2682.48 | 257.99 | 14.51 | 25.33 |

両方の順序で最大2候補が速かった。検証内で重複を除いたExpertの論理重み量は
50.35→49.58 GB、棄却位置しか使わなかった分は3.88→4.19 GB。
物理メモリの転送量は未測定。3候補以上を検証したのは各生成で2回だけで、
両方とも全候補を採択したが、本体の総時間は短縮しなかった。
先行の片順序各4回では、最大5候補で採点95%・保持80%が25.64→25.76、
採点80%・保持60%が25.53→24.88 tok/s。いずれもMacでのqrox内比較。

```bash
export QROX_THREADS=4 QROX_QSA_FLASH_INPUTS=1 QROX_MTP_COARSE_ROWS=32768
export QROX_COMPARE_KEEP_PCT=6 QROX_COMPARE_SECOND_DEPTH=5
export QROX_COMPARE_SECOND_KEEP=60 QROX_COMPARE_SECOND_EXTEND=80
export QROX_COMPARE_SECOND_DEEP_KEEP=90 QROX_PROFILE_MTP_EXPERTS=1
export QROX_MTP_REJECT_HEAD=0 QROX_Q8_EVEN=1 QROX_PREDICT=80
p=profiles/m1-qwen4
for reverse in 0 1; do
  QROX_COMPARE_SECOND_FIRST=$reverse QROX_EXPECT_IDS=$p/story-q6-greedy80.ids \
    bash benches/mtp_depth.sh "$model" "$p/story.ids"
done
```

最大2候補の8回について、各試行内で `blocks=gdn` と `blocks=qsa` の
同じ段階を足してから中央値を取った。decode 3083.7 ms中、Attentionと
再帰処理が1060.5 ms（うちGDN 829.2 ms）、FFNが1047.8 ms、
mixが488.3 ms。FFN内のExpert dispatchは865.5 msで重複加算しない。
下書きと復元を仮に無料にして他を固定しても、3083.7 / (3083.7 − 113.0 − 13.3)
で約1.04倍にとどまる。この計算は採択率が変わらない場合の目安であり、
AMDでの各段階の構成比を示すものではない。

## GDNの入力値を並べ替えずスケールだけを変換

M1 Pro、4スレッド、Q6実モデル、story 9入力・80出力。事前測定8回の中央値で、
2位置のGDN検証1,020回は入力投影313.91 ms、出力投影138.50 ms、
畳み込み65.53 ms、状態更新96.76 ms。処理時間の長い投影を対象に、
2・3位置の入力スケールをワーカーの処理範囲ごとに一度だけFP32へ変換した。
元の34バイトのQ8ブロックから符号付き整数を直接読む。
128ブロックを超える入力は通常経路へ戻る。

`d4f85eb` でABBA BAABとその逆順を別プロセスで実施。各プロセスの初回を
除いた各8回の中央値。初回を含め全18回とも標準llama.cppのgreedy 80 IDと一致。
最大RSSは12,272.4 MiB。検証41回、採択31/7は共通。

| 方式 | 入力投影 ms | 出力投影 ms | 本体検証 ms | 下書き ms | 復元 ms | tok/s |
|---|---:|---:|---:|---:|---:|---:|
| 通常 | 314.67 | 144.30 | 2835.12 | 113.41 | 13.40 | 24.46 |
| スケールのみ | 322.55 | 142.07 | 2889.32 | 114.45 | 13.53 | 24.04 |

投影列は2位置のGDNだけを集計。生成速度は初回を除く79トークンで算出。
Macでの改善は確認できず、既定では無効。通常の生成で試す場合は
`QROX_PACK_PREFIX=1 QROX_PREFIX_SCALES=1` を併用する。

```bash
p=profiles/m1-qwen4
for reverse in 0 1; do
  QROX_THREADS=4 QROX_QSA_FLASH_INPUTS=1 QROX_Q8_EVEN=1 QROX_PREDICT=80 \
    QROX_PREFIX_SCALES=1 QROX_REVERSE=$reverse QROX_EXPECT_IDS=$p/story-q6-greedy80.ids \
    bash benches/mtp_pack_prefix.sh "$model" "$p/story.ids"
done
```

### 2位置のゲート出力を直接書き込む試験

`f7678f7` の `QROX_FUSE_GATE2=1 QROX_DIRECT_GATE2=1` は各ワーカーが
担当する64列を2位置の出力に直接書き、一時配列からの転置を省く。
`QROX_DUAL_GATE=1` は既存の入力パック経路が優先される。

M1 Pro、4スレッド、UD-Q6_Kの第0層のAttention残差混合重み、合成入力。
初回8回を除き、ABBA BAABの順で各200回の中央値を7プロセスで測った。
各プロセスの中央値の中央値は通常255.65 µs、直接書き込み252.50 µs。
全試行で混合後の入力と注入係数がビット一致した。
同時負荷で通常側だけでも154.54〜315.56 µsの幅があり、速度差は小さい。
全層の実モデル生成は通常経路でウォームアップ後も1回のdecodeで
165,127 major faultsを記録したため中断。生成速度の比較には使わない。

```sh
QROX_FIRST_SHARD="$model" RUSTFLAGS="-C target-cpu=native" \
  cargo test --release --bin qrox profile_direct_gate2 -- --ignored --nocapture
```

### 全確定位置からの MTP 再計算と分岐の評価

`QROX_MTP_SHADOW=1` は単独生成の診断専用。確定位置の本体残差を
1位置あたり32 KiB保管し、棄却部分は次の計算で上書きする。生成後に
独立した MTP キャッシュで各位置から最大5段の候補を計算する。
候補集合の選定に使う履歴はその位置まで。後続の確定IDは照合にだけ使う。
初めて外れた位置で、Q8で再評価した128候補中の正解順位を集計する。
それ以降は親が異なるため順位を使わない。確率は候補集合内で正規化したもの。
診断による追加のメモリ使用や再計算があるので速度測定には使わない。

```bash
RUSTFLAGS='-C target-cpu=native' cargo build --release --bin qrox
p=profiles/m1-qwen4
QROX_MTP_SHARE_TOKEN=1 QROX_Q8_EVEN=1 bash benches/mtp_shadow.sh \
  "$model" "$p/story.ids" "$p/story-q6-greedy80.ids"
QROX_MTP_SHARE_TOKEN=1 bash benches/mtp_shadow.sh \
  "$model" "$p/variable.ids" "$p/variable-q6-greedy.ids"
rustc --edition 2021 --test benches/mtp_shadow.rs -o build/shadow-tests
build/shadow-tests
```

M1 Pro、4スレッド、実モデル UD-Q6_K、単独。自由生成9入力80出力、
JSON転記97入力64出力の各1例。初回トークンを除く。
下表の最少回数は正解を知っている場合の計算上の下限。
本体が採択した候補に加えて訂正または次の1トークンを確定できるとし、
各位置から到達可能な確定位置のうち残り回数が最少のものを選ぶ。
最後の1トークンしか残っていないときは通常生成1回を数える。
この回数から速度は求められない。

| 最大候補数 | 自由生成の連続一致 | 最少回数 | JSON転記の連続一致 | 最少回数 |
|---|---:|---:|---:|---:|
| 1 | 60/79 | 44 | 63/63 | 32 |
| 2 | 37/78 | 37 | 62/62 | 21 |
| 3 | 25/77 | 34 | 61/61 | 16 |
| 4 | 13/76 | 32 | 60/60 | 13 |
| 5 | 6/75 | 31 | 58/59 | 11 |

自由生成では先頭候補の外れ19か所のうち、第2候補で拾えるのは5か所。
各段で第2候補を追加し、その枝の子孫を作らない場合、最大5段の最少回数は
31→29。実際に使える規則として最大2段、延長95%、保持80%の先頭だけに
第2候補を加える場合もシミュレーションした。先頭確率75%未満で分岐すると
本体呼び出し41→39回、計算位置89→99、下書き評価58→56。
分岐しない条件は実際の採択31＋7と一致した。分岐処理の速度やKVの復元費用は
未測定。標準経路にツリー処理は追加していない。

入力射影の共有を有効にして再実行しても、自由生成80 IDとJSON転記64 IDは
無効時と同じく各参照列と一致した。JSON転記はMTP検証21回で21＋20採択、
末尾の通常生成1回を含めて計22回。共有時のdecodeでmajor faultがそれぞれ
483,006件、345,866件あり、この実行の所要時間は速度比較に使っていない。

### 検証幅ごとの費用を加えた試算

`QROX_SHADOW_WIDTH_MS=42.75,69.56,92.89,123.19,149.47,162.20` を
`benches/mtp_shadow.sh` に渡すと、幅1から6の所要時間を使い、各位置で
通常生成か正解する候補数までの検証を事後選択した最短時間を出す。
末尾の端数も計算に含める。下書き、棄却、復元費用をすべてゼロとした感度分析。
幅1は別試行の通常生成23.391 tok/sの逆数。幅2〜6はMacの自由生成256の
過去ログからdecodeのmajor faultが0の回だけを抽出し、各回の
(target_ms + logits_ms) / callsの中央値を使った。検証回数は各幅で
713、143、21、6、7。特に後半は標本が少なく、長さ、丸め設定、実行時期が異なる。
同じ費用表を転記にも適用した。AMDの予測や実測上限には使えない。

|最初の出力を除く対象|最大2候補で事後選択 ms|最大5候補で事後選択 ms|仮に5候補が常に正解 ms|
|---|---:|---:|---:|
|自由生成79位置|2652.09|2554.07|2151.35|
|JSON転記63位置|1950.69|1714.89|1714.89|

自由生成は候補上限を2から5にしても事後選択で約3.7%の時間短縮。
転記では正しい5候補を作れる起点を選べば完全な下書きと同じ費用になる。
オンラインでは先の正解を使えない。実際の採択率と速度は別途測る必要がある。

### 検証幅と棄却コストを含めたオンライン規則の試算

同じ2件のログを使い、先の正解を参照せずに延長95%、保持80%で候補数を選ぶ。
上記の幅別費用に加え、評価後に捨てた候補も含め下書き1件4 ms、途中で棄却した
検証1回1.5 msと仮定。分岐は既に採点した第2候補を使い、追加の状態管理は無料とした。
分岐で本命が外れた場合は復元1回を計上する。これらは感度分析用の仮定。
転記ではプロンプト検索を使っていない。各欄は検証回数 / 試算時間ms。

|候補上限|自由生成79位置|JSON転記63位置|
|---|---:|---:|
|通常|79 / 3377.25|63 / 2693.25|
|1|44 / 3250.14|32 / 2323.11|
|2|41 / 3262.27|22 / 2134.11|
|2、先頭75%未満で分岐|39 / 3440.27|22 / 2134.11|
|3|40 / 3229.51|16 / 2128.74|
|4|40 / 3229.51|13 / 2086.53|
|5|40 / 3229.51|12 / 1952.39|

既存の幅別費用と一緒に `QROX_SHADOW_COST_MS=4,1.5` を指定すると再現できる。
自由生成での分岐は幅3の検証が7回から21回に増え、2回の呼び出し削減を相殺した。
各1例の試算であり、実測速度やAMDの見込みには使えない。

### 候補上限5の実モデル照合

M1 Pro、4スレッド、UD-Q6_K実重みで各1回。上記の全位置診断を無効にし、
実際に本体で候補を検証して生成した。2件とも試算と検証幅別の回数、採択数、
棄却回数が一致。下書き評価には検証前に落とした候補を含む。

|入力|参照ID一致|本体検証|下書き評価|深さ別採択|棄却した回数|decode major faults|
|---|---:|---:|---:|---|---:|---:|
|自由生成|80/80|40|60|31＋7＋1＋0＋0|9|728583|
|JSON転記|64/64|12|51|12＋10＋10＋10＋9|0|1769685|

時間は自由生成、転記の順に、下書き2419、3999 ms、本体60571、132820 ms、
語彙2217、8056 ms、復元218、57 ms。ページ読み込みが多く、速度評価には使えない。
自由生成では上限を5にしても実際の提案は最長3だった。既定の候補数は維持する。

```sh
p=profiles/m1-qwen4
export QROX_THREADS=4 QROX_QSA_FLASH_INPUTS=1 QROX_MMAP_Q8=1 QROX_MTP="$model_q6"
export QROX_MTP_COARSE=2 QROX_MTP_COARSE_ROWS=32768 QROX_MTP_DRAFT=5
export QROX_MTP_PREFIX_PCT=95 QROX_MTP_KEEP_PCT=80 QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4
export QROX_MTP_END=1 QROX_MTP_REJECT_HEAD=0 QROX_DRAFT_TRACE=1 QROX_MTP_SHADOW=0
for task in story variable; do
  (
    if [ "$task" = story ]; then
      export QROX_Q8_EVEN=1 QROX_EXPECT_IDS="$p/story-q6-greedy80.ids" QROX_PREDICT=80
    else
      unset QROX_Q8_EVEN
      export QROX_EXPECT_IDS="$p/variable-q6-greedy.ids" QROX_PREDICT=64
    fi
    log=$(mktemp)
    trap 'rm -f "$log"' EXIT
    "${CARGO_TARGET_DIR:-target}/release/qrox" "$model_q6" --generate "$p/$task.ids" >"$log" &&
      bash benches/check_greedy.sh "$log" &&
      grep -E '^(usage=decode|mtp_calls=|mtp_committed=|mtp_depth=)' "$log"
  ) || exit 1
done
```

### 最大5候補の閾値を別入力で検証

先頭の採用、次の候補への延長、2個目以降の保持の順に百分率を指定する。
英語の自由生成 story のみで閾値を探索し、別入力ではそのまま使った。
候補は5ポイント刻みで先頭0〜100、延長50〜100、保持30〜min(延長,95)。
最初から採用しない場合も下書き1回と通常生成1回を計上する。
費用表は前節のMacの仮定であり、AMDでは現地で測った費用が必要。

```bash
p=profiles/m1-qwen4
export QROX_SHADOW_WIDTH_MS=42.75,69.56,92.89,123.19,149.47,162.20
export QROX_SHADOW_COST_MS=4,1.5
QROX_SHADOW_TUNE=1 QROX_Q8_EVEN=1 bash benches/mtp_shadow.sh \
  "$model_q6" "$p/story.ids" "$p/story-q6-greedy80.ids"
QROX_SHADOW_REPLAY=0,95,55 QROX_Q8_EVEN=0 bash benches/mtp_shadow.sh \
  "$model_q6" "$p/variable.ids" "$p/variable-q6-greedy.ids"
QROX_THREADS=4 QROX_Q8_EVEN=1 bash benches/mtp_policy.sh \
  "$model_q6" "$p/story.ids" "$p/story-q6-greedy80.ids" 0,95,80 0,95,55
```

|入力|設定|実モデル検証回数|実採択数|試算 ms|
|---|---|---:|---:|---:|
|story 80|0,95,80|40|39|3229.51|
|story 80|0,95,55|38|41|3153.85|
|variable 64|両方|12|51|1952.39|

最初の出力は対象外。通常のMTP実行で、両設定とも標準版とstory 80/80、
JSON転記 variable 64/64 が一致。storyは下書き採点60→57、検証列88→87、
棄却9→8と試算した。JSON転記で差はなく既定値は維持。

Mac 4スレッドで同一プロセスのstoryを4回測定。各回の設定とIDを個別確認した。

|保持 %|tok/s|major faults|下書き ms|本体 ms|logits ms|復元 ms|
|---:|---:|---:|---:|---:|---:|---:|
|80|1.208|845046|2928.98|57912.94|4249.02|155.58|
|55|5.549|168081|567.32|13214.19|325.87|97.49|
|55|14.980|1867|117.33|4772.01|270.71|87.28|
|80|14.516|6255|145.60|4913.28|267.99|91.48|

読み込みの影響が大きく、後半2回でも差がある。倍率の判定には使わない。

### 日本語の自由生成での不一致

自作の「真夜中の図書館で、誰もいないはずの書庫から小さな音が聞こえた。私は」
を特殊トークンなしで符号化した library.ids（19入力）と、標準CPU版で
2回一致した library-q6-greedy.ids（64出力）を保存した。標準は4スレッド、
repackなし、temperature 0、seed 42、ignore_eos 有効、prompt cache 無効。
Rust通常生成は QROX_Q8_EVEN=1 で5個目、0で8個目に初めて分岐。
最大2候補、延長95、保持80のMTPは同じ丸めのRust通常生成に各64/64一致した。
標準との速度比較から除外する。

偶数丸めで語彙の先頭32768行＋履歴から全248320行に広げると、下書きの採択は
19→22、本体検証は44→41回。下書きの語彙採点は56.69→186.25 ms。
どちらも5連続正解は0/59。先頭32768行で先頭閾値だけを0→75にすると、
延長95、保持55の試算では3417.89→2895.57 ms。通常生成の仮定2693.25 msを
上回り、英語storyでは3153.85→3204.13 msに増える。全語彙化も先頭閾値の
引き上げも一律には適用しない。

### 共有トークン投影の入力準備

`QROX_MTP_SHARE_TOKEN=1` の1位置の投影では、4ストリーム分の連結済み
f32入力（64 KiB）と残差のコピー（32 KiB）を省略した。残差全体のRMSを
求めた後、32要素ずつ正規化・量子化する。トークン部分のみ量子化後に複製。
複数位置、標準経路と本体検証は変更していない。

```bash
QROX_MTP_PREP_ITERS=30000 RUSTFLAGS='-C target-cpu=native' \
  cargo test --release --locked --bin qrox shared_input_matches_materialized_columns -- --nocapture
```

Mac合成入力、量子化ブロックの完全一致を確認。従来20702、20530 ns/行、
変更後18805、18662 ns/行。平均時間は約9.1%減。投影の行列積や他の層を
含まない。storyの下書き57回に単純に掛けると差は合計約0.11 msに限られる。

共有経路の変更後も保持55%で story は80/80、variable は64/64が標準版に一致。
story は検証38回、下書き986.86 ms、本体16853.84 ms、語彙279.59 ms、復元89.13 ms。
variable は検証12回、下書き528.53 ms、本体9843.51 ms、語彙181.60 ms、復元8.90 ms。
major faults は352727、209810で、速度の比較には不適。

### 直近8回の正解数で先頭候補の検証を抑える

`QROX_MTP_FIRST_WINDOW=1` は実験用。既定は0。先頭候補の正解が直近8回で
4回以下なら、採点済みの先頭候補の確率が75%未満のときに通常生成へ戻る。
明示した先頭閾値がさらに高ければそちらを守る。通常生成で決まったIDとも
候補を比較するため、予測が当たり始めれば解除される。履歴は生成ごとに初期化。
後続の閾値と本体による検証条件は維持。MTPの確率計算と延長閾値が必要。

Mac 4スレッド、Q6_K、最大5候補、先頭0、延長95、保持55、先頭32768行、
Q8偶数丸め。library 19入力64出力、同一プロセス内ABBAを2回実行。
各回ともRust通常生成と64/64一致。標準の参照とは5個目が異なるため、
**標準との速度比較から除外**。最初のABBAは順に3.677、13.798、13.334、
11.640 tok/s。初回のdecode major faultsは299391。2回目の全記録を以下に示す。
時間はms。下書き合計には見送り分を含む。見送りの下書きは呼び出し側で測った参考値で、合計に加算しない。通常生成の列は見送り後の本体処理。

|自動調整|tok/s|major faults|見送り|下書き合計|見送りの下書き|本体検証|語彙|復元|通常生成|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|無効|11.417|0|0|130.66|0|5029.71|270.51|70.77|0|
|有効|14.267|0|15|115.26|33.90|3287.05|186.29|51.02|761.09|
|有効|14.243|0|15|115.08|33.52|3276.34|186.44|51.53|772.48|
|無効|11.799|766|0|111.58|0|4847.10|294.98|69.10|0|

2回目の平均は11.608→14.255 tok/s。採択20→19、見送りを含む反復43→44。
先頭が外れたときの余分な検証を減らした。1例であり一般化できない。
同じ偶数丸めでstoryは標準80/80、variableは標準64/64に一致。
それぞれ見送り0、採択41と52。これらはページ読み込みが多く速度評価から除く。

標準参照との比較例。出力が一致しなければスクリプトは失敗する。

```bash
p=profiles/m1-qwen4
QROX_COMPARE_FIRST_WINDOW=1 QROX_THREADS=4 QROX_Q8_EVEN=1 \
  bash benches/mtp_policy.sh "$model_q6" "$p/story.ids" "$p/story-q6-greedy80.ids" 0,95,55
```

上の結果は2f2b2b9の方式。12e372aからは、通常生成への切替と1候補検証が
それぞれ3回以上になると、見送り後の実測時間も考慮する。見送った候補が
当たった割合を p とし、1候補検証の平均時間を (1+p) で割った値が
見送り時の平均以下なら、先頭閾値をユーザー設定に戻す。下書き時間は双方に、
復元時間は検証側に含める。p は見送り時の履歴からの推定で、入力によって変動する。
libraryの再試験で見送りは0、15、15、0、各64/64がRust通常生成と一致。
速度は3.637、13.795、14.354、11.475 tok/s。major faultsは279698、4245、
12、2078。初回の読み込みが重いため倍率は算出しない。

### 下書き語彙で履歴IDが集中する範囲を追加

`QROX_MTP_CLUSTER=1` はMTPの2ビット候補検索で、先頭の指定行と
履歴の16行タイルに最大8192行を追加する。先頭範囲外にある異なる履歴タイルが
512タイル幅に3個以上あれば、最も多く含む区間を中心に広げる。
使用するのは入力と確定済みの出力だけ。候補のQ8再採点と本体の全語彙検証は従来通り。
全行指定や `QROX_MTP_ADAPT_ROWS=1` と併用しない。既定は無効。

M1 Proの実モデル、4スレッド、library.ids、19入力64出力、偶数丸め、
先頭32768行、最大2候補、延長95、保持80。各プロセスの先頭1回を除いた
各条件4回の中央値。Aは従来、Bは追加あり。ページインのある試行も集計した。
各条件で下書きの採択数と本体検証回数は一定だった。

|順序|条件|採択/検証|下書き語彙 ms|下書き全体 ms|本体 ms|語彙 ms|復元 ms|tok/s|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|ABBA BAAB|A|19/44|35.79|114.34|2774.58|253.60|35.20|19.724|
|ABBA BAAB|B|22/41|38.40|108.05|2596.19|237.98|30.52|21.074|
|BAAB ABBA|A|19/44|35.66|114.98|2797.60|259.68|35.55|19.551|
|BAAB ABBA|B|22/41|38.88|109.08|2592.82|238.47|31.11|21.081|

下書きの語彙採点は計1,898,736行から2,105,136行に増えたが、
検証は3回減り、生成速度は6.8%と7.8%改善。18回ともRust通常生成と64 ID一致。
上記のとおりlibraryは通常生成の時点で標準と異なり、標準比の判定から除外する。
この例で探索幅を選んだため、他の日本語入力での再現性は未確認。

標準版の参照IDがある別の2入力を各ABBAで確認した。
storyは採択29/検証33、variableは41/21。各4回とも標準版と64 ID一致し、
探索行数と採択数は変わらなかった。再現例は以下。

```sh
p=profiles/m1-qwen4
export QROX_THREADS=4 QROX_COMPARE_CLUSTER=1 QROX_POLICY_CAP=2
QROX_Q8_EVEN=1 bash benches/mtp_policy.sh "$model_q6" "$p/story.ids" "$p/story-q6-greedy.ids"
QROX_Q8_EVEN=0 bash benches/mtp_policy.sh "$model_q6" "$p/variable.ids" "$p/variable-q6-greedy.ids"
```

#### 探索幅を決めた後の日本語追加例

「雨上がりの朝、駅前の小さなパン屋に入ると、店主が笑顔で」
（bakery.ids、17入力、特殊トークン追加なし）。同じCPU設定で標準版は
2回ともbakery-q6-greedy.idsの64個に一致。Rust通常生成は偶数丸めで
6個目、従来丸めで14個目に標準から分岐した。
偶数丸めで上記と同じ最大2候補のMTPを実行すると、先頭AとABBA BAABの全9回で
Rust通常生成の64個と一致した。採択16→19、検証46→43。
ウォームアップ後もdecodeのmajor faultが各回11,352〜240,671回あり、
生成速度の範囲はAが4.04〜11.04、Bが4.53〜11.82 tok/s。
時間短縮の判定から除外する。2例とも採択数は増えたが、
日本語全般での改善や標準との精度一致は確認できていない。

### Q8の逆数と日本語の分岐

`QROX_Q8_EVEN=1 QROX_Q8_DIRECT=1` はQ8_0の逆数をAVX版と同じ
`127 / max` で計算する。従来の偶数丸めはNEON版と同じ
`1 / (max / 127)`。既定は変更しない。EPYC 9V74での
[合成測定](https://github.com/bokuweb/qrox/actions/runs/53071873414) は
従来5.98、新方式5.89、5.83、従来6.02 ns/32要素。生成速度は未測定。

M1 ProのQ6実モデルで、標準CPU版に正解列を分岐直前まで逐次入力し、
Rust側では同じ列を一括入力した。表は最終層の最終位置の相対L2。
累積列の括弧は予測ID。層別では各層に標準版の入力を渡した。

|例と対象位置|丸め|累積|層別|
|---|---|---:|---:|
|library 5|既定|0.098185 (96450)|0.004189|
|library 5|偶数|0.085355 (95879)|0.003851|
|library 5|偶数＋直接除算|0.092905 (96450)|0.003851|
|bakery 6|既定|0.094132 (73175)|0.005330|
|bakery 6|偶数|0.130414 (96285)|0.005330|
|bakery 6|偶数＋直接除算|0.127804 (73175)|0.005330|

層別は全条件で標準の96450、73175に一致。累積の相対L2が小さくても
先頭候補が一致するとは限らない。直接除算のRust通常生成はlibraryで8個目、
bakeryで5個目に分岐した。bakeryの表では既に5個目まで正解を与えている。
以下の出力先は毎回新規ディレクトリを指定する。全層の中間値はローカル専用。

```bash
p=profiles/m1-qwen4
export LLAMA_RESIDUAL QROX_BIN QROX_THREADS=4
bash benches/mtp_divergence.sh "$model_q6" "$p/library.ids" "$p/library-q6-greedy.ids" 5 build/library5
bash benches/mtp_divergence.sh "$model_q6" "$p/bakery.ids" "$p/bakery-q6-greedy.ids" 6 build/bakery6
```

### 低確率の先頭候補に絞った検証の見送り

`QROX_MTP_WEAK_WINDOW=1` は確率50%未満の先頭候補だけを直近8回分記録する。
4件以上あり正解率が25%以下なら、先頭の確率閾値を最低50%にする。
通常生成で確定したIDも答え合わせに使う。1候補検証と見送りが各3回以上なら
既存の時間比較で通常の閾値に戻せる。後続候補の閾値は変えない。
`QROX_MTP_FIRST_WINDOW` との併用不可。既定は無効。
診断行のscoreは小数6桁に丸めた表示値で集計する。

```bash
p=profiles/m1-qwen4
export QROX_COMPARE_WEAK_WINDOW=1 QROX_THREADS=4 QROX_Q8_EVEN=1 QROX_POLICY_CAP=2
bash benches/mtp_policy.sh "$model_q6" "$p/story.ids" "$p/story-q6-greedy.ids"
```

Mac実モデル、4スレッド、64出力、先頭32768行、最大2候補、延長95、保持80。
bakeryは4回ともRust通常生成と全ID一致。標準と6個目で異なるため標準比から除外。
見送り5回と16回の中で正解は各1回。下書き時間には見送り候補も含む。
表の通常生成は見送り後のみ。時間はms。

|方式|見送り|採択|下書き|本体検証|語彙|復元|通常生成|major faults|tok/s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|無効|0|16|2923.10|58519.00|2879.56|231.66|0.00|860317|0.970|
|有効|5|16|1134.34|27989.17|488.73|103.91|2745.91|475782|1.898|
|有効|16|16|1664.54|20689.90|1656.66|79.81|7031.20|477516|1.984|
|無効|0|16|1428.97|30746.89|360.12|65.50|0.00|602100|1.901|

libraryもRust通常生成と各64 ID一致、標準とは5個目から異なる。
無効、有効、有効、無効の順で5.997、11.770、13.324、13.720 tok/s。
major faultsは146829、11023、5684、6926。各回採択19。
50%未満の候補13個は全て不正解で、うち9個を2試行とも見送った。
各条件の読み込み量が異なり、2例とも速度改善は確定できない。

標準版の参照IDとの照合はstory、variableで各4回とも64/64一致。
storyは採択29、各有効試行で不正解1回を見送った。variableは採択42、
各21反復で2候補とも全て正解し、見送りなし。順序は無効、有効、有効、無効。

|入力|tok/s|decode major faults|
|---|---|---|
|story|2.969、3.087、19.081、20.659|437390、301788、3829、29|
|variable|5.063、5.327、3.138、2.799|233764、212153、363195、348435|

各試行の読み込み量が異なるため倍率は算出しない。最大2候補では全採択でも
1反復あたり最大3トークン。4倍には検証自体の短縮か、さらに多くの候補を
同時に採択できる方式が必要となる。

### 入力例の続きだけで検証候補を作る試験

`QROX_MTP_PLAN_FIRST=1` は `QROX_MTP_COPY_WIDE=1` との併用が必要。入力例から
構成した出力列と、生成済みの全トークンが一致するとき、最大5候補を本体に渡す。
残りの出力枠から補正用に1枠を予約し、候補が COPY_MIN 以下ならMTPへ戻る。
検証済みの確定部分だけを次のMTPキャッシュ更新に使う。既定では無効。

M1 Pro、CPU 4スレッド、UD-Q6_K。variable 97入力、64出力。
予熱・従来・新方式の3回とも標準llama.cppの64 IDと一致。
全試行で外付けストレージへのアクセスが多く、3回の完了時点で残りの試行を中止。
従来方式の試行中にはビルドとテストも実行。以下は各1回の診断値であり、
速度差の推定やAMDの予測には使えない。

|方式|MTP呼出|転記採択|検証回数|本体 ms|語彙 ms|復元 ms|decode major faults|tok/s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|MTPの後に転記|11|41/41|11|26068|863|13|326156|2.237|
|入力例を先に検証|0|52/52|11|32770|414|1|399572|1.898|

両方式で各層・各検証内の重複を除くExpert重みは30,748,745,728バイト。
棄却だけに必要な重みは0バイト。MTPを省いても本体の読み出し対象は減らない。
自由生成のstory先頭12出力では予熱込み9回で標準版IDと一致し、直接転記は0回。
どちらもMTPが7候補中4候補を採択。CPUの使用率が大きく変動し、速度比較は保留。

variable の0始まりの位置33〜80を除いた49入力でも、12出力を確認した。
入力例から5候補を一括で採択し、その後MTPを2回呼び出した。予熱・従来・
新方式で全12 IDが一致。比較先はqroxの投機なしで、この短縮例には標準版の
参照IDがない。こちらも全3回でdecode時に10万件以上のmajor faultsがあり
以降の反復を中止した。KVのバイト単位での一致は未確認。

```bash
export QROX_THREADS=4 QROX_QSA_FLASH_INPUTS=1 QROX_MTP_COARSE_ROWS=32768
export QROX_COMPARE_MTP_COPY=3 QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_REJECT_HEAD=0
p=profiles/m1-qwen4
QROX_PREDICT=64 QROX_EXPECT_IDS=$p/variable-q6-greedy.ids \
  bash benches/mtp_depth.sh "$model" "$p/variable.ids"
```

### 延長しない候補だけを対象に検証を見送る試験

`QROX_MTP_SINGLE_WINDOW=1` で有効。既定は無効。先頭候補の確率が
延長閾値未満のときだけ直近8回の正誤を追跡する。4回以上観測して
正解が半数以下なら、その確率帯の候補を検証せず通常生成に切り替える。
下書き自体は行い、見送り時も通常生成の正解で履歴を更新する。
1候補検証と見送りが各3回以上になると、既存の時間比較で見送りが
割高なら元の閾値に戻す。明示した先頭閾値を下げない。
FIRST_WINDOW、WEAK_WINDOWとの同時指定は不可。

Mac M1 Pro、4スレッド、実モデルQ6、最大5候補、先頭0%、延長95%、
保持55%、先頭32768行。下書きは文脈処理込み。通常生成は見送り後の
本体処理のみ。時間はms。見送り時の下書きは下書き合計に含む。

|入力|有効|見送り|下書き|本体検証|語彙|復元|通常生成|major faults|tok/s|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|library 32|無効|0|824.22|11711.91|424.08|46.55|0|193314|2.356|
|library 32|有効|15|122.13|1877.08|69.96|19.07|1164.25|1023|8.959|
|library 32|有効|15|133.39|1950.86|103.97|29.94|1179.81|0|8.967|
|library 32|無効|0|230.75|8575.43|385.51|96.84|0|25|3.264|
|story 80|無効|0|1626.46|35089.78|806.29|181.56|0|538194|2.095|
|story 80|有効|7|1387.92|27821.84|469.62|201.46|3665.08|460233|2.354|
|story 80|有効|6|1663.56|32008.65|1199.95|227.34|4023.62|437544|2.019|
|story 80|無効|0|1187.36|27368.99|534.78|180.24|0|381376|2.698|

libraryの各回はRust通常生成32 IDと一致し、標準版とは5個目に分岐。
投機検証は23→10回、採択は7→5、通常生成を含む反復は23→25回。
後半2回のdecode CPU時間は有効7.53秒、無効10.68秒。
storyは全4回で標準版80 IDと一致。採択41→39、反復38→40。
decode CPU時間は順に24.82、24.35、23.99、24.16秒で明確な改善はない。
両入力ともページ読み込みやCPU使用率が安定せず、倍率の判定から除外。
時間比較で制御するため実行ごとに見送り回数は変わり得る。

```bash
p=profiles/m1-qwen4
export QROX_COMPARE_SINGLE_WINDOW=1 QROX_THREADS=4 QROX_Q8_EVEN=1
bash benches/mtp_policy.sh "$model_q6" "$p/story.ids" "$p/story-q6-greedy80.ids" 0,95,55
# libraryは同じ丸め設定のRust通常生成の先頭32 IDを指定
bash benches/mtp_policy.sh "$model_q6" "$p/library.ids" "$library_rust32" 0,95,55
```

#### 1候補の検証費用を分離した比較（2b2f53d）

前節と同条件。見送りの費用比較から長い下書きを1候補に縮めた検証を外した。
有効時の1候補検証のうち、比較に使ったのはlibraryで4/8回、storyで18/24回。
各入力をABBAで一度通した後、別プロセスでABBAとBAABを各1回実行。
Aは無効、Bは有効。各4回の中央値。時間はms。CPUはdecodeの合計CPU時間。

|入力|有効|見送り|採択|下書き|本体検証|語彙|復元|通常生成|CPU|tok/s|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|library 32|無効|0|7|68.95|2588.38|143.21|38.09|0|9688.83|10.714|
|library 32|有効|15|5|82.73|1108.93|60.84|16.83|780.42|6926.25|14.737|
|story 80|無効|0|41|149.39|5021.02|265.47|87.93|0|17556.50|14.270|
|story 80|有効|7|39|139.97|4039.27|227.02|78.17|367.70|16124.76|16.349|

storyは全回で標準版の80 IDに一致。libraryはRust通常生成32 IDに一致し、
標準版と5個目で分岐。major faultsはlibrary 0〜163493、story 0〜8714。
特にプロセスの初回が不安定で、2入力の差を他の環境や標準版比に外挿しない。
逆順は前節のコマンドに `QROX_POLICY_ORDER=BAAB` を指定する。

#### 見送った候補が正解なら直ちに費用を再評価（9936d33）

先頭閾値以上、延長閾値未満だけを追跡。比較可能な検証が3回以上あり、
見送った候補が正解だった場合、見送りが3回に達する前でも費用を比較する。
正解は通常生成で確定したIDと照合する。既定では無効。

前節と同じ入力・設定でABBAとBAABを各1回。事前の暖機はなし。
storyは8回とも標準版80 IDと一致。無効時は38検証41採択、
有効時は33検証39採択と通常生成7回。libraryは8回ともRust通常生成32 IDに一致。
無効時は23検証7採択。有効時の1回は18検証6採択と通常生成6回、
残り3回は10検証5採択と通常生成15回。標準版との分岐は残る。
major faultsはstory 142984〜448907、library 0〜221984。
ページ読み込みの影響が大きいため速度判定から除外。

### 低確率の先頭候補だけを追跡する再生テスト

Q6の保存済み実モデルログから先頭候補の確率が0.5未満の箇所を抽出。
テストではその採否だけを順に再生し、確率は一律0.25、下書き込みの通常生成を
8 ms、2列検証を10 msと仮定した。これらは制御のための仮の値で、速度の測定値ではない。
正しい候補を見送ると次の下書き位置が変わるため、そこで集計を終了する。

| 入力 | 低確率の候補数 | 不採択になる検証を回避 | 最初に見送る正解の位置（低確率候補内） |
|---|---:|---:|---:|
| library | 13 | 11 | なし |
| bakery | 20 | 5 | 8 |
| story | 22 | 2 | 13 |

libraryで通常生成を11 msに変更すると、3回の試行後に検証に戻る。
見送り時も本体が次のトークンを選ぶ。下書き計算は残る。
再生はトークン列やKV状態の一致を検証しない。日本語の既知の分岐も未解消。

```sh
RUSTFLAGS='-C target-cpu=native' cargo test --locked --bin qrox low_window_
QROX_COMPARE_LOW_WINDOW=1 QROX_THREADS=4 QROX_Q8_EVEN=1 QROX_POLICY_CAP=2 \
  bash benches/mtp_policy.sh "$model_q6" profiles/m1-qwen4/story.ids profiles/m1-qwen4/story-q6-greedy.ids
```

### 最初の不一致で候補を分岐する場合の検証幅

`benches/mtp_shadow.rs` の `hindsight_siblings` は、最大6列に収まる範囲で
最初の不一致に上位候補を足した場合の事後選択。正解がr位、直前までの一致がh個なら
検証は1+h+r列、進むのはボーナス込みでh+2位置。棄却した枝の子は引き継がない。
順位不明なら分岐しない。通常生成と直線の検証も各位置で選べる。
追加の下書きと状態復元は無料と仮定し、分岐の計算時間は同じ列数の直線の検証で代用した。

上記のMacの費用表 `QROX_SHADOW_WIDTH_MS=42.75,69.56,92.89,123.19,149.47,162.20`
で保存済みの各1例を再集計。上位候補の上限を1〜5に変えても自由生成79位置は
2554.07 ms、JSON転記63位置は1714.89 msで変わらなかった。例えば先頭で2位が正解なら
3列92.89 msを使って2位置進むより通常生成2回85.50 msが安い。
回数だけの計算で上位8候補まで許すと自由生成31→25回だが、そちらは6列制限も
追加列の費用も含まない。ツリーの実装を測った値ではなく、AMDへの外挿にも使えない。

### 棄却直後の1回だけ先頭候補を絞る実験

`QROX_MTP_REJECT_PCT=50` は本体が下書きの一部でも棄却した後、
次のMTP提案に限り先頭確率の下限を50%に上げる。既存の下限が高ければ維持する。
見送って通常生成した場合もそこで解除する。転記による延長では更新しない。
既定は0。下書きの先頭採点費用は残り、本体の余分な列と復元の削減を狙う。

Macの実モデル各1例の記録を再生。先頭0、延長95、保持55、最大5候補。
複数の下限を同じ記録で探索しており、独立評価ではない。時間は上記の幅別費用、
下書き4 ms/候補、棄却復元1.5 ms/回による試算。実行時間の実測ではない。

|記録|採択数（両方）|本体実行数（両方）|棄却回数 0→50|試算 ms 0→50|
|---|---:|---:|---:|---:|
|story|41|38|8→7|3153.85→3125.54|
|library|20|43|29→23|3417.89→3248.03|
|variable|51|12|0→0|1952.39→1952.39|

libraryは通常生成の試算2693.25 msより遅く、標準版との出力差も未解消。
同じ採択数でも本体検証の幅が変わるため、実機では全出力IDを照合する。
再生は `QROX_SHADOW_REPLAY=0,95,55` と上記の幅・費用で
`QROX_MTP_REJECT_PCT` を0と50に変える。実モデル比較は次の通り。

```sh
QROX_COMPARE_KEEP_PCT=6 QROX_COMPARE_SECOND_DEPTH=5 \
QROX_COMPARE_SECOND_KEEP=55 QROX_COMPARE_SECOND_EXTEND=95 \
QROX_COMPARE_REJECT_PCT=50 QROX_MTP_COARSE_ROWS=32768 \
bash benches/mtp_depth.sh "$model" "$prompt"
```

初回は通常生成、その後は0,50,50,0,50,0,0,50の順。
`QROX_COMPARE_SECOND_FIRST=1` で逆順にする。別途同条件の標準版と比較する。

### DFlash2 の検証幅を制限した場合の下書き短縮

`QROX_DFLASH_PREFIX3=1` は単独生成で CAP2 または CAP3 を指定するときの実験用設定。
既定は無効。既知の先頭位置と、確信度の判定に必要な2位置だけを5層に通す。
通常の語彙射影も2位置に絞る。幅2048の AVX-512 VNNI 環境では2列用の既存カーネルを使う。
履歴KVと本体のロールバック用領域は従来通り。短縮時の `clipped` は3位置までしか観測できない。
パネル化した下書き層とは併用不可。疎な語彙でも2位置だけを射影する。パネル化した出力層は従来の射影を使う。

```bash
QROX_COMPARE_DFLASH_PREFIX3=1 QROX_COMPARE_DFLASH_CAP3=1 \
QROX_EXPECT_IDS="$greedy_ids" QROX_PREDICT=64 \
bash benches/dflash_single.sh "$model" "$drafter" "$prompt"
```

CAP2 は `QROX_COMPARE_DFLASH_CAP3` を `QROX_COMPARE_DFLASH_CAP2` に変更。
通常生成、従来幅、短縮、短縮、従来幅、通常生成の順で実行し、
生成ID、確定数の推移、検証幅、短縮経路の実行回数を検査する。
通常生成は qrox 内の対照で、標準 llama.cpp は別途同じ入力・生成長で測る。
自由生成と転記は別に集計する。

Mac 4スレッド、Qwen4 UD-Q6_K の実出力重み、合成入力6種類、
全248320行の上位16件を比較した。各方式12回の中央値は従来の
ストリーミング射影32.919 ms、2位置18.392 ms。先頭2候補位置のIDとスコアが一致。
これは語彙射影と上位選択だけの測定で、本体の検証や復元を含む tok/s は未測定。

[EPYC 9V45 の測定ログ](https://github.com/bokuweb/qrox/actions/runs/53086842961)
は GitHub Actions の4スレッド、native ビルド。下書き5層は固定した
DFlash2 実重みと合成隠れ状態・履歴を使用。各方式12回の中央値。
先頭3位置の正規化前後とセレクター出力をビット単位で比較した。
語彙射影は別の試験で、重みも入力も合成。上位16件のID・スコアを照合した。

| 対象 | 従来 ms | 短縮 ms | 時間削減 |
| --- | ---: | ---: | ---: |
| 下書き5層、位置96 | 15.784 | 9.483 | 39.9% |
| 下書き5層、位置956 | 16.775 | 10.230 | 39.0% |
| 下書き5層、位置4127 | 18.678 | 11.684 | 37.4% |
| 合成語彙射影・上位選択 | 21.966 | 12.821 | 41.6% |

再実行は `gh workflow run rust-q8.yml -f dflash_context=prefix3`。
AVX-512 VNNI 非対応ランナーはスキップするため、ログに
`prefix_ms` と `two_ms` があることを確認する。
CAP3 で一度に確定できるのは最大3トークン。
4倍目標の158.40 tok/sには全採択でも1サイクル18.94 ms以下が必要で、
棄却時はさらに厳しくなる。c8a.8xlarge 32スレッドでの採択・検証・復元込みの評価は未実施。

### DFlash2 の自由生成で最初に外れる位置を調べる

標準版の story 9 ID と greedy 出力80 ID を連結し、一括 prefill で全層の
残差を保存する。各予測時には既知の最後のトークンをアンカーとし、その直前までの
残差から層20、24、28、32、36の入力を再構成する。未来の ID は照合だけに使う。
比較対象は次の5 ID が揃う76位置。窓は重なっており、独立した76件ではない。
同じ重みで通常版と短縮版の下書き状態を別々に更新し、先頭2位置の予測 ID、
上位16件の順序、1位と2位のスコア差、下書きKVを照合する。

```bash
# LLAMA_RESIDUAL は benches/llama-residual.c からビルドした実行ファイル
mkdir -p build
export QROX_REPLAY_IDS=build/story89.ids QROX_REFERENCE=build/story89.bin
cat profiles/m1-qwen4/story.ids profiles/m1-qwen4/story-q6-greedy80.ids > "$QROX_REPLAY_IDS"
QROX_ISOLATE_LAYERS=1 QROX_REFERENCE_FLASH=auto \
  "$LLAMA_RESIDUAL" "$model" "$QROX_REFERENCE" 0 < "$QROX_REPLAY_IDS"
QROX_FIRST_SHARD="$model" QROX_DFLASH="$drafter" QROX_REPLAY_PROMPT=9 \
  RAYON_NUM_THREADS=4 RUSTFLAGS="-C target-cpu=native" \
  cargo test --release --locked --bin qrox profile_dflash_replay -- --ignored --nocapture
```

Mac 4スレッド、Q6実重み、DFlash2。制限語彙では先頭の指定行に加えて
履歴中の ID も候補に含めた。連続一致数は先頭から最初の不一致まで。
不一致時の順位はセレクターで並べ替えた上位16件の中での正解の順位。

| 語彙 | 連続一致 0/1/2/3/4/5 | 初回不一致時の正解順位 2/3–4/5–16/圏外 | 模擬確定数 / 回数 |
| --- | --- | --- | --- |
| 8192＋履歴 | 30/18/15/5/5/3 | 9/12/11/41 | 79/35 |
| 32768＋履歴 | 28/17/15/6/7/3 | 12/12/15/34 | 79/33 |
| 全248320 | 28/17/15/6/7/3 | 13/13/17/30 | 79/33 |

模擬確定数は先頭から一致数＋1だけ進み、次の5 ID を照合できなくなった時点で終了。
全語彙と32768＋履歴は平均2.394トークン。158.40 tok/s を達成するには、
この進み方なら下書き・本体検証・復元等を合計して平均15.11 ms以内が必要。
標準39.60 tok/s の1トークン分は25.25 ms。下書きだけを無料にしても
検証が標準の1トークンと同じ時間を要するなら4倍に届かない。
1例の一括 prefill による診断で、逐次生成との一致や実効速度は未確認。

比較用に入力を `variable.ids` と `variable-q6-greedy.ids` の連結に替え、
`QROX_REPLAY_PROMPT=97` で数字列のJSON転記も再生した。3語彙設定とも
60位置の連続一致数は 0/1/1/2/3/53、模擬確定数は62/11回（平均5.636）。
こちらも合成課題1件で、Agent全般の測定ではない。短縮を一律に使うと
長く一致する区間で確定数を制限するため、既定値は変更しない。

2入力×各3設定の計408位置で短縮前後の照合に成功。
32768＋履歴での語彙射影・選択の累積時間は物語76回で321→158 ms、
転記60回で586→325 ms。テスト用の順位記録を含み、2入力を同時実行した
負荷下の単発値。短縮版の測定には3個目以降の候補が含まれない。
上表の5候補の模擬確定数と短縮版の時間を組み合わせて速度を推定できない。

### 直近の確定数で次の下書き幅を切り替える

`QROX_DFLASH_ADAPTIVE_WIDTH=1` は単独生成の実験用設定。最初は5候補を出し、
確定数（本体の1トークンを含む）が2以下の検証が2回続くと、次から2候補に絞る。
3トークン以上確定した直後に5候補に戻る。両モードともスコア差による
検証幅制限を併用する。固定の CAP2、CAP3、PREFIX3 や下書き層のパネル化とは併用しない。

```bash
p=profiles/m1-qwen4
QROX_COMPARE_DFLASH_ADAPTIVE_WIDTH=1 QROX_DFLASH_SPARSE=1 QROX_DFLASH_VOCAB=32768 \
QROX_EXPECT_IDS="$p/story-q6-greedy80.ids" QROX_PREDICT=80 \
bash benches/dflash_single.sh "$model" "$drafter" "$p/story.ids"
```

同一プロセスで通常生成、従来の検証幅制限、動的下書き、動的下書き、
従来の検証幅制限、通常生成の順に比較する。全出力IDの一致を要求する。
`short_calls` は実際に短縮した回数で、確定数の履歴から再計算して照合する。

上記の残差再生テスト（語彙32768＋履歴）では、全方式で比較可能な
出力長に切りそろえた。各位置で得た予測とスコア差をもとにスケジュールを
模擬し、最後の検証幅は残り出力長で制限した。下書き位置はアンカー込みで
通常6、短縮3として集計。検証位置は本体に要求する幅の合計。

| 入力・出力長 | 制御 | 本体呼び出し | 短縮回数 | 下書き位置 | 検証位置 |
| --- | --- | ---: | ---: | ---: | ---: |
| story 76 | 従来 | 39 | 0 | 234 | 99 |
| story 76 | 固定短縮 | 42 | 42 | 126 | 96 |
| story 76 | 動的 | 41 | 25 | 171 | 98 |
| variable 60 | 従来 | 11 | 0 | 66 | 61 |
| variable 60 | 固定短縮 | 21 | 21 | 63 | 61 |
| variable 60 | 動的 | 11 | 0 | 66 | 61 |

転記の例では固定短縮による本体呼び出しの増加を回避した。
物語では下書き位置が26.9%減った一方で、本体呼び出しは2回増えた。
逐次生成での出力・復元とAMDでの実効速度は未検証。既定では無効。

### 2位置を共有するExpertの一時領域

[AMD EPYC 9V74 での合成測定](https://github.com/bokuweb/qrox/actions/runs/53090116142)。
同じExpertの重みを繰り返し使い、連続位置と非連続位置を交互に処理。
gate / up、SiLU、再量子化、down を含む1組の中央値（µs）。
down は両方とも Q6_K。実モデルのルーティングや同期は含まない。

| gate / up | 通常 | バッファ再利用＋連続入力の借用 | スタック上の2位置専用処理 |
| --- | ---: | ---: | ---: |
| Q6_K | 127.99 | 127.56 | 127.95 |
| Q5_K | 153.89 | 153.32 | 153.78 |

通常処理との出力のビット一致を確認。差が0.4%未満なので本番経路には追加しない。
再現は `RUSTFLAGS="-C target-cpu=native" cargo test --release --locked --bin qrox inline_pair -- --include-ignored --nocapture --test-threads=1`。

### DFlash の分岐候補の再生

上記の `profile_dflash_replay` に `QROX_REPLAY_TREE=1` を指定する。
各深さで語彙射影の上位16件を共有し、親ごとにセレクターのスコアを再計算する。
16件内で正規化した確率を経路に沿って掛け、積が大きい順に枝を追加する。
未来の正解IDは木の構築には使わない。テスト時のみ有効。

- `mode=0` は従来の直列5候補。1〜3は木の5、9、15候補。いずれもアンカーを1枠加える。
- `hits` は重なる全窓での連続一致数の合計。実際の進み方は `calls` で比較する。
- `calls` は一致数＋1ずつ進む模擬検証回数。最後に確定する数は残りトークン数まで。
- `slots` は全回で固定幅を使った検証枠数。比較対象の直列方式も幅を短縮しない。

分岐後の本体の状態更新や棄却時の復元は実行しない。検証回数が減る割合は、
1回あたりのコストが同じと仮定した場合にのみ時間短縮率に対応する。

Mac でのQ6残差再生、語彙32768＋履歴。各欄は模擬検証回数 / 検証枠数。

| 入力 | 直列6枠 | 木6枠 | 木10枠 | 木16枠 |
| --- | ---: | ---: | ---: | ---: |
| story 76 | 33 / 198 | 31 / 186 | 30 / 300 | 29 / 464 |
| variable 60 | 11 / 66 | 11 / 66 | 11 / 110 | 11 / 176 |

物語の6枠では1回の処理コスト増を6.45%未満に抑えられれば直列固定幅より速くなる。
ただしスコア差で幅を切った従来方式は39回 / 99枠。木6枠では検証位置が88%増える。
JSON転記では検証回数に変化なし。どちらも1例なので一般化できない。

### 下書き語彙の自動切り替え

`QROX_MTP_VOCAB=auto` または `QROX_DFLASH_VOCAB=auto` を指定する。
[ds4のMTP](https://github.com/antirez/ds4/blob/main/docs/QWEN4_35B.md#generation-with-mtp)
を参考に、qroxで既に探索する履歴中のIDを考慮した。各下書きの開始時に、
確定済みの履歴（入力を含む）の末尾16トークンで初めて出現したIDを調べる。
範囲外の新規IDが1つ以下になる最小の先頭行数を4,096、32,768、98,304、248,320から選ぶ。
この範囲に履歴のIDまたは該当ページを追加する。本体の検証は全語彙。
下書きの確信度や棄却率は変わり得る。既定は従来どおり全語彙。
全語彙専用のMTPの確率制御とは併用しない。

再現は上記 `profile_dflash_replay` を通常設定と
`QROX_DFLASH_VOCAB=auto` で実行する。再生時は履歴の追加分を個別のIDで評価する。
`windows_per_tier` は4段階それぞれの窓数。`rows` は各方式で実際に訪れる開始位置ごとに、
履歴と重複しない語彙行を1回ずつ数えた合計。物理的なメモリ転送量とは異なる。

Mac、Q6の保存済み残差とDFlash2実重み。各欄は `mode=trim` の
模擬検証回数 / 検証位置数 / 下書きの語彙評価行数。いずれも履歴のIDを追加。

| 課題・出力長 | 全語彙 | 固定32,768 | 自動 |
| --- | ---: | ---: | ---: |
| story 76 | 39 / 95 / 9,684,480 | 39 / 99 / 1,278,030 | 39 / 99 / 1,605,700 |
| library 60 | 42 / 100 / 10,429,440 | 45 / 120 / 1,475,936 | 42 / 105 / 9,398,414 |
| variable 60 | 11 / 61 / 2,731,520 | 11 / 61 / 360,470 | 11 / 64 / 139,354 |

日本語の `library` では `library.ids` と `library-q6-greedy.ids` を連結して
一括prefillし、`QROX_REPLAY_PROMPT=19` を指定した。60窓のうち52窓で全語彙に戻る。
全語彙と比べると、3例とも自動方式で模擬検証回数は変わらず、検証位置数は3〜5増加。
英語の物語では固定32,768の方が少ない行数で同じ検証回数・位置数になった。
実効速度の比較には下書きと本体の両方のコストを含める必要がある。

#### 自動語彙での逐次生成確認

Mac 4スレッド、Q6、story 9入力・64出力、DFlash2。上記
`benches/dflash_single.sh` の動的下書き比較で `QROX_DFLASH_VOCAB=auto`、
`QROX_DFLASH_SPARSE=1`、`QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy.ids`、
`QROX_PREDICT=64`。通常生成2回、検証幅制限2回、動的下書き2回の全出力が
標準版64 IDと一致。DFlashの区間で58トークン確定、検証幅制限は33回78位置、
動的下書きは34回77位置。外付けSSD、同時負荷のある環境で通常生成だけでも
0.862、0.376 tok/sと大きく変動。投機4試行の下書き合計は各1.68〜3.69秒、
本体検証は各37.03〜107.47秒。自動語彙のオンオフ比較やAMDの速度推定には使えない。

### DFlash検証時の埋め込みとPLEの省略

`QROX_DFLASH_TRIM_INPUTS=1` は検証幅が2〜5に決まった時点で、末尾の
トークン埋め込み、n-gramの読み出し、PLEの射影を省く。下書き側の語彙制限とは独立。
通常の6列の作業領域は維持し、末尾には最後の有効な入力を複製する。
畳み込みの履歴には有効な列だけを追加し、棄却時はその列数から確定数を引いた分を戻す。
単独・並列PLE・状態再利用時に限定し、PLE射影キャッシュ使用時には従来経路を使う。
既定では無効。

```bash
p=profiles/m1-qwen4
awk '{for(i=1;i<=NF && n<24;i++){print $i;n++}}' "$p/story-q6-greedy.ids" >build/flash-24.ids
QROX_COMPARE_DFLASH_INPUTS=1 QROX_DFLASH_SPARSE=1 QROX_DFLASH_VOCAB=auto \
QROX_EXPECT_IDS=build/flash-24.ids QROX_PREDICT=24 \
bash benches/dflash_single.sh "$model" "$drafter" "$p/story.ids"
```

同一プロセスで通常生成、従来、入力省略、入力省略、従来、通常生成の順。
検証ごとの確定数の列と出力IDの一致を確認する。入力省略の各試行では
`dflash_skipped_inputs` が検証回数×6から検証位置数を引いた値と一致することも確認する。

Mac 4スレッド、Q6実モデルで6試行とも標準版の先頭24 IDと一致。
`QROX_MMAP_Q8=1 QROX_QSA_FLASH_INPUTS=1 QROX_DFLASH_MTP_EXPERTS=1 QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_BORROW_PAIR=1 QROX_FUSE_GATE2=1 QROX_GDN_PREFIX=1` を併用。
下書きありの4試行はいずれも10回検証、22位置中18確定、検証ごとの確定数も一致。
入力省略の2試行とも60位置から38位置を省略（63.3%）。幅2が8回、幅3が2回。
生成速度は実行順で0.584、0.214、0.683、0.762、2.423、3.270 tok/s。
通常生成の前後だけでも5倍以上変動したため、速度改善の根拠にはできない。
幅4・5の実モデル比較とAMDでの測定は未実施。

### DFlashの検証幅と下書き精度の切り分け

`QROX_DRAFT_TRIM=1 QROX_DFLASH_CONSERVATIVE=1` で従来の検証幅を上限にする。
上位2候補のスコア差をシグモイドで確率に近似し、先頭からの積を累積して
期待確定数を求める。これを「固定費1位置相当＋検証位置数」で割った値が最大の幅を選ぶ。
4候補連続で差が1以上なら従来の幅を維持する。固定費と確率は未校正で既定は無効。
`QROX_COMPARE_DFLASH_CONSERVATIVE=1` を指定して `benches/dflash_single.sh` を実行すると
通常、従来、新方式、新方式、従来、通常の順に検証する。

Q6実モデルの保存済み中間状態と正解列を使った `profile_dflash_replay`。
`QROX_DFLASH_SPARSE=1 QROX_DFLASH_VOCAB=auto`。各セルは検証回数 / 位置数。
cost1～4は上限を従来幅に制限せず固定費を変えた場合。速度の実測値ではない。

| 例 | 出力数 | 従来 | cost1 | cost2 | cost4 | 新方式 |
|---|---:|---:|---:|---:|---:|---:|
| 物語 | 76 | 39/99 | 39/100 | 36/111 | 34/135 | 39/99 |
| JSON転記 | 60 | 11/64 | 12/62 | 12/64 | 11/64 | 11/64 |
| 日本語 | 60 | 42/105 | 42/98 | 42/125 | 42/163 | 42/103 |

各位置での連続一致数を既知とし、途中で正しい候補を捨てて次の有利な位置へ
移る選択まで許した場合の最小検証回数も動的計画法で求めた。
物語33回（2.30トークン/回）、JSON転記11回（5.45）、日本語42回（1.43）。
この下書き列では自由生成2例とも、1回の検証が通常の1トークンと同じ時間で
下書き・復元が無料でも幅制御だけで4倍に届かない。JSON転記でも4倍には
全費用を含む平均1回の処理時間を通常の1.36トークン分以内に収める必要がある。
これは正解列を使った診断で、ハードウェア上の速度上限ではない。

Mac 4スレッド、前節と同じ実モデル設定で `library.ids` を逐次生成。
64出力の通常生成が保存済み標準版と8個目で分岐し、外部照合は失敗。
12出力で再検証すると通常・従来・新方式の各2試行は互いに全ID一致し、
全試行で標準版との最初の差は8個目。従来と新方式はどちらも5回の検証で
7トークン確定、検証位置は17から16に減った。通常生成が前後で3.217から
16.261 tok/sに変動しており、速度向上や標準版との同等性は確認できない。

`story.ids` の先頭24出力は6試行すべて標準版と一致。従来と新方式は
ともに10回の検証で18トークン確定、22位置。実行順の速度は2.323、9.820、
14.520、10.364、13.671、12.641 tok/s。AMDでの測定は未実施。

### 残差ゲートの sigmoid と標準出力の照合（ee57feb）

`QROX_HC_SIGMOID=1` で NEON / AVX-512 の近似を有効にする。既定は無効。
`cargo test --release --bin qrox profile_hc_sigmoid -- --ignored --nocapture`
で射影と混合を含むゲート処理を4スレッドで測定。各方式80試行の中央値（µs）。
Mac は `QROX_FIRST_SHARD` に Q6 の先頭ファイルを指定し、第0層の実重みを使用。
[Xeon 8573C の実行記録](https://github.com/bokuweb/qrox/actions/runs/53097068703)
は合成重み。どちらも合成入力で、出力の最大絶対差は 5.97e-8 未満。

|同時位置数|M1 Pro 既定|NEON|Xeon 既定|AVX-512|
|---:|---:|---:|---:|---:|
|1|126.69|120.31|189.22|177.99|
|2|229.52|225.44|300.30|283.90|
|3|338.56|310.00|424.26|399.05|
|6|642.69|593.17|739.48|693.86|

Mac の実モデルでは下記を各設定・各入力で別プロセスとして実行。
同一プロセスでの比較は library の出力不一致を検出して停止した。
並行実行でディスク競合があるため速度の評価からは除外した。

```bash
p=profiles/m1-qwen4
for name in library bakery story variable; do
  for mode in 0 1; do
    QROX_MMAP_Q8=1 QROX_QSA_FLASH_INPUTS=1 QROX_THREADS=4 QROX_FUSE_GATE=1 \
      QROX_HC_SIGMOID=$mode QROX_PREDICT=32 \
      target/release/qrox "$QROX_FIRST_SHARD" --generate "$p/$name.ids" |
      grep -E '^(hc_sigmoid=|seq=0 ids=)'
  done
done
```

保存済みの `*-q6-greedy.ids` と最初に異なる出力位置（1始まり）。

|入力|既定|NEON|
|---|---:|---:|
|library|8|23|
|bakery|14|6|
|story|32個一致|2|
|variable|32個一致|32個一致|

library の入力19個と標準の先頭7出力を与え、各層の入力を標準版の残差に戻して
最終位置を照合した。相対L2誤差が最大の第14層（0始まり）は既定0.00501453、
NEON 0.00501452。第39層はどちらも0.00375260。この診断は26位置の一括処理であり、
逐次生成での分岐原因までは特定できない。ゲート単体の時間短縮を理由に
既定値は変更しない。AMDでの生成速度と出力一致は未検証。

### 下書き候補の交差照合と DFlash の候補再採点（266815e）

`QROX_MTP_REJECT_HEAD=1` または `QROX_DFLASH_REJECT_HEAD=1` の検証時、
下書きIDの本体スコアを別の検証位置にも使う。位置 i で候補が負けた場合、
i までの全語彙を走査し、i より後だけを省略する。同点なら小さいIDが勝つ。
`QROX_DFLASH_PROBE_HEAD=1` を併用すると、さらに先頭の下書きで既に選んだ
16候補を本体で再採点する。MTP の `QROX_MTP_PROBE_HEAD=1` も幅3〜6で使用可能。
追加の再採点は既定で無効。早期棄却で後続列の積和は減るが、
訂正に使う列では全行の重みを読む。

[AMD EPYC 9V45 のCPUテスト](https://github.com/bokuweb/qrox/actions/runs/53098422544)
で `profile_cross_reject` を実行。合成Q8重み248,320行×2,048要素、
検証幅3、4スレッド、各12回の中央値。16候補の追加再採点は含まない。

|条件|従来 ms|交差照合 ms|
|---|---:|---:|
|全候補一致|14.263|14.237|
|末尾行が先頭の誤りを証明できる場合|13.905|10.839|

後者は2個目の候補が先頭の正解になるよう構成した例。先頭の訂正を維持して
496,640行分の後続列の採点を省いた。Macでは全候補一致時も41.55→28.52 msと
変動したため比較から除外した。いずれも c8a の生成速度は示さない。

保存済み Q6 中間状態と DFlash2 実重みで `profile_dflash_replay` を実行。
`QROX_DFLASH_VOCAB=auto QROX_DFLASH_SPARSE=1`、`mode=trim`。先頭候補が
外れたときに、検証対象の別の下書き位置または先頭の16候補に正解IDが
含まれたかを数えた。正解以外のIDでも先頭候補に勝てる場合がある。
本体での再採点時間や実際の省略量は含まない。

|入力|検証回数|先頭の外れ|別位置に正解|16候補または別位置に正解|該当する後続位置数 / 全検証位置数|
|---|---:|---:|---:|---:|---:|
|story|39|14|0|13|16 / 99|
|library|42|25|0|9|11 / 105|
|variable|11|0|0|0|0 / 64|

`QROX_COMPARE_DFLASH_PROBE=1` で `benches/dflash_single.sh` を実行すると、
通常、交差照合、16候補追加、16候補追加、交差照合、通常の6試行になる。
出力ID、確定数の列、再採点回数を検査する。ログの `early_rejects` は
先頭以外の全列を全行で省略した回数で、交差照合だけで省略できた場合も含む。

Mac 4スレッド、前述の入力省略比較と同じ Q6 実モデル設定に
`QROX_DFLASH_SPARSE=1 QROX_DFLASH_VOCAB=auto QROX_COMPARE_DFLASH_PROBE=1`。
`story.ids` の先頭24出力は6試行すべて保存済み標準版と一致。
下書きありの4試行とも10回検証、22位置中18確定、確定数の列も一致した。

|試行|追加採点|全後続列の早期棄却回数|省略行数|本体検証 秒|出力層 秒|tok/s|
|---:|---|---:|---:|---:|---:|---:|
|1|なし|計測外|978432|158.05|18.88|0.121|
|2|あり|3|992256|201.06|23.05|0.090|
|3|あり|3|993024|74.18|8.99|0.180|
|4|なし|計測外|983296|99.79|12.40|0.146|

省略行数の平均差は11,776行。全22位置×248,320行の約0.22%で、
追加採点自体の費用は含まない。並列実行中の棄却通知のタイミングでも省略量は変動する。
通常生成は前後で0.185、0.214 tok/s。実モデルでの高速化は確認できず、
追加採点は既定で無効のまま。4試行すべて本体検証が出力層の7倍以上を占めた。

### 同じ検証の先頭だけを残した場合の Expert 読み出し

保存済みの `mtp5.routes`（合成の Python・Rust 入力を使った実モデルの
5位置検証15回、計600層分）で、各層40バイトの先頭から8×位置数バイトを
取り、その中の異なるIDを数えた。層間・検証間の再利用は仮定しない。

|位置数|異なるExpertの合計|1層平均|別々に処理した場合の個数÷合計|
|---:|---:|---:|---:|
|1|4800|8.000|1.000|
|2|7697|12.828|1.247|
|3|10142|16.903|1.420|
|4|11847|19.745|1.621|
|5|13452|22.420|1.784|

全位置が確定し、各Expertのサイズが一律の場合の個数比。既存のグループ化で
共有済みの分も含む。UD-Q6_Kの層別バイト数、DRAM転送量、生成速度は未測定。
長い候補を選んだ例に偏るので、通常の2位置検証の代表値にはできない。

`QROX_PROFILE_MTP_EXPERTS=1` では `mtp_expert_prefix` に先頭から残す位置数、
`width` に元の検証幅を出す。同じwidth内で `unique_bytes / committed` を
比較すると、追加位置で初めて読んだ重みと実際の確定数を加味できる。
同じExpertだけを使う位置も確定数に含む。最終位置までの合計は従来の
`mtp_expert_traffic_calls` と照合する。短くした後の再提案やKV復元時間、
下書き・語彙の費用は再現しないため、幅の既定値は変更しない。

### Expert読み出し量による下書き長の調整（実験用）

`QROX_MTP_EXPERT_GUARD=1` は単独生成、grouped、2スレッド以上、
下書き上限2〜5で使う。最大幅で4回検証し、同じ4回の各接頭辞について
論理バイト数の合計を確定数の合計で割る。最小となる下書き長が上限より
短ければ次の8回に適用し、その後は最大幅で測り直す。短い方を優先するのは
同率の場合だけ。検証や棄却後の復元処理は共通。既定は無効。
`mtp_expert_guard_cuts` は次回の上限を縮めた回数で、実際の検証幅の
分布は `mtp_expert_width` で確認する。最終回の後の決定を含む。

```bash
QROX_COMPARE_EXPERT_GUARD=3 QROX_THREADS=32 QROX_PREDICT=112 \
  QROX_EXPECT_IDS="$llama_greedy_ids" bash benches/mtp_depth.sh "$gguf" "$prompt_ids"
```

上限は2〜5。最初の通常生成をウォームアップとし、下書き1個、指定の固定幅、
自動調整、通常生成の順に往復する。各回の出力IDを照合する。
`QROX_EXPECT_IDS` は同じ入力の標準版greedy出力IDを空白区切りで指定する。
省略時はqrox内の一致のみを調べる。自由生成とJSON転記は別々に測る。

#### AMD合成測定

[同一カーネルでの往復比較](https://github.com/bokuweb/qrox/actions/runs/53102474201/attempts/6)。
EPYC 9V74、4スレッド、合成GGUF、入力41、出力112、単独、同じ入力で各2回の平均。
全モードで通常生成と出力IDが一致した。各時間は1生成中のMTP部分の合計（ms）。
採択は下書きに対する数で、確定数には本体のトークンも含む。

|下書き|tok/s|採択数|検証回数|下書きms|本体ms|語彙ms|復元ms|論理MB/確定|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|通常|10.17|–|–|–|–|–|–|–|
|1|12.17|39|67|560|6929|1006|86|776|
|2|10.93|52|54|901|7557|1039|110|755|
|上限2 自動|11.50|48|58|769|7227|1014|98|748|
|3|9.54|58|48|1189|8597|1184|119|736|
|上限3 自動|10.49|50|56|935|7890|1107|106|756|

[幅1〜5の別試行](https://github.com/bokuweb/qrox/actions/runs/53102621719/attempts/3)
では通常10.00、1個11.83、2個10.74、3個8.81、4個9.40、5個8.96 tok/s。
この試行では幅によって有効なカーネルも異なる。6位置分の計測が40層×検証回数に一致。
同一カーネル比較で自動調整は固定2、3個より速いが、1個に届かなかった。
固定3個では1個より論理MB/確定が小さくても本体時間が約24%増えた。
次の判断には本体の実時間を含める。この結果はc8a実機や実モデル、標準llama.cpp
との速度比を示すものではない。

### DFlash2の先頭候補を次の一致確率で再評価

`profile_dflash_replay` に `QROX_REPLAY_LOOK=1 QROX_DFLASH_SPARSE=1` を追加。
自動調整には `QROX_DFLASH_VOCAB=auto` を指定。未指定なら固定3段階を比較する。
保存済みのQ6中間状態とDFlash2の実重みを使用したMac上の再生試験。
先頭の選択に正解IDは使わない。各方式でアンカーと下書き2個を検証し、
最後だけ残り出力数で制限する。スコア差による幅短縮は比較の両側で無効。

先頭候補を a、その後の候補を b とする。先頭16候補のセレクターのスコアから
確率を見積もり、親ごとに2位置目の16候補を再採点する。
2個までの連続一致数の期待値 `p(a) × (1 + max_b p(b|a))` を最大化する。
この値の上限は `2 × p(a)` なので、既に選んだ候補を超えられない親以降は省く。
先頭の確率の分母は全候補に共通なので計算しない。通常版と短縮版で選択した
2つのIDと探索した親の数が等しいことも照合した。

各欄の検証回数は確定済み出力を同じ長さまで進めた回数。
追加の親は先頭1位以外を採点した延べ数。改善・悪化は新方式が訪れた
同じ開始位置で従来候補と比べて確定数が変化した回数。

|入力|語彙|出力数|従来回数|先読み回数|追加の親|交代|改善|悪化|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|物語|自動|76|36|36|6|1|0|1|
|物語|8192|76|37|37|7|2|0|1|
|物語|32768|76|36|36|6|1|0|1|
|物語|248320|76|36|36|6|1|0|1|
|日本語|自動|60|42|42|11|2|0|0|
|日本語|8192|60|46|46|7|1|0|0|
|日本語|32768|60|44|44|7|1|0|0|
|日本語|248320|60|42|42|9|2|0|0|
|JSON転記|自動|60|21|21|0|0|0|0|

9条件とも検証回数は減らなかった。物語では候補の交代により1回の確定数が
減っても、後の開始位置の変化で最終的な回数が同じになった。日本語は
語彙8192から全語彙に広げると46→42回。自動調整も42回だった。
各入力は1例で、語彙違いは同じ正解列を再利用している。
この先読みはテスト専用に留める。検証本体とKV復元を含む生成速度は測定していない。

### DFlash2の未使用候補を確定後に再採点する

`QROX_DFLASH_SUFFIX=1` は単独の6位置検証で `QROX_DRAFT_TRIM=1`、
grouped、並列実行、bridge無効、prefix3無効を前提とする実験。既定は無効。
DFlashの5位置×16候補とセレクターの特徴量を次回のために保存する。
直前の開始位置から1〜4個進み、新規下書きなら全語彙を読む場合に限り、
確定済みの末尾IDを親として残りを順番に再採点する。先頭のスコア差が2以上なら
再利用し、それ以外は新規提案。成功しても連続では使わない。
本体が訂正したIDも親にできる。古い候補集合に正解がなくても本体で訂正する。
検証上限は残りの候補数+1。確定した履歴から下書きのKVを毎回更新する。
`dflash_calls` は新規提案数、`dflash_reused` は再利用数。

Macでの中間状態の再生は `profile_dflash_replay` に
`QROX_REPLAY_SUFFIX=1 QROX_DFLASH_SPARSE=1 QROX_DFLASH_VOCAB=auto` を追加。
元の開始位置からの再採点で5候補のIDとスコア差のビット一致を確認。
各欄は新規提案数 / 本体検証回数 / 検証位置数。前節と同じ正解列を使用。

| 課題 | 再利用なし | 差2以上 | 差2以上かつ全語彙時のみ |
| --- | ---: | ---: | ---: |
| story 76 | 39 / 39 / 99 | 30 / 39 / 104 | 39 / 39 / 99 |
| variable 60 | 11 / 11 / 64 | 10 / 12 / 65 | 11 / 11 / 64 |
| library 60 | 42 / 42 / 105 | 32 / 42 / 103 | 34 / 42 / 102 |

全語彙時に絞ると library で下書きの語彙評価行数が9,398,414から7,411,854へ
約21%減った。制限しない場合、転記では本体検証が1回増えたため採用しない。
再生では本体の検証回数が減った例はなかった。

実生成では Mac 4スレッド、Q6、DFlash2、前節と同じ設定で
`QROX_COMPARE_DFLASH_SUFFIX=1 QROX_DFLASH_SPARSE=1 QROX_DFLASH_VOCAB=auto QROX_PREDICT=16`
を指定して `benches/dflash_single.sh` を library.ids で実行。
通常生成、従来、再利用、再利用、従来、通常生成の順に
0.658、0.567、0.350、0.387、0.282、1.079 tok/s。
qrox内で全16 IDが一致。前述の標準版との8個目の差は未解消。
再利用は両試行とも3回、新規提案が8→5回、検証が8→8回、検証位置が23→22。
下書き合計は従来3.56、2.58秒、再利用1.88、2.67秒。
本体処理は18.73〜37.54秒と変動が大きい。高速化は確認できず、既定では無効。

story.ids は `QROX_DFLASH_VOCAB=248320 QROX_PREDICT=24` とし、
`QROX_EXPECT_IDS` に標準版の先頭24 IDを指定。全12試行で一致。
語彙を固定したため、上の自動選択時の再生とは再利用条件が異なる。

|実行順、tok/s|通常|従来|再利用|再利用|従来|通常|
|---|---:|---:|---:|---:|---:|---:|
|初回|2.304|9.956|11.967|16.708|14.382|16.201|
|再測定|12.641|13.549|7.589|8.116|8.423|8.251|

従来の新規提案10回、検証10回22位置に対し、新規7回と再利用2回、検証9回21位置。
両者とも投機区間の確定数は18。試行間で速度の優劣が逆転した。
再測定の再利用経路では下書き339〜548 msに対し本体1,642〜1,867 ms。
復元や出力層の前に本体だけで下書きの3倍以上を要した。AMD実測は未実施。

### DFlash2の検証で共有できたExpert重み

上の実生成コマンドに `QROX_PROFILE_MTP_EXPERTS=1 QROX_DFLASH_MTP_EXPERTS=1`
を追加。単独の幅制限ありの検証で、各層の各Expertを最初に使った位置に
gate、up、downの量子化データ長を計上する。1位置で各層8個、同じ層では
全Expertが同じサイズなので、先頭位置のバイト数に検証幅を掛けると
共有なしの量になり、確定数を掛けると逐次生成相当になる。
実測した経路から計算した論理量で、DRAM転送量や速度比ではない。
共有Expert、下書き、出力層、投機区間外の通常生成は含まない。

- `grouped` は1回の検証内で同じExpertを1度だけ数えた量。
- `separate` は検証した全位置を個別に計算した場合の量。
- `serial` は確定した位置だけを個別に計算した場合の量。
- `discarded` は棄却した位置だけで使ったExpertの量。groupedに含む。
- `shared_pct` は separate に対する削減率、`vs_serial` は grouped / serial。

Mac 4スレッド、Q6、24出力。単位は10億バイト。並びは通常、従来、再利用、
再利用、従来、通常。storyは全語彙固定、variableは自動選択。

|入力と方式|検証回数|grouped|separate|serial|discarded|vs_serial|
|---|---:|---:|---:|---:|---:|---:|
|story 従来|10|12.286|17.382|14.222|1.398|0.864|
|story 再利用|9|11.463|16.592|14.222|1.050|0.806|
|variable 従来|3|8.555|14.222|14.222|0|0.602|
|variable 再利用|3|8.555|14.222|14.222|0|0.602|

両入力とも全6試行で保存した標準版の先頭24 IDに一致。各方式2試行で
読み出し量も一致した。投機区間はいずれも18個確定。story では再利用で
従来より6.7%減り、逐次換算より19.4%減った。variable は全18位置が
確定し、再利用は発動せず、グループ化だけで39.85%減った。
それでも1回6位置で先頭1位置の平均3.61倍の重みが必要だった。
この経路でさらに検証幅を広げる場合も、新規に触れるExpertが多いと
確定数の増加ほどには読み出し量を削減できない。
通常生成の速度も大幅に変動し、AMDでの速度向上は未確認。

### DFlash2の検証幅を追加のExpert重みと採択率から選ぶ実験

`QROX_DFLASH_ROUTE_WIDTH=1` は単独生成、grouped、並列、幅制限あり、
bridge無効、`QROX_DFLASH_MTP_EXPERTS=1` で利用する。既定は無効。
前節の比較コマンドで `QROX_COMPARE_DFLASH_SUFFIX=1` を
`QROX_COMPARE_DFLASH_ROUTE_WIDTH=1` に替える。両方式で経路を計測する。
候補の並びと本体による訂正方法は共通。履歴は生成の開始時にリセットする。

1. 追加位置ごとに、その位置で初めて使うExpert重みを先頭位置の量で割り、
   過去に検証した回の平均を取る。事前値は0.5を2回分。
2. スコア差を1、2、4で区切り、区間ごとに条件付き採択率を更新する。
   事前値はスコア差のシグモイドを4回分。棄却位置は失敗1回、
   その先は観測なし。幅いっぱい確定した場合は全候補を成功とする。
3. 先頭の1個と、条件付き採択率の累積積の和を期待確定数とする。
   先頭1、下書き仮定0.25、追加位置の平均の合計で割り、最大の幅を選ぶ。
   幅は通常2〜6で、末尾や利用可能な候補数による上限を守る。
   下書き仮定は実測時間ではなく、出力層、復元、同期時間を個別には扱わない。

`profile_dflash_replay` に `QROX_REPLAY_ROUTE_WIDTH=1 QROX_DFLASH_SPARSE=1 QROX_DFLASH_VOCAB=auto`
を指定。保存した正解列上の実モデル下書きを使用。棄却時の経路は保存していないため、
追加位置ごとの新規重みを先頭の25%、50%、75%と仮定した感度分析。
各欄は検証回数 / 検証位置数。

|入力|従来|上限なし25% / 50% / 75%|上限あり25% / 50% / 75%|
|---|---:|---|---|
|story 76|39/99|36/121、38/101、38/96|39/99、39/99、39/98|
|variable 60|11/64|11/64、12/64、12/62|11/64、11/64、11/64|
|library 60|42/105|42/96、44/93、44/91|44/105、44/103、44/102|

上限なしは `bounded=false` の再生用試作。実生成のフラグは上限ありを使う。
従来の `draft_live` を上限とし、先頭4個のスコア差がすべて1以上なら
その幅を維持する。library で検証が2回増えたため既定にしない。

Macで上限なしの試作を実生成で比較。前節と同じ4スレッド、24出力、
今回は両入力とも自動語彙。story では従来の検証10回22位置が
10回25位置になり、確定数は共に18。論理量は12.286から13.462 GBに
9.6%増え、うち棄却分は1.398から2.573 GBに増えた。標準版24 IDと一致。
通常生成の速度も試行前後で1.161から0.637 tok/sに変動しており、
速度の優劣は判定できない。

上限なしの variable（入力97、出力24）では両方式とも検証3回18位置、
18確定、棄却分0、論理量8.555 GB。標準版24 IDと一致。

上限ありの story（入力9、出力24）は通常、従来、新方式、新方式、従来、通常の順で実行。
標準版24 IDと一致。従来と新方式の各2試行とも検証10回22位置、18確定、
論理量12.286 GB、うち棄却分1.398 GB。増加を防いだが削減もない。
通常生成が前後で0.556から11.027 tok/sに変動し、時間の比較には使えない。
上限ありの variable と library は再生のみ。いずれもAMDでの速度を示すものではない。

### 検証位置の追加費用を考慮したDFlash2の分岐

`profile_dflash_replay` に `QROX_REPLAY_TREE=1 QROX_DFLASH_SPARSE=1 QROX_DFLASH_VOCAB=auto`
を指定。保存したQ6残差と実際の下書き重みから再生。候補16件内のsoftmaxで求めた
条件付き確率を経路上で掛け合わせる。上位の経路を順に追加する木と、
各段で最上位だけを選ぶ直列で比較する。どちらも最大6位置（アンカーを含む）、
残り1個の末尾以外は最低2位置。アンカーは既知で本体が最低1個を確定する。

- 1位置追加の費用を1、アンカーと下書き等の固定費を `fixed` とした。
  その場合の総費用は `(fixed - 1) × 検証回数 + 位置数`。実測時間ではない。
- 採択数の期待値を経路の確率の和で近似し、予想確定数を費用で割った値が
  改善する間だけ位置を追加する。直列の `keep_long=true` は先頭4候補とも
  スコア差が1以上なら残り最大6位置を維持する。
- `wins` は木の訪問位置で、同数の直列候補より一致が長くなった回数。
  `oracle_chain` と `oracle_tree` は未来の正解を使い、各開始位置で幅1も許して
  動的計画法で最小化した（費用、検証回数、位置数）。実装可能な速度ではない。
- 実際の分岐ごとの状態更新、KV復元、経路ごとのExpert重みの違いは含まない。
  1例ずつの再生であり、ライブ生成への適用は行わない。

固定費を4位置分と仮定した場合の検証回数 / 検証位置数を示す。費用は検証回数の3倍と検証位置数の和。

| 入力 | trim | 確率で直列幅を調整 | 高信頼時に長さ維持 | 確率で分岐 | wins | 最小費用 直列 / 木 |
|---|---:|---:|---:|---:|---:|---:|
| 英語 76 | 39/99 | 38/101 | 38/106 | 37/102 | 1 | 175/180 |
| 転記 60 | 11/64 | 12/64 | 11/64 | 12/64 | 0 | 93/93 |
| 日本語 60 | 42/105 | 42/99 | 42/107 | 41/102 | 1 | 186/183 |

確率で調整した直列と木の費用は英語で215→213、転記で100→100、日本語で225→225。
英語でも37回合計の分岐管理費が追加2位置分に達すると差が消える。
転記は既存のtrimの費用97を上回る。木は優先順位により直列の続きが候補から
落ちるため、未来を使って幅を選んでも直列より不利な例がある。実行時の採用は見送る。

### 下書き先頭の候補数と選択精度

`profile_dflash_replay` に `QROX_REPLAY_WIDE=1 QROX_DFLASH_SPARSE=1 QROX_DFLASH_VOCAB=auto`
を指定。上と同じQ6保存状態で、trimで実際に先頭候補を検証する位置だけを比較した。
第1列を独立に再計算し、上位16個のIDとスコア、再選択後の1位が元の経路と一致することを検査。
各列は正解が候補内にあった回数。右端は再選択後の正解数。

| 入力 | 対象 | 16 | 32 | 64 | 128 | 256 | 1位正解（全幅共通） |
|---|---:|---:|---:|---:|---:|---:|---:|
| 英語 | 39 | 38 | 38 | 38 | 38 | 38 | 25 |
| 転記 | 11 | 11 | 11 | 11 | 11 | 11 | 11 |
| 日本語 | 41 | 25 | 29 | 31 | 33 | 36 | 16 |

各幅とも正解への変化、正解からの変化はともに0。日本語では候補を増やすだけでは
新たに含まれた11個の正解を選べなかった。位置は固定しており、誤答同士の変化や
後続トークンの一致、生成速度は評価していない。実行時の候補数は16を維持する。

### DFlash2 の候補再評価と追加学習済み重み

同じMac上で `profile_dflash_replay` に
`QROX_REPLAY_SUFFIX=1 QROX_DFLASH_SPARSE=1 QROX_DFLASH_VOCAB=auto` を指定。
上のQ6保存状態を使い、各位置の下書き先頭の一致と、trimで実際に進んだ場合の
検証回数 / 検証位置数を数えた。先頭一致の分母には、直前の一括検証で飛ばされる位置も含む。
`prefix` は全開始位置で先頭から連続一致した長さの合計で、重なりがある。

起点は下書きモデルへの入力に含まれるが、後続位置はマスクされる。そこで上位16件の
元スコアに加えるセレクターの補正を先頭・後続別に変更した。
RadixArkで係数1のとき、すべての開始位置で5トークンとマージンのビット一致を確認。

| 先頭 / 後続の係数 | 英語 | 日本語 | 転記 |
|---|---:|---:|---:|
| 1 / 1 | 39/99 | 42/105 | 11/64 |
| 0 / 0 | 39/117 | 43/131 | 12/61 |
| 0 / 1 | 41/107 | 44/106 | 11/64 |
| 1 / 0 | 38/102 | 42/127 | 12/61 |
| 1 / 0.5 | 37/101 | 42/103 | 12/65 |

先頭を0.5倍にすると日本語で先頭一致22→20、1.5倍では19。
後続だけ0.5倍にすると英語で検証回数が減る一方、転記で増えた。実行時の係数は変更しない。

追加モデルは次のリビジョンから取得し、配布元のSHA-256と照合した。
いずれも同一のconfigと81個のBF16テンソル構成を持つ。読み込み時に
全体のファイルサイズの代わりに、ヘッダーを除く790,317,568バイトの連続性を検査する。
モデルの同一性はファイルのハッシュで別途確認する。

- [Universal](https://huggingface.co/KyokoTanaami/Universal-Qwen4-35B-A3B-DFlash2/tree/db1dc8bc3b92aceb7aba106a2013310b9550bd63) `f1881b5d861c74b182d26e08dea818c9ae5b04d5f655e75bca005c43e7c64e81`
- [incoai](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c57d1bbcaafd9d1f76926faeec721d46328d4272) `9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1`

各欄は先頭一致数、検証回数 / 検証位置数。係数はすべて1。

| 下書き | 英語76位置 | 日本語60位置 | 転記60位置 |
|---|---:|---:|---:|
| RadixArk | 48、39/99 | 22、42/105 | 60、11/64 |
| Universal | 44、42/118 | 21、42/104 | 60、11/64 |
| incoai | 45、37/102 | 21、42/112 | 60、11/64 |

incoaiは英語で検証回数が2減るが、検証位置が3増える。日本語で検証位置が7増え、
転記では差がなかった。各1例の短い保存状態から長文での効果は判断できない。
いずれも実生成速度、生成精度、AMDでの性能を示す値ではない。モデルの推奨は変更しない。

### DFlash2 の候補16件から連続一致の確率を見積もる

`QROX_DFLASH_SCORE_PREFIX=1` は単独生成の実験用。各位置でセレクターの
補正後の上位候補16件に softmax を適用し、先頭から選んだ候補の確率を掛ける。
積が0.4未満になった位置から先を検証対象から外す。通常のマージン判定と
残り長の制限も適用する。従来の2位置以上の検証経路を維持する。
この推定値は16件に限定したもので、本体の採択確率とは異なる。
本体は従来どおり全語彙で検証する。下書きの計算そのものは省かない。
既定は無効。suffix再利用、conservative、route_width との同時指定は不可。

Macで RadixArk の実重みと保存済みQ6状態を使って再生した。
`QROX_DFLASH_SPARSE=1 QROX_DFLASH_VOCAB=auto` で
`profile_dflash_replay` の `width_conf` と `width_oracle` を確認する。
数字は本体検証の回数 / 検証した位置の総数。実生成速度ではない。

|方式|英語76位置|日本語60位置|転記60位置|
|---|---:|---:|---:|
|従来のtrim|39/99|42/105|11/64|
|先頭だけ判定、最小1位置|40/94|44/96|11/64|
|連続一致、最小1位置|40/90|44/87|11/64|
|連続一致、最小2位置|39/95|42/96|11/64|
|正解を事前に使う下限|33/76|42/60|11/60|

下限は各開始位置で一致した長さ+1までの全ての進み方から、残りの呼び出し回数が
最小になるものを末尾から動的計画法で選ぶ。1位置の検証も許す。実行時には使えない。
最小2位置で閾値を0.5に上げると英語39/93、日本語42/93、転記12/64。
3例とも検証回数が増えなかった0.4を試した。閾値選択と再生には同じ短い例を使用した。

#### 実モデルでの64トークン生成

M1 Pro、CPU 4スレッド、UD-Q6_K、sparse、語彙auto。各入力を同一プロセスで
通常、trim、新方式、新方式、trim、通常の順に生成。story と variable は各6回とも
保存済みの標準llama.cpp greedy IDに全64個一致。library は最初の通常生成が
8個目で分岐したため比較を中止した。新方式での日本語の一致は未確認。

|入力|通常 tok/s 初回・最後|trim tok/s|新方式 tok/s|本体検証回数 trim→新方式|検証位置 trim→新方式|
|---|---:|---:|---:|---:|---:|
|story|6.88 / 19.79|12.39 / 17.83|15.76 / 16.75|33→33|78→76|
|variable|4.47 / 18.78|23.38 / 30.17|28.98 / 30.38|11→11|62→61|

story の新方式2回目は下書き461 ms、本体2772 ms、語彙216 ms、復元20 ms。
variable は同じ順に152、1681、133、0.45 ms。本体が依然として支配的。
同じ方式での時間差が大きく、検証位置削減による高速化は確認できない。既定は無効。
冒頭の再生表とは対象長が異なる。AMDの実測値には換算しない。

### 標準版の入力処理と逐次生成の境界をそろえた残差診断

`QROX_REPLAY_PREFILL=auto` を下記のスクリプトに指定すると、Rust側でも
プロンプトの後は標準の既知の出力を1個ずつ与える。指定しないと従来の一括診断。
1系列、入力と既知の出力は合わせて120個まで。残差ファイルはローカルで扱う。

```bash
p=profiles/m1-qwen4
export LLAMA_RESIDUAL QROX_BIN QROX_THREADS=4 QROX_REPLAY_PREFILL=auto
bash benches/mtp_divergence.sh "$model_q6" "$p/library.ids" "$p/library-q6-greedy.ids" 8 build/library8-seq
bash benches/mtp_divergence.sh "$model_q6" "$p/bakery.ids" "$p/bakery-q6-greedy.ids" 5 build/bakery5-seq
```

M1 Pro、CPU 4スレッド、UD-Q6_K。各セルは最終位置の第39層の相対L2と予測ID。
「入力のみ」「生成のみ」はその期間中だけ第0〜38層の出力を標準版の残差に差し替える。
キャッシュ自体はRustで更新するため、過去の位置の影響は残る。全層の入力を
差し替える診断には標準版の計算が必要で、推論の高速化や精度改善の実績には含めない。

|入力・Q8設定|差し替えなし|入力のみ|生成のみ|全期間|
|---|---:|---:|---:|---:|
|library 8 既定|0.08461 / 95879|0.04464 / 97248|0.00963 / 97248|0.00375 / 97248|
|library 8 偶数|0.09726 / 200699|0.06415 / 95879|0.01053 / 97248|0.00453 / 97248|
|library 8 偶数＋直接除算|0.08947 / 95879|0.06310 / 95879|0.00993 / 97248|0.00642 / 97248|
|bakery 5 既定|0.10300 / 193857|0.07898 / 160306|0.00748 / 193857|0.00456 / 193857|
|bakery 5 偶数|0.10693 / 193857|0.08229 / 193857|0.00878 / 193857|0.00456 / 193857|
|bakery 5 偶数＋直接除算|0.10009 / 160306|0.10264 / 193857|0.00944 / 193857|0.00456 / 193857|

library は入力19個と標準出力7個、標準の上位は97248 (13.338185) と
200699 (13.333655)。既定の通常生成と同じ95879への分岐を再現した。
bakery は入力17個と標準出力4個、標準の上位は193857 (13.176898) と
160306 (13.111005)。直接除算での通常生成の分岐を再現した。
両方とも生成中の差し替えで3設定とも一致したが、入力だけの差し替えは
bakery の既定で逆に不一致になった。対象は2位置のみで、生成中のどの演算が
原因かは未特定。量子化の既定は変更しない。

### DFlashの後続位置を中間層で打ち切る試行

Macの保存済みQ6残差とDFlash2実重みで `profile_dflash_replay` に
`QROX_REPLAY_LENS=1 QROX_DFLASH_SPARSE=1 QROX_DFLASH_VOCAB=auto` を指定。
中間層の残差を最終出力用のMixとQ8で処理し、下書きの16候補を再採点した。
他候補が下書き先頭を閾値＋係数×下書きの1位と2位の点差より大きく上回ると、
その位置は最後まで評価して後続を省く。正解列と分岐した後の残差は使用せず、
分岐を検出できなかったときは残りの位置も全層を通すと仮定した。

層数10通り、閾値9通り（無効を含む）、係数5通りを同じ3例で探索した。
各例で本体呼び出しが増えず、合計の位置×層数が最小の共通設定の一つは
8層終了時、閾値4、係数0。全期間で候補を打ち切ったのは計3回だった。

|例|本体呼び出し|従来の位置×層数|中間判定あり|
|---|---:|---:|---:|
|英語76位置|39|3960|3928|
|日本語60位置|42|4200|4136|
|転記60位置|11|2560|2560|

合計10720から10624へ0.90%減。28層終了時、閾値0、係数0では日本語で
42回から55回に増えた。係数0.5でも50回。再採点、同期、KV復元の時間や
Expertの共有は含まず、位置×層数から実効速度は求められない。
この試行では実行時の分岐を追加する根拠が弱いためテスト専用に留めた。

### DFlash2 で正解位置の Expert を何バイト共有できるか

Mac 上の実重みを使った再生診断。Qwen4 UD-Q6_K に入力と出力の固定列を
まとめて与え、全40層で各位置の上位8 Expert を記録する。16層では
1 Expert が 2,301,952 バイト、残る24層では 2,580,480 バイト。
同じ列の llama.cpp の保存済み残差から RadixArk の DFlash2 を
自動語彙で再生した。qrox と標準版で中間値が異なることがあるため、
両者を組み合わせた推計であり、生成速度や DRAM 転送量の測定ではない。

各開始位置で、現在位置と連続一致した下書きまでを区切りの候補とする。
同じ検証内で同じ層の同じ Expert は1回だけ読み、検証間では再利用しない。
各候補の読み出し量に残りの列の最小量を足し、末尾から順に最小値を決める。
未来の正解を使い、棄却位置や復元、下書き、共有 FFN、Attention、出力層の費用を
一切含めない楽観値。完全予測ではすべての下書きが正解と仮定する。

単位は十進 GB。幅は現在位置を含む検証位置数。各課題1例。

|例|1位置ずつ|DFlash2 幅上限3|DFlash2 幅上限6|完全予測 幅上限6|
|---|---:|---:|---:|---:|
|英語の物語 76位置|60.05|43.13|41.04|29.34|
|日本語の説明 60位置|47.41|38.97|38.97|19.32|
|転記 60位置|47.41|35.96|29.44|29.21|

日本語では幅を3から6に増やしても読み出し量は減らず、完全予測との開きが大きい。
転記では下書きを完全予測に置き換えても、幅上限6のままでは 1% も減らない。

現行の下書き長を超える完全予測も仮定すると、読み出し量が単独の
4分の1以下になる最小の幅上限は英語26、日本語19、転記40だった。
幅上限16ではそれぞれ 19.05、12.50、18.50 GB。
この値は Expert 重みだけの指標で、4倍速の必要条件や達成値を意味しない。

再現には上記の `profile_dflash_replay` と同じ環境変数を設定する。
`QROX_REPLAY_IDS` は入力と出力を連結したもの。入力に依存する Expert ID を
出力するため、標準エラーはローカルの一時ファイルだけに保存する。

```bash
set -eu
umask 077
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
xargs <"$QROX_REPLAY_IDS" >"$tmp/ids"
env -u QROX_DFLASH -u QROX_REFERENCE QROX_TRACE_ROUTE_IDS=1 QROX_PRUNE_LAST=0 QROX_PREFILL240=1 QROX_PREFILL_TAIL=1 \
 QROX_THREADS=4 QROX_PREDICT=1 QROX_MMAP_Q8=1 \
 cargo run --release --locked --bin qrox -- "$QROX_FIRST_SHARD" --generate "$tmp/ids" \
 >"$tmp/out" 2>"$tmp/routes"
QROX_REPLAY_ROUTES="$tmp/routes" QROX_DFLASH_VOCAB=auto QROX_DFLASH_SPARSE=1 \
 cargo test --release --locked --bin qrox profile_dflash_replay -- --ignored --nocapture
```

### 単一系列の転記末尾を直前の検証に含める実験

Mac CPU 4スレッド、実モデル UD-Q6_K、variable.ids 97入力、64出力。
最初の試行で通常の6位置検証10回は4.011 tok/s、既存の可変幅36+24は
6.396 tok/s。各1回で、入力込みの時間は31.25秒と29.96秒。
いずれも qrox 内の比較で、自由生成や llama.cpp 比の数値ではない。

可変幅の単独転記で QROX_LOOKUP_SHORT=1 を指定すると、残り8〜35のうち
6で割った余りが2〜3でも、実候補と最大4位置のキャッシュ余裕があれば
検証幅を切り上げる。4〜5の余りには既存の末尾処理も有効になる。
下書きモデル使用時は対象外。今回の出力では36+24と個別3回が36+30になった。

| SHORT | 検証位置 | 採択/提案 | decode 秒 | tok/s |
|---|---:|---:|---:|---:|
| 1 | 66 | 62/64 | 48.478 | 1.300 |
| 0 | 60 | 58/58 | 27.490 | 2.292 |
| 0 | 60 | 58/58 | 32.328 | 1.949 |
| 1 | 66 | 62/64 | 22.719 | 2.773 |

全試行で variable-q6-greedy.ids と64/64一致。先頭の試行はテストの
コンパイルと重なり、逆順で優劣が反転した。平均時間も改善せず既定は無効。
c8aでの速度は未測定。

```bash
QROX_THREADS=4,4,4,4 QROX_LOOKUP_SHORT=1,0,0,1 QROX_EXAMPLE=1 \
 QROX_DRAFT_ADAPTIVE=1 QROX_PREDICT=64 QROX_PRUNE_LAST=1 QROX_PREFILL240=1 \
 QROX_PREFILL_TAIL=1 QROX_MMAP_Q8=1 QROX_QSA_FLASH_INPUTS=1 QROX_DRAFT_TRACE=1 \
 qrox "$QROX_FIRST_SHARD" --generate profiles/m1-qwen4/variable.ids
```

### 逐次生成の最終位置で選ばれたExpertと残差の変化

上の逐次診断で `QROX_TRACE_SCALAR_ROUTES=1` を追加すると、1位置の
FFNで選ばれた8個のIDをローカルの標準エラーへ記録する。入力内容を
推測できる可能性があるため、生のトレースは共有しない。
`benches/mtp_divergence.sh` は最後の生成位置について通常のRust実行と
各層の入力残差を標準版に差し替えたRust実行を比較し、IDを出さずに
集合差の個数を集計する。どちらもルーターとKV更新はRustで実行するため、
標準版のExpert選択との直接比較ではない。

M1 Pro CPU 4スレッド、実モデル UD-Q6_K。既存の標準版残差を再使用。
40層×8個、順番だけの変化は除外。層番号は0始まり。最大増分は通常実行で
標準残差に対する相対L2が前層から最も増えた量。

|位置|Q8設定|入れ替え数 / 320|最大増分|層|その層の入れ替え数|通常の出力ID|
|---|---|---:|---:|---:|---:|---:|
|library 8|既定|4|0.01859|32|1|95879|
|library 8|偶数|6|0.08085|23|1|200699|
|library 8|偶数＋直接除算|1|0.01577|32|0|95879|
|bakery 5|既定|7|0.04565|13|1|193857|
|bakery 5|偶数|8|0.05536|13|1|193857|
|bakery 5|偶数＋直接除算|7|0.04895|22|1|160306|

12実行の各40層で計測追加前と表示精度8桁の相対L2が一致した。
最大増分の層で入れ替えがあったのは6条件中5条件。ただし library の
直接除算では1個の入れ替えでも出力は標準と異なり、bakery の偶数丸めでは
8個でも一致した。集合差だけで投機候補の正しさを判定したり、本体検証を
省略したりする根拠にはできない。速度の測定にはトレースを無効にする。

### MTP の先頭候補を検証するコスト

M1 Pro CPU、4 スレッド、実モデル UD-Q6_K、greedy 48 出力。
初回の 1 トークンと、末尾などで投機しなかった位置を除く。
下書き 2 個まで、先頭候補の確信度は粗い語彙選択の後で計算した値。
同じ層、同じ検証内の同一 Expert を 1 回だけ数える。
実際の DRAM 転送量、ファイル読み出し量、実行時間とは異なる。

```sh
QROX_THREADS=4 QROX_PREDICT=48 QROX_MMAP_Q8=1 QROX_MTP="$model" \
QROX_MTP_COARSE=2 QROX_MTP_COARSE_ROWS=32768 QROX_MTP_DRAFT=2 \
QROX_MTP_PREFIX_PCT=95 QROX_MTP_KEEP_PCT=80 QROX_MTP_END=1 \
QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 QROX_MTP_REJECT_HEAD=0 \
QROX_LIVE_PLE=1 QROX_GDN_PREFIX=1 QROX_BORROW_PAIR=1 QROX_FUSE_GATE2=1 \
QROX_PROFILE_MTP_EXPERTS=1 QROX_DRAFT_TRACE=1 \
target/release/qrox "$model" --generate "$prompt" > "$log"
awk -f benches/mtp_route_cost.awk "$log"
```

1 回の生成ログを渡す。入力や出力 ID は集計には不要。
しきい値を下回る検証区間を、その区間の確定数だけ逐次実行するものとして再計算した。
次の検証開始位置を固定するため、実際に設定を変更した際の候補列とは異なり得る。
extra_steps はこの置き換えで増える本体呼び出し回数。
ログに欠落があれば総バイト数、追加分、棄却分、回数の照合でエラーにする。

各 1 例。単位は十進 GB。しきい値 0 が実際に検証した Expert の論理量。
計測追加前後の 48 出力 ID は 3 例とも一致した。標準版との一致を示すものではない。

|例|検証回数|確定数|逐次相当|しきい値 0|40%|60%|80%|60%で増える呼び出し|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|英語の物語|24|47|37.13|29.63|29.29|29.62|30.40|2|
|日本語の説明|33|46|36.34|36.43|33.78|33.01|32.27|2|
|JSON 転記|16|47|37.13|28.10|28.10|28.10|28.10|0|

日本語の棄却位置だけに必要な重みは 6.53 GB、英語では 1.83 GB、転記では 0。
日本語では 60% で 16 回の検証を置き換えると論理量が 9.4% 減る。
英語は 80% まで上げるとかえって論理量が増える。

#### 日本語 19 入力、48 出力の実生成

`QROX_BIN=target/release/qrox bash benches/mtp_floor.sh "$model" "$prompt"`。
まず先頭のしきい値 0 と 60% のみを ABBA で試すと、
decode は順に 3597、2847、3102、4483 ms で大きく変動した。
上記スクリプトでは逐次生成も加え、ウォームアップ後に
ABC、BCA、CAB の順で各 3 回。トレースと Expert 計測は無効。
全 10 回の ID が一致。各列の中央値、時間は ms、初回出力後の 47 トークン。
全方式 qrox。標準 llama.cpp や AMD での速度比には換算できない。

|方式|下書き|本体検証|logits|復元|検証を省いた位置の逐次処理|decode|tok/s|
|---|---:|---:|---:|---:|---:|---:|---:|
|A 逐次|—|—|—|—|—|3541.78|13.270|
|B MTP 0|107.77|5140.21|234.36|63.11|0|5678.04|8.278|
|C MTP 60%|123.16|3484.02|153.45|41.86|1449.60|5384.78|8.728|

C では毎回 16 回の検証を省略。実際には次の開始位置も変わり、
MTP 呼び出しは 33 回から 34 回に増えた。C の速度は B 比 +5.4% だが
A 比 −34.2%。decode の major fault は A が 1/0/0、B が 0/0/0、
C が 857/31/0。逐次に勝てず、例数も少ないため既定値は変更しない。

### MTP の超過時間に応じて再試行を遅らせる実験

`QROX_DRAFT_RATE=1 QROX_MTP_LOSS_PAUSE=1`。単独、MTP 有効、
32 出力以上。既定はオフ。通常の時間計測による休止は最初の 3 位置を
逐次処理し、3 回の投機にかかった合計時間と、同じトークン数を
逐次処理した場合の推定時間を比較する。後者は逐次処理の移動平均に基づく。
超過時は 12 位置から休止し、連続で遅い場合は休止を倍増する。

新設定は、2 回目の確定が 2 トークン以下で累積超過時間が
逐次 1 位置分以上なら、3 回目を待たず 24 位置以上休止する。
さらに超過時間を逐次処理の位置数に換算し、20 倍して切り上げた値と
従来の休止長の大きい方を採用する。上限 96 位置。
超過分を休止区間の推定時間の 5% に抑えることを目安とし、保証はしない。
`QROX_MTP_SAVINGS=1` では以前の短縮分を引いてから計算する。
別設定の `QROX_DRAFT_EARLY=1` も使うと 1 回目からの休止判定が優先される。

`QROX_FLOOR_MODE=pause QROX_BIN=target/release/qrox bash benches/mtp_floor.sh "$model" "$prompt"`。
上と同じ M1 Pro CPU、4 スレッド、実モデル UD-Q6_K、48 出力、先頭しきい値 0。
A 逐次、B 従来の休止、C 新設定。最初に B でウォームアップし、ABC、BCA、CAB の順。

各列はウォームアップを除く 3 回の中央値。採択は 1 回の生成全体で
採択した下書きトークン数。検証は mtp_target_ms、復元は mtp_recovery_ms。
時間は ms。逐次の MTP 処理は該当なし。

| 入力 | 方式 | tok/s | decode | CPU | 呼出 | 採択 | 下書き | 検証 | logits | 復元 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 日本語 19 | A | 15.082 | 3116 | 8623 | — | — | — | — | — | — |
| | B | 15.055 | 3122 | 9261 | 6 | 3 | 19.65 | 738.59 | 40.17 | 10.59 |
| | C | 16.633 | 2826 | 8762 | 2 | 0 | 6.76 | 247.98 | 13.27 | 2.73 |
| 英語 9 | A | 16.963 | 2771 | 8361 | — | — | — | — | — | — |
| | B | 15.896 | 2957 | 9038 | 6 | 4 | 13.79 | 725.94 | 37.71 | 11.44 |
| | C | 16.445 | 2858 | 8829 | 4 | 2 | 8.84 | 511.11 | 24.44 | 6.86 |
| JSON 転記 97 | A | 10.118 | 4645 | 9006 | — | — | — | — | — | — |
| | B | 8.392 | 5600 | 8873 | 15 | 29 | 462.48 | 3180.19 | 132.41 | 44.41 |
| | C | 4.291 | 10953 | 10678 | 9 | 18 | 452.66 | 4616.87 | 89.88 | 37.47 |

各入力でウォームアップを含む 10 回の greedy 出力 ID が qrox 逐次と一致。
llama.cpp との一致や一般の精度は未検証。各 1 例で、外付け SSD の
ページインが大きく変動。英語 A は decode の major faults が 10485/0/0、
JSON は A が 23694/188835/12463、B が 23644/219153/24377、
C が 84638/215144/112410。JSON の壁時計差を休止制御の効果とは断定できない。
C では JSON の 3 回のうち 2 回で全候補を採択しながら休止した。
自由生成で B より検証時間を削れたが、逐次より CPU 時間が少ない例はなく、
転記で速度低下も観測したため既定では無効。AMD の速度予測には使用しない。

### MTP 検証中に同じ Expert を使う位置数

先頭候補のコスト測定と同じ実モデルログ。最大 3 位置、各層で選ぶ 8 個は
各位置内で重複しないので、mtp_expert_split の routes を R、groups を G、
singletons を S とすると 3 位置共有の組数は T = R - 2G + S、2 位置は
G - S - T。検証幅が 4 以上の実行には使えない。

| 入力 | 1 位置 | 2 位置 | 3 位置 | 3 位置の組数比 |
|---|---:|---:|---:|---:|
| 日本語 19 | 8246 | 6420 | 118 | 0.80% |
| 英語 9 | 7793 | 3807 | 411 | 3.42% |
| JSON 97 | 8386 | 2241 | 724 | 6.38% |

Q5_K と Q6_K の混在。組数比は処理時間の比率ではない。
単独の自由生成では特に 1 位置と 2 位置の処理が多い。

[EPYC 9V74 での合成投影](https://github.com/bokuweb/qrox/actions/runs/53123889177)。
3 入力に対して同じ 128 行列を巡回し、3 回の準備後 15 回の中央値。
行列ごとに全 9 実装を個別投影とビット比較。単位は 1 行列あたりの ns。

| Q6_K | matvec_group | 2 ブロック同時、補正を i16 に集約、スケールをシャッフル | 同左 + GFNI |
|---|---:|---:|---:|
| down | 61987 | 53317 | 51136 |
| gate または up | 67589 | 58926 | 56684 |

`QROX_Q6_TRIPLE=1` は GFNI と AVX-512 VNNI を有効にしたビルドの
3 位置の Q6_K 投影で右端の方法を使う。入力処理も対象。
投影単体の比較元は汎用関数で、AMD の既定設定での生成速度とは区別する。

### Q6_K の 1 位置投影と生成中の呼び出し確認

[EPYC 9V74 合成測定](https://github.com/bokuweb/qrox/actions/runs/53124189698)。
1 入力、1 行列あたり ns。比較元は matvec_blocks4。補正値の i16 集約、
スケールのシャッフル、GFNI を併用。行列の巡回条件はキャッシュの
影響も含み、実モデルでのメモリ帯域を表すものではない。

| 投影 | 1 行列 既存 → 新 | 128 行列 既存 → 新 | 128 行列での比 |
|---|---:|---:|---:|
| down | 23435 → 22416 | 26773 → 24264 | 1.10 倍 |
| gate または up | 26059 → 23982 | 43263 → 29836 | 1.45 倍 |

同じジョブの 3 位置比較は生成速度の根拠から除外。全採択 44 回と
棄却 23 回の提案数が各 1 個で、検証幅は 2。記録された 63 呼び出しは
入力処理分。以後は QROX_PROFILE_Q6_DECODE=1 で初回出力時に全ワーカーの
対象カウンターをリセットし、3 位置比較では下書き長を制限する閾値を
外し、検証幅 3 の記録と有効時の呼び出しの両方を必須とする。

[EPYC 9V45 の 1 位置比較](https://github.com/bokuweb/qrox/actions/runs/53125258639)。
同じジョブの後半の 3 位置比較は検査で失敗。以下は検査を通過して
ログが出力された前半のみ。4 スレッド、合成 Q6/Q5、41 入力、112 出力、
1 回の準備後 ABBA BAAB の各 4 回の中央値。9 回とも生成 ID 一致。
QROX_Q6_BLOCKS4=1 を固定し QROX_Q6_GFNI_PACKED を変更。
有効時の生成中の投影呼び出しは gate/up 100088、down 167104。

| 単独生成 | 既存 | packed |
|---|---:|---:|
| tok/s | 17.035 | 17.266 |
| 生成 ms | 6515.84 | 6428.86 |
| 本体検証 ms | 5197.33 | 5106.39 |
| 下書き ms | 468.65 | 469.93 |
| logits ms | 746.90 | 758.76 |
| 復元 ms | 49.90 | 50.57 |

[通常の合成ルーターでの再検査](https://github.com/bokuweb/qrox/actions/runs/53125760939)
では各回 53 回の 2 トークン提案、うち全採択 22 回、部分採択を含めて
58/106 トークンを採択。検証幅 3 が 2120 層分あるのに生成中の
3 位置投影が 0 回で検査に失敗。検証幅だけでは共有を保証できない。

[EPYC 9V74、候補を 18 Expert に集中させた合成試験](https://github.com/bokuweb/qrox/actions/runs/53126464196)。
同じ手順で QROX_SYNTHETIC_HOT=1、下書き 2、QROX_Q6_TRIPLE のみ切替。
9 回の生成 ID 一致。有効時は生成中に 23768 回の 3 位置投影を確認。
10.494 → 10.482 tok/s、本体検証 8148.37 → 8173.68 ms。
共有が多い条件でも全体の改善を確認できず。両実験とも既定では無効。
いずれも qrox 内の比較で、c8a 実モデルや llama.cpp 比の結果ではない。

### MTP の下書き語彙を複数の範囲に広げる試行

9599150 からの試作。Mac M1 Pro、Qwen4 UD-Q6_K、4 スレッド、
64 出力、Q8 偶数丸め、QSA_FLASH_INPUTS、MMAP_Q8、下書き上限 2、
延長 95%、保持 80%、MTP_SPLIT、GROUP_SPLIT=4、MTP_END、REJECT_HEAD=0。
同一プロセスで A を 1 回実行後 ABBA BAAB、各 4 回の中央値。
下書きは 2 ビットの先頭 32768 行と確定履歴の 16 行単位のタイルを使用。

- A は既存の QROX_MTP_CLUSTER=1。先頭範囲外の異なる履歴タイルが
  512 タイル幅に 3 個以上集まる最密区間の中心から最大 8192 行を追加。
- B は下限を 2 個とし、追加区間内の履歴タイルを除いて最大 3 回繰り返す。
  同数なら ID が小さい区間を優先。追加した行を新しい履歴として数えない。

| 入力 | 方法 | 下書き採点行数 | 採択 1個目 + 2個目 | 本体検証回数 | 本体検証 ms | decode major faults | tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| library | A | 2105136 | 20 + 2 | 41 | 32385 | 550526.5 | 1.835 |
| library | B | 2876800 | 21 + 1 | 41 | 22639 | 407857 | 2.542 |
| bakery | A | 2102432 | 15 + 4 | 43 | 60781 | 877375.5 | 0.973 |
| bakery | B | 2829248 | 15 + 4 | 43 | 33632 | 651034.5 | 1.705 |

各入力 9 回すべての 64 ID が同じ設定の qrox 通常生成と一致。
保存済み llama.cpp 出力とは通常生成から library 5 個目、bakery 6 個目で
異なる。両例で検証回数も採択総数も改善せず、採点行数は約 35〜37% 増加。
両例とも B でページインが大幅に少なく、所要時間の差を手法の効果と
判定できない。試作は本体に組み込まず、AMD の見積もりには使わない。

### 先頭の層を標準版の残差で置き換えた場合の次トークン

M1 Pro CPU、4 スレッド、実モデル UD-Q6_K。投機なしで、標準版の
greedy 列を直前まで入力した。速度や自由生成全体の正解率を測る実験ではない。
`benches/mtp_divergence.sh` の保存先を第 2 引数にする。

```sh
QROX_Q8_EVEN=1 QROX_Q8_DIRECT=1 benches/mtp_layer_scan.sh "$model" "$capture"
QROX_Q8_EVEN=0 QROX_Q8_DIRECT=0 benches/mtp_layer_scan.sh "$model" "$capture"
```

`QROX_REPLAY_LAYERS` は各試行で置換する層の出力範囲（0 始まり、上端を除く）。
全入力位置で同じ範囲を置換する。最終層 39 は必ず qrox で計算する。
表示順は範囲、最後の位置の最終層の相対 L2、出力 ID、標準版との一致。
`none` を最初と最後に実行して同じ ID を再現できるかも検査する。

|位置|Q8 設定|標準 ID|置換なし ID|一致した先頭層数（0 は置換なし）|
|---|---|---:|---:|---|
|library 8|偶数＋直接除算|97248|95879|2, 4, 39|
|bakery 5|偶数＋直接除算|193857|160306|1, 4, 30, 39|
|library 8|既定|97248|95879|4, 30, 39|
|bakery 5|既定|193857|193857|0, 1, 4, 20, 39|

試した層数は 0, 1, 2, 3, 4, 10, 20, 30, 39。4 条件とも最初と最後の
置換なしの ID と相対 L2 は一致した。bakery の偶数＋直接除算では 4 層で
相対 L2 が 0.07610 で一致、20 層で 0.02790 でも不一致だった。
4 層で 4 条件とも一致したが、2 例の特定位置での介入であり、
先頭 4 層が原因と断定できない。残差の大きさだけで投機検証は省略しない。

### 先頭の確信度別に本体の検証幅を選ぶ実験

[ds4のQwen向け投機生成](https://github.com/antirez/ds4/blob/main/docs/SPECULATIVE_DECODING.md)
では直近の採択に応じて下書き長を変える。qroxでは1個だけ予測した場合にも、
その予測を本体の追加列で検証するか、通常の1列だけを計算するかを選ぶ。

M1 Pro、実モデルQ6、4スレッド、48出力、下書き最大2、先頭32,768行、
prefix 95、keep 80。変更前の `mtp_first_score` を集計した。
各セルは先頭正解数 / 試行数と、試行時間の合計を確定トークン数で割った値。
区間ごとに入力位置と下書き長が異なる。各1例で、しきい値の選定にも使用した。

|入力|70%未満|70%以上95%未満|95%以上|
|---|---:|---:|---:|
|library|2/18、279 ms|4/7、193 ms|7/8、181 ms|
|story|3/6、393 ms|7/9、303 ms|9/9、239 ms|
|variable|該当なし|該当なし|16/16、200 ms|

`QROX_MTP_PAIR_BANDS=1` は既定で無効。下書きを延長しない範囲を70%で分割し、
各区間の直近8件までを使う。初期は下側を見送り、3件以上観測して
正解率が2/3以上なら再開する。上側で3件以上観測して半数未満なら
両方を見送る。見送った際も本体の出力と照合し、次の判断に使う。
下書き作成費は残る。利用者が指定した最低確信度は維持する。

```sh
QROX_FLOOR_MODE=bands bash benches/mtp_floor.sh "$model" profiles/m1-qwen4/library.ids
```

ウォームアップ後、通常生成・MTP・区間制御をABC、BCA、CABの順で比較し、
全出力IDが同一であることを検査する。照合対象は同じqroxの通常生成。
llama.cppとの一致は別途検証が必要。

[AMD EPYC 9V74での合成測定](https://github.com/bokuweb/qrox/actions/runs/53131249883)。
4スレッド、混合Q6/Q5、下書きの粗探索は全248,320行、41入力、112出力。
3回の中央値。両条件で各10回の生成IDが一致した。重みを共有する合成モデルで、
c8aの実モデル速度やタスク精度には換算できない。

|下書き|通常 tok/s|MTP tok/s|区間制御 tok/s|採択数 MTP→制御|制御で見送った回数|
|---|---:|---:|---:|---:|---:|
|通常の合成重み|9.76|7.87|8.73|44→24|56/87|
|意図的に予測をずらした重み|9.76|4.80|8.90|0→0|110/110|

通常の合成重みで本体検証は12,127→5,582 ms、復元は240→110 ms。
見送り時の通常生成は5,710 msで、下書き計算は595→774 msに増えた。
採択数は `mtp_accepted` の合計を使う。`mtp_calls` は見送りも含むため、
`mtp_committed` から引く場合は見送り回数を加え戻す。
全件見送りでも下書きに992 msかかった。どちらも通常生成が最速で、既定値は変更しない。
Macの実モデルでの比較は高負荷で約5分経っても最初のウォームアップを
終えられず中止した。上記の実モデルの区間別集計は変更前の別実行による。

### 先頭予測が連続で外れた場合の下書き休止

`QROX_MTP_PAIR_BANDS=1 QROX_MTP_COLD_PAUSE=1` で有効。先頭の予測と
本体の出力が3回連続で異なったら、次の8位置で下書き計算を省く。
再試行も外れたら16、32、64位置まで延ばし、1回当たれば解除する。
1列で検証した予測も数える。時刻には依存しない。既定では無効。
休止中も本体の生成は続き、再開時に必要なMTPの履歴を処理する。

```sh
QROX_FLOOR_MODE=cold bash benches/mtp_floor.sh "$model" profiles/m1-qwen4/library.ids
```

[AMD EPYC 9V74の合成比較](https://github.com/bokuweb/qrox/actions/runs/53132488403)。
前節と同じ入力長、出力長、スレッド数、混合量子化、粗探索の行数。
Aは通常生成、Bは区間制御、Cは区間制御に休止を追加。速度は各3回の中央値。
各条件で準備を含む10回の全出力IDが一致した。

|合成重み|A tok/s|B tok/s|C tok/s|下書き回数 B→C|採択数 B→C|休止回数 C|
|---|---:|---:|---:|---:|---:|---:|
|通常|9.96|8.95|9.56|87→42|24→5|4|
|予測をずらした場合|10.14|9.43|10.07|110→6|0→0|4|

通常の合成重みで下書き計算は748→359 ms、本体の複数列検証は5,542→1,433 ms、
復元は110→24 ms、MTP履歴の処理は38→58 ms。休止中の本体の逐次計算を含む
decode全体は12,406→11,613 ms。予測が常に外れる場合も下書き計算を942→50 msに
減らせたが、どちらもAを超えなかった。実モデルやc8aの速度は未確認。

## 2位置で共有するQ6_K Expertのスケール変換

`QROX_MTP_TUNED_PAIR=1` で2位置をまとめるときに
`QROX_MTP_SCALE_PAIR=1` を指定すると、隣接する2ブロックの係数をF16Cでまとめて
変換し、両位置の整数内積をSIMDで浮動小数点に戻す。加算順は保持する。既定は無効。

[EPYC 9V74のカーネル測定](https://github.com/bokuweb/qrox/actions/runs/53133477029)。
128行列を巡回、1行列あたりの中央値。両位置で個別計算と全行のビットが一致した。

|投影|従来のペア計算 ns|スケール一括 ns|時間短縮|
|---|---:|---:|---:|
|gate または up|50,551|48,130|4.8%|
|down|33,553|32,494|3.2%|

[EPYC 9V45の再測定と合成生成](https://github.com/bokuweb/qrox/actions/runs/53134336208)。
同じ128行列の条件でgate/upは23,030→22,989 ns、downは22,890→22,808 ns。
合成Q6/Q5、Expert選択を集中、4スレッド、単独、入力41、出力112、下書き上限2。
準備1回後にABBA BAABで各4回測定。9回とも全出力IDが一致し、
ペア処理は各64,568回、MTPは70回で1個目40採択、2個目0採択。

|中央値|従来|一括|
|---|---:|---:|
|単独 tok/s|16.109|16.126|
|decode ms|6,890.93|6,883.27|
|下書き ms|478.30|478.33|
|本体検証 ms|5,414.89|5,410.01|
|logits ms|803.78|802.27|
|復元 ms|62.71|62.58|

約0.11%の差は各条件内のばらつきより小さい。従来は15.979〜16.222、
一括は16.084〜16.212 tok/s。既定値を変更する根拠は得られなかった。
比較対象はqrox内の2経路。c8a、実モデル、標準llama.cppとの一致・速度は未検証。

### 逐次生成で固定したExpert重みを保持できる場合の上限

上の `QROX_REPLAY_ROUTES`、`QROX_REPLAY_IDS`、`QROX_REPLAY_PROMPT` を
指定して以下を実行する。モデルの再ロードは不要。出力するのは集計値だけ。

```sh
cargo test --locked --bin qrox profile_resident_routes -- --ignored --nocapture
```

Q6の保存済み全40層のルートを使用。入力末尾で最初の出力を予測する位置から、
最後の出力を予測する位置までを数える。1位置に必要なルーティング対象の
Expert重みは753.5 MiB。前位置との重複は同じ層の同じExpertが連続した
バイト数の全体に対する比率。最初の位置には前位置がないとする。

各容量の列は、将来を含む使用頻度順に固定領域を選んだときの論理読み出し削減率の上限。
初回の読み出しを含み、最後のExpertは領域に入る部分だけ保持できると仮定した。

|入力|出力数|前位置との重複|32 MiB|128 MiB|256 MiB|512 MiB|
|---|---:|---:|---:|---:|---:|---:|
|英語|80|47.8%|4.0%|13.3%|22.8%|36.5%|
|日本語|64|59.6%|4.2%|16.3%|29.5%|47.3%|
|転記|64|30.3%|3.4%|10.9%|18.7%|30.7%|

実際のCPUキャッシュは他の重みや中間値にも使われる。各容量は仮定で、
c8aの搭載量、動的な入れ替えを許した場合の上限、実際のDRAM転送量や速度を表さない。

### 2位置のQ6_K検証で選択済みの行だけを先読み

[EPYC 9V74、128行列を巡回](https://github.com/bokuweb/qrox/actions/runs/53135282587)。
各行列で2位置の結果を個別計算とビット比較。3回の準備後15回の中央値、単位はns/行列。
64バイト間隔でT0ヒントを出し、投影の終端を越える場合は省略する。

|投影|従来|1行先|2行先|4行先|8行先|
|---|---:|---:|---:|---:|---:|
|gate または up|49,081|44,746|45,064|54,896|64,836|
|down|33,181|33,218|35,811|34,294|33,016|

同じ1行列を繰り返すとgate/upは33,186→33,520 ns。
`QROX_MTP_AHEAD_PAIR=1` は `QROX_MTP_TUNED_PAIR=1` のgate/upだけで
1行先を読み、downの方法は変更しない。スケール一括とは同時に使わない。

[同型EPYCでの再測定と合成生成](https://github.com/bokuweb/qrox/actions/runs/53135743005)。
128行列のgate/upは49,633→43,937 ns。しかし合成Q6/Q5、Expert選択を集中、
4スレッド、単独、入力41、出力112では速度向上を再現できなかった。
準備1回とABBA BAABの計9回で全出力IDが一致。先読み経路は有効時に各24,260回、
無効時に0回。各試行でMTPは70回、先頭40採択、2個目0採択。

|各4回の中央値|従来|1行先|
|---|---:|---:|
|単独 tok/s|11.884|11.789|
|decode ms|9,340.20|9,415.36|
|下書き ms|610.29|616.38|
|本体検証 ms|7,381.58|7,441.19|
|logits ms|1,097.32|1,105.09|
|復元 ms|97.70|100.78|

単独生成の中央値は約0.8%低下。無効時11.764〜11.905、有効時11.465〜11.815 tok/s。
本体以外の時間にも変動があり、低下の原因は断定しない。既定では無効のままとする。
この比較はqrox内の2経路で、実モデルやc8aの測定ではない。

### 本体の固定行列も含めた検証位置の共有

Qwen4 UD-Q6_K の両シャードのヘッダーを読み、全語彙での検証1回につき
次の行列を1回ずつ読むと仮定した。単位は十進 GB。出力 0.540、FFN の
共有部分とルーター 0.218、attn と indexer 1.118、ssm 0.275、hc と
ple 0.406、計 2,557,231,104 バイト。これに選択された Expert が
1位置で 790,102,016 バイト加わる。全 Expert の格納量も40層の記録と照合した。
単独では固定部分が76.4%となる。これはファイル上の型で数えた論理量。
再パック、キャッシュ、埋め込みの行参照、KV、下書き、復元、計算時間は含まない。

前述の DFlash2 の保存済み再生結果を使う。各検証の費用を固定部分と
層ごとの選択 Expert の和集合の合計とし、正解を先に知って最小費用で区切る。
幅6の下書き実績では Expert だけで最小となる分割の検証回数が
最少回数（33、42、11）にも一致したので、保存値に固定分を加算できる。
完全予測の同じ区間も最少回数（13、10、10）だった。
下表は逐次の論理量をその最小費用で割った値。大きいほど共有の余地がある。
棄却位置の読み出しも無視した楽観値であり、速度倍率ではない。

|課題|位置数|DFlash2 幅上限6|完全予測 幅上限6|
|---|---:|---:|---:|
|英語の物語|76|2.03|4.06|
|日本語の説明|60|1.37|4.47|
|転記|60|3.49|3.67|

別途、末尾4位置も含めて、過去の入力と確定済み出力から連続した1区間を
自由に選んで転記できる場合を調べた。区間を選ぶときに未来の正解が分かり、
各検証の最後に本体からもう1トークン得られるとする。先頭1個を完全予測する列も
転記元はその予測を含まない確定済み部分に限る。同じ論理量の比を示す。

|課題|位置数|転記 幅6|転記 幅12|転記 幅24|先頭1個完全予測＋転記 幅24|
|---|---:|---:|---:|---:|---:|
|英語の物語|80|1.36|1.36|1.36|2.10|
|日本語の説明|64|1.43|1.43|1.43|2.27|
|転記|64|3.00|3.18|3.18|3.25|

各1例。自由生成2例で過去の連続区間をコピーする長さだけを増やす根拠は
得られなかった。特に日本語では新しい語を連続で当てる精度に改善余地がある。

再現は上記の QROX_REPLAY_IDS、QROX_REPLAY_PROMPT、QROX_REPLAY_ROUTES
を使い、QROX_TARGET_SHARDS に対象2ファイルのパスを OS のパス区切り文字で
連結して指定する。次のテストはヘッダーと保存済みの経路だけを読み込む。

```sh
cargo test --locked --bin qrox profile_target_floor -- --ignored --nocapture
```

同じ追加変数を設定して上記の profile_dflash_replay を再実行すると、幅1〜6ごとに
固定分を含めて改めて分割を最適化し、target_replay にバイト数と検証回数を出す。

### DFlash2 の先頭候補が落ちる段階と前回の候補による補正

上記と同じ保存済み Q6 残差、RadixArk、Mac CPU 4スレッドで
`QROX_REPLAY_SUFFIX=1 QROX_DFLASH_SPARSE=1 QROX_DFLASH_VOCAB=auto` を付け、
`profile_dflash_replay` の `suffix_vote` を比較。trim で実際に訪れる開始位置に
限り、先頭候補が不正解だった回を3つに分けた。各課題1例。

|入力|先頭の外れ / 検証回数|語彙範囲と履歴の両方にない|採点したが上位16件にない|16件内で選ばれない|
|---|---:|---:|---:|---:|
|英語の物語|14/39|1|0|13|
|日本語の説明|25/42|2|14|9|
|転記|0/11|0|0|0|

直前に実際に下書きした窓と重なる場合、その残りを現在の確定トークンに
条件付けて再採点する。先頭の予測が今回の16候補にあれば、前回の再採点での
上位2件の差を最大4に制限し、係数を掛けて今回のその候補に加算。
後続の順位と検証幅も計算し直した。係数0では従来の候補列とスコア差の
ビット一致を確認した。表は検証回数 / 検証位置数。

|入力|−0.5|−0.25|0|0.25|0.5|1|
|---|---:|---:|---:|---:|---:|---:|
|英語|40/100|39/97|39/99|38/100|39/104|42/107|
|日本語|42/103|42/101|42/105|42/105|42/105|42/105|
|転記|11/64|11/64|11/64|11/64|11/64|11/64|

日本語ではいずれも先頭の外れを正解に変えられなかった。英語で係数0.25の
検証が1回減ったのは幅の変化によるもので、先頭の誤りを直した回数は0。
本体の検証、再採点や復元を含む実時間の短縮は未確認。実行経路には採用しない。

### DFlash2 が履歴に取り込む5層の寄与

[配布設定](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/config.json)
と [SGLang の履歴投影](https://github.com/sgl-project/sglang/blob/c19e9c7d19a873498c4fee1d789596c1a2b6e6f0/python/sglang/srt/models/dflash.py#L1340-L1366)
を参照。qrox はゼロ始まりの層19、23、27、31、35の出力残差から次層の
Attention 用の混合を行い、各2048要素を連結、投影後に正規化する。
学習実装との数値一致は未検証。

前節の再生テストに `QROX_REPLAY_TAP_GAINS=1,1,1,1,1.25` のように
浅い順で5個の倍率を指定し、連結の直前に掛けた。下書き専用の履歴だけを変更し、
本体の保存済み残差、入力、正解列は固定した。単位は全開始位置での先頭一致数
（英語76、日本語60、転記60位置）と、trim で進めた検証回数 / 検証位置数。

|倍率|英語|日本語|転記|
|---|---:|---:|---:|
|すべて1|48、39/99|22、42/105|60、11/64|
|0.8,0.9,1,1.1,1.2|46、40/101|23、42/105|60、11/64|
|1.2,1.1,1,0.9,0.8|46、41/99|20、43/99|60、11/61|
|最後だけ0.75|45、41/101|21、42/99|60、11/64|
|最後だけ1.25|48、39/97|23、42/104|60、11/64|
|最後だけ1.5|47、39/98|22、41/105|60、12/65|
|最後だけ2|47、39/98|21、42/103|60、12/65|

最後だけ1.25では英語と日本語の検証位置数が合計3減ったが、検証回数は同じ。
追加の1.5では日本語で検証が1回減る一方、転記で1回増えた。
各1例での再生であり、生成速度、他の入力への効果とも未確認。通常生成は変更しない。

### MTP と DFlash2 の候補を同じ確定位置で比較

実モデル UD-Q6_K の保存済み MTP shadow と DFlash2 の残差再生を照合した。
上記の profile_dflash_replay に QROX_REPLAY_MTP_LOG（QROX_MTP_SHADOW=1
で取得した単独生成の標準出力）、QROX_REPLAY_ROUTES、QROX_TARGET_SHARDS
を指定する。QROX_DFLASH_VOCAB=auto、QROX_DFLASH_SPARSE=1。
同じ入力を使い、生成IDが全件一致することを検査する。日本語は不一致で除外。
先頭の確定後から、後続5個がある位置までを共通区間とした。
MTP は qrox の確定経路、DFlash2 は llama.cpp で取得した残差なので、
同じIDでも内部の浮動小数点値の一致は仮定しない。

幅上限6で各位置の連続一致数を使い、固定行列と選択Expertの論理バイト数を
最小化した。併用列は正解を見て長く一致した方を選べると仮定する。
各セルは先頭一致数、最小バイト時の検証回数、論理GB（十進）。

|入力|MTP|DFlash2|理想的な併用|
|---|---:|---:|---:|
|英語75位置|57、30、115.28|47、33、125.01|60、28、108.92|
|JSON転記59位置|59、10、54.15|59、10、54.23|59、10、54.15|

英語で併用により減らせる量は MTP の最小値から5.5%。幅上限3でも
131.71→125.98 GB に留まった。各1例で、下書き費用、棄却・復元、
キャッシュ効果を含まない。速度の測定値ではない。
両方の下書きを常に実行する変更は採用しない。

### AMDでのGDN 2位置検証と8行分のスケール変換

`QROX_GDN_PAIR_ROWS=534` は524で別々に変換した8行分のFP16係数を
まとめ、2位置の入力係数を上下半分に置き、AVX-512で一括変換・乗算する。
544はさらに64・128ブロックの行幅を定数にし、ほかの幅は534へ戻す。
既定値は変更しない。Q8はGDNの射影で、ExpertのQ6_Kとは別。

単一ワーカー、合成行列、ウォームアップ後12回の中央値（ms）。
各列は既定 / 524 / 534。各実装の出力は計測前にビット一致を検査した。

|CPU|入力 12288行 × 64ブロック|出力 2048行 × 128ブロック|
|---|---:|---:|
|[Xeon 8573C](https://github.com/bokuweb/qrox/actions/runs/53139104502)|2.075 / 1.240 / 1.139|0.690 / 0.378 / 0.346|
|[EPYC 9V74](https://github.com/bokuweb/qrox/actions/runs/53139332221)|1.300 / 1.880 / 1.798|0.414 / 0.342 / 0.325|

同じ9V74の合成Q6_K・Q5_K、4スレッド、単独、入力41、出力112。
ウォームアップ1回後、順序を入れ替え各4回の中央値。既定→534で
入力2010回は1598→1770 ms、出力2010回は505→533 ms、
GDN全体は5663→5890 ms、生成は11.712→11.396 tok/s（−2.7%）。
9回とも生成ID列は一致。出力側も単体の改善が4スレッドでは再現しなかった。
c8aでの実モデル測定やllama.cppとの比較には使えない。

[EPYC 9V45](https://github.com/bokuweb/qrox/actions/runs/53139886067)
で固定幅も比較した。単一ワーカーの既定 / 524 / 534 / 544 は入力が
1.069 / 1.941 / 2.131 / 1.996 ms、出力が0.334 / 0.159 / 0.170 / 0.169 ms。
固定幅で534から入力時間が6.3%減っても、既定より長い。同じランナーで上記と
同条件の合成生成は既定→544で入力1191→1738 ms、出力410→500 ms、
GDN全体4220→4857 ms、生成15.756→14.511 tok/s（−7.9%）。
9回とも生成ID列は一致。異なるCPU間で534と544の生成時間を直接比較しない。
8行版はどちらもAMDの既定候補から外す。

### 実際のMTP検証区間に含まれる行列の論理量

先頭の確信度別の実モデルログ（M1 Pro、各48出力、最大2候補、2 bitの
下書き先頭32,768行）を再集計した。正解を知って分割し直す前述の計算と異なり、
実行時の検証区間を維持した。対象は mtp_committed のみ。初回出力と、
検証外で通常生成した末尾は除く。検証1回で固定行列を1回だけ読むと仮定し、
Expertは選択の和集合、下書き語彙は2 bitの行とQ8再採点の行を合算した。
下書きの内部層、KV、キャッシュ、復元、実装上の重複読み出しは含めない。

|入力|確定数 / 検証回数|逐次本体 GB|固定 GB|Expert GB（うち棄却のみ）|下書き語彙 GB|50%未満を逐次にした差 GB|70%未満の差 GB|
|---|---:|---:|---:|---:|---:|---:|---:|
|日本語|46 / 33|153.98|84.39|36.43（6.53）|0.884|−3.59|+0.95|
|英語|47 / 24|157.32|61.37|29.63（1.83）|0.701|+2.71|+7.71|
|JSON転記|47 / 16|157.32|40.92|28.10（0）|0.659|0|0|

差は先頭確信度が低い検証区間だけを同数の確定トークンの逐次生成で置き換え、
下書き費用と次の開始位置を保った場合。実行時の再提案を予測していない。
3例とも下書き語彙は集計した量の1%未満。重みの共有を狙うなら本体の検証回数を
減らす方が余地が大きい。実効帯域や速度の測定ではない。

再現には各1回分の標準出力を別ファイルに保存する。QROX_DRAFT_TRACE=1、
QROX_PROFILE_MTP_EXPERTS=1、QROX_MTP_COARSE=2、語彙の自動拡大なし。
mtp_routes の件数・確定数・バイト数と集計行が一致するログに限る。

```sh
QROX_TARGET_SHARDS="$shard1:$shard2" QROX_MTP_READ_LOGS="$jp:$en:$json" \
  cargo test --locked --bin qrox reads:: -- --include-ignored --nocapture
```

### Q6 実モデルでの下書き延長と連続採択

M1 Pro、4スレッド、最大5候補、2 bit 先頭32768行。story は9入力・80出力、
variable は97入力・64出力。各入力でウォームアップ後に ABC、BCA、CAB の順で
実行。全20回で保存済みの標準版 greedy ID と一致。延長と保持は累積確率の
閾値（%）。採点は破棄した候補を含む。棄却は一部だけ採択した検証も含む。
時間と速度は各3回の中央値。CPU秒は全スレッドの decode 合計。

|入力|延長/保持|検証|採点|採択/提案|棄却回|CPU秒|tok/s（範囲）|
|---|---:|---:|---:|---:|---:|---:|---:|
|story A|95/80|40|60|39/48|9|17.65|12.52 (9.41–14.43)|
|story B|85/80|38|71|41/51|10|16.65|14.75 (8.08–15.32)|
|story C|65/55|35|81|44/58|11|16.26|9.48 (9.35–15.02)|
|variable A|95/80|12|51|51/51|0|9.23|8.67 (7.79–16.17)|
|variable B|85/80|11|52|52/52|0|7.36|18.73 (3.25–27.98)|
|variable C|65/55|11|52|52/52|0|6.97|26.45 (17.64–28.01)|

variable の B と C は同じ件数でも major faults が中央値で14491対1075。
後半はビルドも並行した。時間差から閾値の優劣や AMD の倍率は判断できない。

次に A を基準として、直前までに MTP の候補が連続して5個以上すべて採択
された場合だけ延長を85%まで緩めた。保持は80%のまま。部分採択でも連続数を
リセットし、転記や通常生成で位置が飛んだ場合も引き継がない。
`QROX_MTP_DRAFT_RUN=1` で有効。既定は無効。検証と復元の処理は共通。
位置は検証済みのバッチ末尾からパディング込みの幅を引いて求める。

無効、有効を各1回ウォームアップ後、無効・有効・有効・無効を2組。
各列は4回の中央値、時間は ms。下書きは提案全体、語彙は本体の logits。
英語の本体検証は約106 ms短縮し、下書きは約5 ms増えた。

|入力|連続判定|検証|採点|採択/提案|棄却回|下書き|本体|語彙|復元|decode|tok/s|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|story|無効|40|60|39/48|9|149|4982|279|85|5503|14.36|
|story|有効|39|62|40/49|9|153|4876|281|85|5403|14.62|
|variable|無効|12|51|51/51|0|177|2636|199|8.34|3073|20.74|
|variable|有効|11|52|52/52|0|169|2197|183|0.45|2552|24.70|

この比較の20回も全出力が保存済みIDと一致。story の速度範囲は
12.72–14.53 → 14.33–14.78 tok/s、variable は17.08–26.16 →
10.85–28.84 tok/s。後者の有効時は最大49659 major faults。
decode CPU時間の中央値は17.47→17.13秒と7.50→6.90秒。
入力は各1例で、同じ qrox 内の比較。標準版との速度比や c8a の実測は未確認。

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --locked --release --bin qrox
for input in story variable; do
    QROX_THREADS=4 bash benches/mtp_extension.sh "$input" "$model_q6"
    QROX_THREADS=4 QROX_COMPARE_RUN=1 bash benches/mtp_extension.sh "$input" "$model_q6"
done
```

### 5候補のうち必要な位置だけを検証する

Q6で上限5、prefix 95、keep 80、coarse 2、DRAFT_RUN有効時にも、
短い下書きには従来の1〜2候補用の経路を適用できるようにした。
`QROX_MTP_LIVE_RUN=1` で有効化。既定は無効。個別スイッチや
TRIM_SUFFIXの指定があるときは自動設定を行わない。
起動ログの `mtp_live_run=true` で設定を確認できる。

M1 Pro 4スレッド、実モデル。両方を1回ずつウォームアップし、
無効・有効・有効・無効を2セット、各4回の中央値。各行で下書き、
検証回数、採択数は同じ。20回すべて標準版の保存済み生成IDと一致。

|入力|採択/提案|検証回数|省略した入力位置|本体検証 ms|復元 ms|decode CPU秒|tok/s|
|---|---:|---:|---:|---:|---:|---:|---:|
|story 9→80|40/49|39|143|4906→3124|84→13|17.13→10.87|14.54→22.07|
|variable 97→64|52/52|11|3|1820→2073|0.40→0.42|6.68→6.83|29.55→26.94|

variableの順序を反転して各8回追加したところ、29.06→27.13 tok/s、
CPU秒6.74→6.73、major faults中央値0→143.5。追加分もウォームアップを
含む18回で64 ID一致。長い下書きをほぼ全採択する入力には効果を確認できず。
storyの1.52倍は同じqroxでの設定比較。

```sh
for input in story variable; do
    QROX_THREADS=4 QROX_COMPARE_RUN=live bash benches/mtp_extension.sh "$input" "$model_q6"
done
```

別試行でstoryを通常生成、上限1、上限2、上限5の順に各4回実行。
各初回を除く中央値は17.315、24.332、22.436、24.527 tok/s。
全16回で80 ID一致。上限5は新設定、上限1はprefixとkeep指定なし。
最速の既存設定との差は約0.8%で、試行順の影響もあり優位性は未確定。

短い検証用の10設定を有効に固定し、DRAFT_RUNを無効にして
prefix/keepを変更。各入力の初回を除いて各3回の中央値。全20回で
保存済みIDに一致。再現には上の比較の `QROX_COMPARE_RUN=live` を
`QROX_COMPARE_RUN=live-depth` に変更する。

|prefix/keep|story 検証回数|採択/提案|tok/s|variable 検証回数|採択/提案|tok/s|
|---|---:|---:|---:|---:|---:|---:|
|95/80|40|39/48|24.90|12|51/51|29.83|
|85/80|38|41/51|24.37|11|52/52|29.81|
|65/55|35|44/58|22.55|11|52/52|30.69|

storyで95/80→65/55にすると、提案時間142→206 ms、本体検証2749→2972 ms、
出力層260→298 ms。検証回数が減っても、長い検証のコストが上回った。
variableの85/80と65/55は検証回数も採択数も同じで、速度差は
各設定内のばらつきより小さい。各入力1例だけでしきい値は決定しない。

### EPYC 9V45 合成重みでの短い検証

[公開CI](https://github.com/bokuweb/qrox/actions/runs/53143156460)、
4スレッド、合成Q5_K/Q6_K、入力9、出力80。上限5、95/80、DRAFT_RUN有効。
両設定とも67回の検証、提案67、採択11、残り1位置は通常生成。
全10回で同じ合成モデルのqrox通常生成と80 ID一致。各1回ウォームアップ後、
ABBAを2回、各4回の中央値。

|設定|省略位置|提案 ms|本体検証 ms|出力層 ms|復元 ms|decode CPU秒|tok/s|
|---|---:|---:|---:|---:|---:|---:|---:|
|全幅|0|303|8814|920|159|37.90|7.662|
|短縮|268|303|6083|929|133|29.07|10.441|

全幅比1.36倍。通常生成は照合用の初回のみ9.293 tok/s。
全提案が1候補に留まった合成ケース。c8a、実モデル、標準版との比較は未実施。

### 計算済みの下書きを検証に残すしきい値

M1 Pro、4スレッド、実モデルUD-Q6_K、単独。上限5、粗探索2ビット先頭32,768行、
延長95%（連続採択時は85%）、DRAFT_RUNと短い検証を有効にして保持だけを変更。
各入力で両設定を1回ずつ予熱後、80/40/40/80を2組。時間は各4回の中央値、ms。
全20試行で保存済みの標準版の出力IDと一致（story 80、variable 64）。
速度の比較対象は同じqrox。AMDの結果や標準版との速度比は含まない。

|入力|保持|本体回数|採点|採択/提案|提案ms|本体ms|語彙ms|復元ms|tok/s（範囲）|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|story|80|39|62|40/49|151.45|2870.03|263.91|12.49|23.91 (23.35–24.58)|
|story|40|38|61|41/53|146.38|2984.21|272.88|17.40|23.05 (19.19–23.84)|
|variable|80|11|52|52/52|132.30|1895.92|170.43|0.38|28.73 (24.03–30.77)|
|variable|40|11|52|52/52|128.26|1775.70|166.25|0.32|30.38 (29.41–30.80)|

storyで検証したが使わなかった候補数を、提案長1〜5別に数えると
80%は[9,0,0,0,0]、40%は[8,3,1,0,0]。補正位置を含む検証列は88→91。
本体の呼び出しを1回減らしても列が増え、復元も延びた。variableはどちらも
5候補10回と2候補1回で全採択。実行内容が同じため速度差を保持条件の効果とみなせない。
storyの40%で最大529回のdecode major faultもあり、速度差にはノイズを含む。
保持80%を維持する。

```sh
for tag in story variable; do
  QROX_THREADS=4 QROX_COMPARE_RUN=live-keep bash benches/mtp_extension.sh "$tag" "$model"
done
```

出力末尾の unused1〜unused5 は各提案長の提案数と採択数の差。
各長さの確定数と全体の採択・提案・呼び出し数の整合も検査する。

### 下書き先頭の探索漏れと直前の予測誤差

M1 Pro、4スレッド、実モデルUD-Q6_K。生成後に確定した各位置で、下書きの
出力層への入力に、直前の位置の「本体入力 − 下書き入力」を係数倍して加え、
再量子化する。2 bit探索と128件の再採点をやり直し、係数0で通常の候補IDと
全順位を照合。生成時の下書きは変更しない。診断は次のように実行できる。

```sh
p=profiles/m1-qwen4
QROX_Q8_EVEN=1 QROX_MTP_SHADOW_DELTA=1 bash benches/mtp_shadow.sh "$model" "$p/story.ids" "$p/story-q6-greedy80.ids"
```

先頭32,768行と履歴タイルを探索。全行は QROX_MTP_COARSE_ROWS=248320。
先頭出力はプロンプトから決まるため集計から除く。探索外、128件外、2位以下は
係数0で重複なし。最後の列は補正せず最大2候補で実際に生成した際の検証回数。

| 入力 | 探索外 | 128件外 | 2位以下 | 1位 | 係数0.125で1位 | 検証回数 |
|---|---:|---:|---:|---:|---:|---:|
| story | 4 | 0 | 15 | 60/79 | 60/79 | 41 |
| variable | 0 | 0 | 0 | 63/63 | 63/63 | 21 |
| library | 30 | 0 | 11 | 22/63 | 24/63 | 44 |
| library 全行 | 0 | 4 | 29 | 30/63 | 35/63 | 41 |

story は偶数丸め、variable は既定で標準版と80、64出力一致。library は
偶数丸めで両探索とも標準版との照合に5個目で失敗。投機なしの同設定の
qroxとは64個一致したため、qrox内の診断に限定した。

採択後はボーナス位置の下書きがなく、毎回直前の誤差を使えるわけではない。
最大1候補で棄却直後だけ係数0.125を使う模擬検証回数は順に44→44、
32→32、46→45、42→41。各1例、補正の計算時間を含まない。
自由生成の短縮効果が小さいため実行経路には採用しない。

### 履歴から追加する探索範囲の並列処理

M1 Pro、実モデルUD-Q6_K、4スレッド、library 19入力64出力、偶数丸め。
Aは先頭32,768行＋履歴と既存の最大8,192行の集中区間。Bは同じ行を
QROX_MTP_JOINT_SCAN=1 で一緒に分割し、各チャンクで候補が256件に
達するごとに128件に絞ってから統合。Cは全行。Aのウォームアップ後に
ABCCBA CABBAC、各4回の中央値。下書き上限2、95/80。

| 方式 | 下書き採点行数 | 下書き出力層 ms | 本体検証回数 | decode major faults | tok/s |
|---|---:|---:|---:|---:|---:|
| A | 2,105,136 | 58.40 | 41 | 107 | 14.05 |
| B | 2,105,136 | 52.29 | 41 | 0 | 16.00 |
| C | 12,167,680 | 167.23 | 41 | 5,908 | 16.37 |

全13回で投機なしqroxの64出力と一致。標準版とは5個目から異なる。
ページ読み込みの偏りが大きく、生成全体の速度差を探索の変更に帰属できない。
再現時は同設定で投機なしの出力を空白区切りで用意する。

```sh
QROX_Q8_EVEN=1 bash benches/mtp_joint.sh "$model" profiles/m1-qwen4/library.ids "$serial_ids"
```

分離測定は実際のQ8出力重みから行を間引いて作った合成入力。4スレッドで
先頭32,768行＋513タイルをAB/BA交互に256組、毎回ID・差・確率を照合。
3試行の中央値はそれぞれ639→552、693→591、676→577 µs。
単体の短縮は14〜15%程度で、実際の生成では下書き出力層の比率が小さい。
AMDは未測定で既定は無効。

```sh
RAYON_NUM_THREADS=4 RUSTFLAGS='-C target-cpu=native' QROX_Q8_OUTPUT="$head_q8" \
cargo test --release --locked --bin qrox profile_history_window -- --ignored --nocapture
```

### First candidate bypass with a joint shortlist

M1 Pro, real UD-Q6_K, four threads, greedy, QROX_Q8_EVEN=1. Run
`QROX_Q8_EVEN=1 QROX_JOINT_MODE=floor bash benches/mtp_joint.sh "$model" profiles/m1-qwen4/story.ids profiles/m1-qwen4/story-q6-greedy80.ids`
or use live-floor for cap 5 with live projection. A verifies every proposal,
B bypasses below 50% first score, C uses adaptive pair bands. All use
32768 prefix rows plus cluster. One A warmup then ABCCBACABBAC.
Medians across four runs per setting. Lost counts bypasses where scalar
decode agreed with the proposal. Misses count failed first guesses that
still paid verification cost. Times sum over one generated sequence.

| prompt / cap | mode | tok/s | bypass | lost | misses | accepted drafts | target ms | scalar ms | major faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| library 64 / 2 | A | 16.16 | 0 | 0 | 21 | 22 | 3382 | 0 | 1 |
| | B | 17.29 | 16 | 2 | 9 | 20 | 2232 | 1035 | 0 |
| | C | 15.50 | 30 | 10 | 5 | 15 | 1716 | 2022 | 652 |
| story 80 / 2 | A | 21.64 | 0 | 0 | 10 | 38 | 3181 | 0 | 6.5 |
| | B | 22.63 | 5 | 2 | 7 | 37 | 2775 | 292 | 0.5 |
| | C | 20.95 | 13 | 9 | 7 | 33 | 2593 | 770 | 26 |
| story 80 / 5 live | A | 23.12 | 0 | 0 | 9 | 40 | 2970 | 0 | 0 |
| | B | 20.54 | 6 | 3 | 7 | 37 | 2996 | 398 | 0 |
| | C | 19.72 | 13 | 9 | 6 | 35 | 2584 | 805 | 0 |

All 13 outputs per sweep matched the respective reference. Story uses
llama.cpp. Library uses local qrox serial IDs because it diverges from
llama.cpp at token five with this rounding mode. Paging confounds cap 2.
At cap 5 the floor cost three accepted drafts and increased scalar time
without reducing median verification time. Keep bypass opt-in. These two
prompts do not establish an AMD speedup.

### Routed Expert setup and reduction during live MTP verification

M1 Pro, four threads, Q6_K real model. Reproduce with a native release build:

```sh
QROX_Q8_EVEN=1 QROX_JOINT_MODE=buffers bash benches/mtp_joint.sh "$model" \
  profiles/m1-qwen4/story.ids profiles/m1-qwen4/story-q6-greedy80.ids
```

A uses fresh output buffers. B reuses them. C also accumulates in tiles of
16 floats. Each sweep uses A for warmup, then ABCCBACABBAC. The reference
and all 13 sequences agreed on all 80 greedy tokens in both sweeps.
The new worker timers start after router selection and input quantization.
Setup covers grouping, buffer acquisition and optional prefetch. Dispatch
covers routed projection jobs. Reduction includes producing the weighted
sum and returning a reused buffer. The shared branch can overlap these
timers. Exclude diagnostic byte counting between setup and dispatch.

| Mode | First sweep tok/s | Timed sweep tok/s | Timed decode major faults | Setup ms | Dispatch ms | Reduction ms | Target ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 21.10 | 19.74 | 92.5 | 15.99 | 1060.78 | 19.60 | 3435.57 |
| B | 20.76 | 22.35 | 2 | 1.45 | 972.53 | 17.14 | 3065.51 |
| C | 22.18 | 19.29 | 1262 | 1.60 | 1100.27 | 15.33 | 3548.74 |

Each column is a median over four runs. First sweep predates the setup and
reduction timers. All timed runs verified 39 batches across 40 layers,
with 69.529 GB of separate routed matrix reads and 49.249 GB after grouping
by Expert (29.2% less logical traffic). This does not measure DRAM bandwidth.
Width two alone accounts for 37.419 GB after grouping. The 14.54 ms setup
saving is only 0.42% of A's target time. Throughput rankings changed between
sweeps and major faults varied substantially. Leave both options off by
default and prioritize width-two projection work over buffer management.

### Paired Q6 activation alignment

On Mac, a single A round of `QROX_Q8_EVEN=1 QROX_JOINT_MODE=buffers`
in `benches/mtp_joint.sh` on story.ids matched story-q6-greedy80.ids.
The verifier accepted 40 of 49 proposals in 39 rounds. Width two
accounted for 37.419 GB of 49.249 GB of grouped routed expert matrices.
The new projection counters count a matrix once per group and classify
it by the number of positions using that expert.

| Width two, decimal GB | one position | both positions |
| --- | ---: | ---: |
| Q6 gate and up | 9.758 | 5.691 |
| Q6 down | 8.479 | 4.568 |
| other | 6.035 | 2.888 |

Both positions used 35.1% of width-two bytes. The paired Q6 gate/up
subset accounts for 11.6% across all widths in this trace. These are
logical bytes, neither DRAM counters nor timing shares. The profile
asserts that weighting each column by its user count reconstructs the
ungrouped byte total. The Mac run did not execute AVX-512.

[EPYC 9V74 synthetic matched pairs](https://github.com/bokuweb/qrox/actions/runs/53148172383)
used 31 samples, alternating ABBA and BAAB after three warmups. For
each shape the unpack path stays fixed. The variant copies Q8 input
bytes into 64-byte aligned planes at projection entry. Speed ratios
are median baseline time divided by variant time.

| projection | repeated matrix | cycling 128 matrices |
| --- | ---: | ---: |
| gate/up | 1.0232 | 1.3183 |
| down | 0.9384 | 0.9345 |

Only gate/up won all 31 samples in each condition. The runtime experiment
keeps down unchanged. Use `QROX_COMPARE_ALIGN_PAIR=1` with
`benches/mtp_pack_prefix.sh` on a native GFNI + AVX-512 VNNI build.
It toggles `QROX_MTP_ALIGN_PAIR` within the tuned path and checks worker
call counts. The switch defaults off.

[EPYC 9V45 integration](https://github.com/bokuweb/qrox/actions/runs/53149693421)
did not reproduce the 9V74 advantage. Matched gate/up ratios were 0.9777
and 0.9795 for one and 128 matrices. The four-thread synthetic mixed
Q6/Q5 run used one warmup followed by ABBA BAAB, 41 prompt IDs and
112 predicted tokens. All nine runs emitted identical IDs. Enabled
rounds made 24,260 aligned calls each, controls made zero. MTP accepted
40 of 70 proposals. Medians over four rounds per mode:

| Metric | tuned control | aligned gate/up |
| --- | ---: | ---: |
| decode tok/s | 12.8475 | 12.889 |
| target ms | 6830.72 | 6797.00 |
| logits ms | 992.98 | 1000.66 |
| recovery ms | 72.43 | 72.55 |
| expert dispatch ms | 1551.34 | 1555.74 |

The 0.32% decode difference is inconclusive. Keep disabled. This is
a synthetic qrox comparison. It gives no measured c8a speedup over
llama.cpp. Dispatch is included in target time.

### GDNの入出力を分けた2列投機検証

[EPYC 9V45での単一スレッド合成測定](https://github.com/bokuweb/qrox/actions/runs/53150721553/attempts/2)。
`pair_planes=true` で実行。Q8入力2列の変換込み、3回のビット一致確認後に
順序を循環させて21回ずつ測定した中央値（µs）。重みの再利用があるため
実モデルのメモリ帯域や生成速度には換算できない。

| 射影 | 通常 | 72バイト間隔 1/2/4行 | 係数分離・64バイト境界 1/2/4行 |
| --- | ---: | ---: | ---: |
| QKVZ 2048→12288 | 1020 | 1010 / 1384 / 1558 | 2155 / 2374 / 2024 |
| 出力 4096→2048 | 322 | 366 / 184 / 177 | 789 / 457 / 284 |

係数分離案は採用しない。`QROX_GDN_PAIR_ROWS=184` は2列の出力射影だけで
既存の4行同時計算を使う。BAとQKVZは通常経路を維持する。

[4スレッドの合成生成](https://github.com/bokuweb/qrox/actions/runs/53150971172)
では逆転した。EPYC 9V45、混合Expert、入力41、出力112、単独生成。
ウォームアップ1回の後、ABBA BAABで各4回の中央値。9回の出力IDは一致し、
MTP採択は44/67。qroxの通常経路を対照とした。

| 指標 | 通常 | 出力だけ4行 |
| --- | ---: | ---: |
| 生成 tok/s | 17.592 | 17.134 |
| GDN入力 ms | 1050.25 | 1067.03 |
| GDN出力 ms | 365.10 | 459.93 |
| 本体検証 ms | 5019.61 | 5165.76 |
| logits ms | 728.42 | 733.08 |
| 復元 ms | 48.79 | 49.34 |

出力射影が26%長くなり、生成が2.6%低下したため184は撤回した。
再現時はコミット `422bc7e` で `sign_rows=184 mixed_experts=true`。
単体測定用の `pair_planes` は残した。c8aの実モデル比較は未測定。

### 確定した位置の本体上位候補を次の下書きに再利用する診断

`QROX_MTP_SHADOW_RECYCLE=1` を指定すると、通常の生成が終わった後に
本体が直前のトークンを選んだときの全語彙のスコアを再計算し、先頭のIDが
実際の確定トークンと一致することを検査する。上位128語を含む16行タイルを
直近1、4、8位置について重複を除いて下書きに追加する。
初回の候補はプロンプト最終位置のスコアだけから取る。未来のトークンは
正解判定にだけ使う。通常の検証では上位128語を保存していない。

```sh
p=profiles/m1-qwen4
QROX_Q8_EVEN=1 QROX_MTP_SHADOW_RECYCLE=1 bash benches/mtp_shadow.sh \
  "$model" "$p/story.ids" "$p/story-q6-greedy80.ids"
```

M1 Pro、4スレッド、実モデルUD-Q6_K。通常は先頭32768行と履歴。
「集中区間」はさらに `QROX_MTP_CLUSTER=1` を設定した場合。
各セルは「全位置での先頭正解数 / 下書き1語の模擬検証回数」。
先頭出力は集計に含めない。採択時はボーナス位置を飛ばすため、正解数が
増えても検証回数は減らない場合がある。

| 入力 | 通常 | 直近1 | 直近4 | 直近8 | 全語彙 |
| --- | ---: | ---: | ---: | ---: | ---: |
| story | 60 / 44 | 60 / 44 | 60 / 44 | 60 / 44 | 60 / 44 |
| variable | 63 / 32 | 63 / 32 | 63 / 32 | 63 / 32 | 63 / 32 |
| library | 22 / 46 | 25 / 45 | 27 / 44 | 27 / 44 | 30 / 42 |
| bakery | 24 / 48 | 27 / 46 | 28 / 45 | 28 / 46 | 28 / 45 |
| library 集中区間 | 27 / 43 | 28 / 43 | 29 / 43 | 29 / 43 | 30 / 42 |
| bakery 集中区間 | 28 / 45 | 29 / 45 | 29 / 45 | 28 / 46 | 28 / 45 |

story は偶数丸めで80出力、variable は既定で64出力が標準版と一致。
日本語2例は偶数丸めの投機なしqroxと各64出力一致。標準版とは
library 5個目、bakery 6個目で異なるので、qrox内の診断に限る。

集中区間に直近4位置を加えても検証回数は変わらず、訪問位置で採点する
下書きの合計行数は library 1774976→1953120、bakery 1855152→1976544。
全語彙に広げても集中区間から削減できる検証は0〜1回だった。
候補保存は通常生成に導入しない。上位語の抽出コストを含む実効速度は
未測定で、この診断からAMDでの速度倍率は算出できない。

### AMD での Q8 活性値の符号付き丸め

[EPYC 9V74 上の合成測定](https://github.com/bokuweb/qrox/actions/runs/53152516645)。
81d2f83、4スレッド、混合 Expert、単独 112 トークン。
従来の剰余比較を A、符号を合わせた 0.5 の直前の f32 を加算して
切り捨てる方式を B とした。QROX_Q8_BIAS=1 で B を選択できる。
AVX-512 でスカラー版と境界値、特殊値、乱数の一致を確認した。

| 測定 | A | B |
| --- | ---: | ---: |
| 32 要素の量子化 ns/block（2回の平均） | 9.655 | 6.855 |
| 生成 tok/s | 11.6115 | 11.7785 |
| 本体検証 ms | 7693.22 | 7577.07 |
| 出力層 ms | 1093.02 | 1098.03 |
| 復元 ms | 79.83 | 80.07 |

生成はウォームアップ後 ABBA BAAB 各4回の中央値。全9回で生成 ID が一致し、
67回の検証で44個の下書きを採択した。生成速度の差は +1.44%、
A は 11.544〜11.706、B は 11.496〜11.822 tok/s と範囲が重なる。
本体検証は依然としてデコードの約80%を占める。既定は A を維持する。
c8a 実モデルおよび llama.cpp との比較はこの測定に含まない。

### GDN 2列の FP16 倍率を単精度への変換前に複製する試行

[EPYC 9V74、4スレッド、混合 Expert の合成測定](https://github.com/bokuweb/qrox/actions/runs/53153516027/attempts/2)。
再現用コミット 6c4e496、mtp-projection.yml の sign_rows=554、mixed_experts=true。
Zen 4 向けの出力で vpbroadcastw と vcvtph2ps を確認した。
行列単体の12回の中央値（µs）を示す。

| 行列 | 既定 | 4行 512 | 4行 554 |
| --- | ---: | ---: | ---: |
| 64ブロック × 12288行 | 1273.4 | 1434.3 | 1394.9 |
| 128ブロック × 2048行 | 422.5 | 362.0 | 349.8 |

ウォームアップ後、既定 A と 554 B を ABBA BAAB で比較。
全9回で112トークンの生成 ID が一致。各67回の検証で44個を採択。
各4回の中央値で生成は12.437→12.0315 tok/s（−3.26%）。
GDN 入力 1485.69→1721.86 ms、出力 471.38→507.73 ms、
本体検証 7190.99→7483.05 ms。Expert dispatch は1923.53→1921.73 ms。
4行同士では単体の時間が減ったが、既定との比較では生成が4回とも遅く、
本体検証の増分の大半を GDN 入出力で説明できるため変更を取り下げた。
実モデルおよび c8a での速度はこの合成測定から推定しない。

### 先頭の確信度が低い場合だけ直近の採択率を使う

`QROX_JOINT_MODE=live-history bash benches/mtp_joint.sh MODEL PROMPT_IDS REF_IDS`。
Q6 の単独生成、4スレッド、下書き先頭32,768行、最大5個、prefix 95、keep 80、
可変長、実際に必要な列だけを計算。Aでウォームアップ後に ABCCBACABBAC の順で各4回。
Aは全候補を検証、Bは先頭の確信度が50%未満なら通常の1列を生成する。
Cは `QROX_MTP_WEAK_HISTORY=1`。80%未満の先頭候補に限って直近8件を記録し、
5件以上で的中率20%以下なら、この範囲は1列に戻す。通常生成時も下書きと
確定IDを比較し、的中率が回復すれば複数列の検証を再開する。
省けるのは追加列の計算で、下書き先頭と本体1列の計算は残る。

M1 Pro、実モデル UD-Q6_K。表は複数列の検証回数 / 1列に戻した回数 / 採択トークン数。
各入力につき全13回の出力IDを照合した。日本語2例は qrox 逐次生成を参照。
保存済み llama.cpp とは逐次生成から library 5個目、bakery 6個目で異なる。
story と variable は llama.cpp の出力を参照。variable 以外は QROX_Q8_EVEN=1。

| 入力 | 出力数 | A | B | C |
| --- | ---: | ---: | ---: | ---: |
| library | 64 | 44 / 0 / 19 | 31 / 13 / 19 | 27 / 19 / 17 |
| bakery | 64 | 44 / 0 / 18 | 25 / 19 / 18 | 21 / 23 / 18 |
| story | 80 | 39 / 0 / 40 | 36 / 6 / 37 | 39 / 0 / 40 |
| variable | 64 | 11 / 0 / 52 | 11 / 0 / 52 | 11 / 0 / 52 |

C が通常の1列で処理した先頭候補のうち正解は library 3件、bakery 1件。
B は story でも正解を3件見送った。処理位置が変わるため見送った正解数は
全体の採択数の差とは一致しない。日本語2例は各条件のメジャーページフォルト
中央値が6,310〜379,856.5。story で同じ採択・検証の A と C も 14.11 と 21.30 tok/s
にばらついた。Mac の所要時間で方式を選ばない。

[AMD EPYC 9V74、4スレッドの合成測定](https://github.com/bokuweb/qrox/actions/runs/53156209721/attempts/2)。
mtp-projection.yml の weak_history=true。合成混合 Expert、80出力。
各条件で逐次生成1回を参照し、ウォームアップを含む13回の出力IDが一致。
A〜Cは各4回の中央値、単位は tok/s。メジャーページフォルトは全計測で0。

| 合成下書き | 逐次 | A | B | C |
| --- | ---: | ---: | ---: | ---: |
| shift=0 | 9.914 | 9.07 | 9.58 | 9.53 |
| shift=1 | 10.020 | 7.82 | 9.56 | 9.44 |

shift=0 で C は検証67→24回、採択11→6個。shift=1 は全て外れ、C は
最初の5回だけ複数列を計算した。本体検証 8175→531 ms、検証の logits
1211→79 ms、復元 257→16 ms。代わりに通常の1列の処理に7299 msかかり、
さらに下書き336 msが残った。B は両条件で全78回を1列に戻した。
どちらも逐次生成を超えず、C は既定で無効のまま。c8a および実モデルの
llama.cpp 比はこの合成測定から推定しない。

### MTP の休止中に一致した履歴を本体で検証する

M1 Pro、4スレッド、外付けSSD、実モデル UD-Q6_K。各入力で B を
ウォームアップ後に ABC / BCA / CAB の順に実行。A は逐次生成。
`QROX_COLD_BASE=1 bash benches/mtp_cold_copy.sh MODEL PROMPT_IDS REF_IDS`
で B は weak history、C はさらに cold pause を使用。variable 以外は
QROX_Q8_EVEN=1。story は80出力、ほかは64出力。

| 入力 | 下書き呼び出し B→C | 採択数 B→C | C の休止回数 |
| --- | ---: | ---: | ---: |
| bakery | 44→6 | 18→0 | 4 |
| library | 46→6 | 17→1 | 3 |
| story | 39→39 | 40→40 | 0 |
| variable | 11→11 | 52→52 | 0 |

bakery で下書きは中央値149.38→14.16 ms、文脈処理は12.80→26.23 ms。
有効な候補も失い、全体で18.32→14.90 tok/s。library の B は
メジャーページフォルト中央値15369回。休止しない条件でもばらつくので
この測定で速度の優劣は決めない。

次に同じスクリプトで QROX_COLD_BASE=0。B は休止あり、C はさらに
QROX_MTP_COLD_COPY=1。休止区間に確定済みの末尾4トークン以上が再出現したら、
続きの2〜5トークンを提案。競合時は共通部分に絞り、本体で照合する。
補正用に1枠確保する。各3回の中央値は以下の通り。

| 入力 | A tok/s | B tok/s | C tok/s | C の転記採択 / 提案 |
| --- | ---: | ---: | ---: | ---: |
| bakery | 18.747 | 18.356 | 18.827 | 5 / 5 |
| library | 17.733 | 17.644 | 17.959 | 0 / 2 |

各入力で転記は1箇所だけ。初回のページフォルトを含み、通常生成を
安定して超えたとは言えない。両実験の全出力IDを参照と照合した。
story と variable は llama.cpp、bakery と library は qrox 逐次生成が参照。
日本語2例はもともと llama.cpp と6、5トークン目でそれぞれ異なる。
休止と転記はいずれも既定で無効。

[AMD EPYC 9V45 の合成測定](https://github.com/bokuweb/qrox/actions/runs/53158313216/attempts/3)。
mtp-projection.yml で cold_copy=true、4スレッド、混合 Expert、80出力。
各条件でウォームアップを含む10回の出力IDが qrox 逐次生成と一致。
全計測のメジャーページフォルトは0。列は直前の転記比較と同じで各3回の中央値。

| 合成条件 | A tok/s | B tok/s | C tok/s | C の転記採択 / 提案 | C / A |
| --- | ---: | ---: | ---: | ---: | ---: |
| shift=0 repeat=0 | 11.125 | 11.069 | 11.119 | 0 / 0 | 1.00 |
| shift=1 repeat=1 | 11.161 | 10.906 | 27.848 | 55 / 55 | 2.50 |

後者は出力行列の先頭8行以外をゼロにして反復を促し、下書き側の
列もずらした極端な条件。比較は行内だけで行う。C の中央試行は
転記11回、検証計16回、本体1827 ms、logits 253 ms、復元11 ms。
転記が完全一致しても検証費用が残る。実モデルや c8a、llama.cpp との
速度比を示すものではない。

### 2位置の残差処理と幅別の本体計時（d958e38）

`QROX_DRAFT_TRACE=1` の `decode_live` は生成中に本体へ渡した有効位置数。
入力処理と GDN・QSA の mix、attention、FFN を幅ごとに集計する。
初期入力、下書き、最終 logits、棄却時の復元はこの内訳に含めない。
`QROX_COMPARE_MTP_INPUTS=3 bash benches/mtp_depth.sh "$model" "$prompt"`
で1候補に固定し、通常生成1回の後に ABBA BAAB。A/B とも入力と残差を
有効位置に制限し、B だけ `QROX_MTP_COMPACT_PAIR=1` で2位置の分岐と
残差を専用処理する。キャッシュの記録と復元方式は共通。

[EPYC 9V45・4スレッドの合成試験](https://github.com/bokuweb/qrox/actions/runs/53159552124/attempts/2)。
各条件で qrox の合成通常生成80 IDと全試行一致。各4回の中央値。

| 下書き | 採択 / 提案 | A tok/s | B tok/s | A 本体 ms | B 本体 ms | B 専用処理回数 / 試行 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 通常 | 33 / 45 | 16.46 | 16.66 | 3728 | 3678 | 1800 |
| 列ずらし | 0 / 78 | 9.41 | 9.37 | 6522 | 6549 | 3120 |

B は検証回数 × 40 層で動作。通常 A の GDN attention は 1448 ms、
GDN FFN は 888 ms。専用化の差は +1.2% と −0.4% で既定は無効。
合成重みの比較から c8a 実モデルや llama.cpp 比は推定しない。

[EPYC 9V74・4スレッドでの再測定](https://github.com/bokuweb/qrox/actions/runs/53160305873)
では `QROX_PROFILE_GDN_PAIR=1` を追加。同じ合成条件で通常 13.55 → 13.73、
列ずらし 7.82 → 7.85 tok/s。通常 A の2位置 GDN attention 1680 ms
のうち入力射影 982 ms、出力射影 312 ms、畳み込み等の入力準備 116 ms、
状態処理 203 ms（各1350回、各項目の中央値）。入力射影は本体検証
4598 ms の約21%。他の時間を固定してこの射影だけを半減させても本体検証は
約1.12倍で、下書きや logits を含む生成全体の改善はさらに小さい。

M1 Pro 32 GiB・外付けSSDの実モデル UD-Q6_K では上記モード3に
`QROX_Q8_EVEN=1 QROX_THREADS=4 QROX_PREDICT=80 QROX_QSA_FLASH_INPUTS=1 QROX_PROFILE_GDN_PAIR=1`
と `QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy80.ids` を指定。
`profiles/m1-qwen4/story.ids` の全9試行で llama.cpp の80 IDに一致。
投機8試行とも35/44採択、B 4試行とも専用処理1760回。生成中の
major fault は15〜684864回で変動が大きく、速度比較には使わない。
この英語1例の一致は他の入力に対する一致を保証しない。

### 転記が続く間の MTP 文脈処理を省く

`QROX_MTP_DEFER_PLAN=1` は `QROX_MTP_PLAN_FIRST=1` が必要。既定は無効。
入力例から作った候補列が指定出力長以上あり、入力と指定出力の合計が
256位置以下で shadow が無効のときだけ使う。下書きが必要になった時点で
元と同じバッチ境界までの確定済み残差を順に処理し、棄却された位置は
再利用しない。残差1位置は32 KiBで、256位置分のデータは8 MiB。
末尾のパディングと Vec の余剰容量は別。RSS 増分は未測定。

`QROX_BIN=target/release/qrox bash benches/mtp_defer_plan.sh "$model"`
で公開サンプル variable の先頭9出力と64出力をチェックできる。
M1 Pro CPU、4スレッド、外付け SSD、実モデル UD-Q6_K。
64出力は ABBA 全4回で llama.cpp の64 IDと一致。転記11回、52/52採択。
通常 A は MTP 文脈処理 155.16 / 111.67 ms、遅延 B は2回とも157位置を
省略し 0 ms。両条件とも MTP 下書き0回。本体検証回数は変わらない。
decode major fault が207259〜887232回で、生成速度の比較には使えない。

9出力では転記1回の後、残り2位置で MTP に戻った。最終ビルドの
AB 再確認で双方とも llama.cpp の9 IDに一致、MTP 呼び出し1回、
文脈処理 79.18 / 77.95 ms。遅延経路でも必要な文脈は復元した。
自由生成や長い入力での速度改善を示す試験ではない。

### 連続採択後の延長を早める試行（不採用）

Mac M1 Pro、Q6 実モデル、story 9入力・80出力、4スレッド、Q8_EVEN=1。
mtp_extension.sh の live-keep と同じ live 設定で両方とも DRAFT_RUN、
延長95%・保持80%。B だけ連続全採択が2候補に達したら延長65%・保持55%に
切り替え、部分採択や途切れで解除した。AB ウォームアップ後 ABBA ABBA。
全10回で標準版の保存済み greedy ID と一致。

|方式|採点|採択/提案|検証|部分・全棄却|下書き ms|本体 ms|語彙 ms|復元 ms|CPU 秒|tok/s（範囲）|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|A|62|40/49|39|9|371|7692|503|27|13.13|10.25 (5.68–14.47)|
|B|69|40/52|39|12|424|7669|538|41|13.79|9.10 (4.79–15.21)|

各時間と速度は4回の中央値。経過時間のばらつきが大きく、速度差の一般化は
できない。検証回数が減らず、棄却と採点が増えたため試作を取り下げた。
深さ2で提案10件・採択9件を文字列として比較すると誤って集計が止まるため、
ベンチ側の件数を数値に変換した。

### 短い検証と下書き延長の休止を併用

`QROX_THREADS=4 QROX_COMPARE_RUN=live-pause bash benches/mtp_extension.sh story "$MODEL"`
で、上記のAと同じ条件に対し、Bだけ既存の `QROX_MTP_TAIL_PAUSE=1` を有効化。
別の10試行で再び全80 IDが保存済み標準版に一致。各Bで4回延長を見送り、
採点62→56、採択40/49→40/48、棄却9→8、検証39→39。
ウォームアップ後各4回の中央値で、下書き241.58→242.10 ms、本体4987→4865 ms、
語彙405→391 ms、復元19.62→16.96 ms。CPU合計13.96→13.04秒、
13.96 (10.23–18.25) → 14.52 (10.21–17.58) tok/s。Macの同一入力で
採点は減るが速度は安定しない。AMD 実モデルへの外挿や既定値変更は保留。

### Recent first-token accuracy and live draft depth

Run QROX_JOINT_MODE=live-flex with benches/mtp_joint.sh to compare the
95/80 policy (A), a fixed 50% first-token floor (B), and QROX_MTP_FLEX=1
(C). C uses the last eight first guesses after four observations, including
scalar bypass results. Below 40% correct it applies the floor. At 75% or
above it uses 80/50/50 for extension, retention and deeper guesses.
Target verification remains mandatory. The default is unchanged.

M1 Pro real Q6, four threads, live cap five, coarse 2, full 32768 rows,
Q8_EVEN only for story. One A/C pair per input. Estimated target matrix
GB include scalar steps via QROX_MTP_READ_ROUNDS=1. These counts exclude
draft work and do not measure DRAM traffic. Major faults exceeded 740k
on each story decode, so timing is unsuitable for speed comparisons.

| Input | Output | Verify calls A/C | Scalar bypass A/C | Guesses scored A/C | Target GB A/C |
|---|---:|---:|---:|---:|---:|
| story | 80 | 39/38 | 0/0 | 62/64 | 148.981/146.352 |
| bakery | 64 | 48/33 | 0/16 | 58/61 | 177.059/174.691 |
| variable | 64 | 11/11 | 0/0 | 52/52 | 58.878/58.878 |
| parcel | 64 | 11/11 | 0/0 | 52/52 | 59.971/59.971 |

All four pairs agreed on token IDs. Story and variable matched llama.cpp.
Both bakery runs diverged from llama.cpp at token 14. Parcel was held
out and had no external reference. Bakery discarded expert GB fell from
11.822 to 6.413 but accepted guesses fell from 15 to 14. Including scalar
steps leaves just 1.34% less estimated target traffic on that input.

[EPYC 9V45 synthetic run before the timing guard](https://github.com/bokuweb/qrox/actions/runs/53165694184/attempts/4)
used four threads and 80 output IDs checked against serial qrox. Median
of four measured trials per policy, zero major faults. Ordinary A/B/C
gave 13.67/11.50/11.57 tok/s. C bypassed 73 times and accepted one guess
vs 11 in A. A spent 4607 ms in the target and 112 ms recovering. C paid
6146 ms in scalar steps alone. Shifting the draft projection gave
11.69/11.52/11.58 with zero accepted guesses. No c8a or llama.cpp comparison.

The revised C policy keeps verification when measured depth-one time
per committed token including recovery is at most the scalar time per
token, after three observations of each path. The above results predate
this change.

[EPYC 9V45 synthetic retest with the timing guard](https://github.com/bokuweb/qrox/actions/runs/53166664732/attempts/4)
used the same protocol. Ordinary A/B/C gave 12.49/10.49/12.34 tok/s.
C bypassed three times and accepted 11 guesses, matching A's acceptance
count. C paid 4887 ms target, 275 ms scalar, 255 ms proposal, 116 ms
recovery and 752 ms logits (component medians). Shifted A/B/C gave
10.49/10.28/10.31 tok/s with no accepted guesses. Compare A and C within
each run because host speed varied between jobs. Leave flex off by default.

### 2位置の検証でFP32ルーターの重みを共有

QROX_LIVE_ROUTER=1 と QROX_LIVE_ROUTER_TILE=1 を指定すると、2位置のときだけ
2行ずつFP32重みを共有する。各内積の8レーンと加算順を保つ。既定は無効。
3〜5位置と圧縮済みルーターは従来経路。profile_live_router_tiles は
40層の合成重みで上位8件と確率を全層照合後、順番を変えて各12回測定する。

[EPYC 9V45、4スレッドの合成測定](https://github.com/bokuweb/qrox/actions/runs/53168722969/attempts/3)
での40層合計の中央値（µs）。

|位置数|従来|1行共有|2行共有|4行共有|
|---:|---:|---:|---:|---:|
|2|2196|1965|1833|7087|
|3|2707|4166|3386|9631|
|4|3224|4661|12735|12284|
|5|3734|5099|15554|15020|

QROX_COMPARE_MTP_ROUTER=1 で benches/mtp_depth.sh を実行。
合成モデル、入力9、出力80、下書き1、通常生成後にABBA BAABの順で
測定した。Aは従来、Bは2行共有。16試行すべてで通常のqroxと生成IDが一致。
各4回の中央値。実モデルやllama.cppとの比較は含まない。

|下書き|採択/検証|A→B tok/s|本体検証 ms|GDN FFN ms|QSA FFN ms|
|---|---:|---:|---:|---:|---:|
|通常|33/45|17.03→17.32|3607→3546|833→816|267→262|
|列をずらす|0/78|10.38→10.41|5884→5853|1350→1342|439→432|

通常のルーター単体の差は45回で約16 ms相当。本体検証の差61 msには、
変更していないAttentionなどの変動も含まれる。生成速度の向上幅は未確定。

### Two-row non-temporal prefetch during verification

[4cc4382, run 53169951534 attempt 3](https://github.com/bokuweb/qrox/actions/runs/53169951534/attempts/3)
tested streaming prefetch at a distance of two rows on the 64-block
Q8 input path (including the small BA projection). At that revision dispatch
`mtp-projection.yml` with `stream_pair=true`. Four threads, AMD EPYC 9V74,
synthetic mixed model, 80 generated tokens, one draft position, input and
residual trimming on both sides. Medians of four runs per mode (ABBA BAAB).
Every output matched the corresponding qrox serial IDs. The timing column
covers paired QKVZ inputs only.

| Draft hits | QKVZ ms baseline → streaming | Target ms | Decode tok/s |
| --- | --- | --- | --- |
| 33/45 | 978.34 → 973.04 | 4566 → 4571 | 13.66 → 13.57 |
| 0/78 | 1683.32 → 1674.76 | 7857 → 7863 | 7.87 → 7.88 |

Removed the experiment. About half a percent less time inside QKVZ
did not translate into a repeatable decode gain. These synthetic results
do not measure c8a performance or real-model accuracy against llama.cpp.

### MTP の履歴更新で確定した位置だけを混ぜる

4970726 では、MTP が確定済みの本体残差から KV を再構築する際、
2〜5位置しかないときに末尾を複製して6位置分の混合を行っていた処理を
実際の位置数に合わせた。候補の提案、採択条件、棄却時の巻き戻しは同じ。
2〜6位置で旧方式の混合出力と有効な入力の全要素をビット単位で照合し、
キャッシュを1件ずつ構築した場合との次の層出力の一致もテストした。

合成重みでの混合部分のみの時間（µs、4スレッド、旧 → 新）。
順序を交互に変えて8回の平均を31組測定し、その中央値を掲載。
[EPYC 9V74 の実行記録](https://github.com/bokuweb/qrox/actions/runs/53171347599/attempts/2)
は mtp-projection.yml の context_mix=true で再現できる。

| 確定位置数 | M1 Pro | EPYC 9V74 |
| --- | ---: | ---: |
| 2 | 666 → 252 | 895 → 342 |
| 3 | 670 → 352 | 898 → 487 |
| 4 | 671 → 457 | 891 → 626 |
| 5 | 678 → 568 | 892 → 766 |

```sh
RAYON_NUM_THREADS=4 cargo test --release --locked --bin qrox -- \
  --include-ignored --nocapture --test-threads=1 \
  grouped_positions_match_single_positions profile_context_mix
```

M1 Pro の実モデル Q6 では、4スレッド、単独、最大5候補、DRAFT_RUN と
LIVE_RUN 有効、COARSE=2、32,768行、延長95%、保持80%で測定。
story は Q8_EVEN=1、variable は0。変更前と保存済み llama.cpp greedy
出力の両方に対し、story は80個、variable は64個の全IDが一致した。

| 入力 | 提案回数 | 採択数 / 提案数 | 次の提案前に処理する2 / 3 / 4 / 5位置の回数 |
| --- | ---: | ---: | ---: |
| story | 39 | 40 / 49 | 5 / 1 / 1 / 0 |
| variable | 11 | 52 / 52 | 0 / 0 / 0 / 10 |

最後の提案の後は更新が不要なので除外。1位置と6位置では従来から
複製はない。実モデルの生成時にはメジャーページフォルトがそれぞれ
213万回、34万回発生したため、速度比較には使わない。
EPYC の表は KV 射影や本体検証を含まず、c8a の実モデル速度は未測定。

### QSA の分割射影で入力の Q8 量子化を共有

Q、K、V が別々の行列でも正規化済みの入力は共通なので、Q8 ブロックを
一度だけ作る。KV のみの更新では量子化が2回から1回、本体では3回から
1回になる。パネルを使う場合は元の専用経路を維持する。

[EPYC 9V74 の合成試験](https://github.com/bokuweb/qrox/actions/runs/53172750398)
は4スレッド、合成した分割行列1層、先に測る側を交互に切り替え、
各4回のウォームアップ後の40回の中央値。全出力が有限かつビット一致。
単位は µs。再現には mtp-projection.yml の shared_qkv=true を指定する。

| 位置数 | QKV 変更前 | 共有後 | KV 変更前 | 共有後 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 277.647 | 269.250 | 40.696 | 36.284 |
| 2 | 539.765 | 522.359 | 77.196 | 68.859 |
| 5 | 1167.034 | 1114.874 | 178.087 | 155.964 |
| 6 | 1399.262 | 1320.403 | 220.141 | 182.243 |

QKV 射影の時間短縮は3.0〜5.6%、KV のみでは10.8〜17.2%。
Expert、Attention のスコア計算や出力射影を含まない。
c8a の生成速度への効果は未測定。

直前の実モデル試験と同じ M1 Pro、Q6、MTP 設定で再確認。
story 80個、variable 64個の生成IDは変更前と保存済み llama.cpp greedy
の両方に一致。採択はそれぞれ40/49、52/52。生成中のメジャーページ
フォルトは約172万回と約250万回で、この2例は出力照合にのみ使用した。

### 先頭の棄却が確定した後の訂正処理

[EPYC 9V74、4スレッドの合成テスト](https://github.com/bokuweb/qrox/actions/runs/53175530030/attempts/2)
で 440e8f4 の `profile_compact_reject_pair` を実行した。
Q8 の 248,320 行 × 2,048 要素で検証幅2。先頭候補より強い行を
事前に1つ渡し、さらに強い最終行が必ず訂正結果になるようにした。
従来の可変幅処理と1列専用の集約を ABBA 順で各12回計測した中央値は
18.485 ms と 18.452 ms。既存の積和カーネルは同じで、専用分岐を
維持するほどの差がなかったため戻した。実モデルの生成速度ではない。

### MTPの動的な下書き長と候補の事前照合

確信度を使うと `QROX_MTP_PROBE_HEAD=1` でも候補の受け渡しが
止まっていた。先頭の下書きでQ8再採点した128件の上位16件を渡す。
確信度の分母と診断用の全順位は変更しない。新たに候補を絞って
本体の正解を選ぶことはなく、訂正位置では全語彙を調べる。

M1 Pro、実モデル UD-Q6_K、4スレッド。再現用の環境変数は以下。
`model` は先頭の GGUF、`qrox` は release バイナリのパス。

```bash
export QROX_THREADS=4 QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2
export QROX_MTP_COARSE_ROWS=32768 QROX_MTP_DRAFT=5 QROX_MTP_DRAFT_RUN=1
export QROX_MTP_LIVE_RUN=1 QROX_MTP_PREFIX_PCT=95 QROX_MTP_KEEP_PCT=80
export QROX_PROFILE_MTP_EXPERTS=1 QROX_DRAFT_TRACE=1 QROX_MTP_SPLIT=1
export QROX_MTP_GROUP_SPLIT=4 QROX_MTP_END=1 QROX_QSA_FLASH_INPUTS=1
export QROX_MTP_REJECT_HEAD=1 QROX_MTP_PROBE_HEAD=1 QROX_MTP_COMPACT_REJECT=0
QROX_PREDICT=80 QROX_Q8_EVEN=1 "$qrox" "$model" --generate profiles/m1-qwen4/story.ids
QROX_PREDICT=64 QROX_Q8_EVEN=0 "$qrox" "$model" --generate profiles/m1-qwen4/variable.ids
```

|入力|事前照合回数 前→後|走査前の棄却 前→後|省略した後続列の行数 前→後|
|---|---:|---:|---:|
|story|0→39|0→9|2,169,088→2,234,880|
|variable|0→11|0→0|0→0|

両例で先頭の確信度ログ、各回の確定数と生成IDが修正前と一致。
保存済み llama.cpp greedy とも80個、64個がそれぞれ一致。
story は幅2/3/4/5で32/5/1/1回。追加で省いた65,792行は
88列 × 248,320行の0.30%。事前照合の追加コストは含まず、
先頭列の重み読み出しは残る。修正後も生成中のメジャーページ
フォルトが約166万回と約50万回あり、速度の評価には使わない。
事前照合は既定で無効のまま。

### 日本語の下書き候補を16行単位にまとめる実験

Qwen4 UD-Q6_K、M1 Pro CPU 4スレッド、QROX_Q8_EVEN=1、各64出力。
MTP 2-bit、最大2候補、95/80。各欄は本体検証回数と下書き出力層の累積走査行数。
各設定1回。履歴は全設定で使用。

| 先頭行数と追加候補 | library | bakery |
|---|---:|---:|
| 32768 | 44 / 1898736 | 46 / 1892640 |
| 32768 + cluster | 41 / 2105136 | 43 / 2102432 |
| 8192 + cluster | 43 / 888000 | 43 / 851472 |
| 8192 + 日本語 | 41 / 983760 | 42 / 997728 |
| 8192 + 日本語 + cluster | 41 / 1381920 | 43 / 1379040 |

`QROX_MTP_JAPANESE=1` は先頭範囲外のかなを含む語と漢字1文字の語を
GGUFのバイトBPEから抽出する。8192行設定では10880語、追加の保持量は
約6.7 MiB。履歴と重複した候補は確率の集計から一方を除く。採否は本体で検証する。
既定では無効。32768 + cluster に対し両例合計で走査行数は52.9%減ったが、
検証は84回から83回。8192 + cluster 比では走査行数が増える。

各例とも既存qroxの64出力IDと一致。保存済みllama.cpp参照との差は
従来通り5番目と6番目から。日本語候補だけを追加した8192行設定で
decode中のmajor faultは571366回と984057回。速度の判定は保留。
比較用に下記のモードを追加し、既存ログの再生で集計を確認した。
Aは32768 + cluster、Bは8192 + cluster、Cは8192 + 日本語。
最初の試行が参照と異なる場合は停止する。

```sh
QROX_JOINT_MODE=japanese QROX_THREADS=32 bash benches/mtp_joint.sh "$model" "$prompt_ids" "$reference_ids"
```

### 日本語の追加行を同じ並列処理で絞り込む

`QROX_MTP_JOINT_SCAN=1` のとき、先頭・履歴・追加候補を同じワーカー群に分割する。
各区間で128件に入れない候補は全体でも入れないため、履歴との重複検索や
最終集計への転送を省ける。スコア同点の場合はID順で比較する。
`QROX_JOINT_MODE=japanese-joint` で上のA/B/Cすべてに適用できる。

[AMD EPYC 9V74、4スレッドの合成測定](https://github.com/bokuweb/qrox/actions/runs/53178861400)
では、先頭8192行と履歴4タイル、等間隔の追加10880行を使用。
各入力で別集計と一括集計を交互に先行させ、最初の4件を除く256件の
候補探索時間は中央値392 → 288 µs、上位四分位410 → 323 µs。
全260件でQ8再評価後の上位128件の順位・上位2件の差・確信度が一致。
同じ手順でMacの実Q6モデルの出力重みと合成入力を使うと642 → 536 µs。
いずれも候補の順位取得を含む部分計測。c8aでの実モデル生成は未測定。
再現には `mtp-projection.yml` の `sparse_window=true` を指定する。

### Q6の単独Expertでgate/upだけにGFNIを適用

M1 Proの実モデルで、最大5候補のMTP検証中に同じExpertを使う位置をまとめた効果を集計。
対象は複数位置を検証する本体側のExpert重みだけ。GBは10進表記で、左は位置ごとに
全量を読む場合、右は同じ検証内で各Expertを1回ずつ読む場合の論理量。
キャッシュやページングを含むDRAM実測値とは異なる。

| 入力例 | 出力数 | 採択/提案 | 複数位置の検証回数 | 個別 GB | 共有 GB | 削減率 |
|---|---:|---:|---:|---:|---:|---:|
| 英語の物語 | 80 | 40/49 | 39 | 69.529 | 49.249 | 29.2% |
| JSON転記 | 64 | 52/52 | 11 | 49.776 | 30.749 | 38.2% |

物語では39回中32回が2位置の検証。共有後の37.419 GBのうち24.272 GBは
片方の位置だけが使うExpertで、Q6のgate/upが9.758 GB、downが8.479 GB、
残り6.035 GBがQ5。そこで単独位置のQ6 gate/upに限って
`QROX_Q6_GFNI_GATE=1` でGFNIを試せるようにした。
`QROX_Q6_GFNI_PACKED=0` のままdownと共有Expertの経路を固定して比較する。

[AMD EPYC 9V74での合成測定](https://github.com/bokuweb/qrox/actions/runs/53179515237/attempts/6)
は4スレッド、Q6/Q5混在、入力41・出力112、実際の提案は全て1候補。
各条件でウォームアップ1回の後にABBA BAABで各4回の中央値を比較。
各行の9試行で出力IDが一致し、GFNIのdown呼び出しは全試行で0だった。

| Expert選択 | 採択/提案 | GFNI gate/up 呼び出し | Expert処理 ms | 本体検証 ms | 単独 tok/s |
|---|---:|---:|---:|---:|---:|
| 分散 | 44/67 | 0 → 100088 | 1808 → 1749 | 6999 → 6944 | 12.772 → 12.832 |
| 18個に集中 | 40/70 | 0 → 59384 | 1868 → 1823 | 7259 → 7238 | 12.139 → 12.169 |

分散時は下書き600 → 597 ms、logits 1003 → 1006 ms、復元73 → 73 ms。
Expert処理の短縮は2.4〜3.3%だが、生成全体の改善は0.25〜0.47%で
試行間のばらつきより小さいため既定では無効。c8a実機やllama.cpp比は未測定。

### 履歴に応じて日本語用の候補探索を切り替える

`QROX_MTP_AUTO_JAPANESE=1` は、入力と確定済み出力に含まれる先頭範囲外の
16行タイルを調べ、うち2タイル以上で日本語候補が8行以上なら日本語の
追加候補を探索する。重複は数えず、同じ下書き内の未確定トークンは使わない。
判定対象は全履歴なので、途中から英語に変わっても一度有効になれば継続する。
追加候補は事前に確保するため省メモリ効果はない。判定用マスクは31,040バイト。
clusterや全語彙への自動拡大との併用は不可。既定は無効。

M1 Proで実モデルQ6、4スレッド、2ビット探索、先頭8192行、joint scan、
最大2候補、延長95%・保持80%。各入力につきA追加なし、B常時追加、C自動の順で
1回ずつ実行。variableだけQ8_EVEN=0、他は1。表の各列はA / B / C順。

|入力|出力数|本体検証回数|下書き探索行数|
|---|---:|---|---|
|story|80|42 / 42 / 42|490736 / 1132656 / 490736|
|library|64|46 / 41 / 41|518704 / 983760 / 983760|
|bakery|64|46 / 42 / 42|494512 / 997728 / 997728|
|variable|64|21 / 21 / 21|346752 / 803712 / 346752|

全12試行で既存qroxの各入力の出力IDと一致。日本語2例では標準llama.cppと
既存qroxの差異が残る。しきい値の検討に使った4例であり、未知の入力への
一般化は未確認。日本語2例は従来の32768行＋clusterの41 / 43回に対して
41 / 42回。ページングが多く、生成速度の比較には使わない。
再測定は `QROX_JOINT_MODE=japanese-auto bash benches/mtp_joint.sh "$model" "$prompt" "$ref"`
でウォームアップ後に順序を変えて各4回実行できる。

### 語彙の初出と低信頼の下書き

`QROX_MTP_NOVEL_FLOOR=1` は直近8個の確定出力に、固定語彙外で
入力を含めて初出の16行タイルがあれば、次の先頭候補に50%の下限を課す。
未確定の下書きは数えない。M1 Pro、Q6、4スレッド、Q8_EVEN=1、
2bit 32768行、clusterなし、最大5、95/80、DRAFT_RUNとLIVE_RUN有効。
Aは下限なし、Bは常時50%、Cは今回の条件付き。各1回、A→B→Cの順。
通常生成に戻った分と末尾も含め、profile_mtp_readsで本体行列の論理GBを
合計した。下書き・KVは含まない。ページングが多く、実効帯域と速度は未評価。

|入力|出力数|本体行列 GB A / B / C|通常生成回数 A / B / C|
|---|---:|---:|---:|
|story|80|148.981 / 156.970 / 147.728|0 / 6 / 3|
|library|64|162.430 / 157.722 / 157.722|0 / 13 / 13|
|bakery|64|171.755 / 163.103 / 164.508|1 / 20 / 17|
|river|64|148.356 / 160.231 / 149.934|0 / 24 / 5|
|moon|64|188.615 / 185.227 / 185.227|1 / 20 / 20|

しきい値決定後に追加した入力は以下の2件。

- river (16) “After three nights of heavy rain, the river changed course. At dawn the villagers”
- moon (15) 「月の裏側で小さな郵便局を開いたロボットは、ある日、」

riverで正解候補を見送った回数はBの12回からCの3回に減ったが、
Aより読み出し量は1.1%増えた。moonではAより1.8%減った。既定は変更しない。
5件ともA/B/Cで出力IDが一致した。storyは標準llama.cppの80個と一致し、
他4件は同じ丸めのqrox通常生成64個と一致した。libraryとbakeryは引き続き
標準版と差があり、riverとmoonは標準版との比較が残る。
反復測定には `QROX_JOINT_MODE=live-novel bash benches/mtp_joint.sh "$model" "$prompt" "$ref"`
を使う。

### 先頭の外れだけを完全に見送れた場合の読み出し削減量

上表のAで最初の候補が外れた回は、通常生成1回に置き換えても
確定する1個と次の開始位置は同じ。本体の固定行列と先頭のExpertは
どちらも読むので、減るのは後続位置でのみ選んだExpertの分。
`profile_mtp_reads` の `first_miss_bytes` でこの分を集計した。
2個目以降で外れた場合を含む `rejected` とは分けている。

|入力|先頭の外れ|先頭の外れで余分に読んだGB|全棄却分GB|本体全体のうち先頭の外れで減らせる割合|
|---|---:|---:|---:|---:|
|story|9|3.599|3.599|2.42%|
|library|27|8.966|9.244|5.52%|
|bakery|32|12.892|15.159|7.51%|
|river|16|7.607|7.607|5.13%|
|moon|39|13.428|13.923|7.12%|

確定数を変えずに先頭の棄却だけを回避する場合の上限。演算時間や同期、
下書きのコストは含まない。これ以上の読み出し削減には、同時に確定する
トークン数を増やすなど、検証そのものの回数か重みの量を変える必要がある。

### 最大5個の下書きで日本語候補を自動追加

同じ実モデル・入力・実行条件で、Aは固定32768行、Bは同じ行数で
`QROX_MTP_AUTO_JAPANESE=1`、Cは8192行で自動追加。各1回。
いずれも履歴の行を含み、cluster、joint scan、先頭下限は無効。
Bでは日本語候補10841行分などで初期パックが7060544バイト増えた。

|入力|本体検証回数 A/B/C|本体行列 GB A/B/C|下書き出力層 GB A/B/C|
|---|---|---|---|
|story|39/39/42|148.981/148.981/160.122|1.319/1.319/0.392|
|river|39/39/39|148.356/148.356/148.453|0.936/0.936/0.248|
|library|44/41/41|162.430/151.061/151.046|1.231/1.427/0.644|
|bakery|44/39/39|171.755/152.735/152.735|1.378/1.623/0.730|
|moon|50/49/50|188.615/184.461/188.191|1.251/1.653/0.758|

Bでは日本語3件の本体検証が合計138回から129回に減少。英語では
Bの本体と下書き出力層の論理読み出し量はAと同じ。Cはstoryで退行。
15試行すべて直前の比較のAと出力IDが一致。標準版との一致範囲は
前述のとおり。各試行でmajor faultが1970〜467223回あり、速度評価は保留。
本体と下書き出力層の列には下書き本体、KV、初期パックを含めていない。

順序を入れ替えて各4回測るコマンドは以下。

```sh
QROX_Q8_EVEN=1 QROX_JOINT_MODE=live-japanese bash benches/mtp_joint.sh "$model" "$prompt" "$ref"
```

### 2個目の下書きの条件を緩める試行

Q6、M1 Pro、4スレッド、Q8_EVEN、最大5個。前節のBと同条件で
`QROX_MTP_SHADOW=1` のログを `benches/mtp_shadow.rs` で解析した。
初回出力を除く各開始位置から下書きを作り直し、正解を知っていると仮定して
本体の呼び出し回数を最小化した。右2列は最初の不一致で別候補を1個だけ
採択できると仮定した場合。別候補の先に続く下書きは使えない。

|入力|5個連続一致/対象位置|本体最少回数（1位）|2位まで|128位まで|
|---|---|---|---|---|
|story|6/75|31|29|24|
|river|1/59|28|24|19|
|library|0/59|39|34|27|
|bakery|0/59|38|36|32|
|moon|0/59|47|40|30|

5例合計331トークンに対して183、163、132回。下書き、追加候補の検証、
復元のコストを無視しても平均1.81、2.03、2.51トークン/回。
この候補列と分岐方法に限った分析で、速度倍率には換算できない。

次にSHADOWを無効にし、Aは従来の延長95%、保持80%、
B/Cは `QROX_MTP_SECOND_PCT=70` / `50` とした。
B/Cでは先頭が指定値以上なら2個目を採点し、累積80%未満でも
2個目の条件付き確率が95%以上なら本体で検証する。3個目以降の条件は共通。

|入力|本体回数|下書き採点数|採択数|本体 GB|下書き出力層 GB|棄却分のExpert GB|
|---|---|---|---|---|---|---|
|bakery|40/40/39|57/69/71|23/23/24|152.735/153.902/150.997|1.623/1.965/2.022|10.574/11.789/11.983|
|library|41/41/41|50/58/68|22/22/22|151.061/151.354/152.311|1.427/1.655/1.940|6.993/7.285/8.242|
|moon|50/48/48|58/69/75|13/15/15|184.461/177.635/177.977|1.653/1.966/2.138|12.912/12.263/12.606|
|river|39/38/38|44/50/57|24/25/25|148.356/145.283/145.699|0.936/1.064/1.213|7.607/7.607/8.022|
|story|39/40/40|62/72/78|40/39/39|148.981/152.526/152.526|1.319/1.532/1.659|3.599/4.242/4.242|
|合計|209/207/206|271/318/349|122/124/125|785.594/780.700/779.510|6.958/8.182/8.972|41.685/43.186/45.095|

各セルはA/B/Cの順。各条件1回。major faultは204〜275756回。
本体回数には末尾の単独処理も含む。棄却分は本体の内数で、GBは論理読み出し量。
各試行で前節の参照IDと一致。今回の5例は調整にも使用しており、独立評価ではない。
CはA比で本体3回減、採点78回増。本体と下書き出力層の合計は
792.552→788.482 GB（約0.51%減）で、下書き本体の費用は別途かかる。
ページングの影響も大きく、速度改善の根拠にはできないため既定は無効のまま。
順序を入れ替えて各4回測る場合は次を使う。

```sh
QROX_Q8_EVEN=1 QROX_JOINT_MODE=live-second bash benches/mtp_joint.sh "$model" "$prompt" "$ref"
```

### 確定した位置での下書き誤差を次の先頭候補に反映する

M1 Pro、4スレッド、実モデルUD-Q6_K、Q8_EVEN。前節Aと同じ設定で
下書き出力層の探索を全248320行に広げ、日本語候補の別枠を外した。
5例の確定位置で先頭候補が一致した数は176/331から177/331になった。
実生成のMTP呼び出しは合計207回から208回に増え、全出力IDが一致した。
このため以後は前節Aの探索範囲を維持した。

`QROX_MTP_SHADOW_BIAS=1` は確定済みの系列を再生し、下書き1個の場合を
係数ごとに独立に追う。先頭候補を選ぶときに、出力層への入力に補正量の
scale倍を加える。選んだ後で次の式で更新する。初期値はゼロ。

```text
補正量 += rate × (本体の入力 − 補正前の下書き入力 − 補正量)
```

採択後のボーナス位置は飛ばし、そこでの誤差は使用しない。
補正なし、rate=0.125でscale=1、rate=1でscale=1の本体推定回数は
5例合計で223、217、245回。末尾1個だけ残る場合も本体1回と数える。
再生時の回数は推定値で、出力速度の測定には使わない。

`QROX_MTP_BIAS=1` はrate=0.125、scale=1を実際の下書きの先頭にのみ適用。
本体が読み込む最初の位置は下書きの成否にかかわらず確定済みなので、
その位置の誤差を1回だけ反映する。棄却された後続位置からは更新しない。
補正量は生成ごとに初期化し、検証とKV処理は変更しない。

M1 Pro、4スレッド、実モデル UD-Q6_K、Q8偶数丸め。下書き最大5、
95/80、先頭32,768行、履歴に応じた日本語行の追加あり。各入力ごとに
同一プロセスで補正なし/ありを順に1回ずつ測定。上段5例が開発用、
下段3例は設定を固定してから追加した。story は80出力、他は各64出力。
本体回数には最後に残った1個の処理も含む。GB は行列の論理読み出し量
（10進）。棄却分は本体の内数。下書き側は出力層のみを数えた。

|入力|本体回数|下書き採点数|採択数|本体 GB|下書き出力層 GB|棄却分のExpert GB|
|---|---|---|---|---|---|---|
|bakery|40/40|57/55|23/23|152.735/153.187|1.623/1.566|10.574/11.026|
|library|41/39|50/44|22/24|151.061/143.623|1.427/1.256|6.993/5.730|
|moon|50/44|58/54|13/19|184.461/162.988|1.653/1.539|12.912/9.495|
|river|39/39|44/43|24/24|148.356/148.430|0.936/0.915|7.607/7.612|
|story|39/40|62/64|40/39|148.981/152.790|1.319/1.361|3.599/4.215|
|小計|209/202|271/260|122/129|785.594/761.018|6.958/6.637|41.685/38.078|
|weather|42/42|53/49|21/21|153.399/153.297|1.511/1.397|7.027/6.568|
|tea|38/38|47/45|25/25|138.176/138.577|1.334/1.277|4.022/4.346|
|bridge|34/35|45/45|29/28|128.421/132.006|0.956/0.956|2.987/3.730|
|小計|114/115|145/139|75/74|419.996/423.880|3.801/3.630|14.036/14.644|

開発5例の本体読み出しは3.13%減ったが、追加3例では0.92%増えた。
decode の major faults は4,018〜283,639回で順序による偏りも大きい。
速度向上を示す結果とは扱わず、既定は無効のままとする。

全8例で補正の有無による出力IDの差はゼロ。追加3例は投機なしの
qroxとも全192個一致した。標準llama.cpp（525dba5、CPU、repackなし、
同じ入力ID、greedy）とはweather、tea、bridgeでそれぞれ11、1、17個目
から異なった。投機なしでも同じ位置から異なる。前節で未照合だった
moonとriverも9、4個目から異なる。story以外で標準版との完全一致は
確認できておらず、同等の精度を保証する結果ではない。

追加の入力はBOSなしで次の文をトークン化した。

- weather は「天気予報では晴れのはずだった。ところが、駅の改札を出ると、」
- tea は「おいしい緑茶をいれるには、まず」
- bridge は「When the last train crossed the old iron bridge, the engineer noticed」

反復測定には以下を使う。参照IDには照合先の生成列を空白区切りで指定する。

```sh
QROX_Q8_EVEN=1 QROX_JOINT_MODE=live-bias bash benches/mtp_joint.sh "$model" "$prompt" "$ref"
```

### QSA の Query 精度と最初の出力差

M1 Pro、CPU 4スレッド、UD-Q6_K。緑茶の入力9トークンで llama.cpp
525dba5 の先頭候補は 31171 (13.396333)、次点は 5205 (13.358936)。
qrox で Q8 の偶数丸めを使うと 5205 になった。各層の入力を参照実装の
残差に固定して個別に比較すると、QSA 全10層で末尾の相対 L2 誤差が
0.00127〜0.00482 あった。

第3層（0始まり）の Q/K/V とゲート直前の出力を参照実装から取り出し、
9位置 × 16ヘッド × 256要素を倍精度で再計算した。K/V を FP16 に丸めると、
Query を FP16 にした場合の相対 L2 誤差は 7.26e-5、FP32 では 1.37e-7。
この確認は Mac 上のこの層に限る。

QROX_QSA_FLASH_INPUTS=1 に QROX_QSA_F32_QUERY=1 を加えると、K/V の丸めを
維持して Query の丸めだけを省ける。偶数丸めで10層中7層の個別誤差が
3e-7 未満になったが、全層を通した最終残差の誤差は 0.04168 → 0.04420。
先頭も 5205 のまま。以下は QROX_Q8_EVEN=1 で参照 greedy 列と先頭から
連続一致したトークン数。FP32 は投機なし。比較元は直列との一致を確認済みの列。

| 入力 | 生成長 | 従来 | FP32 Query |
|---|---:|---:|---:|
| tea | 64 | 0 | 0 |
| library | 64 | 4 | 4 |
| bakery | 64 | 5 | 13 |
| moon | 64 | 8 | 41 |
| weather | 64 | 10 | 2 |
| river | 64 | 3 | 4 |
| bridge | 64 | 16 | 4 |
| story | 80 | 80 | 71 |

3例改善、3例悪化、2例不変。これは先頭一致の診断であり、回答の正答率は
測っていない。既定は変更しない。

### 4個のKeyを同時に採点

単一ヘッド内で4本の内積を並行に計算し、各内積では従来と同じ8レーンと
加算順を維持した。複数ヘッドで Key を共有する経路が選ばれる場合は適用しない。

[EPYC 9V45 での合成計測](https://github.com/bokuweb/qrox/actions/runs/53187295413)
は GitHub Actions 上で実施。1スレッドで16ヘッド、凍結した共通部分と末尾2行、
密な KV を使い、射影を含まない read_row を測る。順序を交互にし、予熱後に
各8反復 × 8組の中央値を取った。全比較で出力一致。単位は µs/行。

| KV位置数 | 従来 | 4本同時（Rust） |
|---:|---:|---:|
| 65 | 36.13 | 48.00 |
| 957 | 456.11 | 624.75 |
| 2048 | 955.83 | 1312.72 |

M1 Pro の実モデルでは Q8 偶数丸め、Query は従来の丸め、4スレッド、
MTP 最大5、prefix 95、keep 80、日本語自動選択、bias 無効。
QROX_QSA_FOUR_KEYS=0,0,1,1,0 とし、初回を除く生成速度を順番に示す。

| 入力 | 従来 | 4本 | 4本 | 従来 | 単位 |
|---|---:|---:|---:|---:|---|
| story | 18.701 | 20.697 | 22.403 | 24.070 | tok/s |
| moon | 14.798 | 15.656 | 15.272 | 15.294 | tok/s |

全試行とも従来の qrox と生成 ID が一致。story は標準版とも80個一致。
moon は従来と同じく標準版との先頭一致が8/64。story は経時変化が大きく、
moon は QSA の attention 時間が従来321/325 ms、4本327/330 ms で、
この変更による実効速度の改善は確認できない。

story 最後の従来試行は39回の検証で40個採択。下書き146 ms、本体2839 ms、
出力層277 ms、復元12 ms。moon は49回で13個採択。同順に158、3514、329、
49 ms。本体検証が生成時間の8割以上を占めた。上の合成値もこの実モデル値も
c8a の実測ではない。

次に x86_64 で AVX 有効ビルドの場合のみ、8要素ずつの乗算と加算を
別命令で明示した。再現には RUSTFLAGS="-C target-cpu=native" を使い、
実行時に QROX_QSA_FOUR_KEYS=1 を指定する。既定は無効。

[EPYC 9V74 での同じ合成テスト](https://github.com/bokuweb/qrox/actions/runs/53187567582)
は3件合格。CPU が前回と異なるため比較は各行の中だけで行う。

| KV位置数 | 従来 µs | 4本同時 AVX µs | 速度比 |
|---:|---:|---:|---:|
| 65 | 60.51 | 55.70 | 1.09 |
| 957 | 759.42 | 687.93 | 1.10 |
| 2048 | 1543.87 | 1370.78 | 1.13 |

これは QSA の一部分の速度比。AVX 版の c8a 上での生成速度は未測定。

### GDNの2位置検証でQ8の符号と倍率を事前変換

16ブロックごとに符号を反転した重み512バイトと展開済み倍率64バイトを
まとめる。AVX-512 VNNI で2位置の符号付き入力を同時に処理し、
重みのオフセットに相当する分は入力ごとに一度だけ計算する。

[EPYC 9V74 の単一スレッド合成試験](https://github.com/bokuweb/qrox/actions/runs/53188428540)。
従来は生のQ8を使う2位置の射影。表は事前変換を除き、入力の準備を含む
21回の中央値。単位は µs。重みは周期的な合成値。

|行列|従来|1行ずつ|2行ずつ|4行ずつ|
|---|---:|---:|---:|---:|
|QKVZ 2048→12288|1293.6|1095.0|3577.4|3098.4|
|出力 4096→2048|419.5|451.5|637.4|318.8|

実験設定 `QROX_GDN_PAIR_ROWS=564` は入力1行、出力4行を組み合わせる。
他の検証幅でも元の重みを使えるように両方を保持するため、30層で
1080 MiBの追加領域を要する。既定は無効。

[EPYC 9V45、4スレッドでの合成生成試験](https://github.com/bokuweb/qrox/actions/runs/53189294720)。
混合Expert、入力41、出力112、単独生成。初回を除きABBA BAABの各4回の
中央値を比較。Aは従来のqrox、Bは564。初回を含む9回の出力IDが一致。
各回67回の検証で44個採択。Bは毎回4020回の射影が新経路を通った。
追加1132462080バイト、初期変換132.93 msは生成時間の外。

|項目|A|B|
|---|---:|---:|
|入力射影 ms|1173.54|1297.45|
|出力射影 ms|407.43|529.83|
|下書き ms|504.09|506.49|
|本体検証 ms|5575.84|5804.57|
|出力層 ms|806.64|792.55|
|復元 ms|54.25|54.57|
|生成 tok/s|15.845|15.370|

単体試験とはCPUと並列度が異なる。両射影で時間が増え、全体でも約3%低下。
既定経路に採用しない。これはc8a上の実モデルやllama.cppとの比較ではない。

### 目標速度で扱う行列の量

`profile_mtp_reads` の複数回測定で `QROX_MTP_READ_ROUNDS=1` と
`QROX_MTP_GOAL_TPS=158.4` を指定。上の実モデルQSA比較の最終回を使う。
初回の出力はprefillに含め、残りの生成数で本体行列と下書き出力層の
合計バイト数を割る。棄却した候補の検証も含む。

|入力|生成数（初回を除く）|本体 GB|下書き出力層 GB|GB/トークン|158.4 tok/s 時の論理 GB/s|
|---|---:|---:|---:|---:|---:|
|story|79|148.981|1.319|1.9025|301.36|
|moon|63|184.461|1.653|2.9542|467.95|

各1例で、同じ採択状況を仮定した計算。下書きの中間層やKVの読み書きは
含めず、キャッシュに当たる行も数える。物理メモリ帯域の実測値や
生成速度の上限には換算できない。

### ds4の下書き候補数を試す

[ds4のQwen4設定](https://github.com/antirez/ds4/blob/main/docs/QWEN4_35B.md#generation-with-mtp)
から、先頭98,304行を採点する案を試した。ds4の全語彙への切り替えは
再現せず、qroxの履歴と日本語行の自動追加を共通で有効化。
M1 Pro 4スレッド、実モデルUD-Q6_K、最大5個、2ビット下書き出力層。
Aは `QROX_MTP_COARSE_ROWS=32768`、Bは98304。各設定を別プロセスで
2回繰り返し2回目を記録した。moonのみBを先に実行。

|入力|採択 A/B|本体検証回数 A/B|下書き ms A/B|生成 tok/s A/B|major fault A/B|
|---|---:|---:|---:|---:|---:|
|story|40/40|39/39|128.81/192.20|23.854/23.152|0/0|
|moon|13/13|49/49|142.14/174.38|15.801/15.517|151/1872|
|library|22/22|41/41|119.02/160.39|17.942/18.921|3649/172|

入力ごとに4回ともqroxの生成IDが一致。標準版との一致を示す試験ではない。
全例で下書きの時間が増えた。libraryでは本体時間が3061→2839 msに
短縮したが、ページフォルトの差が大きい。候補拡大による採択改善は
確認できず、既定値は変更しない。

### 先頭候補の誤差補正と検証回数の内訳

M1 Pro、4スレッド、実モデル UD-Q6_K、単独、Q8_EVEN、QSA入力共有、
日本語候補自動追加、2ビット32,768行、最大5候補、95/80。
各入力で A 無補正、B 既存の QROX_MTP_BIAS=1、C 類似度補正の順に1回ずつ。
C は確定した直近16個の先頭位置について、補正前の下書き出力層入力と
本体との差を保存。B の移動平均を重み1、過去の各誤差を
4 × max(0, cos類似度)^4 で重み付けして平均した。C は不採用。

|対象|方式|本体呼び出し|採択|本体 GB|棄却 Expert GB（内数）|下書き出力層 GB|
|---|---|---:|---:|---:|---:|---:|
|開発5例|A|209|122|785.595|41.684|6.959|
|開発5例|B|202|129|761.018|38.077|6.638|
|開発5例|C|206|125|777.454|42.621|6.758|
|追加3例|A|114|75|419.996|14.036|3.801|
|追加3例|B|115|74|423.880|14.645|3.630|
|追加3例|C|114|75|420.965|14.269|3.524|

入力は上の補正試験と同じ。初回出力を除く520位置を集計し、末尾の単独処理も
本体呼び出しに含めた。各入力で3方式とも既存qroxの生成IDに一致。
標準版との一致やタスク正答率は未確認。先行する試行のページフォルトが
多いため経過時間による優劣は判断しない。

QROX_MTP_GOAL_TPS 指定時の profile_mtp_reads に論理バイト比を追加。
分子は投機なしの同じ位置の本体行列合計。B の8例合計では 1740.613 GB。
分母を本体と下書き出力層の合計にすると1.456倍、棄却分のExpertと
下書き出力層を無料と仮定しても1.537倍。同じ検証区切りで全位置が
同じExpertを選んでも520/317 = 1.640倍。4倍のバイト比を得るには
完全共有でも本体呼び出しを130回以下にする必要がある。
各比は合計バイトから算出。下書きの中間層、KV、演算や同期、キャッシュは
対象外であり、実際の速度倍率や物理帯域の上限を示すものではない。

### 第2候補以降の枝でも下書きを続ける場合

M1 Pro、実モデル UD-Q6_K、4スレッド、単独、前節Aの生成後に
独立したMTPキャッシュで各開始位置を再生。各段の候補を採点してから
正解トークンを次の入力に渡す。途中で1位が外れても、その先の順位を観測できる。
開始時の語彙候補集合は固定し、将来のIDを候補集合に追加しない。
順位0は上位128件に正解がないことを示し、その先は採択しない。
本体の生成には参照列を渡さない。

```bash
export QROX_SHADOW_WIDTH_MS=42.75,69.56,92.89,123.19,149.47,162.20
export QROX_MTP_SHADOW_BRANCH=1 QROX_MTP_AUTO_JAPANESE=1 QROX_MTP_JAPANESE=1
export QROX_MTP_DRAFT_RUN=1 QROX_MTP_LIVE_RUN=1 QROX_MTP_FLEX=0 QROX_Q8_EVEN=1
bash benches/mtp_shadow.sh "$model" profiles/m1-qwen4/story.ids profiles/m1-qwen4/story-q6-greedy80.ids
```

通常生成の下書きと再生はいずれも最大5段。最大5候補と本体の1位置を
検証する。木では正解の順位が r の段で上位 r 個を検証し、正解の枝だけを
深くする。再順位付けでは正解を事前に選べると仮定して1個だけ検証する。
どちらも各位置から最後までの最少回数と最小費用を別々に事後選択した。
費用は「検証幅ごとの費用を加えた試算」と同じMacの直列検証時間。
木の分岐処理、下書き、順位付け、復元は無料と仮定している。

|8入力、初回を除く520位置|最少呼び出し|検証費用の最小値 ms|
|---|---:|---:|
|1位の連鎖|279|18169.95|
|木、各段2位まで|233|18160.68|
|木、各段5位まで|217|18160.68|
|理想的な再順位付け、2位まで|231|17275.51|
|同5位まで|192|16444.72|
|同128位まで|135|15200.20|

事後選択を使わず同じ4候補を出す場合、1本で4段なら282回、41098.86 ms。
最初に2枝を出し各枝を1段延長すると277回、40636.83 ms。末尾は残り長で
短縮した。固定形状は両方とも幅の費用が高い。事後選択でも木による費用減は
0.051%で、この費用表からは分岐処理の実装を支持する結果が得られなかった。
128件から正解を選べても平均3.85位置/回。下書きの候補集合自体も課題。

全8入力の生成IDが前節の無補正qroxと一致。従来の再生ログがある開発5例の
331位置で最初の不一致までの連続一致数と不一致時順位が従来の再生に一致。
標準版の参照列ではstoryが80個一致し、moonでは9個目の相違を検出した。
AMD実測、実際の木の実行時間や標準版との精度一致を示すものではない。

### 下書きの先頭が外れたときだけ補正を更新する試行

M1 Pro、4スレッド、単独、実モデルUD-Q6_K。前々節と同じ8入力。
先頭候補に加える移動平均（係数0.125）を、本体での照合後に
先頭候補の採否で更新する試作を加えた。初回の出力を除く520位置。
本体の論理読み出しは各検証で固定行列を1回、同一層の同一Expertを1回と数えた。

|更新条件|開発5例の本体回数|追加3例の本体回数|採択数|本体 GB|下書き出力層 GB|
|---|---:|---:|---:|---:|---:|
|補正なし|209|114|197|1205.591|10.760|
|毎回|202|115|203|1184.898|10.268|
|先頭棄却時|204|114|202|1187.926|10.431|
|先頭採択時|206|113|201|1193.338|10.460|

各試行の更新回数を先頭採択数と照合。全条件で補正なしqroxと528個の
生成IDが一致し、先頭2条件は以前の検証幅・採択・Expertバイト数も再現した。
先頭採択時だけ更新すると追加3例で本体回数が最少になるが、全体で毎回更新を
上回らず、条件分岐は不採用。固定順で実行し、decode中のmajor faultsが
1〜277,662回と偏るため、速度の比較には使わない。

### 確定したExpertの選択と下書きの順位を合わせた試算

同じ8入力の各位置で選ばれた40層×8ExpertのIDを取得。
次回の検証開始位置を境に棄却分とパディングを取り除く。
本体の全呼び出しを再現する仮定で、固定行列は1回、Expertは同じ呼び出しの
同じ層で重複した分を除いて数える。各位置を起点に、残りの読み出しが最小になる
検証幅を正解列を使って選ぶ。下書き、分岐、復元、KV、演算の費用は含まない。

先頭補正のみの試行と2〜5段目にも個別の移動平均を持つ試行を照合。
後者では、それまでの下書きがすべて一致している段だけを更新した。
両者の確定IDと各層のExpert選択は全件一致。本体317回、採択203個で変化なし。
本体は1184.898→1185.634 GB、下書き出力層は10.268→10.297 GB。多段補正は見送った。

前節の分岐診断で得た無補正の順位を生成IDの一致確認後に組み合わせた。
上位k件からの選択は、各段で正解がk位以内なら常に選べるという仮定。
幅は現在位置を含む。単位は10進GB。

|仮定|最大幅|本体回数|本体 GB|逐次のGB / 本体GB|
|---|---:|---:|---:|---:|
|逐次|1|520|1740.613|1.000|
|下書き1位|6|279|1012.126|1.720|
|上位2件|6|231|862.973|2.017|
|上位5件|6|192|740.940|2.349|
|上位128件|6|135|560.663|3.105|
|全問正解|5|107|477.125|3.648|
|全問正解|6|91|420.895|4.135|
|全問正解|8|66|334.475|5.204|

幅6で逐次の1/4に当たる435.153 GBまで削ると仮定すると、下書きがすべて
当たっても残りは14.258 GB。先頭補正だけの実行で下書き出力層だけでも
10.268 GBを要したが、採択が変わればこの量も変わる。
重みの論理量の比から実行速度の倍率は決められない。キャッシュ、スレッドの
利用効率、下書きの演算も変わる。c8a実測や標準版の精度確認は含まない。

物語での再現は上の分岐診断の環境変数に次を追加して実行する。
変数には読み込む全GGUFファイルをコロン区切りで指定する。
経路IDは入力に依存するため、スクリプトは一時ディレクトリ内で処理して削除する。

```bash
export QROX_MTP_ROUTE_FLOOR=1 QROX_TARGET_SHARDS="$shards"
bash benches/mtp_shadow.sh "$model" profiles/m1-qwen4/story.ids profiles/m1-qwen4/story-q6-greedy80.ids
```

### 1候補を途中で打ち切る場合の再計算

同じQ6実モデルの8入力で、最初の実行のうち本体2位置の286回を再生した。
採択150回、棄却136回。各層の2位置目だけが使ったExpertのバイト数を
IDから集計し、各回の全層合計と棄却量を実行時のカウンターに照合した。
本体の重みは計1,060.461 GB。最初から棄却をすべて予知できる場合でも、
1位置目と共有する重みが残り、削減できるのは50.499 GB（4.76%）。

途中で候補を捨てると、それ以降の層で候補独自のExpertを省ける。
正解を捨てた場合は、元の次の検証開始位置に戻るために1位置の逐次実行を加算する。
他の候補数、下書き、KV操作、キャッシュ、演算時間は対象外。
次の検証位置も変える方策や実行速度の上限を示すものではない。

入力を1件ずつ除外し、他の7件で削減量が最大の条件を選び、除外した入力で評価した。
下書き確信度がしきい値未満かつ先頭の指定層までの候補独自の重みが
層平均のしきい値以上なら候補を捨てる。確信度は5〜50%の5ポイント刻み、
重みは0〜12 MBの1 MB刻み。0層は確信度だけを使う。改善がなければ打ち切らない。

|処理済み層|完全予知で省けるGB|打ち切り回数|うち再計算|実際の判定による増加GB|
|---:|---:|---:|---:|---:|
|0|50.499|7|1|0.736|
|4|44.695|5|2|4.903|
|8|39.551|13|3|5.571|
|16|29.843|10|3|7.438|
|24|19.803|2|1|3.123|
|32|10.312|3|2|6.478|

全条件で重みの論理量が増えたため、生成時の打ち切りは導入しない。
再現には入力ごとに同じ設定で得た一対の .routes と .raw が必要。
前者は経路ID付き標準エラー、後者は QROX_PROFILE_MTP_EXPERTS=1 付き標準出力。
各入力の最初の実行で全検証に mtp_routes が出力される設定を使う。
経路と生成IDはローカルだけで扱う。

```bash
QROX_TARGET_SHARDS="$shards" QROX_VERIFIED_ROUTES="$colon_separated_routes" \
QROX_PROFILE_PAIR_CUTS=1 cargo test --locked --bin qrox profile_verified_routes -- --ignored --nocapture
```

### MTPの候補を本体の出力層で並べ替える試行

M1 Pro、4スレッド、実モデル UD-Q6_K。上記「第2候補以降の枝でも下書きを続ける場合」の
環境で次を実行する。通常生成の後にだけ診断する。

```bash
export QROX_MTP_SHADOW_MIX=1 QROX_MTP_SHADOW_BRANCH=1
bash benches/mtp_shadow.sh "$model" profiles/m1-qwen4/story.ids profiles/m1-qwen4/story-q6-greedy80.ids
```

下書きの各段で同じ隠れ状態をMTP側と本体側のミキサーに渡し、上位16候補の
Q8スコアをそれぞれ a, b とする。本体を追加で1段進めることなく a+s×(b−a)
が最大の候補を選び、正解と比較する。初めて外れたところで連続一致を打ち切る。
各開始位置で最大5段を通して同じ s を使う。oracle は正解を見てから
9通りのうち連続一致が最長の s を選ぶため、運用には使えない。

自由生成8入力の520位置を集計。末尾を除き5段を試せるのは488位置。
全入力の生成IDと補正前の順位列は以前のqrox対照と一致。
llama.cppの参照列で照合したのは story のみ。

| s | 1段以上 | 5段一致 | 4段固定の検証回数 | 最少検証回数 | 幅別コストでの最短試算 ms |
|---|---:|---:|---:|---:|---:|
| 0 | 286 | 9 | 282 | 279 | 18169.95 |
| -0.5 | 285 | 7 | 281 | 278 | 18181.64 |
| -0.25 | 286 | 9 | 281 | 277 | 18143.97 |
| -0.125 | 287 | 9 | 281 | 278 | 18157.49 |
| -0.0625 | 285 | 9 | 282 | 279 | 18173.43 |
| 0.0625 | 286 | 10 | 282 | 279 | 18169.95 |
| 0.125 | 286 | 10 | 283 | 280 | 18178.92 |
| 0.25 | 285 | 9 | 283 | 279 | 18159.49 |
| 0.5 | 280 | 9 | 287 | 284 | 18215.16 |
| oracle | 297 | 11 | 274 | 271 | 18030.79 |

最後の2列は正解を知って検証幅を選び、それぞれ独立に最小化した値。
幅1〜6の費用は上記のMac測定値を使い、下書き、再採点、復元は含めない。
最短試算の短縮は固定係数で最大0.14%、oracleでも0.77%にとどまる。
実際の生成速度やAMDの測定値ではない。通常経路には適用しない。

### Q6の2位置共有でdownの一時出力を省く

M1 Pro 4スレッド、実モデルUD-Q6_K、storyのgreedy 80トークン。
「第2候補以降の枝でも下書きを続ける場合」の生成設定でshadowを無効化。
QROX_MTP_STACK_PAIR=1、QROX_MTP_SPLIT=1、QROX_MTP_GROUP_SPLIT=4、
QROX_PROFILE_MTP_EXPERTS=1、QROX_MTP_DRAFT=5、QROX_MTP_COARSE_ROWS=32768。
各版を native release ビルドし、暖機後 ABBAABBA 順に実行。中央値を示す。

| 比較 | 2位置のExpert dispatch ms | 単独 tok/s |
|---|---:|---:|
| 元の実装 (3383336) | 769.23 | 22.623 |
| 全Q6投影を行ごとの参照に変更 | 823.34 | 22.167 |
| 元の実装を再測定 | 769.37 | 22.586 |
| 2位置共有のdownだけ行ごとの参照に変更 | 766.71 | 22.540 |

暖機を含む全19回で参照IDが80個一致。2位置検証で共有したQ6 downは5311組。
各組で出力のコピー16 KiBを省けるが、重み4.568 GBの読み出し量は同じ。
本体の2位置検証全体ではExpertの重み50.57 GBのうち既に重複を除いて
37.42 GBを処理している。これらは行列サイズから数えた値で、DRAMカウンタではない。

合成ベンチはQ6_K 512行×512列の128枚を2入力で処理。
全出力のビット一致を確認してから順序を反転しつつ16回ずつ測定する。

```sh
RUSTFLAGS="-C target-cpu=native" cargo test --release --locked --lib profile_q6_down_tiles -- --ignored --nocapture
```

[AMD EPYC 9V45での合成測定](https://github.com/bokuweb/qrox/actions/runs/53195185712)
では一時配列あり6333 ns（四分位6303〜6446）、直接書き込み5808 ns
（5735〜5962）。この投影で8.3%の時間短縮。通常のQ6カーネルを使った結果で、
centeredや専用の2ブロック実装には適用できない。c8aの実モデル速度は未測定。
変更は既存のオプション QROX_MTP_STACK_PAIR=1 のみに適用し、既定は変えない。

### Q6 downの直接書き込みをMTP全体で比較

[GitHub Actionsの測定](https://github.com/bokuweb/qrox/actions/runs/53196189160)
はEPYC 9V74、4スレッド、合成Q5/Q6、入力41・出力32、下書き1。
同じジョブで512行の投影単体は10,303→9,554 ns（7.3%短縮）。
`bash benches/mtp_down.sh` を QROX_SYNTHETIC_HOT=1 と 0 で実行。
Aは QROX_MTP_STAGE_DOWN=1 で一時配列を使用、Bは直接書き込み。
暖機後にABBA BAABの順で各4回。表は各列の中央値（ms）。
Expertは本体検証の内数。生成時間は初回出力後の31トークン分。

|Expert共有|方式|採択/提案|下書き|本体検証|うちExpert|出力層|復元|生成時間|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|多|A|5/25|102.86|3405.80|681.49|373.91|62.41|4052.87|
|多|B|5/25|102.25|3405.05|680.33|372.95|62.26|4047.82|
|少|A|6/24|101.09|3423.71|733.14|378.87|57.70|4073.04|
|少|B|6/24|101.03|3418.03|733.87|376.44|57.42|4063.12|

両条件で暖機を含む各9回の出力IDが同じQSA設定の通常生成と一致。
A/Bの採択数と投影別の処理量も一致。共有したQ6 downは多で3.42 GB、
少で0.104 GB（重みサイズの合計）。生成時間の短縮は0.12%、0.24%で、
どちらも試行間の変動内。既定設定は変更しない。合成モデルの採択率から
実モデルの速度は推定できない。c8aやllama.cppでの測定は含まない。

### GDNの検証幅をまたぐ作業領域の再利用

M1 Pro、4スレッド、実モデルUD-Q6_K、story 9入力・80生成。
2ビット下書き出力層で先頭32,768行、最大5候補、延長95%、保持80%、
`QROX_MTP_STACK_PAIR=1 QROX_MTP_GROUP_SPLIT=4 QROX_PROFILE_GDN_PAIR=1`。
Aは従来通り。Bは単一タイルの確定時に各層の12,288行×6列の
QKVZを保持し、次の検証で幅が変わっても使い回す試作。
同一プロセスの暖機Aを除きABBA BAABの各4回の中央値。

|条件|再利用回数|GDN attention 合計 ms|生成 ms|生成 tok/s|生成 tok/s 範囲|
|---|---:|---:|---:|---:|---:|
|A|0|921.20|3340.41|23.655|21.505–24.024|
|B|1140|930.36|3332.32|23.707|22.326–23.905|

別プロセスでの各4回は22.471→21.869 tok/s。生成中のmajor fault中央値は
1→91.5。両試験の暖機を含む19回で標準版の80 IDと一致。
再確保を抑えても速度差の方向が安定しないため試作は不採用。
短い検証で未使用の列をNaNにして状態への混入を検出するテストを残した。

### 2位置の入力処理とゲート参照を組み合わせる

同じstoryで、上の試作を無効にして既存の3設定
`QROX_GDN_INPUT_PAIR`、`QROX_GDN_REUSE_PAIR`、`QROX_GDN_BORROW_Z` を
すべて `0,0,1,1,0,1,0,0,1` に設定。暖機を除く各4回の中央値。

|設定|2位置の畳み込み等960回 ms|GDN attention 合計 ms|生成 ms|生成 tok/s|
|---|---:|---:|---:|---:|
|すべて無効|65.19|932.10|3373.73|23.422|
|すべて有効|39.80|892.38|3291.09|24.004|

9回とも標準版の80 IDと一致。有効時は930回再利用、ゲート参照1,110回。
暖機直後の無効側1回だけ生成中のmajor faultが1,743回で、残り7回は0。
その1回を除いた無効側の中央値は23.786 tok/sで、差は約0.9%。
短い英語1例での測定。AMDの性能や各設定単独の効果は未確認。

### 語彙を拡張しない場合だけ下書きを延長する実験

M1 Pro、4スレッド、Qwen4 UD-Q6_K、単独greedy。Aは従来の95/80、
Bは `QROX_MTP_COMPACT_TAIL=1`。自動日本語行を追加しないときだけ
延長と保持の閾値を40/30に下げる。言語判定は行わず、最初の下限、
本体検証と復元は共通。既定は無効。A、Bを各1回暖機後、A B B Aの順に
測定。左右はA→B、時間と速度は各2回の中央値。本体回数には末尾の
単独処理も含む。時間は1生成あたりのms。

|入力|生成数|本体回数|下書き採点数|下書きms|検証ms|復元ms|tok/s|
|---|---:|---:|---:|---:|---:|---:|---:|
|bridge|64|34→26|45→72|100→160|2492→2664|11→30|21.77→20.10|
|story|80|39→34|62→87|158→199|3289→3350|13→27|20.88→20.42|
|weather|64|42→42|53→53|128→131|2845→2882|30→30|18.78→18.58|
|tea|64|38→38|47→47|118→110|2552→2485|17→17|20.91→21.43|

bridgeの検証で確定位置から参照されなかったExpert重みは2.99→8.29 GB、
検証全体は40.68→42.51 GB。論理量で、実DRAM転送量とは異なる。
ページフォルトの影響があり、bridgeのdecode中のmajor faultsがゼロの
各1回に限っても23.60→21.58 tok/s。storyでも未使用分が3.60→7.87 GBに
増加した。日本語2件は処理量が同じで速度差を改善とはみなせない。

全4入力で各6回のIDはqroxの既存出力に一致。標準llama.cppとの
先頭一致数は表の順で16、80、10、0。従来の差が残り、同等精度やAMDでの
高速化は未確認。再現には同じ入力のqrox参照IDを指定する。

```sh
QROX_Q8_EVEN=1 QROX_JOINT_MODE=live-compact \
  bash benches/mtp_joint.sh "$gguf" "$prompt_ids" "$qrox_ids"
```

### 先頭スコア20%未満で通常生成に戻す場合

8入力の既存ログで、先頭スコアが20%未満の23回中、正解は1回だった。
そのうち4入力を選び、既存の `QROX_MTP_FIRST_PCT` を0と20で往復した。
入力選択と評価に同じ例を使っている。未知の入力への効果は未確認。
M1 Pro、4スレッド、Qwen4 UD-Q6_K、単独greedy、各64生成。
A、Bを各1回暖機後、A B B Aの各2回の中央値。Bでは先頭候補を見送ると
通常の1位置を実行する。下書きの先頭を採点するコストは残る。

|入力|見送り（うち正解）|本体回数 A→B|Expert GB A→B|行列 GB/生成 A→B|tok/s A→B|
|---|---:|---:|---:|---:|---:|
|moon|6（0）|50→50|56.60→54.18|2.954→2.916|15.79→16.11|
|library|6（0）|41→41|46.21→43.81|2.421→2.382|17.11→18.12|
|river|4（0）|39→39|48.62→46.77|2.370→2.340|19.81→20.63|
|weather|2（1）|42→43|45.99→46.62|2.459→2.510|18.61→18.57|

本体回数と `decode_expert_bytes` は末尾の1位置と見送りを含む。
行列量は `profile_mtp_reads` で本体と下書き出力層を合算し、prefill後の
63生成で割った論理量。下書き本体とKVは除外した。実DRAM帯域は未測定。
weatherの検証だけを見るとExpertは45.20→44.25 GBだが、通常生成を含めると
逆転する。4入力合算の行列量は約0.5%減。decodeのmajor faultsの中央値は
Aで143〜1085回、Bで0〜802回と偏った。速度差を一般化せず既定は維持する。

各入力の全6回で既存qroxと生成IDが一致。保存済みllama.cppと一致する
接頭辞は表の順に8、4、3、10トークン。標準版との同等精度は未確認。

```sh
QROX_Q8_EVEN=1 QROX_JOINT_MODE=live-floor \
  bash benches/mtp_joint.sh "$gguf" "$prompt_ids" "$qrox_ids"
```

### MTPの共有Expertを選択Expertと同時に処理

Aは従来の8個の後で共有Expertを実行。Bは `QROX_MTP_JOINT_FFN=1` で
共有Expertも同じRayonループに投入し、入力のQ8量子化と出力領域を再利用。
加算順は同じ。BはMTP状態ごとに72 KiBの領域を保持する。packed共有重みは対象外。

M1 Pro、4スレッド、実モデルUD-Q6_K。各入力でA/Bを暖機後、ABBAの
各2回の中央値。時間は出力全体の累積。採択/採点数は両条件で同じ。

|入力|採択/採点|下書き ms A/B|本体検証 ms A/B|復元 ms A/B|生成 tok/s A/B|major fault A/B|
|---|---:|---:|---:|---:|---:|---:|
|story|40/62|130.18/126.43|2883/2851|12.14/12.40|23.69/23.94|95/0|
|weather|21/53|141.69/143.53|3044/3291|30.78/30.47|17.64/16.45|177/2861.5|
|moon|13/58|149.98/135.64|3525/3395|51.12/48.77|15.23/15.81|11/0|

全6回とも入力ごとに既存qroxと全ID一致。保存済みllama.cppとの一致接頭辞は
順に80/80、10/64、8/64。標準版と同じ精度かは未確認。weatherは本体検証の
変動が下書きの差より大きく、ページフォルトも偏った。下書きはAで本体検証の
約4〜5%にとどまる。実モデル全体で安定した改善を確認できず既定は変更しない。

```sh
QROX_Q8_EVEN=1 QROX_JOINT_MODE=live-ffn \
  bash benches/mtp_joint.sh "$gguf" "$prompt_ids" "$qrox_ids"
RAYON_NUM_THREADS=4 cargo test --release --locked --bin qrox profile_draft_experts -- --ignored --nocapture
```

合成測定では16組の異なる選択Expert重みを使い、32入力で全出力のビット一致を確認。
32入力×8周を1試行としてABBA BAABで各4試行、FFN単体の中央値は
470.46→415.02 µs（時間約11.8%減）。実モデルの生成倍率やAMDの測定値とは異なる。

### GDNの2位置射影で倍率変換をワーカー間でも共有

`QROX_PREFIX_FIXED_SCALES=1` は入力64ブロック、出力128ブロックの
2位置投影だけを固定長化する。Q8入力の倍率をワーカー分割前にまとめて変換し、
入力のバイト列は借用。3位置は従来のワーカー単位での変換を維持する。
追加の重みコピーは不要。Zen 5向けのクロスビルドで固定長の両関数に
vpdpbusd と vfmadd を確認した。AMDの実行時間は未測定。

M1 Pro、UD-Q6_K実モデル、4スレッド、story 9入力80出力。プロセスごとに
通常版を1回暖機し、各条件4回の中央値。GDNは2位置の入力と出力が各1020回。
全18回で保存済み標準版の80 IDに一致。各回本体41回、採択は1段目31、2段目7。

|試行|倍率変換|GDN入力 ms|GDN出力 ms|本体検証 ms|下書き ms|復元 ms|生成 tok/s|
|---|---|---:|---:|---:|---:|---:|---:|
|1|通常|387.61|154.83|3053.14|120.68|13.59|22.61|
|1|固定長・共有|389.18|157.62|3080.16|121.99|13.61|22.43|
|2|通常|390.42|157.93|3172.88|125.33|14.23|21.83|
|2|ワーカーごと|382.34|154.21|3055.89|120.47|13.59|22.63|

試行1は通常と固定長で各1回のdecodeにmajor faultが36930、1016回、
他は0回。試行2は測定順を反転し、暖機後は全て0回。プロセス間で
通常版の速度も異なる。固定長で改善を確認できず、既定は変更しない。

```sh
for fixed in 1 0; do
  QROX_THREADS=4 QROX_QSA_FLASH_INPUTS=1 QROX_Q8_EVEN=1 \
    QROX_PREFIX_SCALES=1 QROX_PREFIX_FIXED_SCALES=$fixed QROX_REVERSE=$((1-fixed)) \
    QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy80.ids \
    bash benches/mtp_pack_prefix.sh "$gguf" profiles/m1-qwen4/story.ids
done
```

### MTPの先頭信頼度が低いときだけDFlash2に切り替える

前述の `profile_dflash_replay` と同じ2件で、`QROX_REPLAY_MTP_LOG`
に先頭スコアを含むshadowログを渡す。生成IDの一致を確認後、各検証開始位置で
MTPの先頭スコアが閾値未満ならDFlash2を使う。選んだ後でのみ一致長を参照し、
一致長+1（検証幅と残り位置数で制限）だけ進む。末尾1行では切り替えない。
棄却行は実行した検証行のうち次の位置に進めなかった行。下書き時間、復元時間、
切り替え時の履歴更新費用は含まない。Macでの実モデル記録の再生であり、速度ではない。

英語75位置で先頭が両方一致44、MTPだけ13、DFlash2だけ3、両方不一致15。
各セルは本体呼び出し回数 / DFlash2選択回数 / 棄却行数。

|幅|MTPのみ|閾値0.25|閾値0.50|閾値0.75|DFlash2のみ|
|---|---|---|---|---|---|
|2|42 / 0 / 8|44 / 3 / 12|44 / 9 / 12|46 / 21 / 16|47 / 46 / 18|
|3|35 / 0 / 29|35 / 0 / 29|35 / 6 / 29|37 / 16 / 38|36 / 36 / 33|
|6|30 / 0 / 104|30 / 0 / 104|31 / 5 / 110|34 / 16 / 123|33 / 33 / 117|

JSON転記59位置は両方の先頭が全件一致。幅6でどの閾値でも本体10回。
今回の切り替えでは本体回数を減らせず、通常生成には組み込まない。

### 1位置だけが使うExpertの分割とワーカーの待ち仕事

`QROX_MTP_BUSY_SPLIT=1` は `QROX_MTP_SPLIT=1` かつ `QROX_MTP_DOWN8=0`
のとき、1位置だけが使うExpertでgate/upの半分ずつを担当する各ワーカーが
自身のキューを確認する。待ち仕事があればその半分のgateとupを逐次に計算する。
downの開始時にも再確認し、待ち仕事があれば4分割を省く。
他の位置と共有するExpertの分割や重みの読み出し量は変えない。

M1 Pro、4スレッド、実モデル UD-Q6_K。9入力80生成で暖機後に順逆各8回、
各設定8回の中央値。暖機を含む18回すべてで参照IDと一致。
本体41回、1個目31回、2個目7回採択。

|設定|幅2 Expert ms|幅3 Expert ms|本体 ms|復元 ms|単独 tok/s|
|---|---:|---:|---:|---:|---:|
|既存|693.25|203.47|3071.36|13.52|22.474|
|待ち仕事で分割を省略|713.91|207.57|3142.69|13.74|21.986|

暖機後にもmajor faultのある試行を含む。改善を確認できず既定は無効。
AMDでの速度や標準llama.cpp比を示す数字ではない。

```sh
cargo build --release --locked --bin qrox
for reverse in 0 1; do
  QROX_THREADS=4 QROX_QSA_FLASH_INPUTS=1 QROX_Q8_EVEN=1 \
  QROX_COMPARE_BUSY_SPLIT=1 QROX_REVERSE=$reverse \
  QROX_EXPECT_IDS=profiles/m1-qwen4/story-q6-greedy80.ids \
  bash benches/mtp_pack_prefix.sh "$model" profiles/m1-qwen4/story.ids
done
```

### 本体のQ8出力層を6ビットで候補選別する実験

M1 Pro 4スレッド、UD-Q6_K、story 9入力・80生成、下書き最大2個。
同一プロセスで表の順に測定。4回とも参照IDと80個すべて一致した。

|候補選別|生成 tok/s|MTP本体の出力層 ms|候補走査回数|Q8全走査回数|
|---|---:|---:|---:|---:|
|無効|21.389|280.05|—|—|
|4ビット|20.275|691.69|2|42|
|6ビット|12.885|2878.33|42|0|
|無効|22.521|276.82|—|—|

`QROX_HEAD_COARSE=6` は各重みを4の倍数に丸め、残差ノルムから
勝ち得る行を残し、元のQ8で再採点する。追加の表は414,197,760バイト、
構築372 ms。247列を42回にまとめ、再採点は合計3,468行。
全走査1回あたり540,344,320バイトとすると、論理読み出し量は
(414197760 × 42 + 2176 × 3468) / (540344320 × 42) ≈ 76.7%。
実測帯域やRSSの値ではない。Macの汎用実装では展開・採点が高コストで
既定は無効。Zen 5向けVNNI経路はクロスコンパイルの型検査のみ。
無効時の出力層は最後の生成時間の約8%で、この箇所単独で4倍には届かない。

AMDでの再現手順は以下。リポジトリ直下から実行する。

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --locked --release --bin qrox
QROX_THREADS=32 bash benches/mtp_head_six.sh "$MODEL"
```

### Q8の射影で未処理の仕事量に応じて行を分割する

M1 Pro 4スレッド、実モデルUD-Q6_K、story 9入力・80出力、MTP最大2候補。
同一プロセスで暖機後、A B C C B A B A C C A B の順に計測。各4回の
中央値。全13回で保存済み標準版の80 IDに一致。どの回も本体検証41回、
48候補中38採択。Expertの初回参照を検証単位で数えると50.35 GB中、
棄却部分だけが使った重みは3.88 GB（7.7%）。実メモリの転送量とは異なる。

|設定|2位置GDN入力 ms|同出力 ms|本体検証 ms|復元 ms|生成 tok/s|
|---|---:|---:|---:|---:|---:|
|A 固定2（既定）|391.87|160.43|3139.38|13.64|22.019|
|B 固定8|362.30|145.56|3068.21|13.68|22.399|
|C 動的8|375.11|143.88|3118.19|13.68|22.114|

固定8の生成は既定比+1.7%。動的8は固定8を上回らず、既定を維持。
`QROX_Q8_GUIDED=1` は通常のQ8分割が扱う262144ブロック以上の行列で、
ワーカーごとの連続領域を、ローカルキューに仕事がないときだけ再分割する。
`QROX_Q8_TASKS` は最小分割幅の算出に使う。AMDの実測は未実施。

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --locked --release --bin qrox
QROX_THREADS=32 bash benches/mtp_head_six.sh "$MODEL" schedule
```

### 連続採択に応じた下書き長の制御

[ds4 の Qwen 投機生成](https://github.com/antirez/ds4/blob/18495dccf94a1f15c5e3442437dcfc01f1649859/ds4.c#L83721-L83750)
では直近8回の先頭採択と2個目の連続棄却で下書き長を選ぶ。
qrox の `QROX_MTP_CHAIN_GATE=1` は CPU の最大5候補用に別の規則を試す。
先頭が2回連続で一致すると2候補を試し、2候補とも一致すると最大長を許す。
先頭が外れると1候補に戻る。2個目だけ外れると次の試行に必要な連続一致を
最大4回まで増やし、ペアが通ると2回に戻す。途中で通常生成などを挟むと
履歴はリセットする。確率による打ち切りと本体の貪欲検証はそのまま使う。
既定はオフ。既存の backoff、adaptive、expert guard との同時指定は不可。

```sh
cargo build --release --locked --bin qrox
p=profiles/m1-qwen4/story
QROX_THREADS=4 bash benches/mtp_chain.sh "$model" "$p.ids" "$p-q6-greedy.ids"
```

M1 Pro、UD-Q6_K 実モデル、4スレッド、Q8偶数丸め、8タスク。各入力で
Aのウォームアップ後にA→B→C→Dを各1回。Aは上限2で延長95%、保持80%。
Bは上限5、Cは上限5で延長75%、保持55%、3個目以降の保持75%。
DはCに新しい制御を追加。各64出力で先頭を除く63個の生成を測る。
比較スクリプトは全ラウンドが一致し、かつ標準のIDに一致した場合だけ成功する。

|入力|decode 秒 A / B / C / D|本体のMTP検証回数 A / B / C / D|標準版と最初に異なる位置（1始まり）|
|---|---|---|---|
|story|5.615 / 4.636 / 4.380 / 4.231|33 / 33 / 31 / 32|なし|
|bakery|14.936 / 6.327 / 7.005 / 5.938|46 / 44 / 43 / 46|6|
|variable|3.286 / 2.209 / 2.024 / 2.428|21 / 11 / 11 / 13|なし|
|library|5.665 / 5.574 / 5.881 / 5.917|44 / 44 / 43 / 46|5|

4件とも全ラウンドで64 IDが一致。標準版とは2件で既存の差があり、同等精度の
速度比較は未成立。Aは特にbakeryで時間の振れが大きく、固定順の単発測定から
倍率は推定しない。各設定の4件合計を以下に示す。時間はMTPの区間計測で、
最終単独ステップなどを含むdecode全体とは異なる。Expert量は検証ごとに
重複を除いた論理量で、実メモリ転送量ではない。

|設定|提案 / 採択|下書き / 本体 / logits / 復元 ms|Expert GiB / うち棄却分|
|---|---|---|---|
|A|179 / 106|1053 / 26873 / 999 / 282|171.65 / 25.14|
|B|194 / 118|719 / 16651 / 999 / 229|165.20 / 26.08|
|C|219 / 122|719 / 17186 / 1016 / 224|169.05 / 31.89|
|D|186 / 113|496 / 16647 / 1000 / 221|166.77 / 24.64|

C→Dで棄却分は約23%減るが、採択が9個減り検証が9回増えるため、
Expert全体の削減は約1.35%。variableでは先頭から予測が当たり、
短い下書きから始めるコストが出た。BとDの本体時間はほぼ同じ。
AMDでの測定は未実施。

### 下書き上限を切り替える場合の本体検証

従来の `QROX_MTP_LIVE_RUN=1` は上限5固定、95/80、DRAFT_RUN有効時のみ
使えた。前節の上限2と5を切り替える比較では短い検証でも6位置のMixと
Attentionを計算していた。Q6、coarse 2、固定上限2〜5の各ラウンドで
実際の検証幅に従うよう変更。確率の設定やCHAIN_GATEに依存しない。
この設定では不要な残差更新も既定で省き、3〜5位置の射影も
BORROW_PAIRとTRIM_RESIDUALがともに有効ならタイルを直接更新する。
個別のLIVE設定、TRIM_SUFFIX等を指定した場合は従来どおり自動選択を解除する。
比較スクリプトは `mtp_live_run=true` が出ないと失敗する。

変更前のバイナリで前節Cと同じ75/55/75、上限5、M1 Pro 4スレッド。
LIVE_GDN、LIVE_QSA、LIVE_MIX、LIVE_COLUMNS、LIVE_ROUTER、
MTP_TRIM_INPUTS、MTP_TRIM_RESIDUALをまとめて1（ウォームアップ）、
0、1、1、0の順に指定。storyは全回31検証、40提案、31採択。
下表の区間はMTP検証だけを合算した。decodeは先頭以外の63個を含む。

|設定|省略した入力位置|Mix ms|Attention ms|FFN ms|decode ms|
|---|---:|---:|---:|---:|---:|
|無効|0|894|1625|1272|4660|
|有効|113|443|888|865|2705|
|有効|113|512|1022|1110|3236|
|無効|0|926|1663|1067|4249|

variableは全回11検証、52提案、52採択で、省略できた入力は3位置。
別ビルドと重なり、decodeが3.12〜15.94秒と大きく変動したため速度比較から除外。
両入力とも全回64 IDが標準と一致。

変更後に `benches/mtp_chain.sh` で前節と同じA〜Dを再測定。
ウォームアップを含む各5回とも標準の64 IDと一致した。
単位は生成 tok/s。順序固定の各1回で、入力処理と先頭トークンを含まない。

|入力|A 上限2|B 上限5|C 上限5・閾値緩和|D Cに履歴制御を追加|
|---|---:|---:|---:|---:|
|story|21.294|22.319|21.184|22.422|
|variable|18.340|24.201|24.550|27.211|

storyのCでは113入力位置と4600層分の残差更新を省略した。
短い検証が多い場合に余分な処理が減る。自動で短い検証を使っていた
固定上限1に対する倍率でも、AMD上でのllama.cppとの比較でもない。

### 検証済みの高信頼な1候補から長い下書きへ移る実験

QROX_MTP_CHAIN_GATE=1 に QROX_MTP_CHAIN_FAST=1 を加えると、単発の候補が
本体と一致し、スコアが0.9999以上、直近の失敗が残っていない場合に
次の位置で上限5まで試せる。延長に必要な累積確率は最低0.99に上げる。
本体による検証は全候補で行う。既定は無効。

```bash
QROX_COMPARE_CHAIN_FAST=1 bash benches/mtp_chain.sh "$model" profiles/m1-qwen4/variable{,-q6-greedy}.ids
```

M1 Pro CPU 4スレッド、実モデルQ6、variable 97入力、64生成。
Aは従来の履歴制御、Bは上記の試行。ABAで準備後、ABBA、BAAB。
11回とも標準版の64 IDと一致。最初の1トークンを除く63個で
MTP検証13→11回、採択50→51個、通常生成0→1回、本体合計13→12回。

|隣接組|A tok/s|B tok/s|A/Bのメジャーページフォルト数|
|---|---:|---:|---:|
|1|20.450|30.259|9672 / 1212|
|2|31.476|31.505|0 / 0|
|3|27.091|30.503|1825 / 18|
|4|30.332|30.358|0 / 473|

各4回の中央値は28.712→30.431 tok/s。下書き105.7→111.1 ms、
MTP本体検証1904.6→1703.9 ms、復元0.40→0.43 ms。
通常生成込みのdecodeは2201.3→2070.3 ms。ページフォルトが双方ゼロの
組では差が0.1%未満で、安定した速度向上は確認できない。
別のstory自由生成（9入力、Aで準備後ABBA）でも全回標準版の64 IDと一致し、
両方式とも検証32回、採択30個。AMDでの効果は未測定。

### 先頭の不一致と途中の不一致を分ける

`benches/mtp_chain.sh` は各試行について first（先頭で棄却）、
later（途中で棄却）、full（全採択）を出す。割り当て幅6ではなく
`mtp_routes` の実際の検証幅で分類する。各区分の時間には正しい出力を
得るために必要な処理も含まれ、丸ごと短縮できる時間ではない。
`discarded_bytes` は未採択の位置でのみ必要だったExpert重みの論理量で、
DRAMの実測転送量ではない。

M1 Pro CPU 4スレッド、Q6実モデル、story 9入力・64生成。
履歴制御あり・上限5・延長75%・継続55%・深い位置75%。
初回を除く通常設定2試行のうち最後の試行（decodeのmajor faultは0）。
最初の出力と末尾の通常生成1回を除く62個を集計した。

|結果|回数|確定数|下書き ms|本体 ms|出力層 ms|復元 ms|棄却分 GB|
|---|---:|---:|---:|---:|---:|---:|---:|
|first|7|7|18.9|476.0|46.1|8.7|2.865|
|later|1|2|4.4|83.6|7.3|2.1|0.240|
|full|24|53|80.4|1680.4|172.9|0.8|0|

先頭の外れに棄却分の92%が集中。全採択でも本体が約1.68秒を占める。
短い検証のコスト自体も大きい。

単発が1度一致した直後、直近の2個目の失敗が残っていなければ
現在の先頭スコアに応じて2個目を試す変更も試作した。
通常・95・90・通常・95・90・85・85・90・95・通常の順で全11回とも
標準版の64 IDと一致。初回を除く通常は23.902、23.857 tok/s。
85%では採択30→31個、通常生成1→0回、23.683、23.519 tok/s。
90%は20.772〜23.948、95%は21.924〜23.241 tok/s。
単一の入力で安定した改善が見られず、この試作は取り込まなかった。

### AVX-512 VNNIの2位置ゲートで入力パックと直接書き込みを併用

c411a30以降は `QROX_FUSE_GATE2=1 QROX_DUAL_GATE=1` のまま
`QROX_DIRECT_GATE2=1` を指定すると、2位置の量子化入力と符号補正を
8ブロックだけ準備し、全ワーカーで再利用する。各ワーカーが4ストリームを
元の順で加算して2位置の出力へ直接書く。以前の同時指定では入力パックだけが
有効だった。既定値は変更していない。

```sh
QROX_DUAL_GATE=1 RUSTFLAGS="-C target-cpu=native" \
  cargo test --release --locked --bin qrox profile_direct_gate2 -- --ignored --nocapture
```

[GitHub Actionsの実行ログ](https://github.com/bokuweb/qrox/actions/runs/53208170908)。
Xeon 6973P-C、4スレッド、合成重みと入力、2位置の残差混合全体。
1プロセスで基準1回、準備8回、ABBA BAABの反復で各200回。
全409回で入力パックを確認し、出力と注入係数がビット一致。
5プロセスの中央値の中央値は通常234.07 µs、直接229.39 µs。
5回中4回で短縮。AMDでの効果や生成全体の倍率には換算できない。

生成全体の合成試験は次の組み合わせで実行できる。9回すべてで
直接書き込みの切替順、パック回数とゲート回数の一致、出力IDの一致を確認する。

```sh
MTP_PAIR=true MTP_YMM=true MTP_DUAL=true MTP_GATE2=true bash benches/mtp_synthetic.sh
```

[242bfa7での合成生成試験](https://github.com/bokuweb/qrox/actions/runs/53208322105/attempts/4)。
最初の3回はIntel機のため計測対象外。4回目はAMD EPYC 9V45、4スレッド、
単独、41入力・112生成。各回の2位置ゲートは5,360回で、同数のパックと
全9回の生成ID一致を確認した。準備1回を除き、ABBA BAAB順で各4回。

|入力パックあり|生成 tok/s（実行順）|中央値 tok/s|decode中央値 ms|本体検証中央値 ms|復元中央値 ms|
|---|---|---:|---:|---:|---:|
|A 通常|15.806 / 15.577 / 15.734 / 15.621|15.6775|7080.16|5555.51|57.07|
|B 直接|15.375 / 15.490 / 15.326 / 15.895|15.4325|7192.72|5655.30|57.24|

直接書き込みは中央値で1.56%低下、隣接する4組中3組で低速。
実行間のばらつきもあり、併用を既定にする根拠は得られなかった。
両方ともqroxの合成重みでの結果で、c8aの実モデルや標準版との比較は未測定。

### 履歴制御と先頭候補の見送りを組み合わせる

```sh
QROX_COMPARE_CHAIN_FLOOR=1 QROX_THREADS=4 bash benches/mtp_chain.sh \
  "$gguf" profiles/m1-qwen4/story.ids profiles/m1-qwen4/story-q6-greedy.ids
```

M1 Pro、UD-Q6_K実モデル、単独greedy、64生成。上限5、延長75%、
継続55%、深い位置75%、CHAIN_GATEあり。下書きの先頭スコアが閾値未満なら
通常生成に戻す。0で1回暖機後、0・40・60・60・40・0の順に測定。
速度は各2回の平均。見送り時の候補と本体の確定IDを比較した。
本体回数は複数位置の検証と通常生成の合計。Expert重みは各検証内の
重複を除き、見送りと末尾の通常生成も加えた論理量（10進GB）。
入力処理と下書きはこの量に含まない。速度には下書きと復元も含む。

|入力|閾値 %|見送り (正解)|本体回数|Expert GB|tok/s|decode major faults|
|---|---:|---:|---:|---:|---:|---:|
|story|0|0 (0)|33|40.59|21.62|3759 / 1574|
|story|40|5 (2)|34|39.79|22.92|2 / 106|
|story|60|11 (6)|39|41.84|19.64|2677 / 1449|
|library|0|0 (0)|46|51.09|15.09|13970 / 4476|
|library|40|11 (0)|46|47.08|17.42|51 / 0|
|library|60|19 (1)|46|44.45|19.92|0 / 0|
|bakery|0|0 (0)|47|56.75|13.60|22944 / 215|
|bakery|40|12 (0)|47|51.73|16.72|1 / 634|
|bakery|60|23 (1)|48|48.18|17.19|202 / 788|

storyは7回とも標準llama.cppの64 IDと一致。libraryとbakeryは7回とも
保存済みqrox逐次生成の64 IDと一致するが、標準版とはそれぞれ5個目と
6個目で分岐し、上のスクリプトで標準IDを渡すと失敗する。両例は内部診断のみ。
variableは最初の通常設定で全13回の先頭スコアが98%以上、全候補が採択され、
閾値の比較にならないので途中で打ち切った。

40%で論理量は順に約2%、8%、9%減る。60%ではstoryで見送った正解が増え、
通常生成を含めると論理量が逆に増える。ページフォルトの偏りが大きく、
速度差を閾値だけに帰属できない。既定は変更しない。AMD実モデルは未測定。

### 低確信度の下書きを見送る範囲

M1 Pro 4スレッド、実モデルUD-Q6_K、単独greedy 64 ID、最大5候補。
chain gateあり、延長75%、継続55%、深い位置75%。Aは先頭40%固定。
Bは75%未満の予測を直近最大8回記録し、4回以上かつ正解率25%以下なら
先頭を75%に引き上げた。通常生成でも正解を記録して判定を更新した。
各方式1回ずつ予熱後、ABBAの2回ずつの平均。見送りの括弧内は正解数。
本体回数とExpertの論理読出量は通常生成を含む。GBは実DRAM転送量ではない。

|入力|方式|見送り (正解)|本体回数|Expert GB|tok/s|major fault 2回|
|---|---|---:|---:|---:|---:|---:|
|story|A|5 (2)|34|39.79|23.61|0 / 0|
|story|B|5 (2)|34|39.79|23.71|0 / 0|
|library|A|11 (0)|46|47.08|18.51|234 / 874|
|library|B|23 (3)|48|45.28|17.91|53 / 225|
|moon|A|13 (0)|52|53.34|17.05|304 / 17|
|moon|B|29 (1)|53|48.75|17.36|1666 / 8|
|weather|A|12 (0)|48|48.19|18.47|1043 / 0|
|weather|B|22 (4)|51|48.60|18.47|0 / 0|
|river|A|16 (7)|43|45.61|20.86|1531 / 0|
|river|B|20 (11)|45|46.50|20.70|0 / 0|

全30回で入力別の保存済みqrox出力に一致。storyは標準版と64 ID一致。
他4件は保存済みの標準版との比較で分岐があるため内部診断に限る。
標準版の再実行はメモリ負荷のため中止。moonで論理量が8.6%減った一方、
4入力で本体回数が増え、減った入力はない。75%への引き上げは採用しない。

次に同じAと、直近4回の40%未満の予測が2回以上当たれば閾値を0%に
下げるCを比較した。通常生成で検証した予測も履歴に含む。別プロセスの
A→C予熱後にACCA、全12回で入力別に既存の生成IDと一致。測定8回は
major faultなし。時間は生成63ステップあたりの平均ms。下書き以降の
4列は投機バッチ内のみで、通常生成なども含む全体とは合計が異なる。
採択数は投機バッチの確定数から検証回数を引いた値。

|入力|方式|採択数|本体回数|Expert GB|tok/s|全体|下書き|本体検証|logits|復元|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|river|A|20|43|45.61|21.04|2995|61|1769|175|8|
|river|C|22|41|47.28|20.56|3065|87|2225|216|16|
|story|A|29|34|39.79|24.29|2594|91|1953|196|8|
|story|C|29|34|41.04|23.53|2677|99|2173|218|12|

riverは採択が2個増えても本体検証の増分を相殺できない。storyでは
先頭で外れる投機が4回から7回に増えた。Cも不採用。Aのstoryで
投機バッチの本体検証が全体の約75%を占める。この時間を保ったまま
他の処理をすべて省いた仮定でも約32.3 tok/s。これはこのMacの
この経路の内訳に限った試算で、別の検証方式やAMDの上限ではない。

### UD-Q6_KでQ5_KのExpertを共有する場合

M1 Pro 4スレッド、単独greedy 64 ID、最大5候補。先頭40%、延長75%、
継続55%、深い位置75%、chain gateあり。UD-Q6_Kでも一部のgate/upが
Q5_K。AはQ5_Kを2位置ずつ処理し、奇数なら末尾を単独で処理する。
Bは `QROX_SHARE_Q45=1` で同じExpertを選んだ位置をまとめる。
2位置でもカーネルが変わる。Q6_K本体の投影方式は共通。

`QROX_PROFILE_MTP_EXPERTS=1` の `mtp_q5_width` は、各Q5_K行列の
バイト数に (利用位置数を2で割って切り上げた値 − 1) を掛けて合計した
`pair_extra_bytes` を検証幅別に出す。Aでの追加走査の論理量であり、
実DRAM転送量やキャッシュミスは表さない。Bでも同じ仮定で集計する。
投機バッチのExpertの重複を除いた論理量に対して、storyで
0.307 / 35.051 GB (0.88%)、variableで1.319 / 32.216 GB (4.10%)。
幅2ではどちらも追加分ゼロ。

```sh
cargo build --locked --release --bin qrox
for mode in 1 2; do
  for input in story variable; do
    p=profiles/m1-qwen4/$input
    QROX_THREADS=4 QROX_COMPARE_CHAIN_Q5=$mode bash benches/mtp_chain.sh \
      "$model" "$p.ids" "$p-q6-greedy.ids"
  done
done
```

各プロセスで両方式を1回ずつ予熱後、モード1はABBA、2はBAAB。
各2回の平均。dispatchはルーティングされたExpertの処理時間。

|入力|モード|tok/s A/B|dispatch ms A/B|major fault 実行順|
|---|---:|---:|---:|---:|
|story|1|24.35/24.30|608.53/609.31|0/0/0/0|
|story|2|22.89/23.61|662.02/634.29|0/0/2/0|
|variable|1|30.09/29.75|636.47/632.33|0/0/0/10|
|variable|2|30.43/30.97|629.79/614.75|0/0/0/0|

予熱を含む24回すべてで標準版の64生成IDと一致した。両入力とも
モード1ではBがわずかに遅く、モード2ではBが速い。計測カウンタ追加前の
予備試験ではstoryが21.65→23.37、variableが31.26→30.66 tok/sだった。
storyの約8%の改善は再現せず、共有は既定で無効のままとする。
この結果はM1 Proの実モデル測定で、AMDでの効果は未検証。

### GDNの2位置と3位置でQKVZ作業領域を共用

`QROX_GDN_REUSE_PAIR=1` の対象を3位置にも広げた。各層で
12,288行×6列のf32配列（288 KiB）を次の短い検証に引き継ぐ。
2位置と3位置の間で切り替わっても、有効列だけを上書きし、
採択した列だけから履歴を復元する。回帰テストは未使用列をNaNにし、
3位置から1位置または2位置を残した状態を逐次計算と照合する。

M1 Pro、4スレッド、UD-Q6_K実モデル、story 9入力64出力。
`QROX_GDN_INPUT_PAIR=1 QROX_GDN_BORROW_Z=1 QROX_PROFILE_GDN_PAIR=1`。
各条件で再利用を0,1,0,1,1,0の順で切り替え、最初の2回を除いた
各2回の平均。上限5は上記Q5比較と同じ75/55、深い段75、先頭40、
ゲート有効。上限2は95/80、深い段と先頭の閾値0、ゲート無効。
両条件ともQ5共有無効。Aは再利用なし、Bは2・3位置の再利用あり。

|下書き上限|2位置 / 3位置の層呼出回数|Bの再利用回数|GDN ms A/B|decode ms A/B|tok/s A/B|
|---|---:|---:|---:|---:|---:|
|5|690 / 120|780|1679.21 / 1672.91|2606.40 / 2598.53|24.17 / 24.25|
|2|840 / 150|960|1757.56 / 1720.82|2702.28 / 2668.05|23.32 / 23.61|

予熱を含む12回とも標準版の64生成IDと一致。計測8回のdecode中の
major faultは0。2位置だけの再利用との差は切り分けていない。
上限2のAの2回は23.00と23.64 tok/sで、差は平均の改善幅より大きい。
既定値は無効のまま。AMDの実行速度は未測定。

同じstoryで `mtp_expert_traffic_calls` を見ると、上限5の複数位置検証
28回では、重複を除いたExpert重み35.05 GB中、棄却部分だけが使う重みは
1.85 GB（5.3%）。上限2の33回では40.46 GB中3.60 GB（8.9%）。
単独位置への見送り等は集計外で、実メモリ転送量ではない。棄却をなくしても
残る採択部分の読み出しが大きく、採択率だけでは改善余地を判断できない。

### 採択した位置のExpert重みを次の検証まで保持できる上限

M1 Pro、UD-Q6_K、4スレッド、各64出力。上記の上限5・再利用ありで
`QROX_TRACE_ROUTE_IDS=1 QROX_TRACE_SCALAR_ROUTES=1 QROX_PROFILE_MTP_EXPERTS=1`
を有効化し、1件ずつ実行。先頭出力後の63位置で、各検証の採択された
接頭部分を復元した。最終単独ステップ、見送りも含む。全件で逐次換算の
49.78 GBから同じ層・同じ検証のExpert重複を除いた。同時に、実行時の
unique_bytesからdiscarded_bytesを引き、単独ステップ数×790,102,016
バイトを加えた量と照合した。

「直前と重複」は連続する検証の両方に出る同一層のExpertの論理量。
右4列は、集約後の量からさらに削減できる割合の理想上限。層の順序を保ち、
各層の処理終了から次の使用まで任意のバイトを保持できると仮定した。
将来を既知とし、容量超過時には次の使用が最も遠い分から捨てる。
初期状態は空で、棄却位置や他のテンソルは容量を消費しない。
容量は仮定であり、特定CPUのキャッシュ構成や実際のヒット率を表さない。

|入力|検証回数|集約後 GB|直前と重複 GB|32 MiB|96 MiB|256 MiB|512 MiB|
|---|---:|---:|---:|---:|---:|---:|---:|
|story|34|37.94|16.86|2.9%|8.8%|23.3%|42.6%|
|variable|13|32.22|15.96|1.2%|3.7%|10.0%|19.9%|
|bakery|47|42.70|19.86|3.6%|10.8%|28.4%|49.6%|
|library|46|41.78|23.16|3.6%|10.8%|28.9%|54.0%|

storyとvariableは標準版と64 ID一致。bakeryとlibraryはqrox逐次版と
64 ID一致するが標準版とはそれぞれ6個目、5個目で分岐するため内部診断のみ。
storyで32 MiBを完全に使えても1.11 GBしか減らず、検証をまたいだ
小容量のExpert保持は優先しない。速度換算はしていない。

再生には、同じ非公開の作業ディレクトリで実行ごとに標準出力を
`.raw`、標準エラーを同名の `.routes` に保存し、両方をローカルで扱う。
経路IDは入力に依存する。各入力の生成IDは別途基準と照合する。

```bash
QROX_TARGET_SHARDS="$shards" QROX_VERIFIED_ROUTES="$colon_separated_routes" \
QROX_PROFILE_KEPT_CACHE=1 cargo test --locked --bin qrox profile_verified_routes -- --ignored --nocapture
```

### 2位置の残差ミキサーで入力スケールを共有

`QROX_MIX_PAIR_SCALES=1` は2位置の並列Q8射影で8192入力、260行
（最終段は256行）の場合に、入力512ブロックのスケールを一度だけ
f32に変換し、各ワーカーから参照する。重みと内積の加算順は維持。
AMDで明示的に選択した行パックがある場合はそちらを優先。既定はオフ。

M1 Pro 4スレッド、UD-Q6_K、story 9入力64出力。上記のGDN再利用あり、
下書き上限5、`QROX_MTP_LIVE_RUN=1`。同一バイナリで
`QROX_MIX_PAIR_SCALES=0,1,0,1,1,0` と逆順の `1,0,1,0,0,1` を実行。
それぞれ先頭2回を除いた各4回の中央値。全計測で標準版の64 IDと一致し、
decodeのmajor faultは0。2位置の検証は各23回。

|スケール共有|2位置のGDN + QSA mix ms|decode ms|単独 tok/s|
|---|---:|---:|---:|
|なし|280.86|2665.60|23.64|
|あり|276.75|2607.57|24.16|

変更対象の差は約4 msで、全体の約58 msの差を説明できない。
直前の別試行でも共有なしで24.25 tok/sだった。AMDでの効果は未測定。

### 採択履歴で制御したMTPのスレッド数比較

M1 Pro（高性能6コア、高効率2コア）、UD-Q6_K、1系列64 ID。
最大5候補、先頭40%、延長75%、保持55%、深い位置75%、履歴ゲート有効、
GDNの入力ペア、作業領域再利用、Z借用あり。入力はstoryが9 ID、
variableが97 ID。各比較は同一プロセスで両条件を1回ずつ暖機後にABBA。
各2回の平均。速度倍率はdecode時間の比。TTFTは入力処理込みで別記。
下書き・検証・出力層・復元はMTP区間の内訳で、全体には通常生成なども含む。

先に4スレッドで2候補目への延長条件を緩めた。既定の
`QROX_MTP_SECOND_PCT=0` と50を比較。storyは下書き採点45→49回、
採択29→29、本体34→34回、24.07→22.38 tok/s。
variableは採点50回、採択50、本体13回で変化なし（対照の1回で
decode major faultが1件）。以降は0を使用した。

|入力|スレッド|TTFT ms|decode ms|下書き ms|検証 ms|出力層 ms|復元 ms|tok/s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|story|4|312.7|2615.7|93.6|1965.0|204.3|7.80|24.09|
|story|6|284.5|2423.5|93.6|1823.9|163.6|5.88|26.00|
|variable|4|2599.1|2027.5|106.6|1731.2|170.6|0.29|31.08|
|variable|6|2284.2|1702.9|99.4|1459.5|125.6|0.52|37.00|

4→6スレッドではstoryが1.079倍、variableが1.191倍。
プロセスのピークRSSはそれぞれ約11.3、14.4 GiB。各プロセス内で
両条件を切り替えるため、条件別のメモリ増分はこの値からは出せない。

別試行の6→8スレッドはstoryで26.38→25.67 tok/s（0.974倍）。
variableは6→8で52件、8→6の再試行でも1件のdecode major faultが
あったため速度倍率は保留。4対6の両入力、6対8のstoryでは暖機後0件。
全条件で標準版の各64 IDと一致。Macの結果をEPYCに外挿しない。

```sh
p=profiles/m1-qwen4/story
QROX_THREADS=4 QROX_COMPARE_CHAIN_THREADS=6 \
  bash benches/mtp_chain.sh "$model" "$p.ids" "$p-q6-greedy.ids"
```

比較時は入力ごとに標準版のIDを指定する。各回のスレッド数、生成ID、
検証幅・採択数・Expertバイト数の系列と先頭候補の確信度・採否を照合。
条件間で系列が違えば失敗し、暖機後のdecodeでmajor faultがあれば
個別の計測値だけを報告して倍率を出さない。

### 並列ミキサーの二乗平均

`QROX_MIX_RMS_LANES=1` で 2048 個の f32 二乗値を 16 列で f64 加算し、
誤差範囲の両端が同じ f32 に丸められる場合だけその値を使う。既定は逐次加算。
M1 Pro の単体合成測定は 64 行を 100 周、各方式 20 回の中央値で
1 行 1818 → 208 ns。Zen 5 向け単体コードでは AVX-512 命令を確認。AMD の速度は未測定。

Q6 story、6 ワーカー、最大 5 の MTP、64 ID。最初の 2 試行は暖機後も
major fault があり、同一プロセスで 4 回暖機後に再測定した。
`QROX_MIX_RMS_LANES=0,1,0,1,0,1,1,0,1,0,0,1` の後半 8 回は
decode の major fault が全てゼロ。全 ID が標準 greedy と一致し、
28 回の検証の採択数・Expert バイト数の系列も一致。
各 4 回の中央値で幅 2 の 23 呼び出しのミキサー累計は 271.966 → 267.403 ms、
生成は 27.088 → 27.115 tok/s。生成速度の差は試行間の変動より小さい。

### 直近 32 トークンによる MTP の語彙切り替え

[ds4 の Qwen4 の方式](https://github.com/antirez/ds4/blob/18495dccf94a1f15c5e3442437dcfc01f1649859/ds4.c#L83704-L83717)
を参考にした `QROX_MTP_RECENT_ROWS=1` は、入力を含む直近 32 トークンに
範囲外の ID が 2 回あれば下書きの採点を全語彙に広げる。同じ ID の反復も数え、
会話と推論の開始・終了記号は GGUF から引いて除く。既定はオフ。
qrox の 2 ビット候補選択、履歴からの補完、本体の全語彙検証は維持した。
`QROX_MTP_ADAPT_ROWS`、日本語追加、クラスタ、novel floor とは併用しない。

```sh
p=profiles/m1-qwen4/story
QROX_THREADS=6,6,6,6,6,6 QROX_PREDICT=64 QROX_EXPECT_IDS="$p-q6-greedy.ids" \
QROX_QSA_FLASH_INPUTS=1 QROX_Q8_EVEN=1 QROX_Q8_TASKS=8 QROX_DRAFT_HEAD_COLUMNS=1 \
QROX_MMAP_Q8=1 QROX_MTP="$model" QROX_MTP_COARSE=2 QROX_MTP_DRAFT=5 \
QROX_MTP_PREFIX_PCT=75 QROX_MTP_KEEP_PCT=55 QROX_MTP_DEEP_KEEP_PCT=75 \
QROX_MTP_CHAIN_GATE=1 QROX_MTP_FIRST_PCT=40 QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4 \
QROX_GDN_INPUT_PAIR=1 QROX_GDN_REUSE_PAIR=1 QROX_GDN_BORROW_Z=1 \
QROX_MTP_END=1 QROX_PROFILE_GDN_PAIR=1 QROX_PROFILE_MTP_EXPERTS=1 QROX_MTP_REJECT_HEAD=0 \
QROX_MTP_LIVE_RUN=1 QROX_DRAFT_TRACE=1 QROX_MTP_RECENT_ROWS=0,1,0,1,1,0 \
QROX_MTP_COARSE_ROWS=32768,98304,32768,98304,98304,32768 \
target/release/qrox "$model" --generate "$p.ids"
```

M1 Pro、Q6、各方式 1 回暖機後 ABBA。A は 32,768 行、B は 98,304 行と直近 32 トークンの判定。
採択数は各深さの合計。速度と major fault は測定順に記載。

|入力|設定|採択|mtp_calls|下書き ms|生成 tok/s|decode major fault|
|---|---|---:|---:|---|---|---|
|story|A|29|33|89.74 / 87.91|26.573 / 27.325|33 / 0|
|story|B|29|33|112.00 / 114.79|26.754 / 26.236|0 / 0|
|library|A|17|46|97.26 / 103.13|21.350 / 20.548|155 / 14|
|library|B|19|44|162.36 / 161.88|22.041 / 22.156|0 / 1|

両入力とも A と B の 64 ID は一致した。story は標準版とも一致し、
library は標準版と 5 個目で分岐するため内部診断のみ。ページフォルトの
偏りがあり速度の優劣は保留。別の固定幅試験で story は 4,096 行だと
採択 23、32,768 行と 98,304 行は 29。variable は 3 設定とも 50。

### 現在の下書き確信度で履歴制限を越える試験

M1 Pro、UD-Q6_K、単独 greedy 64 ID。下書き上限を 2 / 3 / 4 / 5 と
変えると story の採択数は 27 / 29 / 29 / 29、variable は
41 / 46 / 49 / 50。上限 2 のみ deep keep は無効。
規則的な variable では冒頭の履歴待ちに短い検証が集中した。

そこで A は通常の chain gate、B は履歴上限に達した時点の下書きの
累積確率が 0.9999 以上なら先へ進める `QROX_MTP_CHAIN_PROBE=1`。
2 個目を外した後の抑制は保持し、全候補を本体で検証する。
既定はオフ。両方を 1 回ずつ暖機して ABBA の順で測定した。

|入力|A → B 採択数|A → B 本体呼び出し（単発を含む）|A tok/s|B tok/s|
|---|---:|---:|---:|---:|
|variable|50 → 51|13 → 12|37.041 / 36.446|37.908 / 36.884|
|story|29 → 29|34 → 34|24.117 / 21.406|26.270 / 23.907|

variable の B は検証 11 回と末尾の単発 1 回。decode 中の major fault は
全計測 0。story は A が 6 / 42、B が 52 / 7 で、検証対象の Expert
推定バイト数も同じなので速度差を改善とは扱わない。各入力で上限試験と
ABBA の計 12 回すべて標準版の 64 ID と一致。AMD の速度は未測定。

```bash
for name in variable story; do
  p=profiles/m1-qwen4/$name
  QROX_THREADS=6 QROX_COMPARE_CHAIN_PROBE=1 QROX_GDN_INPUT_PAIR=1 \
  QROX_GDN_REUSE_PAIR=1 QROX_MIX_RMS_LANES=0 QROX_GDN_BORROW_Z=1 \
  bash benches/mtp_chain.sh "$model" "$p.ids" "$p-q6-greedy.ids"
done
```

### 共有 Expert の AVX-512 パネルを実際の検証幅で計算

[EPYC 9V45 の合成試験](https://github.com/bokuweb/qrox/actions/runs/53218573536)。
4 スレッド、共有 Expert 1 層、常駐パネル 3,342,336 bytes。gate/up と down の
元の重みを解放してから、6 列の従来経路と実際の列数だけを計算する経路を
交互に実行。各 4 回の暖機後 80 回の中央値。新経路は行への転置も含む。
列順 [5, 2, 4, 0, 3] の先頭 N 列で全要素のビット一致を確認した。

|位置数|従来 µs|実列のみ µs|倍率（2 回の試行）|
|---:|---:|---:|---:|
|2|127.908 / 129.591|50.957 / 49.735|2.51 / 2.61|
|3|123.446 / 126.682|67.602 / 70.246|1.83 / 1.80|
|4|122.770 / 126.902|91.418 / 93.110|1.34 / 1.36|
|5|123.026 / 126.321|110.306 / 112.711|1.11 / 1.12|

共有 Expert とルーティングされた Expert は並行実行されるため、この倍率を
生成速度に換算できない。比較対象は同じパネルでの従来の 6 列処理。
パネル無効時および標準 llama.cpp との比較は別途必要。

AMD 実モデル比較用のコマンド。native VNNI ビルドで、暖機後 ABBA 順に
`QROX_SHARED_PANEL6=1` を固定し `QROX_LIVE_COLUMNS=0/1` を切り替える。
各回の元重み解放、2 位置検証、共有 Expert 経路の切り替え、標準版 80 ID
との一致を確認する。計測時は decode の major fault と FFN 時間も比較する。

```bash
QROX_THREADS=32 bash benches/mtp_head_six.sh "$model" shared-short
```

### Routed Q6 down の出力を直接書く試験

`QROX_MTP_DIRECT_GROUP=1` は `QROX_MTP_GROUP_SPLIT=4` の通常グループで
同じ Expert を使う 2〜6 行の出力を、それぞれ最終バッファの 512 要素ずつに
直接書く。専用ペア経路、centered や tuned triple が選ばれた場合は既存の
計算を維持する。`mtp_direct_rows` は実行した出力行数で、
`avoided_copy_bytes` は省いたコピーのペイロード。DRAM 帯域の測定値ではない。

M1 Pro、6 CPU スレッド、実モデル、64 ID、暖機 1 回と ABBA BAAB の各 4 回の
中央値。5db7250 時点の同一バイナリで全 18 回がそれぞれの標準 greedy ID と一致。
計測はプロファイル有効、最初のトークンを除く。暖機後も少数の major fault があった。

|入力|従来 tok/s|直接 tok/s|本体検証 ms 従来 / 直接|下書き ms 従来 / 直接|復元 ms 従来 / 直接|
|---|---:|---:|---:|---:|---:|
|story|26.19|25.52|1786.76 / 1824.55|100.42 / 95.19|5.85 / 6.98|
|variable|34.38|34.72|1579.15 / 1556.37|102.05 / 104.39|0.46 / 0.57|

story は MTP 33 回で各深さの採択数 24/4/1/0/0、variable は 13 回で
13/10/9/9/9。速度差は方向が揃わず既定では無効。AMD や llama.cpp 比の数値ではない。
AMD での再測定では実際に直接書いた行数と全回の ID 一致を検査する。

```bash
QROX_THREADS=32 bash benches/mtp_direct_group.sh "$model"
```

カウンタ追加後に上記スクリプトを 6 スレッドで再実行。全 18 回が標準の
64 ID と一致した。直接書き込みは各 4 回で同数。story は 10,641 行
（87,171,072 bytes）で 25.93 → 24.41 tok/s、variable は 957 行
（7,839,744 bytes）で 35.30 → 34.55 tok/s。省いた出力コピーだけでは
実効速度を改善できなかった。入力の検証幅と同一 Expert の処理行数は異なり、
このカウンタは通常グループの直接書き込みを通った行だけを数える。

### MTP の履歴制限を越える累積確率の比較

`QROX_MTP_CHAIN_PROBE=1` のときだけ `QROX_MTP_PROBE_PCT` で履歴上限に
達した時の累積確率の下限を 1〜100 % の整数で指定できる。0 または未指定なら
従来の 99.99 %。通常の継続条件より低くはならず、2 個目の予測に失敗した後の
制限も維持する。最終的な採択には本体の greedy 検証を使う。既定では probe 無効。

M1 Pro、実モデル UD-Q6_K、6 スレッド、64 ID、下書き上限 5。
値は採択数 / 本体で検証した下書き数。先頭で棄却して検証を省いたものは
分母に含めない。固定順の探索でページフォルトや実行時間のばらつきが大きく、
採択数から生成速度は推定しない。

|入力|通常|99%|95%|90%|80%|
|---|---:|---:|---:|---:|---:|
|story|29/34|30/35|30/35|31/36|31/36|
|bakery（内部診断）|16/40|17/42|17/46|18/47|18/47|
|library（内部診断）|17/35|18/38|19/41|19/42|19/42|
|variable|50/50|51/51|52/52|52/52|52/52|

story、variable は全 6 回ずつ標準 llama.cpp の 64 ID と一致。bakery、library
は全 6 回ずつ保存済み qrox 逐次版と一致したが、標準版との既知の分岐
（6 個目、5 個目）は残る。90 % 設定では 4 例とも採択数は 2 増えたが、
内部診断の 2 例はそれぞれ追加の 7 候補を検証した。

通常と 90 % の交互測定は各条件を 1 回暖機した後 ABBA の順で行う。
下の例は Mac のスレッド数。AMD の再測定では 32 に変更する。

```bash
for p in story variable; do
    f=profiles/m1-qwen4/$p
    QROX_THREADS=6 QROX_COMPARE_CHAIN_PROBE=1 QROX_COMPARE_PROBE_PCT=90 \
    QROX_GDN_INPUT_PAIR=1 QROX_GDN_REUSE_PAIR=1 QROX_MIX_RMS_LANES=0 \
    QROX_GDN_BORROW_Z=1 bash benches/mtp_chain.sh "$model" "$f.ids" "$f-q6-greedy.ids"
done
```

M1 Pro、実モデル、単独生成での結果。A は履歴上限で延長しない設定、
B は 90 % での延長。両入力とも全ラウンドで標準 llama.cpp の保存済み
greedy 64 ID と一致した。表は暖機後の生成速度（tok/s）。

| 入力 | A | B | B | A | B/A（順、逆） |
| --- | ---: | ---: | ---: | ---: | ---: |
| story | 24.806 | 26.832 | 26.752 | 26.976 | 1.082、0.992 |
| variable | 33.014 | 26.415 | 31.721 | 30.674 | 0.800、1.034 |

story の major fault は全て 0。最後の A では decode 2,335 ms のうち
GDN 層群が 1,513 ms、QSA 層群が 475 ms を占めた。variable の major
fault は測定順に 280、70、9、2。どちらも実行順で優劣が入れ替わったため
既定値は維持する。この比較から AMD での速度や標準版に対する倍率は求められない。

詳細カウンタも表示するようにした後の story 再試行は順に 20.116、
22.493、22.653、21.204 tok/s（全 ID 一致）。最初の試行との速度差が
設定間の差より大きい。最後の A の GDN ペア処理 690 回は入力射影
276 ms、出力射影 110 ms、畳み込み 41 ms、状態更新 90 ms。
全層の Expert 合流 1,120 回は 843 ms、そのうち routed 側の完了待ち
298 ms、shared 側の完了待ち 3 ms。GDN ペアと全層では集計対象が異なる。

### Router の上位 8 件の選択

256 件のスコアを f32 の全順序の降順、同点は Expert ID 昇順で
並べる 64 bit キーに変換。8 番目を確定し、先頭 7 件だけをソートする。
確率の計算には元のスコアを使う。符号付きゼロ、無限大、NaN、同点を含めて
安定ソートと照合した。

```bash
cargo test --locked --release --bin qrox profile_router_selection -- --ignored --nocapture
```

M1 Pro、合成スコア 2,048 組、各 11 回の中央値。従来と新方式の
1 回あたりの時間は 792 → 468、784 → 464、769 → 453 ns。
全組で上位 8 件と順序が一致。40 層、各 1 回の選択に単純換算すると
差は約 13 µs。行列積、softmax、Expert 実行は測定対象外。

実モデルは同じ M1 Pro、6 スレッド、Q6、単独生成、履歴制御あり、
上限越えなし。入力ごとに旧版（1a7eeaa）、新版の順で各 3 回実行し、
初回を除いた 2 回を掲載。全 12 回でそれぞれ標準版の greedy 64 ID と一致。

| 入力 | 旧版 tok/s | 新版 tok/s |
| --- | --- | --- |
| story | 26.066、24.204 | 26.404、25.712 |
| variable | 36.567、36.841 | 36.528、36.122 |

旧版 story の 2 回目は major fault が 16 件、ほかの掲載分は 0 件。
実行順は固定で、全体の改善は確認できない。AMD での速度は未測定。

### 共有 Expert の開始をルーター選択後に移す試験

`QROX_MTP_JOIN=router_first` は 2〜5 位置をまとめる MTP 検証で、
ルーターを全ワーカーで先に処理し、その後に通常の Expert と共有 Expert を
並行処理する。従来の `routed` はルーターと共有 Expert を並行して開始する。
カンマ区切りで各ラウンドの実行順を指定できる。`mtp_router_ms` は選択処理の
経過時間の合計。`mtp_join` の wall_ms はどちらもルーター開始前から
両分岐の終了までを含み、各処理の時間とは重複する。

```bash
QROX_THREADS=6 QROX_COMPARE_ROUTER_FIRST=1 bash benches/mtp_direct_group.sh "$model"
```

M1 Pro、Q6 実モデル、単独生成。暖機 1 回の後 ABBA BAAB で各 4 回の
中央値。表は従来 / 先行の順。両入力とも全 9 回が標準 greedy 64 ID と一致。

|入力|tok/s|ルーター ms|合流まで ms|本体検証 ms|下書き ms|復元 ms|
|---|---|---|---|---|---|---|
|story|26.64 / 26.28|97.85 / 80.30|621.67 / 656.32|1757.41 / 1788.86|93.62 / 92.61|6.30 / 5.82|
|variable|36.63 / 35.66|14.48 / 11.52|99.21 / 105.52|1490.76 / 1511.57|100.78 / 106.94|0.45 / 0.43|

採択数は深さ順に story が 24/4/1/0/0、variable が 13/10/9/9/9 で
各試行とも同じ。ルーター先行で選択時間は減ったが合流までの時間は増えた。
既定は従来のままとする。variable は対象が 520 回のうち 160 回で、
残る 360 回は 6 位置の処理。暖機後も variable の最初の 3 回には
15,459、230、14 件の major fault があり、速度差の解釈には注意が必要。
AMD 実測ではない。

### 6位置の検証でExpertの行を分担する実験

`QROX_MTP_FULL_SPLIT=1` は単独MTPの検証で6位置が揃ったときにも
`QROX_MTP_SPLIT=1` の分割を使う。プロファイルの有無に依存せず、
同じ形状のプロンプト処理は対象外。既定は無効。
同一Expertの入力をまとめたまま、gate/upとdownを出力行で分担する。
今回の比較では `QROX_MTP_GROUP_SPLIT=4` を使用した。

```sh
QROX_COMPARE_FULL_SPLIT=1 QROX_THREADS=6 bash benches/mtp_direct_group.sh "$model"
```

M1 Pro、UD-Q6_K実モデル、単独greedy 64トークン。初回を除くABBA BAAB各4回の中央値。
Aは2〜5位置の分割のみ。Bは6位置にも適用。両入力の各9回で基準IDと一致し、
採択数も同一。初回はページ読み込みが多く、比較対象のdecodeのmajor fault中央値は両群0。

| 入力 | 6位置の層呼び出し | tok/s A → B | 本体検証 ms A → B | 6位置Expert実行 ms A → B |
| --- | ---: | ---: | ---: | ---: |
| story | 0 | 26.53 → 26.51 | 1774.73 → 1778.51 | 対象外 |
| variable | 360 | 36.58 → 36.28 | 1479.43 → 1493.48 | 373.40 → 381.66 |

variableの6位置は同一Expertをまとめると論理重み量が42.67 GBから26.32 GBになる。
この共有はAでもBでも実施済み。DRAMの実測転送量ではない。
追加の行分割でMacの速度改善は見られなかった。AMD 32コアでは未測定。

### 履歴上限の直後に追加する候補の条件付き確率

`QROX_MTP_CHAIN_PROBE=1` で履歴上限を越えるとき、追加した最初の候補だけ
`QROX_MTP_PROBE_KEEP_PCT`（既定0、1〜100で有効）で絞る。
累積確率が直前の累積確率 × 指定割合を下回れば、そこで下書きを打ち切り、
その候補を本体の検証対象から外す。候補を計算する費用は掛かる。
通常の累積確率条件と本体のgreedy検証は維持する。

M1 ProのUD-Q6_K実モデル、単独生成64トークン。履歴上限を越える条件は
両群とも90%。Aは追加条件なし、Bは85%。各群1回暖機後にABBA。
採択/検証の分母は本体へ渡した下書き数。速度は実行順の各ペアをA→Bで表示。

| 入力 | 採択/検証 A→B | 1組目 tok/s | 2組目 tok/s |
| --- | --- | --- | --- |
| story | 31/36 → 31/36 | 26.407 → 23.922 | 25.529 → 25.578 |
| variable | 52/52 → 52/52 | 37.321 → 37.232 | 36.644 → 37.451 |
| bakery（内部比較） | 18/47 → 19/47 | 17.909 → 19.510 | 19.155 → 19.442 |
| library（内部比較） | 19/42 → 19/39 | 18.262 → 20.372 | 20.031 → 20.402 |

storyとvariableの全6回で標準llama.cppの保存済み64 IDと一致。
bakeryとlibraryの全6回でqrox逐次版の64 IDと一致。標準版とは従来から
それぞれ6個目と5個目で分岐する。内部比較の1組目はdecodeのmajor faultが
156→1、857→0で速度差をそのまま採用できない。両群0の2組目では
libraryの下書き134.23→134.06 ms、本体2166.11→2138.49 ms、
復元22.47→17.86 ms。標準版と一致した2例では一貫した速度向上がなく既定は無効。
AMDの速度は未測定。

```bash
for p in story variable; do
    f=profiles/m1-qwen4/$p
    QROX_THREADS=6 QROX_COMPARE_CHAIN_PROBE=1 QROX_COMPARE_PROBE_PCT=90 \
    QROX_COMPARE_PROBE_KEEP_PCT=85 QROX_GDN_INPUT_PAIR=1 QROX_GDN_REUSE_PAIR=1 \
    QROX_MIX_RMS_LANES=0 QROX_GDN_BORROW_Z=1 \
    bash benches/mtp_chain.sh "$model" "$f.ids" "$f-q6-greedy.ids"
done
```

### Q6 単入力の積和分割と先読み

[公開CIの単体測定](https://github.com/bokuweb/qrox/actions/runs/53223421222)
は Xeon 6975P-C の合成入力。各列は4096ブロックの処理時間の中央値（µs）。
全24経路の出力を参照実装とビット比較した。K=8 は gate/up、K=2 は down と同じ幅。
1組は同じ重みを反復し、128組は約105 MiBを巡回する。

| K | 重みの組数 | 通常の後補正 | 前半と後半を分割 | GFNI + packed | GFNI + packed + 4タイル先読み |
|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 20.958 | 20.966 | 17.990 | 18.264 |
| 2 | 128 | 36.976 | 35.847 | 34.914 | 29.798 |
| 8 | 1 | 22.809 | 22.792 | 20.647 | 21.396 |
| 8 | 128 | 37.008 | 36.474 | 36.793 | 29.359 |

分割は単体ベンチに限定。先読みはK=8の128組で20.2%時間短縮、
1組では3.6%時間増加。通常の4タイル先読みも128組で29.404 µsなので、
既存の先読み経路に対する優位性は確認できない。
実モデルでは QROX_Q6_BLOCKS4=1 と QROX_Q6_GFNI_GATE=1 を固定して
QROX_Q6_GFNI_PF4=0,1 を切り替える。QROX_Q6_GFNI_PACKED=1 ならdownも対象。
既定は無効。c8aの実モデル単独生成速度への換算は行わない。

[AMD EPYC 9V74 の合成生成](https://github.com/bokuweb/qrox/actions/runs/53223723294)
では4スレッドでQ6/Q5混在、入力41、出力112。gate/upのGFNIを固定し、
先読みだけを無効→有効で比較。各条件はウォームアップを除きABBA BAABの
各4回の中央値。各行で9回の出力IDが一致。downのGFNI呼び出しは0。

| Expert選択 | 採択/提案 | 下書き ms | 本体検証 ms | うちExpert dispatch ms | 復元 ms | 単独 tok/s |
|---|---:|---:|---:|---:|---:|---:|
| 分散 | 44/67 | 597→596 | 6870→6855 | 1751→1770 | 76→75 | 12.987→12.991 |
| 集中 | 40/70 | 617→624 | 7118→7247 | 1813→1923 | 96→97 | 12.363→12.188 |

分散は+0.03%、集中は−1.42%。既定では先読みを追加しない。
QROX_COMPARE_GFNI_PF4=1 で benches/mtp_pack_prefix.sh の比較を再現できる。

### 高確信度の先頭候補を棄却した後の検証量

QROX_MTP_PROBE_GUARD=1 は、先頭候補の推定確率が90%以上で外れた後、
先頭候補を検証する下限を80%、履歴上限を超える下書きの下限を99%に引き上げる。
既存の下限がさらに高ければそちらを使う。2回連続で先頭候補を採択するか、
検証位置が不連続になれば解除する。最初に試した一律1候補への制限は
storyで正解する候補まで削り、31採択が30に減ったため採用しなかった。

Mac実モデル、6スレッド、最大5候補、先頭40%、通常の延長75%、
履歴上限を超える延長90%、追加候補の条件付き確率85%で比較。
暖機を含めてABABBAで各64トークン。Aは従来、Bは上記の条件変更。

| 入力 | 採択/検証 A | 採択/検証 B | 参照ID |
|---|---:|---:|---|
| story | 31/36 | 31/36 | llama.cpp |
| variable | 52/52 | 52/52 | llama.cpp |
| bakery | 19/47 | 19/45 | qrox逐次 |
| library | 19/39 | 18/37 | qrox逐次 |

bakeryとlibraryは従来から標準版と出力が分岐するため内部比較に限る。
bakeryの測定1組目はdecode中のmajor faultが411060→826で、
下書き1663→289 ms、本体29672→5194 ms、復元140→79 msの差を
変更の効果として扱えない。2組目も復元は43→66 ms。
標準版と一致する2例で検証量の改善がなく、既定は無効。AMD実機は未計測。

```bash
for p in story variable; do
    f=profiles/m1-qwen4/$p
    QROX_THREADS=6 QROX_COMPARE_CHAIN_PROBE=1 QROX_COMPARE_PROBE_PCT=90 \
    QROX_COMPARE_PROBE_KEEP_PCT=85 QROX_COMPARE_PROBE_GUARD=1 \
    QROX_GDN_INPUT_PAIR=1 QROX_GDN_REUSE_PAIR=1 QROX_MIX_RMS_LANES=0 \
    QROX_GDN_BORROW_Z=1 bash benches/mtp_chain.sh "$model" "$f.ids" "$f-q6-greedy.ids"
done
```

### Q6_K の2位置共有で補正を16ビットにまとめる実験

[EPYC 9V74 での合成測定](https://github.com/bokuweb/qrox/actions/runs/53226502700)。
同一の2位置用F16Cスケール変換で、従来の gate/up (GFNI、入力和で補正)、
down (32ビット補正4本) を、両方ともGFNI、16ビット補正2本、スケールの
バイトシャッフルに変更した。128行列の全行で独立計算とビット一致。
順序を反転するABBA、準備3回後の31回。比は従来時間÷候補時間の中央値。

|投影|1行列反復|128行列巡回|
|---|---:|---:|
|gate/up|0.9843 (0勝)|0.9929 (8勝)|
|down|0.9945 (1勝)|0.9984 (9勝)|

全条件で中央値が1未満なのでベンチのみに保持。c8aでの生成速度は未測定。

```sh
rustc --edition 2021 --test -C opt-level=3 -C target-cpu=native src/lib.rs -o q6-tests
QROX_PAIR_ABBA=1 QROX_PAIR_PACKED_G2=1 ./q6-tests --exact q6::profile_q6_pair_stream --ignored --nocapture --test-threads=1
```

別途、MacのUD-Q6_K実モデルの保存済みルートを再集計した。最大5候補、
延長95%、保持80%、深い位置の追加制約なし。各入力の最初の試行で
prefill・単独ステップを除外し、同じ検証・層内のExpert IDを数えた。
全8入力で重複除外した総量がログの `mtp_expert_traffic_calls` 行の
`unique_bytes` と一致。表はその総量に対する割合 (%)。
1行列はQ6_Kが860160バイト、Q5_Kが720896バイト。
3位置以上で共有した分は表から省略。DRAM転送量や時間の比率ではない。

|入力|1位置 Q6 gate/up|1位置 Q6 down|1位置 Q5|2位置 Q6 gate/up|2位置 Q6 down|2位置 Q5|
|---|---:|---:|---:|---:|---:|---:|
|bakery|27.1|22.64|15.24|12.87|10.7|7.15|
|bridge|28.29|23.75|16.1|13.11|10.83|7.17|
|library|21.91|19.85|14.91|17.86|14.19|8.82|
|moon|22.41|20.83|16.14|16.86|13.22|8.02|
|river|29.33|25.25|17.74|11.81|9.45|5.94|
|story|26.14|22.78|16.28|13.24|10.76|6.93|
|tea|19.31|19.03|15.71|19.97|15.25|8.83|
|weather|20.53|19.12|14.84|19.38|15.22|9.27|

### 単入力の GFNI で4ブロックの係数をまとめて変換

Q6_K の単入力で補正を16ビットにまとめた経路を基準にした。
Q8_K は292バイト間隔なので、入力の256バイトを64バイト境界に
コピーする方法と、4ブロック分の半精度係数を1回の `vcvtph2ps`
で変換する方法を分離。係数変換後も積と加算の順序は維持する。
Zen 5向けのアセンブリではdownの4ブロックあたり同命令が2回から1回になった。

[EPYC 9V45](https://github.com/bokuweb/qrox/actions/runs/53227029199) と
[Xeon 6975P-C](https://github.com/bokuweb/qrox/actions/runs/53226856182) の合成測定。
4096ブロックの処理時間の中央値 (ns)。128組の重みは約105 MiB。
各組の全行を独立計算とビット比較した。K=2はdown、K=8はgate/up。

|CPU|K|組数|基準|入力整列|係数一括|併用|
|---|---:|---:|---:|---:|---:|---:|
|EPYC|2|1|11116|11012|10560|10852|
|EPYC|2|128|24387|23864|24213|23357|
|EPYC|8|1|11370|11295|11136|11021|
|EPYC|8|128|25925|25325|25460|25996|
|Xeon|2|1|18047|18222|18109|18009|
|Xeon|2|128|57132|58116|57968|59191|
|Xeon|8|1|19659|19621|19480|19910|
|Xeon|8|128|65973|66628|65243|66833|

EPYCで4条件とも短縮した係数一括のみ生成に接続。
`QROX_Q6_BLOCKS4=1 QROX_Q6_GFNI_PACKED=1 QROX_Q6_GFNI_GROUP=1`
で使用する。gate/upのみなら PACKED の代わりに `QROX_Q6_GFNI_GATE=1`。
PF4との併用は不可。既定は無効。

[EPYC 9V45 での合成生成](https://github.com/bokuweb/qrox/actions/runs/53227267318)。
Q5/Q6混在、4スレッド、単独、入力41、出力112、MTP上限2。
準備1回後の ABBA BAAB 各4回の中央値。各条件内の9回で全出力ID一致。
AはGFNI packed、Bは同じ設定で係数一括を有効化。

|Expert選択|gate/up・down呼出数|採択1個目・2個目 / 検証回数|本体検証 ms A/B|decode ms A/B|tok/s A/B|
|---|---:|---:|---:|---:|---:|
|分散|100088・167104|44・0 / 67|4790.32 / 4844.75|6044.50 / 6107.71|18.3645 / 18.1745|
|集中|59384・98904|40・0 / 70|5208.13 / 5199.15|6619.29 / 6629.44|16.7695 / 16.7460|

単体の短縮は生成全体では確認できず、既定には採用しない。
同じマシンで実モデルを比較する場合は以下を使う。c8aの実測は未実施。

```sh
QROX_THREADS=32 QROX_COMPARE_GFNI_GROUP=1 bash benches/mtp_pack_prefix.sh "$model" "$prompt_ids"
```

### 長文の索引で4行の積和を交互に実行

`QROX_QSA_INDEX_FOUR=1` は索引の key (128 行) と query (512 行) で
入力を4行に共有する。各行の積和は従来と同じ8レーンで同じ順に加算する。
x86 AVX では乗算と加算を別命令にした。既定は無効。
短文で索引を省略する通常の生成には影響しない。

```sh
QROX_THREADS=6 QROX_QSA_INDEX_FOUR=1 target/release/qrox "$model" --qsa-long 3
RAYON_NUM_THREADS=4 RUSTFLAGS="-C target-cpu=native" cargo test --locked --release \
  --bin qrox -- index_four --include-ignored --nocapture --test-threads=1
```

M1 Pro、UD-Q6_K の第3層 (0始まり)、合成入力。各位置で従来版と
4行版の実行順を入れ替え、全4,127位置の出力が一致した。ビルドと重なった
初回を除き3回測定。各位置までの直近21回の中央値の比 (従来時間 / 4行時間)。

|位置|1回目|2回目|3回目|倍率の中央値|
|---:|---:|---:|---:|---:|
|956|1.096|0.957|0.957|0.957|
|2051|1.086|0.981|0.925|0.981|
|2072|0.907|1.045|0.975|0.975|
|4127|0.963|1.329|0.943|0.963|

長文用キャッシュで全位置の key を計算し、2,052位置目から query も計算する。
Mac で安定した改善は見られなかった。全モデルの生成速度は測っていない。

[AMD EPYC 9V74 の合成試験](https://github.com/bokuweb/qrox/actions/runs/53228224084)
では索引射影単体を測った。各条件で出力のビット一致を確認した。

|行数|並列化|従来 µs|4行 µs|倍率|
|---:|---|---:|---:|---:|
|128|なし|23.80|12.89|1.85|
|512|なし|94.67|57.32|1.65|
|128|Rayon|15.97|13.66|1.17|
|512|Rayon|41.65|37.54|1.11|

並列時の差を QSA 10 層に単純換算すると、索引の両射影を実行する位置で
(2.31 + 4.11) × 10 = 64.2 µs。c8a の実機測定や生成速度の保証には使えない。

### MTP の採択履歴と検証時の重み共有

M1 Pro、6 スレッド、UD-Q6_K、単独 greedy、64 ID。最大 5 候補、先頭
40%、継続 55%、深い位置 75%、累積 75%、先頭 32,768 語。
A は履歴制御と再試行を有効化（probe 90%、keep 85%）、B は両方を無効化。
ABABBA の全試行で各入力の標準版 64 ID と一致した。

|入力|採択 / 検証 A・B 共通|検証した Expert GB A / B|棄却部分だけで必要な GB A / B|
|---|---:|---:|---:|
|story|31 / 36|34.518 / 34.720|1.851 / 1.915|
|variable|52 / 52|30.799 / 30.799|0 / 0|

各検証内で同じ層の同じ Expert を 1 回として数え、下書きなしの処理は除外。
最初の AB を除いた A の 2 回平均で、下書き・本体・logits・復元は
story が 209・2872・517・9 ms、variable が 456・7260・301・1 ms
（mtp_depth の合計）。実行時間のばらつきが大きく、A/B の速度優劣は保留。

別途 A で QROX_TRACE_ROUTE_IDS=1 と QROX_TRACE_SCALAR_ROUTES=1 を指定し、
標準版 ID と照合後、確定した 63 位置の経路を再集計した。
QROX_TARGET_SHARDS に GGUF 全分割、QROX_VERIFIED_ROUTES に同名 .raw がある
.routes をそれぞれコロン区切りで指定し、以下を実行する。

```sh
QROX_PROFILE_DRAFT_BYTES=0,50000000,100000000,150000000,200000000,250000000 \
cargo test --locked --release --bin qrox profile_verified_routes -- --ignored --nocapture
```

全候補が正しく、検証ごとに共通行列と選択された各 Expert を 1 回だけ読むと仮定。
各検証の先頭以外には仮の下書き費用を課し、動的計画法で最小費用の区切りを選ぶ。
逐次の 210.882 GB を 1/4（52.720 GB）以下にするのに必要な最小の検証幅は次の通り。
幅は先頭を含む。0 は全位置をまとめても予算超過を表す。

|仮の MB / 候補|0|50|100|150|200|250|
|---|---:|---:|---:|---:|---:|---:|
|story|6|7|7|8|9|9|
|variable|7|8|9|9|11|12|

最大幅 6 では下書き無料でも story は 52.406 GB、variable は 58.902 GB。
したがって variable では採択率だけを改善しても、この仮定で読み出し量を
1/4 にできない。転記は長い一致を一括検証する候補になる。自由生成では
棄却のコストもあり、常に幅を増やす根拠にはならない。各数値は論理的な
重み量であり、キャッシュ、KV、演算、実際の DRAM 転送量や速度は含まない。

### 入力例と一致する区間を直接検証する

単独の MTP 生成で `QROX_MTP_PLAN_PANEL=1` を設定すると、入力例から
組み立てた出力候補が確定済みの全文と先頭から一致する限り、12〜36 位置を
本体で検証する。予測が外れたら最初の不一致を本体の ID で修正し、残りを破棄する。
通常の MTP と同様に、末尾の余分な位置はコンテキストと QSA キャッシュに
収まる場合のみ許す。要求した長さを超えて出力しない。既定は無効。

```sh
cargo build --release --locked --bin qrox
for p in variable story; do
    f=profiles/m1-qwen4/$p
    bash benches/mtp_plan_panel.sh "$model" "$f.ids" "$f-q6-greedy.ids"
done
```

M1 Pro、6 スレッド、実モデル UD-Q6_K。A は従来の EXAMPLE と
DRAFT_ADAPTIVE、B は MTP_PLAN_PANEL。BA でウォームアップ後に ABBA。
variable の初回比較で A は本体検証 3 回（36、24、残り 3 を幅 6 で処理）、
B は 2 回（36、残り 27 を幅 30 で処理）。どちらも計 66 位置だが、
末尾の MTP 2 候補を B では省けた。全 6 回で標準版 64 ID と一致。

前節の variable の確定経路を同じ区切りで再集計すると、Expert の論理重みは
13.843 → 12.214 GB、共通行列も各検証で 1 回と仮定すると 21.514 → 17.329 GB。
末尾の余分な位置、KV、実装内部の再読み出しは除外。実転送量は未測定。

|variable、ウォームアップ除外|A 平均 decode ms|B 平均 decode ms|A tok/s|B tok/s|
|---|---:|---:|---:|---:|
|1 回目|2780.89|4252.33|22.65|14.82|
|再測定|4290.09|2927.68|14.69|21.52|
|合計時間で集計|3535.49|3590.00|17.82|17.55|

両セットとも計測は各条件 2 回ずつ、各回 63 位置。再測定は回数ログと
単体テストの追加後に再ビルドし、全 6 回で標準版と一致した。初回の B は
GDN が 4315 ms と 1609 ms で、処理時間の差が大きい。検証回数の削減による
安定した速度向上は確認できなかった。c8a の実測値には使えない。

story では B の 3 回とも mtp_plan_panel_batches=0。全 6 回で標準版の
64 ID と一致し、転記候補のない入力では通常の MTP に戻ることを確認した。

### 2位置のExpert検証でdownを一括配分する実験

`QROX_MTP_FLAT_TWO=1` は `QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4` の
2位置で、全Expertのgate/upと中間量子化が終わってからdownの各512行を配る。
同じExpertを使う2位置は同じ重みを読む。位置が逆順または重複なら従来経路を使う。
既定は無効。比較は両群とも `QROX_MTP_STACK_PAIR=1`。

[AMD EPYC 9V74、4スレッドの合成測定](https://github.com/bokuweb/qrox/actions/runs/53231309917)。
Q5_KとQ6_Kのgate/up、Q6_Kのdown。各位置8 Expert、重み8セットを巡回。
各セットで前後を入れ替え、準備4組を除く32組の中央値。全出力がビット一致。
共有数は合成入力で指定した値で、実モデルのルーティングの変更は行っていない。

| 共通Expert数 | 従来 µs | 一括 µs | 従来時間÷一括時間 |
|---:|---:|---:|---:|
| 0 | 1020.1 | 1028.5 | 0.992 |
| 4 | 843.4 | 863.4 | 0.977 |
| 8 | 578.7 | 593.2 | 0.975 |

M1 Pro CPU 6スレッド、実モデルUD-Q6_K、単独greedy、64トークン。
初回を除くABBA BAABの各4回の中央値。各入力9回すべてで基準IDと一致。
投機の先頭から各深さで採択した数はstoryで24/4/1/0/0、variableで13/10/9/9/9。
一括経路の実行回数は各回920と120、対照ではいずれも0。

| 入力 | 2位置Expert ms 従来→一括 | 本体検証 ms 従来→一括 | tok/s 従来→一括 |
|---|---:|---:|---:|
| story | 523.85 → 644.34 | 2311.55 → 2816.18 | 20.54 → 17.47 |
| variable | 88.79 → 62.60 | 2089.17 → 1689.97 | 26.23 → 32.17 |

variableの対照でdecodeのmajor faultが最大32,456回。2位置Expert以外の
時間差も大きく、速度差を一括配分の効果とみなせない。storyとAMD合成で
改善せず、既定経路を維持した。c8a.8xlargeでの実生成は未測定。

```sh
RAYON_NUM_THREADS=4 RUSTFLAGS='-C target-cpu=native' cargo test --release --locked --bin qrox profile_flat_two -- --ignored --nocapture
QROX_COMPARE_FLAT_TWO=1 QROX_THREADS=6 bash benches/mtp_direct_group.sh "$model"
```

### 下書きの2個目が弱いときに3個目まで調べる試験

6919365 に一時的な Rust の変更を加え、M1 Pro 6スレッドで Q6 を単独生成。
A は下書き上限5、先頭40%、保持55%、延長と深い位置の保持75%、
履歴による制限と追加探索あり（90%、追加保持85%）、候補32,768行。
B は先頭の確率が99%以上、2個目の累積確率が40%以上で通常は延長を
止める場合に、履歴上限が2のときを除き、残り枠があれば3個目まで採点。
3個目の条件付き確率が90%以上なら3個を本体で検証し、未満なら
A で保持する長さに戻す。両方式を1回ずつ暖機後、ABBA順で測定した。

|入力|方式|採択|MTP呼出|下書き ms|本体 ms|復元 ms|生成 tok/s|decode major fault|
|---|---|---:|---:|---|---|---|---|---|
|story|A|31|31|155 / 158|2425 / 2756|7.69 / 8.64|19.662 / 17.184|124 / 0|
|story|B|32|30|167 / 200|3293 / 2807|10.42 / 6.72|15.305 / 17.053|0 / 0|
|variable|A|52|11|176 / 609|5097 / 12302|0.86 / 0.68|11.532 / 4.789|41688 / 242076|
|variable|B|52|11|165 / 571|2658 / 14869|0.46 / 0.90|20.714 / 3.923|3403 / 292690|

各入力の全6回で標準版の64 IDと一致。story は1個多く採択しても
生成時間を短縮できず、variable は採択数が同じでページフォルトの差が大きい。
この変更は採用せず。AMD での測定結果は含まない。

### AVX-512でFP32ルーターの2位置を同時に計算

`QROX_LIVE_ROUTER=1 QROX_LIVE_ROUTER_TILE=1 QROX_ROUTER_PAIR=1` の組み合わせで
2位置のFP32ルーターを4行ずつ計算する。ZMMの上下にそれぞれの位置の
8レーンを入れ、重みを両方に複製する。乗算と加算を分け、各位置の加算順を
維持する。AVX-512Fがなければ従来の2行処理。既定設定は変更しない。

[EPYC 9V45、4スレッドの合成試験](https://github.com/bokuweb/qrox/actions/runs/53232702958)
では40層すべてで上位8件のIDと確率を照合。逆順の2位置も別のテストで一致。
40層合計、12回の中央値は次の通り。

|通常 µs|従来の2行共有 µs|AVX-512 4行 µs|AVX-512 8行 µs|
|---:|---:|---:|---:|
|2146|1768|1634|1711|

同じジョブで合成モデルの単独生成を通常と **8行版** で各4回比較。
両入力で全試行の80 IDがqroxの逐次生成と一致。値は中央値。

|下書き採択|通常 tok/s|8行 tok/s|通常の本体 ms|8行の本体 ms|
|---|---:|---:|---:|---:|
|33/45|17.460|16.859|3525|3658|
|0/78|9.777|9.692|6272|6321|

単体で短縮できても8行版の生成速度は低下した。4行版の合成生成試験は
対象CPUが割り当てられず未測定。c8aでの実モデル性能は未確認。

```sh
RUSTFLAGS='-C target-cpu=native' cargo test --release --locked --bin qrox profile_live_router_tiles -- --ignored --nocapture
QROX_ROUTER_PAIR=1 QROX_COMPARE_MTP_ROUTER=1 QROX_THREADS=4 bash benches/mtp_depth.sh "$model" "$prompt"
```

### Q6 単独位置の GFNI とゼロ点補正

[合成測定](https://github.com/bokuweb/qrox/actions/runs/53234026899)
は Xeon 6975P-C、1 スレッド。q6-stream.yml の kernel_only=true で再現できる。
同じスケール展開で、積和後に 16 ビットで補正する方式と、4 本の VNNI
累積値を補正値で初期化する方式を比較した。両方とも 4 タイル先を先読み。
各方式 128 行列で参照出力と全ビット一致。下表は 128 回の射影の平均時間を
15 回測った中央値で、単位は ns/行列。

|射影|行列数|既存 gfni_packed_shuffle_pf4|新規 gfni_seed_shuffle_pf4|
|---|---:|---:|---:|
|down|1|18124|17024|
|down|128|32192|33042|
|gate/up 片方|1|19847|20079|
|gate/up 片方|128|34912|36754|

down で同じ行列を反復した場合だけ短縮。128 行列を巡回すると down は
2.6%、gate/up は 5.3% 時間が増えた。新方式は比較テスト内に限定する。
AMD の実モデル生成速度はこの測定から推定しない。

### 2個目の棄却後に確信度の高いペアを再試行する

M1 Pro 6スレッド、UD-Q6_K、貪欲生成64 ID。df7dde0 に一時的な変更を加えた。
A は履歴制御あり、最大5候補、先頭40%、延長75%、保持55%、深い位置75%、
履歴を超える延長90%・保持85%、候補32,768行。B は2個目を外して履歴上限が
1個の間も、現在の先頭が95%以上なら2個目を採点し、その条件付き確率が
90%以上なら2個まで検証。両方を1回ずつ暖機して ABBA。各入力の全6回で
標準版の64 IDと一致した。速度は先頭を除く63 IDで測定。

|入力|採択 A / B|生成 tok/s ABBA|decode major fault ABBA|
|---|---|---|---|
|story|31 / 31|17.828 / 17.355 / 16.661 / 15.822|0 / 0 / 0 / 0|
|variable|52 / 52|22.611 / 28.075 / 20.974 / 28.977|259 / 3 / 1775 / 157|

story では B の下書き採点が32,784行増えたが、実際に検証する位置数も
採択数も変わらなかった。variable は全候補が採択されて再試行なし。
両入力とも速度差を再試行の効果と判断できず、この制御は採用しなかった。

`QROX_PROFILE_MTP_WIDTH=1 bash benches/mtp_chain.sh "$model" "$prompt" "$ref"`
または保存した単独生成ログに
`awk -v by_width=1 -f benches/mtp_outcomes.awk "$log"` を使うと、パディングを
除いた検証位置数と採択結果を組み合わせて集計できる。live はボーナスを含む。
story の A の測定2回で、検証したバッチの合計6577msのうち、全採択した
2位置が3639ms（55.3%）、全幅の復元合計が18.6ms（0.28%）。
先頭で外れた4回/試行はいずれも2位置。通常生成に戻した4回/試行は
この集計に含まない。AMDの実測値は未取得。

### 2・3位置の畳み込みバッファ

`QROX_GDN_INPUT_PAIR=1 QROX_GDN_REUSE_CONV=1` で、各ワーカーが
最大3行（96 KiB）のQKV作業領域を保持する。履歴や復元用の射影は共有しない。
M1 Pro、実モデルUD-Q6_K、story 9入力・64出力、6スレッド、下書き上限5、
chain gateとprobe（90/85）、先頭40%、prefix 75%、keep 55/75%、
REUSE_PAIR・BORROW_Z有効。Aは再利用なし、Bはあり。
BAを予熱として除外し、ABBA BAABの各4回の中央値を比較した。

| 条件 | 2・3位置の畳み込み合計 ms | decodeに対する割合 | 単独 tok/s（範囲） |
|---|---:|---:|---:|
| A | 59.64 | 1.85% | 19.21（16.87–26.71） |
| B | 43.21 | 1.68% | 24.54（18.20–26.35） |

10回とも標準greedyと全ID一致。31回のMTPで位置別採択数は23/7/1/0/0。
Bでは1770行中1767行の再確保と初期化を省いた。予熱後のdecodeの
major faultは全試行ゼロ。ただし隣接ペアの生成速度はBが2勝2敗で、
対象区間の比率も小さい。全体の中央値差を再利用の効果とは判断できず、
既定は無効。c8aの実測は未取得。

### 2位置のうち片方だけで選択されたExpertのタスク数

M1 Proで前節と同じstoryを使用。畳み込みバッファ再利用は無効。
実モデルの2位置検証は19回、40層で760回。各位置が別々に重みを
読む場合の30.02 GBに対し、同一Expertをまとめると22.36 GB。
内訳は片方だけで選択されたExpertが14.70 GB、両方で選択されたものが
7.66 GB。行列サイズからの集計で、物理的なDRAM転送量ではない。

片方だけのExpertについて、Aは従来の4分割、Bはgate/upを同じ256行の
ブロックごとに1つのタスクにまとめ、downも1024行ずつ2分割した。
ABBA BAABとその逆順を各2回の予熱後に実行。予熱を含む全20試行で
標準版64 IDと一致し、採択数も23/7/1/0/0で一致。
隣接する両試行のdecodeでmajor faultがゼロだった5組のB/A中央値。

| 指標 | 比率 | Bが速かった組 |
|---|---:|---:|
| 2位置のExpert配分から完了までの時間 | 0.985 | 3/5 |
| 3位置の同区間（変更対象外） | 0.975 | 3/5 |
| 単独生成 tok/s | 0.985 | 2/5 |

対象外の3位置でも同程度の時間差があり、単独生成の改善は確認できない。

合成Q5/Q6で同じ6スレッドの `profile_half_single` を実行。
共有するExpertが0/4/8個の順に、初回のA時間/B時間は0.810/0.983/0.987、
その後5回の中央値は1.051/1.005/0.999。8個共有なら両経路の処理は同一。
実モデルの共有率に近い4個でほぼ差がなく、2分割はテスト専用にした。
c8aでの計測は未実施。

```sh
RAYON_NUM_THREADS=6 cargo test --release --locked --bin qrox profile_half_single -- --ignored --nocapture
```

### 低確率の3候補目を4候補目で再判定する実験

M1 Pro、6スレッド、Q6、story、greedy 64出力。MTP最大5、coarse 2 bit
32768行、first/extend/keep/deep=40/75/55/75%、chain gateとprobe
（90/85%）を使用。2候補の累積確率が95%以上で、3候補の累積が
20%以上75%未満なら、履歴上の上限が2の場合を除き4候補目を追加で計算。
条件付き確率が95%以上なら3・4候補を本体で検証し、未満なら両方を捨てる。
5候補目にも同じ95%を要求した。閾値の選定にもstoryを使用。

Aは従来、Bは試作。BAでウォームアップ後、ABBA BAABの各4回の中央値。
全回で基準の64 IDと一致。時間はMTPログの区間ごとに集計した。

| 指標 | A | B |
| --- | ---: | ---: |
| MTP呼び出し | 31 | 29 |
| 検証ごとに重複を除いたExpert重みの推計合計 GB | 34.518 | 33.173 |
| うち破棄分 GB | 1.851 | 1.851 |
| 下書き ms | 156.67 | 154.74 |
| 本体検証 ms | 2639.94 | 2984.20 |
| logits ms | 237.53 | 242.87 |
| 復元 ms | 9.33 | 8.20 |
| 単独生成 tok/s | 17.98 | 16.51 |

Bが速いのは隣接4組中1組。Aの2回でdecode中のmajor faultが1件と5件。
両側とも0件の2組でもBは遅かった。重みの推計は実メモリ帯域の測定値ではない。
実行時間のばらつきも大きく、試作は採用しなかった。AMDは未測定。

`benches/mtp_shadow.sh` の `weak_third_all_starts` は、履歴制限をかけず
重複を含む全開始位置を調べる。probesは4候補目の計算回数、
extra_hitsは条件を通過して追加の一致が0/1/2個だった位置数。5候補目は数えない。
保存済みのstory 79位置では95%で4回中3回通過、内訳は[1,0,2]。
bakery、ja、variableの各63位置では該当なし。実際に生成で訪れる回数とは異なる。

対照のvariableも同じ10回で基準64 IDと一致。A/Bとも呼び出し11回、
重み推計30.799 GB。major faultが多く、この入力の速度差は判断に使わなかった。

### 4・5位置のGDN射影でQ8入力のスケール変換を共有

`QROX_PACK_LONG=1` はGDNの4・5位置用に入力の値とf32スケールを
ブロック順にまとめ、全ワーカーに渡す。重みは元のQ8_0のまま、出力は
2行ずつ計算する。既定はオフ。2・3位置の `QROX_PACK_PREFIX` と独立。
GDNのprefix処理を有効にするので、比較時は両経路で `gdn_prefix=true` を確認する。
Zen 5向けに生成した5位置の内側ループでは、重み1ブロックあたり
`vcvtph2ps` が6回から1回になる。入力を詰める費用は別途発生する。
AVX-512 VNNI/VL向けにクロスチェック済み。AMDの実行時間は未測定。

M1 Pro、4スレッドのGDN第1層。実モデルの重みと合成入力を使用。
A/Bを交互に実行し、5回のウォームアップ後21回の中央値を取り、
別プロセスで5回繰り返した中央値を示す。状態確定を含む。
通常は確定位置数を1から全位置まで循環、初回棄却は常に1位置のみ確定。
各回とも変更対象の射影は2回。有効列の出力・再帰状態・履歴が
ビット単位で一致した。負荷の変動が大きく、一部では悪化した。

| direct | 位置 | 通常 A→B µs | Bが速い回数 | 初回棄却 A→B µs | Bが速い回数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| false | 4 | 4471→3172 | 5/5 | 5097→4599 | 4/5 |
| false | 5 | 5409→6039 | 3/5 | 5644→4874 | 5/5 |
| true | 4 | 6122→3731 | 4/5 | 4449→3611 | 4/5 |
| true | 5 | 5495→4912 | 4/5 | 6423→4734 | 4/5 |

```sh
# 初回棄却は QROX_SCAN_REJECT=1 を追加
for i in 1 2 3 4 5; do
  RAYON_NUM_THREADS=4 QROX_FIRST_SHARD="$model" QROX_COMPARE_PACK_LONG=1 QROX_SCAN_COMMIT=1 \
    cargo test --release --locked --bin qrox profile_live_gdn -- --ignored --nocapture
done
```

実モデル単独生成では、最初のB/A両方で標準greedyの64 IDが一致。
Bで5位置の射影720回、4位置は0回。decodeのmajor faultが
696503 / 673113回に達したため2回完了後に中止。速度比較から除外した。
これは数字の反復を含む入力で、自由生成における採択率の評価には使えない。

```sh
p=profiles/m1-qwen4/variable
QROX_THREADS=6 QROX_QSA_FLASH_INPUTS=1 QROX_Q8_EVEN=1 QROX_Q8_TASKS=8 \
  QROX_DRAFT_HEAD_COLUMNS=1 bash benches/mtp_pack_long.sh "$model" "$p.ids" "$p-q6-greedy.ids"
```

### 検証位置数ごとのGDN畳み込みと入力の転置

M1 Pro、4スレッド。A は6列分のバッファを用意し、有効列だけ畳み込む。
B は有効列だけ用意する。2・3列は既存の QROX_GDN_INPUT_PAIR、
4・5列への拡張はテスト限定。通常ビルドの再利用バッファは3列のまま。

合成射影を使い、入力準備・畳み込み・解放を計測。A/B順を毎回反転し、
12回の暖機後100回の中央値を7プロセスで測定。表はその中央値（µs）。
window は履歴をレジスタに保持して全位置を順に計算する設定。

|位置|window off A→B|Bが速い回数|window on A→B|Bが速い回数|
|---:|---:|---:|---:|---:|
|2|69.6→61.1|7/7|66.1→57.5|7/7|
|3|93.0→71.3|6/7|93.8→85.7|6/7|
|4|117.3→120.9|3/7|106.4→109.5|5/7|
|5|137.6→131.3|7/7|136.9→135.8|5/7|

実モデル第1層の重みと合成入力で、射影・状態更新・確定も含めて比較。
両側とも有効列だけ射影し、direct の B はゲートを元の列から読む。
各プロセスで暖機5回後21回、5プロセスの中央値（µs）。他ビルドの負荷あり。
有効列の出力、確定後の状態・履歴はビット単位で一致した。

|direct|位置|確定位置数を循環 A→B|初回棄却 A→B|
|---|---:|---:|---:|
|false|4|4287→4437|4527→4171|
|false|5|3623→3871|4803→5814|
|true|4|3982→4560|4801→4221|
|true|5|5862→6026|4526→5415|

4・5列で層全体の改善が安定しないため、生成経路には追加しない。
この測定からAMDの生成速度や標準版との倍率は算出できない。

```sh
cargo test --locked --release --bin qrox profile_live_convolution -- --ignored --nocapture
# 初回棄却の測定は QROX_SCAN_REJECT=1 を追加
QROX_FIRST_SHARD="$model" QROX_COMPARE_CONV_LONG=1 QROX_SCAN_COMMIT=1 \
  cargo test --locked --release --bin qrox profile_live_gdn -- --ignored --nocapture
```

### MTPの上位128件を並列で絞り込む

`QROX_MTP_TREE_TOPK=1` で確信度を使う下書き探索に限り、各区間の上位128件を
二分木の各段で128件に絞る。2ビットの近似スコアが同じ場合は語彙IDの小さい順。
比較対象は区間ごとの候補を最後にまとめて絞る既存処理。両方とも追加語彙を
同時走査し、最後の128件を同じQ8で再採点する。

M1 ProでQ6版の実際の出力重みから行を抜き出して合成クエリとした。
各条件260件で順番を毎回反転し、先頭4件を除いたp50を3試行で集計。
全件で順位と確信度が一致した。表は3試行の中央値（µs、既存→並列）。

| Rayonスレッド | 履歴を追加 | 飛び飛びの語彙を追加 |
|---:|---:|---:|
|4|571→569|345→345|
|8|811→848|468→465|
|32|974→855|559→501|

32スレッドはMacの物理コア数を超える。スレッド数間の比較からAMDの性能は推定できない。

[AMD EPYC 9V74、4スレッドの公開測定](https://github.com/bokuweb/qrox/actions/runs/53239129505)
では重みも合成した。履歴ありで685→675 µs、追加語彙ありで274→270 µs。
各条件3回とも短縮したが差は約1.5%であり、既定はオフのまま。
別の1試行で既存の `QROX_MTP_JOINT_SCAN=1` 単独の効果は追加語彙ありで381→284 µs。
いずれも下書きの語彙探索のみで、c8aでの実モデル生成や採択率は測っていない。

```sh
# 実際の出力重みを使う場合は QROX_Q8_OUTPUT を指定
QROX_COMPARE_TREE_TOPK=1 RAYON_NUM_THREADS=4 cargo test --release --locked --bin qrox \
  -- --ignored --nocapture --test-threads=1 profile_history_window profile_sparse_window
```

### 観測済みの検証区間を選び直した場合の本体読み出し量

M1 ProのUD-Q6_K実モデルログで、storyとvariableを各34回（6+6+6+6+10）。
同一入力で下書きの停止・延長条件を変えた試行を集め、greedy 64 IDの完全一致を確認した。
末尾が欠けたログを含む2系列は両入力で除外。先頭のprefill出力を除く63位置を対象にした。
ログに入力IDはないため同一入力の選別は呼び出し側で行い、解析側で入力長も照合する。

同じ開始位置で実際に検証した区間だけを選び、採択後の位置へ移る。
どの位置でも通常の1ステップに戻れる。区間ごとに固定重みと全検証位置のExpertの和集合を課金し、
合計バイト数が最小の経路を動的計画法で求めた。履歴の異なる試行をまたぎ、結果を知った上で選ぶため
実行可能な制御方針ではない。表は十進GBと本体呼び出し回数。幅は現在位置を含む。

| 使用可能な最大幅 | story GB / 回 | variable GB / 回 |
| ---: | ---: | ---: |
| 1 | 210.882 / 63 | 210.882 / 63 |
| 2 | 166.409 / 48 | 210.882 / 63 |
| 3 | 127.762 / 35 | 205.204 / 61 |
| 4 | 118.587 / 32 | 205.204 / 61 |
| 5 | 115.357 / 31 | 205.204 / 61 |
| 6 | 112.127 / 30 | 58.929 / 11 |

長い区間を途中で切った場合は推定しない。variableは幅6の記録に偏るため、
幅5で実行した場合の速度はこの表から分からない。各入力1例での診断に限る。

単一試行の最小値は113.840 / 58.929 GB。選び直しによる削減は1.50% / 0%。
さらに棄却位置だけが使ったExpertを無料にしても111.989 / 58.929 GBで、
通常の4分の1（52.720 GB）には届かない。これには未観測の候補や長い転記は含まれない。
下書き、KV、キャッシュ、演算時間を含まない論理量であり、DRAM実測や速度の上限ではない。
実際、storyで113.840 GBの試作は上記の通り17.98から16.51 tok/sに低下した。

同一入力の完全なログを用意して次のように集計する。ログ自体はローカルに保存した。

```sh
QROX_TARGET_SHARDS="$shard1:$shard2" \
QROX_MTP_REFERENCE=profiles/m1-qwen4/story-q6-greedy.ids \
QROX_MTP_READ_LOGS="$log1:$log2" \
cargo test --locked --bin qrox profile_observed_paths -- --ignored --nocapture
```

### EPYCでの短い検証区間のQ8出力投影

AVX-512 VNNIのPanel16で4096入力（128ブロック）、3・4列に限り、
8個の部分和を4行まとめて縮約する。3列は余分な列を並べ替え、12要素だけを
マスク付きで書き込む。2048入力の3列は最初の試行で1882→2035 µsに
退行したため従来のまま。2・5・6列や非パネル経路の設定は変更しない。

下表は公開CIの合成Q8重み、1スレッド、2048出力行、各20回の中央値を3組。
単位はµs、各組で新旧を交互に計測。9V45では試作、9V74では採用後の
score_prefixを従来版と比較し、全出力のビット一致を検査した。
9V74ではさらに元の行配列のmatvec_prefixとも2〜5列で照合した。

| CPU | 列数 | 従来→変更後 1 | 2 | 3 |
| --- | ---: | ---: | ---: | ---: |
| [9V45](https://github.com/bokuweb/qrox/actions/runs/53241200175) | 3 | 232.7→216.0 | 232.9→215.0 | 239.7→217.9 |
| 9V45 | 4 | 285.7→281.8 | 287.8→280.9 | 283.1→279.2 |
| [9V74](https://github.com/bokuweb/qrox/actions/runs/53241474919) | 3 | 352.1→349.9 | 350.8→340.7 | 346.2→342.4 |
| 9V74 | 4 | 453.0→448.5 | 453.4→449.9 | 458.7→451.5 |

GDNでは既存の短いパネル経路を選択した場合に適用する。
比較用スクリプトは benches/mtp_head_six.sh の gdn-short。
Macのstoryで観測した検証25回の一例では3列4回、4列1回のみ。
この回数は適用できる幅の例で、AMDでの実行回数や生成速度は未測定。

```sh
RUSTFLAGS="-C target-cpu=native" cargo test --locked --release --lib short_reductions -- --include-ignored --nocapture --test-threads=1
```

### MTPの共有Expertで2位置の縮約を使い分ける

QROX_SHARED_PANEL6=1 で2位置を処理する場合、gate/upは16行で入力とスケールを共有し、
downは8行ずつ既存のSIMD縮約を使う。既定のパネル有効化条件や重み形式は変更しない。
再現は AVX-512 VNNI で gh workflow run six.yml -f shared_pairs=true。
カーネルは単一スレッド、合成Q8重み、各8回の暖機後、順序を変えながら24回の中央値を
3組計測。1層は同じ配列を繰り返し、40層は各射影別に異なる重みを順に読む。
40層分のgate/upは約85 MiB、downは約42.5 MiB。実際の層間の他演算は含めない。

[EPYC 9V45の候補比較](https://github.com/bokuweb/qrox/actions/runs/53241972425/attempts/2)。
各列は3組の中央値（µs）。従来は8行ずつ計算し、最後に行ごとに縮約していた。
専用版は2列をまとめて縮約する。

| 射影 | 層 | 従来 | 8行版 | 16行版 | 採用 |
| --- | ---: | ---: | ---: | ---: | --- |
| gate/up | 1 | 31.10 | 30.49 | 26.87 | 16行 |
| gate/up | 40 | 3998.24 | 3890.01 | 3517.40 | 16行 |
| down | 1 | 16.18 | 14.32 | 13.32 | 8行 |
| down | 40 | 1738.40 | 1610.67 | 2583.23 | 8行 |

downを16行にすると40層で全3組とも47〜51%遅くなるため、1層でも40層でも短縮した
8行を選んだ。gate/upとdownは別々に計測しており、合計時間を生成速度に換算できない。

[最終構成のXeon 6973P-Cでの確認](https://github.com/bokuweb/qrox/actions/runs/53242254977)。
通常のscore_prefix呼び出しで40層のgate/upは5546→4740 µs、downは2195→2045 µs。
両CPUで全候補の行列出力を従来版とビット比較した。別途4スレッドのデバッグテストで
元の重みを解放後に2〜5列の共有Expert全体を計算し、再配置前と全出力がビット一致した。
EPYCでは候補比較時のテストは両射影が16行、最終構成のテストはXeon。
c8a.8xlargeの実モデル速度は未確認。

### 同じ候補数での分岐と単独生成の時間予算

「第2候補以降の枝でも下書きを続ける場合」の実モデル8入力を再生。
520位置の先頭順位は1位286、2位66、3位28、4〜128位86、圏外54。
入力を1件ずつ除外し、残る7件で本体呼び出し合計を最小にする木を選んだ。
各親の子は上位から順に採り、1〜5候補でそれぞれ1、2、5、14、42形状。
同数では先に列挙した形状を優先し、最初は1本の連鎖。
評価入力では採択数とボーナス1位置の分だけ先に進む。末尾は残り位置に
収まる深さに切り詰める。各列は8件合計、時間予算のみ1回平均。

|候補|連鎖の回数|選択後の回数|回数が減った入力|選択後の検証費用の試算 ms|158.40 tok/s に必要な全処理の予算 ms/回|
|---:|---:|---:|---:|---:|---:|
|0|520|520|0|22230.00|6.313|
|1|342|342|0|23628.66|9.599|
|2|303|303|0|27805.13|10.834|
|3|286|281|4|34112.83|11.683|
|4|282|266|5|38837.40|12.341|
|5|282|264|6|41890.70|12.435|

4候補では毎回、1位の3段と初段の2位が選ばれた。5候補でも平均1.970位置/回。
予算は520 ÷ 回数 ÷ 158.40 秒で、下書き・本体検証・復元をすべて含む。
一方、検証費用は以前のMacの直列処理の幅別時間だけを使用した。
分岐処理を無料としても全候補数で投機なしを上回る費用となり、既定動作は維持。
AMDでの実測速度や分岐実装の出力一致を示すものではない。

上記8件の標準出力を入力ごとに別ファイルに保存して再現する。

```sh
rustc --edition=2021 -O benches/mtp_shapes.rs -o build/mtp_shapes
QROX_TARGET_TPS=158.40 QROX_SHADOW_WIDTH_MS=42.75,69.56,92.89,123.19,149.47,162.20 \
  build/mtp_shapes traces/*.branch
```

### 確定トークンの通常生成時間と実際の検証時間を比較する

単独の `QROX_MTP_ADAPTIVE=1 QROX_MTP_DRAFT=5` に
`QROX_MTP_SINGLE_US` で同じ環境・入力条件の投機なしdecode 1トークン当たりの
マイクロ秒を渡す。未設定または0なら既存の採択数による制御。
下書き開始から本体検証と復元終了までを計時し、確定数×通常時間との差を累積する。
貯められる余裕は通常1トークン分。損失が1トークン分に達したら48位置、
回復前の再発は96位置、通常生成に戻る。全採択かつ損失のない回だけ深さを1増やす。
履歴による下書き延長とは併用しない。

実モデルの自由生成8件の順位記録と、JSON転記1件の連続一致数を別々に再生。
上記Macの幅別費用表を使用。各入力は深さ1から開始、次の位置は採択数+1だけ進める。
表は合計の試算で、各セルは本体回数 / 提案数 / 採択数 / 時間ms。
下書きと復元を無料とした場合と、下書き1個3ms、棄却1回1msの仮定を比較。
後者は感度分析用であり測定値ではない。

|入力と追加費用|既存の可変長|時間で制御|投機なし ms|
|---|---:|---:|---:|
|自由生成、無料|477 / 96 / 43 / 22892.47|489 / 75 / 31 / 22870.31|22230.00|
|自由生成、3msと1ms|477 / 96 / 43 / 23220.47|494 / 65 / 26 / 23041.90|22230.00|
|JSON、無料|13 / 50 / 50 / 1775.46|13 / 50 / 50 / 1775.46|2693.25|
|JSON、3msと1ms|13 / 50 / 50 / 1925.46|13 / 50 / 50 / 1925.46|2693.25|

前の分岐試験と同じ下書き4ms、復元1.5msでも再生した。
自由生成は既存23336.47ms、時間制御23120.90ms。8件中5件で短縮、1件同じ、2件延長。
1件の短縮237.36msが全体の差215.57msより大きく、入力に依存する。
JSONは両方1975.46ms。

自由生成では通常生成が最速。JSONで初めから深さ5なら追加費用なしで11回、1714.89ms。
同じ開始位置で下書きが変わらないと仮定した再生で、休止後の状態の変化や
文脈更新の費用は含まない。c8aの実測倍率には使えない。

```sh
rustc --edition=2021 -O benches/mtp_budget.rs -o build/mtp_budget
export QROX_WIDTH_US=42750,69560,92890,123190,149470,162200
export QROX_DRAFT_US=3000 QROX_RESTORE_US=1000
build/mtp_budget traces/*.branch
build/mtp_budget traces/variable.shadow
```

各入力は1生成分の `mtp_branch` または `mtp_shadow` の全位置。
mode 0〜5は固定深さ、6は時間で制御、7は既存の可変長。

動作確認は `bash benches/mtp_budget.sh`。Macで合成Q6/Q5、入力41、生成64、
4スレッド。休止を強制する1µsでは検証2回、休止2回。休止を避ける10000000µsでは
検証31回、休止0回。どちらも通常生成の全64 IDと一致。閾値は分岐確認用で速度比較には使わない。

### 本体の出力層で有力な1行を先にQ8で採点する

4または6ビットの表で得たスコアの下限が最大の行を選ぶ。上限がその下限に
届く候補が17行以上なら、この1行のQ8スコアを新しい下限に使う。
上限が下限と等しい行も残し、同点では元の小さいIDを優先する。
対象は `QROX_HEAD_COARSE` の厳密な4・6ビット経路。既定は引き続き無効。

訂正：この表の通常Q8と全走査への復帰は直列で動作した。候補選別はRayon 4スレッド。
同じプールでの比較は後述の5ビットの表を参照。

M1 Pro。Qwen4の実モデルから保存した出力層の
Q8_0重み（248,320行 × 2,048要素）と20列の入力を1列ずつ再生した。
表の作成時間は除外し、失敗後の休止を0回に固定した。各条件で全20列の
greedy IDを通常のQ8と照合した。変更前後を ABBA BAAB の順に別プロセスで
4回ずつ実行した中央値。生成全体やAMDでの速度は測っていない。

|経路|Q8全走査回数 / 20|追加のQ8採点行数|20列の合計 ms|
|---|---:|---:|---:|
|通常Q8 変更前|20|0|396.95|
|4ビット 変更前|20|0|855.93|
|6ビット 変更前|0|659|826.19|
|通常Q8 変更後|20|0|384.89|
|4ビット 変更後|10|573|655.62|
|6ビット 変更後|0|86|672.66|

全条件でIDは20/20一致。4ビットは全走査への復帰が半減しても、
論理読み出し量は通常の約103%（1156/2176 + 10/20 + 573/(20 × 248320)）。
6ビットは再採点が87%減ったが、毎列の表だけで414,197,760バイトあり、
追加で削減できた量は1列平均約62 KB。6ビット変更後は535〜1422 msと
変動が大きく、変更前との差を安定した速度向上とは判断できない。
どちらも通常のQ8より遅く、標準経路には採用しない。

再生にはヘッダーなしのQ8_0重みと同形式の入力を使う。

```sh
RAYON_NUM_THREADS=4 QROX_Q8_OUTPUT="$head_q8" QROX_Q8_INPUTS="$inputs_q8" \
  cargo test --locked --release --bin qrox profile_exact_head_replay -- --ignored --nocapture
```

### 残差ゲートの活性化を32要素ごとにQ8へ渡す

既存のEPYC 9V74・4スレッドの2位置検証ログ（67回、111位置確定）では、
ルーティングされたExpertを別々に読むと105,873,670,144バイト、
検証内でまとめると104,504,672,256バイト。重複は1.29%で、
この差はすでに集約済み。実際のDRAM転送量ではない。
同じ試行で残差ミキサーはGDN 825.19 ms、QSA 276.33 msだった。

融合ゲートで低次元射影を列ごとに256要素ずつ転置して保存する代わりに、
32要素ずつSiLUを適用し、従来の量子化関数に渡す。1回あたり
位置数×1024バイトの中間配列を省き、1・6位置では量子化後の配列も
固定長にした。ゲートを融合しない経路や有効化の条件は変更していない。

M1 Pro、4スレッド、UD-Q6_Kの第1層の実重みと合成入力。
変更前後をABBA BAABの順で2周。プロセス内中央値を各8回集計した中央値。
ゲートを含むミキサー全体の時間で、単位はµs。勝数は対応する8組で
変更後の時間が短かった回数。

|位置数|変更前|変更後|勝数|
|---|---:|---:|---:|
|1|130.93|130.04|6|
|2|249.68|248.80|6|
|2 直接書き込み|245.58|245.87|5|
|6 通常レイアウト|659.55|657.23|3|

全条件で差は1%未満。中間配列は削減できたが安定した高速化は確認できない。
1〜6位置で従来の中間配列から作ったQ8ブロックとバイト単位で一致した。
AMDの変更後の速度や実モデルの生成速度は未測定。

```sh
QROX_FIRST_SHARD="$shard1" cargo test --release --locked --bin qrox -- \
  --ignored --nocapture --exact linear::profile_hc_gate linear::profile_direct_gate2 \
  linear::profile_hc6 --test-threads=1
```

### Q6 MTP の検証幅を期待節約時間で選ぶ

Mac の全語彙 shadow ログを再生。自由生成5件331位置とJSON転記1件63位置。
各段までの累積確率の和に通常生成の時間を掛け、検証の追加時間と
棄却確率に応じた復元時間を引いて、最も有利な長さを選ぶ。
以降の累積確率が全く下がらなくても追加の下書き時間を回収できないところで止める。
既に採点した分は検証を見送っても課金する。実際の一致数は幅を決めた後だけ参照する。
各入力で通常生成に対する累積損失が予算以上になったら、残りは通常生成とする。
予算の単位は通常生成1個分で、最後の試行は超過しうる。

```sh
rustc --edition=2021 -O benches/mtp_shadow.rs -o build/mtp_shadow
export QROX_SHADOW_WIDTH_MS=42.75,69.56,92.89,123.19,149.47,162.20
export QROX_SHADOW_COST_MS=3,1
for thresholds in 40,75,55 80,90,80; do
  QROX_SHADOW_REPLAY=$thresholds build/mtp_shadow < "$trace" |
    grep -E '^(surplus_budget|tail_cap=|simulated_cap=5 )'
done
```

入力ごとに実行して所要時間を合計した推定値（ms）。下書き1段3ms、復元1回1msは仮定。
固定閾値は先頭、延長、維持の順で、深い段にも同じ維持閾値を使った。

| 入力 | 通常 | 40/75/55 | 80/90/80 | 予算なしで継続 | 予算0.5 | 予算1 |
|---|---:|---:|---:|---:|---:|---:|
| 自由生成 | 14150.25 | 15524.78 | 14242.96 | 15020.06 | 14303.67 | 14188.73 |
| 転記 | 2693.25 | 1870.89 | 1870.89 | 1870.89 | 1870.89 | 1870.89 |

下書きと復元を無料にすると自由生成の予算1は13557.30ms、6msと2msなら14377.78ms。
3msと1msの予算1で通常生成に勝つのは5件中1件。実行時の既定動作は変更しない。

自由生成で下書きと復元が無料、事後に最適な幅を選べても約11607ms（1.22倍）。
さらに全候補が正解でも9011ms（1.57倍）。この幅別費用では6位置を常に
一括確定できても、4倍には検証と下書きの合計を64.125ms以下にする必要がある。
現状の検証だけで162.20ms。幅別の時間を固定し、休止で同じ位置の下書きが
変化しないと仮定した診断で、AMD実測やllama.cppとの比較には使えない。

### GDNの検証用QKVZ領域を幅4〜6でも再利用

`QROX_GDN_INPUT_PAIR=1 QROX_GDN_REUSE_PAIR=1` の単一系列・時間方向の検証で、
2〜3位置に加えて4〜6位置でも、検証が1タイルなら確定後に作業領域を保持する。
既定では無効。1層あたり12288行×6列×4バイト（288 KiB）、30層で最大8.44 MiBを
次の検証まで保持する。既に短い幅で保持しているときは同じ領域を使う。
同じ領域を再びゼロ初期化する処理も不要になる。重みの読み出し量は変わらない。

M1 Pro、4スレッド、UD-Q6_Kの第0層、合成入力。各幅で新旧交互に26回、
先頭5回を除く中央値を取り、9試行の中央値を比較。単位はµs、commitを含む。
右端は各方式で再利用の方が速かった試行数。2〜3位置は既存機能の対照。

| 位置 | direct=false 新規→再利用 | direct=true 新規→再利用 | 短縮回数 false / true |
|---:|---:|---:|---:|
|2|1075→999|1242→1226|6 / 3|
|3|1525→1413|1436→1368|5 / 7|
|4|1989→1861|2043→1969|6 / 5|
|5|2094→2123|2156→2101|5 / 4|
|6|2872→2718|2715→2694|6 / 5|

作業領域のアドレス再利用を確認。確定数を1〜幅で変化させた場合と、
常に1位置だけ確定する別試行で、全有効出力・再帰状態・畳み込み履歴が
ビット単位で一致。幅5で中央値が悪化する場合もあり、安定した速度向上とは判断できない。
AMDやモデル全体での生成速度は未測定。

```sh
export QROX_FIRST_SHARD="$shard1" QROX_COMPARE_REUSE_TILE=1 QROX_SCAN_COMMIT=1
cargo test --release --locked --bin qrox -- --ignored --nocapture profile_live_gdn
QROX_SCAN_REJECT=1 cargo test --release --locked --bin qrox -- --ignored --nocapture profile_live_gdn
```

### 前回の確定位置と棄却位置から次のExpertを予測する

UD-Q6_K の実モデルログを Rust で再生した。自由生成8件の連続した検証304組のうち、
前回の検証で棄却があったのは140組。JSON転記1件は10組とも全採択。
各ファイルの先頭の生成だけを使い、入力処理、初回の検証、単独の末尾を評価から除外した。
同一層で前回最後に確定した位置をAとし、最初に棄却された位置をBとする。
全採択ならAのひとつ前をBとする。A、Bは次のルーティングより前に確定している。
順位はAでの選択順。下表は各Expertの重みサイズで加重した割合。

| 入力 | 予測に使うExpert | 的中率 | 次の検証のExpert読み出しをカバー | 外れによる追加量 |
|---|---|---:|---:|---:|
| 自由生成 | Aの全8件 | 62.36% | 41.42% | 25.00% |
| 自由生成 | AとBの共通分 | 80.89% | 29.27% | 6.92% |
| 自由生成 | Aの上位4件でBにもある | 87.70% | 20.17% | 2.83% |
| 自由生成 | Aの上位2件でBにもある | 91.25% | 11.54% | 1.11% |
| 自由生成 | Aの先頭でBにもある | 92.83% | 6.13% | 0.47% |
| JSON転記 | Aの上位2件でBにもある | 81.69% | 2.75% | 0.62% |

次の検証のいずれかの位置で同じ層の予測先が使われれば的中。
後ろ2列の分母は次の検証で同じ層の重複をまとめたExpert量。
自由生成の上位2件では予測45.740 GB、次の先頭で使用39.664 GB、
全位置で使用41.737 GB、入力別の的中率83.84〜96.66%。
毎回固定行列を2,557,231,104バイト読むと仮定すると、的中分は
41.737 / (361.601 + 304 × 2.55723) = 3.66%。
先読みは読み出し時刻を変えるだけで、この量の転送自体は必要になる。
CPUキャッシュの滞留、競合、実効帯域や生成速度は未測定。実行経路の変更はなし。

```sh
# 単独のMTP生成で QROX_TRACE_ROUTE_IDS=1 QROX_TRACE_SCALAR_ROUTES=1
# QROX_PROFILE_MTP_EXPERTS=1 を有効化。入力依存の記録はローカルに限定する。
rustc --edition 2021 --test benches/mtp_prefetch.rs -o build/test_prefetch
build/test_prefetch
rustc --edition 2021 -O benches/mtp_prefetch.rs -o build/mtp_prefetch
build/mtp_prefetch "$trace_dir"/*.routes
```

### 本体出力層の5ビット候補絞り込み

`QROX_HEAD_COARSE=5` は16行分の下位4ビットに上位1ビットの面を加え、
刻み8で近似したスコアと誤差上限を計算する。勝つ可能性が残る行だけ元の
Q8_0で採点する。既定は無効。元の重みを保持するため追加メモリが必要。

訂正：初回は通常Q8がプール外で直列になっていたため、以下の表を再測定値に更新した。
M1 Pro、全経路で同じRayon 4スレッドのプールを使用。Q6実モデルのQ8_0出力層と保存済み20列を
1列ずつ再生。表の構築を除き、全走査後の休止を無効化した。
別プロセス5回、各回は表の順に測定。全方式で全20列のgreedy IDが一致。

|方式|追加表 MiB|Q8全走査回数|追加Q8行|20列の中央値 ms|最小〜最大 ms|
|---|---:|---:|---:|---:|---:|
|通常Q8|0|20|0|195.2|135〜268|
|4ビット|273.8|10|573|464.1|309〜769|
|5ビット|334.4|0|6888|523.7|297〜617|
|6ビット|395.0|0|86|428.7|343〜657|

5ビットの表と再採点の重みの合計は通常の約65%。
計算式は (1412 × 248320 × 20 + 2176 × 6888) / (540344320 × 20)。
実際のDRAM転送量は未測定。Macでは展開処理込みの中央値が通常Q8を上回り、
各方式のばらつきも大きい。AMDのVNNI経路はznver5向けのコンパイル確認のみ。
生成全体の速度はこの試験から推定しない。

```sh
RAYON_NUM_THREADS=4 QROX_Q8_OUTPUT="$weights" QROX_Q8_INPUTS="$inputs" \
  cargo test --locked --release --bin qrox profile_exact_head_replay -- --ignored --nocapture
```

### 先に棄却位置が分かる場合の出力層

`QROX_MTP_REJECT_HEAD=1 QROX_MTP_COMPACT_REJECT=1` で、先頭の誤りを
訂正する列まで残し、残りが2〜5列なら有効な列だけの連続バッファを使う。
入力のスケールはワーカー間で共有する。幅2048のQ8_0に限定し、
1列は従来の専用処理、全列を使う間は通常の検証処理を使う。既定は無効。

M1 Pro、Rayon 4スレッド。Q6の保存済み出力層と先頭6列を使用。
棄却位置は人工的に指定した。正解IDの次のIDを誤った下書きとして渡し、
正解IDをヒントに含めた。走査前に棄却が確定する最良条件。
全方式で訂正位置までのIDが一致し、打ち切り時は後続IDが0で省略数も一致。
各プロセスで順序を交互に反転、暖機2回後に6回の中央値を取得。
表は3プロセスの中央値（ms）。最後の列は各プロセス内の従来時間÷圧縮時間。

|残す列数|全6列|従来の打ち切り|打ち切り＋圧縮|倍率の範囲|
|---:|---:|---:|---:|---:|
|1|16.90|6.52|6.79|0.92〜0.99|
|2|20.14|9.10|7.93|0.95〜1.23|
|3|21.83|14.02|11.73|1.03〜1.20|
|4|20.32|18.16|13.65|1.33〜1.75|
|5|24.48|18.02|16.73|1.08〜1.58|
|6|20.64|18.80|19.12|0.96〜1.06|

3〜5列では各回とも短縮した。全列を計算する条件でも時間が揺れており、
実際の下書き採択率、ヒント取得時間、途中で棄却が分かる場合の効果、
AMDの生成速度は測っていない。

```sh
RAYON_NUM_THREADS=4 QROX_Q8_OUTPUT="$weights" QROX_Q8_INPUTS="$inputs" \
  cargo test --locked --release --bin qrox profile_live_reject -- --ignored --nocapture
```

### 実生成中の棄却とExpert処理の比較

M1 Pro、4スレッド、Q6、story 9入力・64出力、各1回。両方とも標準版のgreedy IDと64/64一致。
QROX_PROFILE_REJECT=1 は同じ下書きに対して全行走査、通常の早期棄却、残った列をまとめる早期棄却を
同一スレッドプールで計測する。全6通りの順序を巡回し、採用位置と最初の不一致位置までのIDを検査する。
今回の候補ヒント数はゼロ。通常生成での既定値は変更していない。

| prefix/keep | 採択/下書き | 検証回数 | Expertルート数 | Expert処理 | 下書き | 復元 |
|---|---:|---:|---:|---:|---:|---:|
| 0/0 固定最大5 | 37/128 | 26 | 49,280 | 33.45秒 | 2.86秒 | 185ms |
| 95/80 動的 | 29/38 | 33 | 22,720 | 22.24秒 | 1.68秒 | 28ms |

固定時は省略可能な22,597,120行中、通常棄却で22,189,056行、列をまとめると22,063,872行を省略。
動的制御時は2,234,880行中それぞれ1,914,112行と2,066,944行を省略したが、累積時間は386msと406ms。
列をまとめる経路の常時有効化は見送る。動的制御では本体検証32.61秒のうち22.24秒をExpert処理が占めた。
出力層を3回実行し、ページフォルトも約131万回と約76万回で異なるため、通常生成の速度比較には使えない。

```sh
QROX_THREADS=4 benches/mtp_reject_live.sh "$model" profiles/m1-qwen4/story.ids profiles/m1-qwen4/story-q6-greedy.ids
```

### 2位置の検証でgateとupを同じワーカーにまとめる試験

前節の動的制御では33回中28回が2位置の検証だった。共有Expertはすでに
2位置の重みを一緒に読んでいる。そこでdownを共通キューに積む flat_two について、
ワーカーに別の仕事が残る間だけgateとupを逐次計算し、タスク分割を減らした。
M1 Proで合成Q5_K/Q6_K重み128組を巡回。各設定で4回暖機後32回、実行順を交替。
全出力のビット一致を検査し、基準時間の中央値を変更後の中央値で割った。
下表は2、4、6スレッドを変えながら3巡したときの各倍率の中央値。

| スレッド | 共有0/8 | 共有4/8 | 共有8/8 |
|---:|---:|---:|---:|
| 2 | 1.022 | 0.980 | 0.978 |
| 4 | 0.924 | 1.033 | 0.617 |
| 6 | 1.183 | 0.880 | 1.219 |

4スレッド・共有8個は0.568〜1.268倍と変動も大きい。安定した短縮は確認できず、
試験経路はテストビルドに限定した。AMD実機および実モデルの生成速度は未測定。

```sh
for n in 4 6 2 4 6 2 4 6 2; do
  RAYON_NUM_THREADS=$n cargo test --locked --release --bin qrox profile_busy_flat_two -- --ignored --nocapture
done
```

### 先頭候補の予測誤差で下書き長を調整する試験

`QROX_MTP_CALIBRATE=1` は生成ごとに直近8回の先頭候補の確信度から
実際の一致（1 または 0）を引き、合計を12で割って各しきい値に加える。
下書きを見送った場合も通常生成で答えが判明してから更新する。
0 と 1 の固定設定は動かさない。既定はオフ。

全語彙の自由生成ログ5件を先頭70%、延長80%、保持70%で再生。
各経路が訪れた位置で、検証して捨てた列は41→21、見送った一致候補は113→124。
後者は複数位置で重複し得る。幅1〜6の費用を42.75,69.56,92.89,123.19,149.47,162.20 ms、
下書きと復元を3,1 msとした推定合計は14.60→14.11秒。JSON転記1件は両方1.87秒。
これは実行時間の実測ではない。以下は2ビットの下書き候補選択で実モデルを測る手順。

```sh
for p in story bakery; do
  QROX_POLICY_ORDER=ABBA QROX_THREADS=4 QROX_COMPARE_CALIBRATE=1 \
  QROX_MTP_LIVE_RUN=1 QROX_Q8_EVEN=1 bash benches/mtp_policy.sh "$model" \
    profiles/m1-qwen4/$p.ids profiles/m1-qwen4/$p-q6-greedy.ids 70,80,70
done
```

M1 Pro、単独生成。Aが固定、Bが補正。story は全4回とも標準版の64 IDに一致。
採択は26→25、検証呼び出しは36→37、先頭の見送りは12→14。
生成速度は実行順で3.022、10.699、9.986、11.244 tok/s。
初回を含め変動が大きく、実効速度の改善は確認できない。
bakery は最初のAで標準版の6個目と一致せず比較から除いた。
従来から分岐する入力で、今回の補正による変化は判定できない。

### 2位置検証でExpertの中間値を256要素ごとに並列化

既存の flat_two は各Expert内で gate/up と前半/後半に分けて Rayon の join を使う。
試作は Expert 数の2倍の作業に分け、各作業内で gate と up の同じ256行を順に処理した。
2位置が使うExpertは両方の入力を同時に計算する。中間値の並べ直しを計測に含め、
down は共通の4分割。試作を選ぶ経路はテストビルドに限定した。

M1 Pro、合成Q5_K/Q6_K重み128組を16組ずつ巡回。各試行で4回暖機後、
実行順を交替して32回計測し、既存時間の中央値を試作時間の中央値で割った。
下表は各条件9試行での倍率の中央値。毎回、両方式の全出力が有限かつビット一致した。

| スレッド | 共有0/8 | 共有4/8 | 共有8/8 |
|---:|---:|---:|---:|
| 2 | 0.982 | 1.009 | 0.993 |
| 4 | 0.994 | 1.033 | 1.011 |
| 6 | 0.986 | 1.027 | 0.978 |

共有4個で中央値はわずかに上がったが、4スレッドでは0.882〜1.190倍に分布し、
全9条件で1倍をまたいだ。通常経路には採用しない。AMDでの実行と生成速度は未測定。

```sh
for trial in 1 2 3; do
  for n in 2 4 6 6 2 4 4 6 2; do
    RAYON_NUM_THREADS=$n cargo test --locked --release --bin qrox profile_half_queue -- --ignored --nocapture
  done
done
```

### 転記で延長できる範囲と下書き各段の順位の影響

M1 Pro で保存した Q6 の全語彙 MTP 記録を再解析。qrox 内部の生成列であり、
一部は標準版と異なる。速度測定や標準版との一致試験には使えない。

自由生成5件（bakery、library、moon、river、story）の331位置について、
正解と最適な検証幅を事前に知り、最大5候補と本体の1トークンを確定する場合を計算。
入力と確定済み出力から、直前の指定個数と下書きの一致部分をすべて含む連続区間を探す。
コピー元の末尾は確定位置まで。検索費用は無視。下書きのみで最少181回、
直前3個一致で180回、1個で176回、制約なしで163回。JSON転記 variable の
63位置は全条件で11回。これ以上検証回数を減らすには検証幅を広げる必要がある。
rank=2 は最初の外れで2位が正解なら追加費用なしで使える仮定。

別の8件（上記5件と bridge、tea、weather、計520位置）で正しい親を与えた
各段の順位を使用。指定段だけ上位 k 個から無料で正解を選べる仮定での最少検証回数。
補正なしは279回。mask の最下位ビットが先頭。正解が圏外ならそこで打ち切る。

| k | 先頭のみ | 2段目のみ | 最初の2段 | 全5段 |
|---:|---:|---:|---:|---:|
|2|251|271|240|231|
|5|233|255|211|192|
|128|211|237|177|135|

5件の通常記録で将来の正解を参照せず、先頭の確率が20%未満のときだけ
2位を1個検証する案と、投機を見送る案を比較。その他は延長80%、保持70%。
時間は幅別の下記費用と下書き1個4 ms、棄却1回1.5 msの仮定。2位の取得費はゼロ。

|条件|検証回数|下書き数|棄却回数|推定合計 ms|
|---|---:|---:|---:|---:|
|1位を使用|207|314|118|16876|
|2位に変更|204|311|112|16623|
|投機を見送り|207|315|99|16342|

2位への変更は見送りを上回らず、通常経路には導入しない。

各入力で個別に実行して合算。shadow は QROX_MTP_SHADOW=1 の単独ログ、
branch はさらに QROX_MTP_SHADOW_BRANCH=1 を付けた別ログ。
ids には同じ入力の1行のトークン列を指定する。長さは照合するが内容の同一性は検証できない。

```sh
rustc --edition=2021 -O benches/mtp_shadow.rs -o build/copybound
rustc --edition=2021 -O benches/mtp_branch.rs -o build/depthbound
QROX_SHADOW_COPY_PROMPT="$ids" build/copybound <"$shadow" | grep -E '^(weak_first|copy_bound)'
QROX_SHADOW_WIDTH_MS=42.75,69.56,92.89,123.19,149.47,162.20 build/depthbound <"$branch"
```

### 単独生成の実時間から1候補の検証を見送る試験

Q6、M1 Pro 4スレッド、story、標準版の64 IDと毎回照合。
先頭の確率だけを70%→90%→90%→70%と変更し、延長80%、保持70%で比較した。

|先頭 %|採択数|先頭棄却|見送り|decode major faults|tok/s|
|---:|---:|---:|---:|---:|---:|
|70|26|5|12|660933|1.877|
|90|22|2|23|352114|2.484|
|90|22|2|23|483769|1.880|
|70|26|5|12|675868|1.418|

全4回で標準版の64 IDと一致。先頭棄却時の累計時間は下書き129〜406 ms、
本体1324〜5759 ms、出力層32〜898 ms、復元13〜44 ms。
90%では先頭の棄却が減る一方、正しい候補も見送り、下書き呼び出しが36→40に増えた。
モデルを常駐できず、大量のページフォルトが発生した。別のビルドも並行していたため、
この測定でCPUの演算性能やAMD上の速度差を判定できない。

試作 QROX_MTP_PAIR_PRICE=1 では、下書きを見送った通常生成の時間 S と
1候補だけ検証した時間 P を各5回まで記録。下書き時間を含め、検証では復元も加算。
各3件以上から直近の中央値（偶数件は中央2件の大きい方）を使う。
採択確率 p の1候補で平均1+p個確定する近似から、P/(1+p) が S を超えるとき見送る。
先頭確率の下限を P/S−1 に応じて上げ、ユーザー指定の先頭閾値から延長閾値までに制限。
先頭閾値は0より大きく延長閾値未満にする。過去の計測値は生成ごとにリセット。
標準設定は無効。学習済みの確率補正や他のウィンドウ制御とは排他。

```sh
p=profiles/m1-qwen4
export QROX_THREADS=4 QROX_Q8_EVEN=1 QROX_MTP_LIVE_RUN=1
bash benches/mtp_policy.sh "$model" "$p/story.ids" "$p/story-q6-greedy.ids" 70,80,70 90,80,70
QROX_COMPARE_PAIR_PRICE=1 bash benches/mtp_policy.sh "$model" "$p/story.ids" "$p/story-q6-greedy.ids" 50,95,80
```

先頭50%、延長95%、保持80%。全ログを照合できた4回を実行順で示す。
いずれも標準版と64 IDが一致した。

|時間による調整|採択数|先頭棄却|見送り|decode major faults|tok/s|
|---|---:|---:|---:|---:|---:|
|無効|29|5|4|17989|2.000|
|有効|24|5|14|421844|1.214|
|有効|29|3|6|376283|2.360|
|無効|29|5|4|290001|3.462|

有効時の1回目では正しい候補を失い、2回目では採択数を維持し棄却を2回減らした。
ページフォルト等を含む経過時間で制御すると同じ入力でも選択が安定しない。
速度改善は確認できず既定では使わない。AMDでの効果は不明。

### 単独生成のQ8_0出力層で16行の同じ4バイトをまとめる（x86合成）

従来の Head16 は1本のZMMに2行の重みを置き、スケールを行ごとに展開する。
新しい Lanes は16行の同じ4バイトを集め、16個のスケールをそのまま使う。
入力と補正を4バイトずつブロードキャストする。行内の8個の部分和と
4→2→1の加算順序を保持する。テストでは全行を f32::to_bits で比較する。

[初回](https://github.com/bokuweb/qrox/actions/runs/53256122258) は
AMD EPYC 9V45、1スレッド、合成重み、パック時間を除いたABBA中央値。
幅2048の128行は1507→1562 ns、12288行は761786→697180 ns、
248000行は17.071→16.181 ms。幅4096の2048行は76940→75949 ns。

AVX-512 VNNI対応ビルドで単独生成の全ラウンドを QROX_HEAD16=1、
QROX_TILED_HEAD=1、QROX_HEAD_PANEL6=0 に設定し、別プロセスで
QROX_HEAD_LANES=0 と 1 を比較する。既定は0。1では初期化ログの
head_lanes_bytes が540344320になる。Head16と同じサイズで、転置は
16行単位。元のQ8行列を残す場合は未パック時に対し515.3125 MiB増える。
複数位置の検証では元の行列を利用する。実測RSSと区別すること。

語彙数を248320に合わせて再測定した。単位はms。1スレッドは採点のみ。
4スレッドは別の合成重みで入力を変え、最大値のID選択を含む。
3方式の実行順を回ごとにずらし、先頭3回を除く15回の中央値を掲載した。
両CPUで1スレッドの全スコアと4スレッドの18入力の選択IDはそれぞれ一致。

|Actions CPU|1スレッド Head16 → Lanes|4スレッド 未パック → Head16 → Lanes|
|---|---:|---:|
|[EPYC 9V45](https://github.com/bokuweb/qrox/actions/runs/53256691649)|18.143 → 15.503|16.491 → 12.367 → 12.025|
|[Xeon 6975P-C](https://github.com/bokuweb/qrox/actions/runs/53256379660)|32.651 → 33.324|19.909 → 14.469 → 14.608|

AMDの4スレッドではHead16比で0.342 ms短縮。直列の転置だけで256 ms
かかったため、この差が続く場合は約749回の採点で転置時間を回収する。
実装は初期化時に並列パックするので、この回数は参考値。
Xeonでは短縮せず既定は維持。1スレッドと4スレッドは重みと計測区間が異なる。
c8aの実モデル速度、標準版との出力一致、4倍目標は未検証。

合成測定は q8-zmm.yml の lane_layout=true で再現。
実モデル用には次のコマンドで毎回の出力を標準版のIDと照合し、
Head16、Lanes、Lanes、Head16 の順でパック時間と生成速度を表示する。

```sh
QROX_THREADS=32 bash benches/head_lanes.sh "$model" "$prompt_ids" "$llama_greedy_ids"
```

### MTPの2位置を同じ語彙重みで採点する

[Actions EPYC 9V74](https://github.com/bokuweb/qrox/actions/runs/53257190880)
で同じ合成試験を2位置にも拡張した。4スレッド、248320行、幅2048、
各18入力のうち最後の15回の中央値。単位は1呼び出しあたりのms。

|位置数|未パック|Head16|Lanes|
|---|---:|---:|---:|
|1|21.339|15.146|14.999|
|2|17.528|28.986|15.650|

2位置では未パック比で10.7%短縮。Head16は2位置で未パックより遅かった。
各方式の選択IDは一致し、別の単体試験でHead16との全スコアのビット一致も確認した。
1位置と2位置の未パックは別の実装。c8aでの実モデル生成への効果は未測定。

次の試験では同一プロセスでLanesを一度用意し、2位置の採点だけを
未パック、Lanes、Lanes、未パックの順に切り替える。各回に2位置の呼び出しが
あり、標準版の生成IDと一致することを要求する。trimmed_head_width=2 の時間は
出力層の混合と入力の量子化を含む。3位置以上のため元の重みも保持する。

```sh
QROX_COMPARE_HEAD_LANES=1 QROX_THREADS=32 bash benches/mtp_policy.sh "$model" "$prompt_ids" "$llama_greedy_ids" 70,80,70
```

### 2位置で共有するExpert数と処理の分割

[Actions Xeon 8370C](https://github.com/bokuweb/qrox/actions/runs/53257951718)
で gate/up が Q6 の層を3層、Q5 を2層、down は全層 Q6 にした合成試験。
各位置で8個を選ぶ。5層を連続処理して1層あたりの時間を算出。
4方式の順序を巡回し、先頭4回を除く16回の中央値を記録した。
全20回で全位置の出力が有限かつビット一致。4スレッド2巡の値を µs で示す。

|共有数|通常の4分割|2位置専用の固定長配列|downを一括配分|待ち仕事がある間は分割を省略|
|---:|---:|---:|---:|---:|
|0|1467.5 / 1462.3|1475.5 / 1455.1|1483.1 / 1472.4|1469.1 / 1467.9|
|2|1446.3 / 1444.6|1324.9 / 1321.6|1347.7 / 1346.2|1417.1 / 1390.3|
|4|1424.5 / 1429.7|1152.5 / 1174.1|1189.4 / 1200.8|1319.4 / 1321.2|
|8|1358.3 / 1340.7|840.2 / 836.3|846.3 / 839.8|1116.4 / 1136.6|

共有なしでは最初の2方式は同じ処理。共有時の固定長配列経路では
down の結果を直接書き込む。共有4個ならこの区間は1.22〜1.24倍。
AMD に割り当てられた追試2回は EPYC 7763 で VNNI 非対応のため測定なし。
合成試験は q6-stream.yml の pair_layers=true で再現。

実モデルの比較では QROX_MTP_STACK_PAIR を同一プロセス内で順番に切り替える。
下記の試験は各回に共有Q6 downの読み出しがあることと、生成IDが全て
llama.cppの参照列と一致することを要求する。

```sh
p=profiles/m1-qwen4
QROX_COMPARE_STACK_PAIR=1 QROX_THREADS=4 QROX_Q8_EVEN=1 QROX_MTP_LIVE_RUN=1 \
  bash benches/mtp_policy.sh "$model" "$p/story.ids" "$p/story-q6-greedy.ids" 70,80,70
```

M1 Pro、UD-Q6_K、9入力64出力。4回とも64 ID一致。各回36回のMTP呼び出し、
採択は深さ順に19、6、1、0、0。2位置のExpert呼び出しは720回ずつ。

|固定長配列|2位置Expert累計 ms|生成 tok/s|decode major fault|
|---|---:|---:|---:|
|オフ|13136.05|1.602|440805|
|オン|12053.67|1.464|445416|
|オン|9442.61|1.954|513151|
|オフ|10102.02|1.915|623630|

外付けSSD利用、decodeのCPU使用量は平均0.38〜0.59コアに留まる。
2位置の処理は両組で短縮したが、全体の速度差の向きは揃わない。
メモリ常駐時やc8aの性能推定には使えない。既定は維持する。

### EPYC の2位置Expert処理とスレッド数の切り分け

[EPYC 9V74 の合成測定](https://github.com/bokuweb/qrox/actions/runs/53258925814)。
5層を通した1層あたりの中央値（µs）。2位置がそれぞれ8個選択。
4スレッドを2回、間に2スレッドを1回。全出力のビット一致を検査した。

|共有数|4スレッド 4分割→固定長配列と直接出力（1回目）|2スレッド|4スレッド（2回目）|
|---:|---:|---:|---:|
|0|1040.9→1043.5|1057.8→1053.7|1072.2→1065.5|
|2|910.2→914.7|959.8→943.2|965.1→956.4|
|4|797.7→775.3|864.3→811.4|821.9→805.0|
|8|603.0→567.1|730.5→606.3|615.0→583.9|

共有が少ない場合は差が小さい。標準の4分割との比較だけでは、
32スレッドで分割自体を有効にする根拠にはならない。
以下の2種類は単独位置で Q6_BLOCKS4 を有効にする。
前者はヒープ・ヒープ直接出力・固定長コピー・固定長直接出力の順。
後者は分割なし・単独のみ分割・全4分割・全4分割と固定長直接出力の順。
いずれも実モデルの採択率、KV復元、出力層の時間は含まない。

```sh
export RUSTFLAGS="-C target-cpu=native"
for n in 4 8 16 32; do
  RAYON_NUM_THREADS=$n QROX_PAIR_ABLATE=1 cargo test --locked --release --bin qrox profile_pair_layers -- --ignored --nocapture
  RAYON_NUM_THREADS=$n QROX_PAIR_SCALING=1 cargo test --locked --release --bin qrox profile_pair_layers -- --ignored --nocapture
done
```

[切り分け測定](https://github.com/bokuweb/qrox/actions/runs/53259276304)
の実行機は Xeon 6975P-C。4スレッドの初回、4共有では順に
1070.6 / 824.3 / 1072.4 / 821.3 µs、8共有では
1067.4 / 588.2 / 1068.3 / 581.3 µs。
主な差は直接出力経路で生じた。呼び出すカーネルの違いも含み、
コピーだけのコストとは断定できない。AMDでの要因別の寄与は未測定。

AMD VNNI、単独Q6、固定1下書きで既存の4スレッド自動分割が
選ばれた場合に限り、共有2位置に固定長配列と直接出力を使う。
従来の経路を指定するには QROX_MTP_SPLIT=1 QROX_MTP_GROUP_SPLIT=4
QROX_MTP_STACK_PAIR=0 を併用する。32スレッドとMacの既定は維持。

### 検証中の実時間で2位置のExpert並列度を選択

`QROX_MTP_PAIR_TUNE=1` は単独Q6 MTP検証用の試験設定。既定はオフ。
明示的な分割指定との併用は不可。2位置で選択されるExpertの重複数
（0〜8）とgate/up形式（Q5_KまたはQ6_K）の組ごとに、
最初の16回をABBA順に振り分ける。AはExpert単位、Bは各Expertを4分割し、
共有Expertの2位置を固定長配列で計算してdownを直接出力する。
各検証で片方だけを実行するため、再計算や追加のKV復元はない。
Bの中央値がAより3%超短ければ、同じ組の17回目以降はBを使う。
集計は生成ラウンドごとに初期化。採択、KV復元、出力層はこの時間に含まない。

```sh
QROX_COMPARE_PAIR_TUNE=1 QROX_THREADS=32 \
  bash benches/mtp_policy.sh "$model" profiles/m1-qwen4/story.ids \
  profiles/m1-qwen4/story-q6-greedy.ids 70,80,70
```

上の比較は既定と自動選択をABBA順に実行し、各回の全出力IDを
標準版の記録と照合する。選択後の呼び出しがない場合も失敗とする。
`mtp_pair_tune` の時間はns、`calls` は学習中の16回を含む。
組ごとに異なる層やトークンが混ざるため、キャッシュやCPU負荷の偏りに注意。

M1 Pro 4スレッドの合成テストで4共有の同一入力を18回処理し、
毎回Expert加重和まで分割なしとビット一致。ビルド終了後に
独立に10回試すと、4分割の選択はQ5で7回、Q6で2回。
同じ入力でも選択は変動する。

[Xeon 6973P-Cでのテストと合成測定](https://github.com/bokuweb/qrox/actions/runs/53260010384)
では4共有のQ5、Q6とも4分割を選択した。別の5層ストリーム測定で
4スレッド・4共有の分割なし→固定長直接出力は1567.6→1089.0 µsと
1664.3→1152.3 µs。共有なしでは1316.9→1309.4 µsと
1387.7→1344.3 µs。c8aや単独生成の倍率には換算しない。

実モデルの初回試験はM1 Pro、4スレッド、story先頭24出力、
`QROX_Q8_EVEN=1`。2セットのABBA全8回で標準版と24 ID一致。
各セット最初のAに211764回、118518回のdecode major faultが
偏ったため、スクリプトにAとB各1回の暖機を追加した。

暖機2回を含む全6回も24 ID一致。暖機後の結果は以下の通り。

|経路|2位置Expert ms|本体検証 ms|復元 ms|decode major fault|平均使用コア|tok/s|
|---|---:|---:|---:|---:|---:|---:|
|A|201.44|743.03|2.86|0|2.96|19.129|
|B|189.82|675.79|12.90|0|3.26|21.725|
|B|275.02|924.24|3.27|454|2.77|16.141|
|A|389.99|1387.49|4.69|0|2.32|11.721|

Bで両組のExpert時間が短縮。ただしA同士でも約1.9倍の時間差があり、
平均使用コア数の変化も大きい。安定した速度向上は未確認。

### 採択が続くまで下書きを2個に制限する

Qwen4 UD-Q6_K、M1 Pro、4スレッド。各設定を1回ずつ暖機した後、
同じプロセスでABBAの順に実行。各回の出力24個を保存済みの標準版greedyと照合。
Aは上限5、Bは上限2。信頼度しきい値は同じ。下記の2回目はBだけ可変上限にする。

```sh
p=profiles/m1-qwen4/story
xargs <"$p-q6-greedy.ids" | cut -d' ' -f1-24 >build/tune-24.ids
for cap in 2 run; do
    QROX_COMPARE_CAP="$cap" QROX_THREADS=4 QROX_Q8_EVEN=1 QROX_MTP_LIVE_RUN=1 \
        bash benches/mtp_policy.sh "$model" "$p.ids" build/tune-24.ids 70,70,45
done
```

story の固定上限比較は全6回一致。計測4回のdecode中のmajor faultは0。
上限5は20.263、20.157 tok/s、上限2は21.762、22.003 tok/s。
下書き採択はどちらも10個。上限2で検証回数が8→9になり、通常生成に戻る
処理の合計時間が平均227.76→167.11 msに減った。本体検証は722.18→711.16 ms、
下書きは48.12→43.47 ms、復元は4.87→4.97 ms。
bakeryとlibraryは標準版とそれぞれ6、5個目で分岐したため比較から除外。

`QROX_MTP_RUN_CAP=1` は通常は下書き2個まで。連続する検証で下書きが
累計4個以上すべて採択された場合だけ、次の上限を設定値まで広げる。
一部棄却や通常生成を挟めば再び2個まで。本体の判定と復元処理は共通。
既定は無効。AMDでの速度や標準版に対する倍率は未測定。

可変上限の比較を2セット実行し、storyは暖機を含む全12回で24 IDが一致。
各セットの計測4回のmajor faultは364776/352842/290226/73948と
731/3802/0/95572。読み込みの変動が大きいため速度判定から除外した。
variableの固定上限比較はビルドと重なり中断した。

### Q6 の下位と上位の4ビットから復元した重みを別々に累積

AVX-512の単入力でVPMADDUBSWにより2要素ずつ足し、VPDPWSSDで
各16要素の符号付きスケールを掛ける。積和の絶対値は最大16128で
符号付き16ビットの飽和は起きない。ブロックごとにQ8の部分和から
ゼロ点32の寄与を引く。Zen 5向けに生成したアセンブリでは、
4ブロックの内積にVPMADDUBSW、VPERMW、VPDPWSSDが各16命令。
既存経路のパックが不要になる一方、スケールを並べ替える回数が増える。

公開CIで4096ブロックの合成投影を各128回実行し、暖機3回後の15回の
中央値をµsで示す。全32経路の出力をビット比較。K=2がdown、
K=8がgate/up。128組は約105 MiBを巡回。既存最短と試作最短は
それぞれ同じ測定内の29経路と3経路の最小値。実モデル速度ではない。

|CPU|K|重みの組数|既存最短|試作最短|
|---|---:|---:|---:|---:|
|[Xeon 6975P-C](https://github.com/bokuweb/qrox/actions/runs/53261551152)|2|1|16.587|22.475|
|同上|2|128|47.091|49.434|
|同上|8|1|18.961|23.534|
|同上|8|128|53.033|55.839|
|[EPYC 9V45](https://github.com/bokuweb/qrox/actions/runs/53261761947)|2|1|9.901|11.087|
|同上|2|128|20.982|21.641|
|同上|8|1|10.390|11.449|
|同上|8|128|20.784|20.804|

両CPUとも試作が既存の最短時間を下回らなかったためテストに限定する。
EPYCの128組では blocks4 がdown 25.631、gate/up 24.606 µs。
先読み付きの既存GFNIがdown（gfni4）、gate/up（gfni_seed_shuffle_pf4）
それぞれで最短だった。c8a.8xlargeでの再現性と生成全体への効果は未検証。

### EPYCでのgate/upとdownの先読み同時適用

[公開CI](https://github.com/bokuweb/qrox/actions/runs/53262138387)
の q6-stream.yml で gfni_gate=true と gfni_down=true を同時に指定。
EPYC 9V45、4スレッド、Q5/Q6混在の合成モデル、入力41、出力112、
batch=1、MTP下書き2。QROX_Q6_BLOCKS4=1 を共通とし、比較側だけ
QROX_Q6_GFNI_GATE=1、QROX_Q6_GFNI_SEED=1、QROX_Q6_GFNI_DOWN=1。
暖機後にABBAとBAABを各1回。各条件4回の中央値。各ルートで暖機と
全ラウンドの出力IDが一致。呼び出しは有効時の1ラウンドあたり。

|Expert選択|既存 tok/s|先読み tok/s|既存 decode ms|先読み decode ms|gate/up 呼出|down 呼出|
|---|---:|---:|---:|---:|---:|---:|
|分散|17.708|17.783|6268.58|6242.83|100088|178315|
|集中|16.011|16.210|6932.77|6847.84|59384|101120|

差はそれぞれ+0.43%、+1.24%。試行間の変動があるため既定値は維持。
比較対象はqrox内の既存経路。実モデル、c8a、標準llama.cpp比は未測定。

### 連続採択がないときのMTP下書き延長

QROX_MTP_RUN_CAP=1 と QROX_MTP_PROBE_PCT=98 を併用すると、
連続採択が4個に届く前でも先頭2個の累積スコアが0.98以上なら
3個目以降を試せる。既存の延長条件も満たす必要がある。
スコアは下書き側の推定値。本体の検証は全候補に行う。既定は無効。

M1 Pro、実モデル UD-Q6_K、4スレッド。設定ごとに暖機1回後ABBA順に比較。
Aは通常の最大5個、Bは上記の可変上限。各入力6回とも標準版greedy先頭24 IDと一致。
表は1回分。初回出力、下書きを使わない位置は本体検証回数に含めない。

|入力|設定|検証回数|提案|採択|棄却|
|---|---|---:|---:|---:|---:|
|story 9入力|A|8|15|10|5|
|story 9入力|B|9|14|10|4|
|variable 97入力|A|4|19|19|0|
|variable 97入力|B|4|19|19|0|

storyでは3個提案して全棄却する回が消えたが、検証は1回増えた。
variableでは両方とも5個全採択が3回、4個全採択が1回。
計測4回のdecode中major faultはstoryで407〜52524、variableで106060〜299932。
速度比較には使えない。c8aでの改善は未確認。

```sh
for sample in story variable; do
  p=profiles/m1-qwen4/$sample
  xargs <"$p-q6-greedy.ids" | cut -d' ' -f1-24 >"build/$sample-probe.ids"
  QROX_THREADS=4 QROX_Q8_EVEN=1 QROX_MTP_LIVE_RUN=1 QROX_COMPARE_CAP=probe \
    bash benches/mtp_policy.sh "$model" "$p.ids" "build/$sample-probe.ids" 70,70,45
done
```

QROX_DRAFT_TRACE=1 の mtp_match は提案数と採択数別の集計。
提案、本体検証、logits、復元はその組み合わせの呼び出し全体の時間。
棄却位置だけの限界費用は示さない。計27組の深さ別集計と照合した。
