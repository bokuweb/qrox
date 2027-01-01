# qrox

最優先は AMD EPYC（c8a.8xlarge）での Qwen4-35B-A3B UD-Q6_K。標準 llama.cpp と同条件、同等精度で、単独生成・8 並列合計・Agent 100 件の処理速度をそれぞれ **4 倍** にする。未達。[Mistral 5 Nano](profiles/nano.md) の 4 倍目標も維持し、次順位とする。

Qwen4 の Rust 単独生成（`--generate`）では、AMD AVX-512 VNNI で `QROX_MTP="$MODEL" QROX_MTP_DRAFT=1 QROX_MTP_COARSE=2` を指定すると、固定1トークン先読みの検証で[必要な2位置だけを計算する](profiles/q6-c8a-budget.md#2位置の検証とavx-512)。MTP層を含むGGUFが必要。`QROX_LIVE_GDN`、`QROX_LIVE_QSA`、`QROX_LIVE_MIX`、`QROX_LIVE_COLUMNS` のいずれかを明示すると自動選択を解除し、未指定の項目は無効になる。従来の計算量で比較するには `QROX_LIVE_GDN=0` を追加する。

上記のAMD自動設定では、[Expert 選択と埋め込みの射影](profiles/q6-c8a-budget.md#epycでの併用と短いgdn射影)も2位置に絞る。以前の自動設定と比較するには `QROX_LIVE_ROUTER=0 QROX_LIVE_PLE=0` を追加する。どちらか一方を明示すると、もう一方は無効になる。MTP 自体は明示指定が必要。

Q6 の下書き上限2〜5では、`QROX_MTP_COARSE=2 QROX_MTP_LIVE_RUN=1` を追加すると、各回の実際の下書き長に合わせて[余分な計算を省く](profiles/m1-qwen4/q6-mtp.md#下書き上限を切り替える場合の本体検証)。上限をカンマ区切りで変える場合も使える。起動時に `mtp_live_run=true` を確認する。既定は無効。比較には `QROX_THREADS=4 bash benches/mtp_chain.sh "$MODEL" profiles/m1-qwen4/story.ids profiles/m1-qwen4/story-q6-greedy.ids` を使う。

macOS arm64 でも Q6・4スレッド・`QROX_MTP_COARSE=2` で、候補上限が1または2なら、検証に必要な2〜3位置を自動選択する。AMD と Mac の Q6 自動設定では、未使用位置のトークン埋め込みと N-gram の読み出しも省く。`QROX_MTP_TRIM_INPUTS=0` で入力の省略だけを解除できる。[1候補の実測](profiles/m1-qwen4/q6-mtp.md#固定1候補の自動設定と入力の省略)と[最大2候補の実測](profiles/m1-qwen4/q6-mtp.md#最大2候補の自動設定)。

Nano 95B の AVX-512 対応 CPU での 8 並列には [`qrox "$MODEL" --nano-parallel 8`](profiles/nano.md#dot16実験用--nano-parallel-8-で既定オン) を使う。Rust の DOT16 と Expert キューを併用する。llama-server を直接 `--no-repack` で起動すると DOT16 は動かない。従来の 8 枠設定は `QROX_NANO_DOT16=0` で比較できる。

Nano の `--nano-parallel 8` は同一 JSON Schema の文法判定を自動で共有する。比較時は `QROX_GRAMMAR_CACHE=0` で無効化できる。生の llama-server では `QROX_GRAMMAR_CACHE=1` で有効化する。[条件と測定結果](profiles/nano.md#並列リクエストの文法判定の共有)。

AMD Family 19h・1Ah の対応 CPU では、Nano 95B の `--nano-parallel` で通常生成時の GDP（再帰状態の更新）を自動で最適化する。複数トークン入力への Rust 最適化だけを外すには `QROX_NANO_GDP=decode`、GDP 最適化全体を外すには `QROX_NANO_GDP=0 qrox "$MODEL" --nano-parallel 8` を使う。[AMD AVX-512 での合成測定](profiles/nano.md#amd-avx-512-での通常生成の-gdp)。

AMD Family 1Ah の対応 CPU では、準備済み DOT16 の 8 列入力を自動で並べ替える。従来の配置と比較するには `QROX_NANO_INPUT8=0 qrox "$MODEL" --nano-parallel 8` を使う。[合成ベンチ](profiles/nano.md)では CPU によって効果が異なるため、他の CPU は従来の配置を維持する。

[Graviton5 と AMD の CPU 比較手順](profiles/ec2-cpu.md) で、実効読み出し帯域、生成速度、簡易精度、出力単価を測定できる。

## Qwen4 の高速化目標

[開発目標](GOAL.md) は Rust で推論本体を自作すること。Rust 単体でトークン ID から単独・6系列の連続生成ができる。サーバーでは llama.cpp に一部の Rust 演算を組み込んで検証している。

Qwen4-35B-A3B UD-Q4_K_M / UD-Q6_K 用の CPU 推論実験。対象は EC2 c7a.8xlarge（第4世代 AMD EPYC、32 vCPU、64 GiB）。単独生成は 26.8 から 107.2 tok/s、長文 6 件の完了時間は 52.8 秒から 13.2 秒（抽出 30/30 維持）を目指す。両方とも同じ条件の llama.cpp 比 4 倍を確認する。**c7a.8xlarge での実モデル速度と抽出精度は未測定。** [Apple M1 Pro 実重み測定](profiles/m1-qwen4/README.md)には実際の GGUF を使った。別の [Qwen4 グラフの動作確認](profiles/qwen4-smoke.md) には重みをゼロにしたファイルを使った。

## 実装

[Rust 単体の連続生成と計測](profiles/m1-qwen4/rust-generate.md) は `--generate` と `--generate6` で実行できる。[入力長の異なる6系列](profiles/m1-qwen4/rust-ragged.md)もまとめて生成できる。重みを保持し、入力処理から各系列のキャッシュ更新、次トークンの選択までを CPU 上で行う。トークナイザーと JSON Schema 制約は未実装。
[層ごとの計測と並列化の比較](profiles/m1-qwen4/rust-stages.md) に、単独と6系列で処理を切り替える理由をまとめた。
[6系列での Expert の重複と2系列同時計算](profiles/m1-qwen4/rust-grouped.md) は `QROX_GROUPED=0,1` と `QROX_THREADS=4,4` で従来経路と比較できる。
[30位置にまとめた場合の計測](profiles/m1-qwen4/rust-ffn30.md) は `QROX_FFN30=1` で試せる。
[最大480位置をまとめる入力処理](profiles/rust-prefill480.md) は `QROX_GROUPED=1 QROX_PREFILL480=1` で試せる。6系列では各80位置。`QROX_PREFILL_TAIL=1` を併用すれば956位置を480+476に分けられる。合成Q6_K FFNでは240位置ずつ処理する場合に比べ、EPYC 9V45 で1.08〜1.11倍、Xeon 6975P-C で1.20〜1.22倍。EPYCのIQ4_XSとQ5_KのExpertでは約2%遅くなった。一時メモリが増えるため既定では無効。 120位置以上で共有Expertの加算と端数のルーティングを並列化するには `QROX_PROMPT_PAR=1` を追加する。

[入力処理を240位置に拡大した計測](profiles/rust-prefill240.md) は `QROX_PREFILL240=1` で試せる。M1 Pro の第0層では120位置とほぼ同速で、一時メモリが増えるため既定では無効。 120・240位置設定では `QROX_PREFILL_TAIL=1` で最後の端数も層ごとにまとめられる。

6件の入力長が異なる場合は [`QROX_POOL_TAILS=1`](profiles/m1-qwen4/rust-ragged.md#6位置に満たない差分の一括処理) で各系列に残る1〜5位置の Mix と Expert 計算をまとめられる。さらに `QROX_POOL_ATTN=1` を併用すると、端数から作れる6位置の組で GDN と QSA の重みも共有する。最後の3〜5位置にも適用するには `QROX_POOL_PARTIAL=1` を追加する。単独の `--generate` では `QROX_POOL_PARTIAL=1` だけで末尾3〜5位置をまとめられる。いずれも複数スレッドのグループ実行用で既定は無効。
[共有 Expert の端数処理](profiles/m1-qwen4/rust-shared-tail.md) は `QROX_SHARED_TAIL=1` で最後の1〜5位置を他の Expert と並行して計算する。`QROX_SHARED_COLUMNS=1` はこの処理を有効にし、2〜5位置で共有 Expert の重みをまとめて読む。既定は無効。

[入力処理を120位置に拡大した計測](profiles/rust-prefill120.md) は `QROX_PREFILL120=1` で試せる。EPYC 9V74 の合成 FFN で30位置比7.4〜11.5%短縮。


[Expert の Q8_K 入力量子化](profiles/m1-qwen4/rust-activation-pack.md) を NEON と AVX-512 で高速化。Xeon では量子化単体で4.74倍、合成 Expert 全体の時間差は1%未満。

[使用頻度の高い Expert の分割](profiles/rust-expert-chunks.md) は `QROX_EXPERT_CHUNKS=1` と `QROX_FFN30=1` または `QROX_FFN36=1` を併用する。 大きなグループだけを分割する場合は `QROX_EXPERT_BALANCE=1` を単独の分割設定として使う。

[Expert の配分と 8 入力共有の比較](profiles/rust-expert8.md) は `QROX_EXPERT_SPREAD=1` と `QROX_EXPERT8=1` で個別に試せる。
[Q6_K の先読みと補正](profiles/rust-q6-stream.md) は Rust 単独生成の連続4ブロック版で `QROX_Q6_STREAM=1` を指定すると試せる。既定は無効。
[Q6_K の重複 Expert 共有](profiles/qwen-q6-pair.md) は AVX-512 VNNI の CPU サーバーで `QROX_RUST_EXPERT=56-pair` を指定すると試せる。Q5_K も対象にするには `56-pair-all` を使う。既定は無効。

[Q6_K の入力を64バイト境界にそろえる実験](profiles/rust-q6-aligned.md) は EPYC 9V45 の合成 Expert 処理で単独が4.41%、6並列が既定比2.43%遅くなったため、テスト限定。

[Q4_K・Q5_K の入力を並べ替える方式](profiles/rust-q45-planes.md) は AVX-512 VNNI 用。1位置は `QROX_Q45_PLANES=1`、2〜8位置をまとめて処理する場合は `QROX_SHARE_Q45=1 QROX_Q45_SHARED_PLANES=1` で有効になる。重みの追加コピーは不要。既定は無効。

[1位置の Q4_K・Q5_K を4ブロックずつ集計](profiles/m1-qwen4/rust-single-q45.md) は `QROX_SINGLE45=1` で gate と up に適用できる。AMD AVX-512 VNNI の4スレッド、Q6 の単独生成で下書き上限1か2、COARSE=2 の固定 MTP では[自動選択する](profiles/rust-q6-stream.md#4ブロック集計を短い-mtp-に自動適用)。無効化は `QROX_SINGLE45=0`。
[Q4_K・Q5_K の2ブロック同時集計](profiles/m1-qwen4/rust-paired-q45.md) は AVX-512 VNNI 向けの実験。 `QROX_Q45_TWO=1` で複数位置が同じ Expert を使うときの gate と up に適用する。

[Q8_0 の重みを GGUF から直接参照する実験](profiles/m1-qwen4/rust-mmap-q8.md) は `QROX_MMAP_Q8=1` で有効になる。QSA の結合・パネル化を無効にした場合、Qwen4 の重みのヒープへのコピーを約 2.24 GiB 省く。実行中は GGUF を変更しないこと。

[大きい Expert から順に配る実験](profiles/m1-qwen4/rust-expert-queue.md) は `QROX_EXPERT_QUEUE=1` で7位置以上の処理に適用する。6位置の処理には独立して `QROX_SIX_QUEUE=1` を指定できる。6位置で1入力の Expert を分割する実験は `QROX_SIX_SPLIT=1`、2入力以上の Expert の出力行を4分割する実験は `QROX_GROUP_QUARTERS=1`、4位置以上で共有する Expert に限定する場合は `large` を指定する。
[6位置での負荷分散](profiles/m1-qwen4/rust-six-balance.md) は `QROX_SIX_BALANCE=1` で次の Expert をアトミック加算で割り当てる。`QROX_SIX_FINISH=half` は同じキューを使い、[最後の数個だけ行を分担する](profiles/m1-qwen4/rust-six-balance.md#キューの終盤だけ行を分担する)。[`QROX_SIX_PIPE=tail`](profiles/m1-qwen4/rust-six-balance.md#gate-と-up-を別々に割り当てる) は gate と up を別々に割り当て、終盤だけ down を分割する。いずれも既定は無効。
`QROX_BORROW_INPUTS=1` で[同じ Expert に渡す連続した入力のコピー](profiles/rust-six-routes.md#連続した入力のコピーを省く)を省ける。既定は無効。

[同じ Expert に集中した位置の分担](profiles/m1-qwen4/rust-expert-queue.md#同じ-expert-に集中した位置の分担) は `QROX_HOT_ROWS=96` で試せる。M1 Pro での時間差は約0.2%にとどまり、既定では無効。
[単独入力の連続6位置をまとめる処理](profiles/m1-qwen4/rust-prefill.md) は `--generate` の入力処理に適用する。標準設定では生成中は1位置ずつ処理する。
[長文生成時の QSA 並列化](profiles/m1-qwen4/rust-qsa-parallel.md) では、128位置以降のヘッド分割とインデクサーの並列化を比較した。[複数ヘッドでキーを共有する実験](profiles/m1-qwen4/rust-qsa-keys.md) は `QROX_QSA_KEYS=1` で試せる。[6系列のQSAを同時に処理する実験](profiles/m1-qwen4/rust-qsa-rows.md) は `QROX_QSA_ROWS=1` で有効になる。
[同じ入力の連続6位置で QSA を並列化](profiles/m1-qwen4/rust-qsa-causal.md) するには `QROX_QSA_CAUSAL=1` を指定する。M1 Pro 8スレッドの第3層単体で956位置付近は1.22倍、4096位置付近は1.56倍。既定は無効。

[6系列でヘッド分割数を調整](profiles/m1-qwen4/rust-qsa-rows.md#6系列でヘッド分割数を調整する) は `QROX_QSA_BATCH_HEADS=1` で有効になる。4096位置の QSA で短縮が見られたが、956位置では結果が分かれた。
Rust の生成時は [QSA の KV キャッシュ](profiles/m1-qwen4/rust-qsa-values.md#kv-キャッシュの事前確保) を系列ごとの入力長と生成数に合わせて確保する。共有部分は一度だけ確保する。

[共有 Expert の gate と up をまとめる実験](profiles/rust-shared-panel6.md) は AVX-512 VNNI ビルドで `QROX_SHARED_PANEL6=1` を指定する。EPYC 9V74 の合成 Q6_K FFN で単独は既定から約12%、既存の行並列版から約3%短縮。6位置の FFN 全体はほぼ同じで、既定は無効。

[QSA の入力・出力射影を16行ずつ再配置する実験](profiles/rust-qsa-panel6.md) は AVX-512 VNNI ビルドで `QROX_QSA_PANEL6=1` を指定する。単独・6並列・KV のみの処理で配置を共有し、最終ラウンドで元の重みを解放する。既定は無効。

[QSA の Q・K・V の一括計算](profiles/m1-qwen4/rust-qkv.md) は `QROX_QSA_QKV=1` で試せる。
[QSA の値ベクトル集約](profiles/m1-qwen4/rust-qsa-values.md) は `QROX_QSA_VALUES=1` で有効になる。
[GDN の状態更新から量子化までの並列化](profiles/m1-qwen4/rust-gdn-fusion.md) は `QROX_GDN_FUSED=0,1` と `QROX_THREADS=4,4` で従来経路と比較できる。 [同じキーを使う2ヘッドをまとめる試作](profiles/m1-qwen4/rust-gdn-pipeline.md) は `QROX_GDN_PIPELINE=1` で有効になる。[6系列と連続6位置の比較](profiles/m1-qwen4/rust-gdn6.md) には `QROX_GDN_PIPELINE6=1` と `QROX_GDN_STRIPE=1` を使った。

[GDN の再帰更新の比較](profiles/m1-qwen4/rust-gdn-pair.md) では、AVX-512F 有効ビルドで `QROX_THREADS=32,32,32,32 QROX_GDN_REG=0,1,1,0` を指定すると従来版と状態をレジスタに保持する版を交互の順序で比較できる。2行を同時処理する `QROX_GDN_PAIR=1` と併用すると2行をレジスタに保持する。両方とも既定は無効。
[4行をまとめて更新する実験](profiles/m1-qwen4/rust-gdn-pair.md#4行の同時更新) は `QROX_GDN_QUAD=1` で有効になる。EPYC 9V74 では同一ヘッドの反復と30層相当の測定で傾向が逆転したため、既定は無効。
[語彙出力の最大値探索と最終層の入力処理](profiles/m1-qwen4/rust-tiled-head.md) は既定で有効。`QROX_TILED_HEAD=0` と `QROX_PRUNE_LAST=0` で個別に無効化できる。

[IQ4_XS の VNNI 最適化と実測](profiles/rust-iq4-vnni.md) は Q4 モデルの一部の Expert に適用する。
[6位置の Expert 選択を再生した試験](profiles/rust-six-routes.md) で AMD EPYC 9V74 の合成 Expert 処理が IQ4_XS で27.2%、Q4_K で11.5%、Q5_K で12.9%短縮。AVX-512 VNNI・BW・AVX2 対応の x86_64 ビルドで Q4_K・Q5_K の共有と IQ4_XS の入力変換を既定にした。

[Expert 番号ごとの振り分け](profiles/rust-six-routes.md#expert-番号ごとの振り分け) は2位置以上で有効。比較ソートを省き、同じ Expert 内の計算順を維持する。

[IQ4_XS の複数入力共有](profiles/rust-iq4-shared.md) は `QROX_SHARE_IQ4=1` で試せる。
[AVX-512 の16入力カーネルで端数もまとめる実験](profiles/rust-tail16.md) は、対象形式の `QROX_Q45_LANES16=1`、`QROX_Q6_LANES16=1`、`QROX_IQ4_LANES16=1` と併せて `QROX_PANEL_MIN=12` を指定する。既定は16。EPYC 9V74 の合成重み・240位置の Expert 処理で0.55〜2.37%短縮した。

[IQ4_XS を最大8位置で共有する実験](profiles/rust-iq4-eight.md) は `QROX_SHARE_IQ4=1 QROX_IQ4_8=1` で長文の入力処理に適用できる。既定は無効。 AVX-512 VNNI で入力の並べ替えも試す場合は `QROX_IQ4_PLANES=1 QROX_IQ4_FOLD=1 QROX_IQ4_PACK=1` を追加する。 さらに `QROX_PREFILL240=1 QROX_IQ4_LANES16=1` で同じ Expert に集まった16位置を AVX-512 VNNI でまとめて処理できる。通常の1系列・6系列の生成ステップには適用されない。

[IQ4_XS の32位置共有](profiles/rust-iq4-eight.md#iq4_xs-の32位置共有) は `QROX_PREFILL240=1 QROX_SHARE_IQ4=1 QROX_IQ4_LANES32=1` で試せる。16位置の処理も有効になる。重みを複製せず、同じ Expert に集まった32位置で重みの展開を共有する。既定は無効。

[IQ4_XS の入力変換](profiles/rust-iq4-planes.md) は `QROX_IQ4_PLANES=1` で試せる。EPYC 9V45 の合成試験で従来の共有版に比べ、6位置の選択分布を近似した128行列で1.32倍、FFN 1層の6位置で1.07倍。

[IQ4_XS の複数入力の加算](profiles/rust-iq4-planes.md#iq4_xs-の複数入力の加算をまとめる) は AMD の AVX-512 VNNI・BW・AVX2 対応ビルドで入力変換と併用する。EPYC 9V45 の合成 Expert 処理が6位置で5.3〜6.8%短縮。`QROX_IQ4_FOLD=0` で無効にできる。

[IQ4_XS の単独入力で4ブロックをまとめる実験](profiles/rust-iq4-blocks4.md) は `QROX_IQ4_PLANES=1 QROX_IQ4_BLOCKS4=1` で有効になる。Xeon での改善は小さく、既定では無効。

[大きな Q8_0 行列の分割数](profiles/rust-q8-tasks.md) は `QROX_Q8_TASKS=1,2,4,8,16` でラウンドごとに比較できる。既定はワーカーあたり2タスク。

[短い検証の Q8_0 入力再配置](profiles/rust-q8-widths.md) は VNNI 対応ビルドで `QROX_Q8_TAIL_ROWS=auto` を指定すると、3位置をまとめて検証する場合だけ出力2行で入力を共有する。既定は無効。

[単独生成の Q8_0 行数比較](profiles/rust-single-q8.md) は `QROX_SINGLE_Q8` で切り替える。AVX-512 VNNI ビルドでは `QROX_SINGLE_Q8=auto QROX_PACK_SINGLE=auto` で大きな投影に使う入力の符号補正も起動時に比較できる。符号補正の事前計算は既定で無効。
[単独生成の Q8_0 を2行ずつ処理する実験](profiles/rust-single-pairs.md) は AVX-512 VNNI ビルドで `QROX_SINGLE_PAIRS=1` を指定する。`QROX_SINGLE_GROUP_SCALES=1` を併用すると8行の係数を一括変換する。重みの再配置は不要。既定は無効。
[GDN 出力の重み再配置](profiles/rust-gdn-out16.md) は `QROX_GDN_OUT16=1` で試せる。30 層の合成測定では入力側だけの再配置が最速。出力側のパネルは 255 MiB、既定は無効。

[残差の二乗和の同時計算](profiles/rust-hc16.md#4-本の二乗和を同時に求める実験) は `QROX_HC_RMS4=1` で試せる。4 本の加算順をそれぞれ維持する。Xeon 8370C の合成ベンチで残差混合が 1.5〜4.5% 短縮したが、M1 Pro の実モデルでは入力込みの時間が縮まらず、既定は無効。

[残差混合の重み再配置](profiles/rust-hc16.md) は AVX-512 VNNI ビルドで、単独生成には `QROX_HC16=1`、6 位置の一括処理には `QROX_HC_PANEL6=1` を指定する。片方だけならそれぞれ 344.25 MiB、340 MiB 増える。両方を有効にすると同じ重みを共有し、最終ラウンドで元の行列を解放するため、変換後の行列本体の増分はゼロ。いずれも既定は無効。

[Q6_K 単独生成の読み込み量の試算と4ビットで絞り込む語彙出力](profiles/q6-c8a-budget.md) は `QROX_HEAD_COARSE=1` または `likely` で試せる。`likely` は首位を保証しない。既定は無効で、実モデルの速度は未測定。同じ文書に、本体の GGUF に含まれる MTP 層で先読みする `QROX_MTP` の説明もある。

[単独生成の語彙層と GDN 入力の重み再配置](profiles/rust-head16.md) は `QROX_HEAD16=1` と `QROX_GDN16=1` で個別に試せる。変換中は両方で約 1.25 GiB 追加。先読みなしの単独生成では最終ラウンドで元の語彙重み約 515 MiB を解放する。6 並列や一括検証にも再配置を使う実験は `QROX_HEAD_PANEL6=1`。6 位置で遅くなる場合があり、いずれも既定は無効。

[Q8_0 の6入力の並べ替え](profiles/m1-qwen4/rust-pack-q8.md) は `QROX_PACK_Q8=1` で全6列積、`head` で語彙出力層に適用する。対象の x86_64 ビルドでは[起動時に VNNI の幅を自動選択](profiles/rust-q8-vnni.md)する。他の環境の既定は無効。
[6列で GDN の入出力と語彙層を別々に測る](profiles/rust-large6.md)には `QROX_PACK_Q8=large`、[GDN の入出力だけを測る](profiles/rust-gdn-stream.md)には `QROX_PACK_Q8=gdn` を使う。AVX-512 VNNI ビルド向け。

[GDN の連続6位置の状態更新](profiles/m1-qwen4/rust-gdn-temporal.md) は `QROX_GDN_TEMPORAL=1` で有効になる。
同じ経路で [転置と畳み込みの統合](profiles/m1-qwen4/rust-gdn-temporal.md#6位置の転置と畳み込みをまとめる) を試すには `QROX_GDN_WINDOW6=1` を追加する。
[6位置のレジスタ保持と先読み](profiles/rust-gdn-keep6.md) は AVX-512F 有効ビルドで `QROX_GDN_PREFETCH6=1` を指定すると試せる。
[GDN 入出力を4行ずつ処理する実験](profiles/rust-gdn-bias6.md) は AVX-512 VNNI ビルドで `QROX_GDN_ZMM4=1` を指定する。
[6 入力の GDN 射影で重みを共有する実験](profiles/rust-gdn-panel6.md) は `QROX_GDN_PANEL6=1` で入力側に 765 MiB のパネルを用意する。追加で `QROX_GDN_ALIGN6=1` を指定すると 6 列の入力と符号補正値を 64 バイト境界に揃える。最終ラウンドではパネル化した射影の元の行列を層ごとに解放する。EPYC と Xeon で性能差があるため既定は無効。
[単独生成の32ヘッド並列処理](profiles/rust-gdn-pipeline32.md) は `QROX_GDN_PIPELINE32=1` で試せる。AVX-512 VNNI では `QROX_GDN16=1` と併用できる。

[Blood の Q8_0 量子化と長文の出力比較](profiles/m1-qwen4/blood-quant.md) では llama.cpp の重み再配置の影響を層ごとに測定した。

[Blood で入力行から JSON の次の値を先読みする試作](profiles/m1-qwen4/rust-template.md) はビルド時に `QROX_BLOOD=1`、生成時に `QROX_TEMPLATE=1` を指定する。モデルによる検証と状態復元は Rust が行う。

[6並列での Blood の候補選択と Expert の共有](profiles/m1-qwen4/rust-template6.md) は `QROX_TEMPLATE_ONLY=1` と `QROX_FFN36=1` で個別に試せる。

[表の先頭と末尾の値を使う先読み](profiles/m1-qwen4/rust-columns.md) は Rust 版の単独・6 系列生成で `QROX_COLUMNS=1` を指定すると有効になる。既定は無効。

[GGUF 語彙と入力末尾の出力例を使う先読み](profiles/m1-qwen4/rust-fields.md) は `QROX_FIELDS=1` で有効になる。等幅の表が対象で、候補はモデルで検証する。 `QROX_EXAMPLE_ONLINE=1` を併用すると、生成中に最初のレコードが完成した場合も、次のキーを確認して後続の行を予測する。

[記入例から区切りを推定する先読み](profiles/m1-qwen4/blood-example.md) は `QROX_EXAMPLE=1` で有効になる。4〜32トークンの可変長の値を出力形式に合わせて並べ、各候補をモデルで検証する。探索は標準ビルドで Rust、`QROX_BLOOD=1` ビルドで Blood が担当する。 記入例がない場合は `QROX_EXAMPLE_ONLINE=1` で[確定した1件目から書式を推定](profiles/m1-qwen4/online-example.md)できる。 `QROX_EXAMPLE_WRAPPER=1` はこの機能を有効にし、最初の値と区切りが確定した時点で次の開始記号も予測する。

`QROX_FIRST_COPY=1` はオンラインの書式推定を有効にし、出力冒頭が入力の行頭と一意に一致するとき、最初の値の続きも最大5トークン先読みする。追加のモデルは不要。

単独生成で先読み候補が途中で外れる場合、`QROX_VERIFY_PROBE=compact` で[語彙層の早期終了](profiles/rust-verify72.md#再配置した語彙重みを使う場合)を試せる。`QROX_HEAD_PANEL6=1` で再配置した重みも直接使える。Xeon 8573C の合成測定では36位置の語彙計算が先頭で外れると113.8 msから24.2 ms、14番目で外れると113.9 msから64.2 msに短縮。全候補一致ではわずかに遅くなるため既定は無効。`QROX_DRAFT_TRACE=1` で事前採点と語彙検証全体の時間を確認できる。

同じ設定で[単独生成の6位置検証](profiles/rust-verify72.md#単独生成の6位置検証)にも対応。EPYC 9V74 の合成測定で先頭の外れを検出できた場合、通常配置の語彙計算は30.21 msから15.36 msに短縮。実モデルでの検出率と生成全体の改善幅は未測定。

6系列すべてで転記候補が11個以上揃う場合、`QROX_SIX12=1 QROX_VERIFY36=1` で[各系列12位置の一括検証](profiles/m1-qwen4/online-example.md#6系列で12位置ずつ検証)を試せる。Expert の処理を72位置でまとめる。`QROX_SIX12_RESUME=1` を追加すると、[転記が途中でずれた後も直近12トークンが一致すれば再び延長できる](profiles/m1-qwen4/online-example.md#途中でずれた系列を12位置検証に戻す)。さらに `QROX_VERIFY72=1` で[語彙層も72位置まとめて走査](profiles/rust-verify72.md)できる。EPYC 9V45 の合成測定で stream の語彙層が約1.09倍。`QROX_GDN_LAZY_RECOVERY=1` で[復元用の射影記録](profiles/m1-qwen4/online-example.md#12位置の遅延復元)を約5.67 MiB削減できる。[先頭の候補が外れた場合](profiles/m1-qwen4/online-example.md#先頭で外れた系列の復元)は1層・1系列あたり192 KiBの一時配列も省く。層全体では速度改善が安定せず、既定では無効。

`QROX_LOOKUP_DIRECT=1 QROX_GDN_AFTER_FIRST=1` で[確定入力を処理した後のGDN状態を保存](profiles/m1-qwen4/online-example.md#確定入力を処理した後のgdn状態を保存)する。EPYC 9V74の合成測定で、6系列すべてが最初の候補で外れた場合はGDN 1層が1.030倍、全採用なら1.002倍。既定では無効。

`QROX_SIX12_PROMPT=1` を追加すると、[書式がない系列の入力転記](profiles/m1-qwen4/online-example.md#書式がない系列の入力転記)でも12位置まで検証できる。入力中に直近12トークンが一度だけ現れることを Rust または Blood で確認する。

1系列だけ転記がずれた後に `QROX_LOOKUP_RESYNC=1 QROX_SIX12_RETRY=1` で再試行する。さらに `QROX_SIX12_RETRY_WIDE=1` を指定すると、全系列で続きが一意に見つかった場合に[各11候補をまとめて検証](profiles/m1-qwen4/online-example.md#転記再開時の11候補検証)できる。`QROX_SIX12_RETRY_SYNC=1` を併用すると[6系列が同時に外れた場合](profiles/m1-qwen4/online-example.md#6系列が同時に外れた場合)も再試行できる。WIDE と `QROX_SIX12_RETRY_SPAN=1` を併用すると、[複数トークンの変更後に転記を再開する](profiles/m1-qwen4/online-example.md#複数トークンの変更後に転記を再開する)ための候補を探す。さらに `QROX_SIX12_RETRY_PERIOD=1` で[同じ間隔で転記がずれる場合の検証幅](profiles/m1-qwen4/online-example.md#同じ間隔で転記がずれる場合の検証幅)を短縮できる。いずれも既定は無効。
6系列の転記予定のうち最短の残りが1〜4候補なら、`QROX_PLAN_TAIL=1` で[転記の末尾と次の1位置をまとめて検証](profiles/m1-qwen4/rust-plan-tail.md)できる。全系列で確定済み出力と転記予定の先頭が一致する場合に限る。既定では無効。

[単独生成の可変幅の先読み](profiles/m1-qwen4/rust-adaptive.md) は `QROX_DRAFT_ADAPTIVE=1` で6〜36位置をまとめて検証する。実重みと短い数字列で検証回数は5回から1回に減ったが、速度向上は安定しなかった。 長い候補を外した後に再び幅を広げるには、キャッシュ再利用と併せて `QROX_DRAFT_RETRY=1` を指定する。 [周期的な変更](profiles/m1-qwen4/rust-adaptive.md#周期的な変更の後で先読みをまとめる) では、書式と直近2回の確定列が一致した範囲をまとめて検証する。

[72位置の転記検証](profiles/m1-qwen4/rust-draft72.md) は単独生成で `QROX_DRAFT_ADAPTIVE=1 QROX_DRAFT72=1` を指定する。長い転記例で検証回数は3回から2回に減り、再測定で平均生成時間が13.3%短縮した。高負荷時には遅くなり、結果が安定しないため既定では無効。 訂正後の再開は同ページの `QROX_DRAFT72_RESUME` を参照。

[転記候補の末尾を再検索](profiles/m1-qwen4/rust-overlap.md) するには `QROX_DRAFT_ADAPTIVE=1 QROX_DRAFT_OVERLAP=1` を指定する。単独生成の短い転記例で検証を2回から1回にまとめられたが、生成時間は入力やページ読み込みの影響を受けるため既定は無効。

Rust の単独・6列の greedy 生成では、全語彙を採点後、16行ずつ首位の更新が必要かを判定する。[選択処理と出力層全体の測定](profiles/greedy-score-groups.md) に M1 Pro と AMD EPYC 9V74 の結果を記載した。

[DFlash2 の CPU 先読みと実測](profiles/m1-qwen4/dflash.md) は `QROX_DFLASH=/path/to/model.safetensors` で単独生成時に有効になる。指定した Qwen4 用補助モデルの重みを Rust で読み込み、5候補を本体で検証する。履歴が128位置以上なら過去4位置のキーと値をまとめて処理する。候補の採用が低迷すると休止する。`QROX_LOOKUP=1 QROX_DRAFT_ADAPTIVE=1` を併用すると、履歴から最大36位置をまとめて検証し、候補を作れないときはDFlash2に戻る。既定のモデル構成に追加ダウンロードは不要。

AVX-512 VNNI 対応ビルドでは `QROX_DFLASH_PANEL=1` で補助モデルの MLP 重みを読み込み時に並べ替えられる。[EPYC 9V45 での補助モデル5層の比較](profiles/m1-qwen4/dflash.md#dflash2-の-mlp-を-avx-512-で6位置まとめて処理する) は実重みと合成履歴で1.31〜1.40倍。生成全体の倍率は未測定。

先読み時だけ候補を絞るには `QROX_DFLASH_VOCAB=8192` を追加する。先頭8192行と履歴のトークンを含む範囲を使い、本体の検証では全語彙を使う。[候補選択の測定条件と制約](profiles/m1-qwen4/dflash.md#履歴を使った候補語彙の絞り込み) を参照。 履歴の周辺行を省く実験は [QROX_DFLASH_SPARSE=1](profiles/m1-qwen4/dflash.md#履歴中のトークンだけを追加する実験) を参照。

単独生成で `QROX_DRAFT_TRACE=1` を指定すると候補作成・本体検証・復旧の時間を確認できる。[初回履歴の短縮](profiles/m1-qwen4/dflash.md#初回履歴の短縮) は `QROX_DFLASH_HISTORY=256` で試せる。短くすると採用率が下がる場合があるため既定は2047位置のまま。

[LocalMaxxer の速度比較](https://github.com/LocalMaxxer/LocalMaxxer/blob/9e79fe7884d0c8d0e74fcb51e85db691d7022f88/engine/src/runtime.rs#L2043-L2062) を参考に、先読み有効時に `QROX_DRAFT_RATE=1` を追加すると、単独生成と[6並列生成](profiles/m1-qwen4/rust-lookup6.md)で、各32トークン以上を要求した場合に先読みを実測で制御する。最初の生成トークンに続く3回は通常生成し、以後も通常生成の所要時間を移動平均で更新する。検証3回ごとにキャッシュ復旧を含む確定トークンあたりの時間が通常生成を上回れば12〜96トークン休止する。休止回数は `draft_rate_pauses`。既定は無効。速度比較だけを有効にしても補助モデルは読み込まない。6並列では全系列で確定したトークン数の合計を使う。

同時に [`QROX_DRAFT_EARLY=1`](profiles/m1-qwen4/dflash.md#早期休止) を指定すると、検証1〜2回でも直近の確定数が平均2個以下かつ累積の超過時間が通常生成1ステップ分以上なら24〜96ステップ休止する。既定は無効。
単独生成のDFlash2では [`QROX_DRAFT_MARGIN=1`](profiles/m1-qwen4/dflash.md#検証前の候補選別) で先頭2候補のスコア差を見て本体の検証前に休止できる。実験用で既定は無効。
同じ単独生成で [`QROX_DRAFT_TRIM=1`](profiles/m1-qwen4/dflash.md#候補の後半のexpert計算を省く) を指定すると、確信度の低い候補以降のExpert計算を一部省ける。既定は無効。 `QROX_LIVE_COLUMNS=1` を併用すると[共有Expertも残った位置だけ計算](profiles/m1-qwen4/rust-shared-tail.md#検証と生成末尾の共有expert)する。EPYC 9V45 の合成 FFN 1層で2位置を残す場合、従来の削減処理と比べ IQ4_XS で1.24倍、Q6_K で1.12倍。
`QROX_DRAFT_TRIM=1 QROX_LIVE_GDN=1` で[GDNの検証幅を絞る](profiles/m1-qwen4/dflash.md#gdnの検証幅を絞る)。単独生成で検証が2〜5位置に縮んだときだけ有効。既定は無効。
`QROX_DRAFT_TRIM=1 QROX_LIVE_QSA=1` で[QSAの検証幅を絞る](profiles/m1-qwen4/dflash.md#qsaの検証幅を絞る)。先頭の候補だけを検証する場合、残りの位置の KV 書き込みと Attention を省く。既定は無効。
[`QROX_DRAFT_PAUSE=1`](profiles/m1-qwen4/dflash.md#先読みを再開する間隔の調整) で候補選別を有効にし、見送りや不採用が続くと補助モデルの再試行を遅らせる。既定は無効。
単独の [DFlash2 と転記の併用](profiles/m1-qwen4/dflash.md#転記候補との連結) は `QROX_DRAFT_ADAPTIVE=1 QROX_DRAFT_BRIDGE=1` で試せる。書式から直接候補を作れる場合は補助モデルなしの経路とも比較する。

[単独生成の35トークン先読み](profiles/m1-qwen4/rust-draft36.md) は `QROX_DRAFT36=1` で試せる。注文表の検証回数は半減したが、測定順で速度の優劣が逆転したため既定は無効。

[先読み時の状態保存と復元](profiles/rust-gdn-recovery.md) に、保存領域の再利用と採用位置数ごとの計測結果をまとめた。AVX-512 VNNI 対応ビルドでは先読み棄却時の GDN 復元に 2 行ずつの更新とプリフェッチを使う。比較用に `QROX_GDN_RECOVER_PAIR=0` で従来版に戻せる。

[3〜5トークンの短い一致からの転記](profiles/m1-qwen4/rust-short-suffix.md) は `QROX_SHORT_SUFFIX=1` で通常の履歴検索に追加する。既定は無効。転記6件の保存済み出力を使った再生で本体呼び出しは35回から23回に減った。さらに `QROX_EXAMPLE_ONLINE=1` を併用し、[入力の隣り合う2行を使った推定](profiles/m1-qwen4/online-example.md#入力が値から直接始まる場合)を追加すると、同じ再生で14回になった。計算位置が増える例もあり、実モデルの時間短縮は未確認。

[履歴を使った投機的デコード](profiles/m1-qwen4/rust-lookup.md) は単独生成と[6並列生成](profiles/m1-qwen4/rust-lookup6.md)で `QROX_LOOKUP=1` を指定すると有効になる。6並列では `QROX_LOOKUP_TAIL=1` を追加すると、末尾4〜5個も24〜30位置にまとめて検証する。`QROX_LOOKUP_SHORT=1` なら末尾2〜5個を12〜30位置にまとめる。さらに `QROX_LOOKUP_SKEW=1` で1系列だけ先行したときに残り5系列の末尾をまとめる。追加で [`QROX_LOOKUP_GROUP4=1`](profiles/m1-qwen4/rust-lookup6.md#group4) を指定すると、残り4系列でもまとめて処理し、完了した系列のルーティング先の Expert 計算を省く。予測が外れた場合は検証中の射影結果を再利用する。対応ビルドでは単独の6〜36位置、または6系列各6位置の検証時に [GDN の行列コピーを省く](profiles/rust-gdn-recovery.md)。従来のコピーに戻すには `QROX_LOOKUP_DIRECT=0` を指定する。従来の再計算と比較するには `QROX_LOOKUP_REUSE=0` を指定する。[Blood の候補探索と照合](blood/lookup.blood) も独立してテストできる。

[履歴の先読みを編集後に再開する](profiles/m1-qwen4/rust-resync.md)には `QROX_LOOKUP_RESYNC=1` を追加する。複数トークンの変更にも対応する実験には代わりに `QROX_LOOKUP_SPAN=1` を指定する。単独生成と6並列に対応。既定は無効。
[DFlash2 の2位置検証](profiles/m1-qwen4/dflash.md#検証に必要な先頭2位置だけを採点する) では `QROX_DRAFT_TRIM=1 QROX_DRAFT_HEAD2=1` で語彙スコアの計算も絞れる。EPYC 9V74 の合成出力層（131072行）で14.663 msから7.345 msに短縮。`QROX_HEAD_PANEL6=1` で元の語彙行列を解放した場合にも、[2位置専用のVNNIカーネル](profiles/rust-head16.md#再配置済みの語彙層で2位置を検証する)を使える。生成全体への効果は未測定。

[検証幅に合わせた語彙採点](profiles/m1-qwen4/dflash.md#語彙の採点を検証幅に合わせる) は `QROX_DRAFT_TRIM=1 QROX_DRAFT_HEAD_COLUMNS=1` で有効。EPYC 9V74 の4スレッド合成テストで、6位置14.74 msに対し、従来の2位置8.05 ms、今回追加した3位置10.40 ms、4位置12.92 ms。5位置は遅いため6位置版を使う。`QROX_HEAD_PANEL6=1` では無効。

`QROX_DRAFT_TRIM=1 QROX_LIVE_GDN=1` では[再帰計算と畳み込みも検証幅に合わせる](profiles/m1-qwen4/dflash.md#gdnの状態更新を検証幅で止める)。2位置の検証と確定は、射影だけを絞る従来版に対してEPYC 9V74の合成GDN層で1.23倍、M1 ProのUD-Q4_K_M第0層で1.32倍（直接書き込み、4スレッド）。

[Expert の仕事量と読み出し順の比較](profiles/rust-expert-lpt.md) では、240位置の処理で動的キューを安定して上回る効果は確認できなかった。`QROX_EXPERT_LPT=1` と `local` は比較用で既定は無効。

先読みの12〜36位置の一括検証では `QROX_VERIFY_ROWS=48` または `96` で6列のまま首位を選択できる。[出力層と実モデルの測定](profiles/rust-verify-rows.md) では生成全体の短縮を確認できず、既定は64行。

[AVX-512 VNNI による語彙層の一括検証](profiles/rust-verify36-stream.md) は、6 系列では `QROX_LOOKUP=1`、単独生成では `QROX_DRAFT_ADAPTIVE=1` または `QROX_DRAFT36=1` と一緒に `QROX_VERIFY36=stream` を指定する。
[残差混合と入力埋め込みの並列化](profiles/m1-qwen4/rust-mix-ple.md) は `QROX_MIX_PARALLEL` と `QROX_PLE_PARALLEL` で個別に切り替えられる。
[PLE の投影結果の再利用](profiles/m1-qwen4/rust-ple-cache.md) は `QROX_PLE_CACHE=1` で試せる。最大512件、投影結果20 MiB。M1 Pro の短い合成転記で全114 IDが一致。生成全体の改善は未確認。
[先頭 GDN 層の入力投影の再利用](profiles/m1-qwen4/rust-gdn-memo.md) は Rust 版の `QROX_GDN_MEMO=1` で試せる。入力と投影結果は最大25.19 MiB。生成全体の改善は未確認のため既定は無効。
[6列の残差混合](profiles/m1-qwen4/rust-hc6.md) は `QROX_FUSE_GATE6=1` で試せる。
[6列で共有する Expert の並列化](profiles/m1-qwen4/rust-group-halves.md) は `QROX_GROUP_HALVES=1` で gate と up を並行実行し、down の出力行を二分する。M1 Pro の合成測定では改善が安定せず、既定は無効。

[Expert 内の gate と up の並行実行](profiles/rust-expert-join.md) は `QROX_EXPERT_JOIN=1` で試せる。Unix では `QROX_FFN_FAULTS=1` で FFN 区間のページフォルトを集計できる。

[Expert の行分割とルーター並列化](profiles/m1-qwen4/rust-expert-split.md) は `QROX_EXPERT_SPLIT=1` と `QROX_ROUTER_ROWS=1` で個別に試せる。
単独生成で `QROX_DOWN_SUM=1` を指定すると、down の出力を64行ずつ重み付き加算し、8個の Expert の出力バッファ計64 KiB を省く。既定では無効。
[6系列のルーター比較](profiles/m1-qwen4/rust-router.md) に Blood と Rust の合成試験、Rust の実モデル測定を記載した。
[Rust ルーターの可逆圧縮](profiles/rust-router-bf16.md) は `QROX_ROUTER_BF16=1` で試せる。さらに `QROX_ROUTER_PAIR=1` で6入力に AVX-512 の8行版を使う。EPYC 9V45 の4スレッド合成試験で、40層分のルーター処理が AVX2 4行版の1.709 ms から1.396 ms に短縮した。
`QROX_ROUTER_GROUPS=1` で12位置以上のルーター処理を6位置単位で並行実行できる。[EPYC 9V45 での比較](profiles/rust-router-bf16.md#複数の6位置タイルを同時に処理する) ではルーター単体が1.14〜1.22倍、72位置の FFN 層全体が0.99〜1.03倍。既定では無効。

[Rust FFN 1層の比較](profiles/rust-full-ffn.md) は1・6・30位置で計測した。`QROX_REUSE_OUTPUTS=1` で Expert の出力バッファを再利用できる。120位置未満はワーカーごと、120位置以上は[プール内で最大1個](profiles/rust-prefill480.md)を保持する。既定は無効。
[Q8_0 の入力スケールを SIMD 幅に展開する実験](profiles/m1-qwen4/rust-q8-expanded.md) は `QROX_PACK_Q8=expanded` で選択できる。EPYC 9V74 で既存の256ビット版を上回らず、既定の選択は維持している。

[Q6_K の最大6入力での共有](profiles/rust-q6-group.md) は AVX-512 VNNI と Arm dotprod のビルドで有効。同じ Expert に4件以上集まったときに適用する。

[Q6_K の16入力 SIMD](profiles/rust-q6-lanes16.md) は `QROX_PREFILL120=1 QROX_Q6_LANES16=1` で試せる。Xeon 8573C の全 Q6_K 合成 FFN で、120位置版からさらに18.1%短縮。
[Q4_K・Q5_K の16入力 SIMD](profiles/rust-q45-lanes16.md) は `QROX_PREFILL120=1 QROX_Q45_LANES16=1` で試せる。Xeon 6973P-C の合成 FFN で、Q6_K のみ16入力化した状態からさらに6.8〜14.2%短縮。

[Q6_Kの32位置処理](profiles/rust-q6-lanes16.md#32位置で展開を共有する) は `QROX_PREFILL240=1 QROX_Q6_LANES32=1 QROX_PANEL_MIN=12` で試せる。Xeon 6973P-C で記録済みの Expert 選択と合成重みを使うと、同じ下限12の16位置版に対して対象3構成で1.51〜2.38%短縮した。通常生成の1位置や6位置では発動しない。

[32位置で重みの展開を共有する実験](profiles/rust-q45-lanes16.md) は `QROX_PREFILL240=1 QROX_Q45_LANES32=1` で試せる。Xeon 8370C の合成 Expert 処理で、`QROX_PANEL_MIN=12` の16位置版に対し、Q4_K・Q5_K の gate・up を含む3構成は1.12〜3.20%短縮、Q5_K の down のみの構成は0.38%増加。単独・6並列の逐次生成には適用されない。

AMD 向けの AVX-512 VNNI・BW・AVX2 ビルドでは、Rust の生成時に [Q6_K の入力和補正と水平加算](profiles/rust-q6-packed.md) を自動選択する。単独リクエストでは1入力の行列積に連続4ブロック版も使う。6並列では2・3・5・6位置から選ばれた Expert に連続2ブロック版を使う。この変更だけを無効にするには `QROX_Q6_TWO=0`、従来の Q6_K に戻すには `QROX_Q6_FUSED=0` を指定する。

[Q6_K の down で入力を行ごとに読み直す実験](profiles/rust-q6-packed.md#入力再読み込みの実測) は `QROX_Q6_TWO=1 QROX_Q6_RELOAD_DOWN=1` で試せる。EPYC 9V45 で6系列の Expert 選択を再生した合成測定では96件の合計時間が1.2〜2.6%短縮した。既定は無効。

[Q6_K の16ビット補正](profiles/rust-q6-packed.md) は `QROX_Q6_PACKED=1` で有効になる。補正配列の容量は半分になる。EPYC の合成 FFN では `QROX_Q6_CENTERED=small` と併用して6位置で改善したが、単独と30位置では改善が安定せず、既定は無効。

[Q6_K のゼロ点補正](profiles/rust-q6-centered.md) は AVX-512 VNNI 向けの実験機能。`QROX_Q6_CENTERED=small` は1・2入力、`QROX_Q6_CENTERED=1` は最大6入力に適用する。EPYC の合成試験で30位置の処理が遅くなる場合があり、既定では無効。

[Q4_K・Q5_K の最大6入力での共有](profiles/m1-qwen4/rust-share-q45.md) は `QROX_SHARE_Q45=1` で試せる。旧実装では M1 Pro の956 ID 入力で `QROX_FFN30=1` と併用すると初回応答が4.9%短縮。短い6系列では再測定で逆転したため 当時の M1 では既定で無効にしていた。[Arm DotProd の共有処理](profiles/rust-six-routes.md) は `QROX_SHARE_Q45=1 QROX_SHARE_IQ4=1` で試せる。M1 では引き続き既定で無効。[Blood の Q4_K 試作](blood/q4.blood) は単体ベンチ用。

[Routed Expert の SIMD SiLU](profiles/m1-qwen4/rust-simd-silu.md) は `QROX_SIMD_SILU=1` で有効。AVX-512F と NEON に対応し、指数関数の近似で出力が変わるため既定では無効。

[Q8_0 / Q8_K の入力の SIMD 量子化](profiles/m1-qwen4/rust-simd-quant.md) は AArch64 と AVX-512 VNNI 対応ビルドの生成時に既定で有効。`QROX_SIMD_QUANT=0` で従来版と比較できる。

[Q4_K / Q5_K の補正計算](profiles/m1-qwen4/rust-fixed-k.md) は `QROX_FIXED_Q4=1`、`QROX_FIXED_Q5=1` で個別に有効化できる。AMD の AVX-512 VNNI 向けビルドでは既定で有効。各変数に 0 を指定すると従来版に戻る。
[6系列の共通入力を1回だけ処理する](profiles/m1-qwen4/rust-prefix.md) 機能は `--generate6` で標準有効。`QROX_PREFIX=0` で無効にできる。
[一部の系列だけが共有する入力の再利用](profiles/m1-qwen4/rust-prefix-groups.md) は、全件共通部分を除く入力の25%以上かつ120トークン以上を省ける場合に自動で有効になる。`QROX_PREFIX_GROUPS=0` で無効、`1` で閾値を外せる。分岐点の検出は通常 Rust、`QROX_BLOOD=1` ビルドでは Blood が担当する。

[トークン ID から全語彙のスコアまで](profiles/m1-qwen4/rust-forward6.md) は Rust 単体の `--forward6` で PLE と最終出力層を含めて実行する。UD-Q4_K_M の合成入力6件で次トークンの第1候補を固定版 llama.cpp と照合した。

[Rust 単体での40層の接続と長文 Attention の計測](profiles/m1-qwen4/rust-stack6.md) では、合成入力で6系列の投影共有と KV キャッシュの再利用を検証した。この計測では PLE と最終出力層を除外した。

[Blood での SIMD 試作と測定結果](blood/README.md) は GDN の状態更新、Q8 の6系列投影、Q6_K の Expert 演算を単独で検証できる。

[再帰型30層での6系列の比較](profiles/m1-qwen4/rust-linear6.md) は Rust 単体で `--linear6 all` を使い、残差の混合から FFN までを層ごとに計測する。

[Rust 版の実測と再現手順](profiles/m1-qwen4/rust-q8.md) を参照。Rust 単体の CLI は GGUF から Q8_0 行列、指定した Q6_K Expert、または指定層のルーターと選択された8 Expertを読み、合成入力で計測する。サーバーでは `QROX_RUST_Q8=1` で連続配置の Q8_0 単列演算を Rust に切り替えられる。初回実行ログは `QROX_RUST_Q8 active`。[Rust Expert のプロファイル](profiles/m1-qwen4/rust-expert.md) に単体実行とサーバーの実測を記録した。サーバーで通常配置の Q5_K と Q6_K を試すには `QROX_RUST_EXPERT=56`、Q4_K と IQ4_XS も含めるには `1` を指定する。

`target/release/qrox "$SHARD" --ffn all` で全40層の共有 Expert を含む FFN を層別に計測できる。[Rust 版 FFN の検証と IQ4_XS の実測](profiles/m1-qwen4/rust-ffn.md) を参照。

`target/release/qrox "$SHARD" --gdn 0` は再帰型 Attention を1層ずつ Rust で実行する。[全30層の状態更新の照合と処理時間](profiles/m1-qwen4/rust-gdn.md) を参照。

[llama.cpp の固定リビジョン](https://github.com/ggml-org/llama.cpp/tree/525dba5653262812d0a607e9ef1d81a9c74a2fee) に Rust の処理分配を組み込む。サーバーの GGUF 読み込み、グラフ、標準の量子化内積、生成処理には upstream を使う。両ビルドとも実行ホスト向けにコンパイルする。Q5_K では専用の AVX-512 VNNI 内積を選べる。

- [対象の GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M) は gate/up が IQ4_XS、Q4_K、Q5_K、down が Q5_K、Q6_K。出力層は Q8_0。
- `src/lib.rs` は 256 個から選ばれた 8 個の expert の出力行を 16 行単位で分割する。たとえば 1 系列、32 スレッド、512 行では各スレッドが 1 expert の 128 行を担当する。
- `QROX_DECODE=1 ./build.sh` で有効になる `decode.inc` は各スレッドのローカル領域で入力を Q8_K に変換し、選択 ID を直接参照する。共有の対応表と演算内の同期を省く代わりに、一部の入力変換が重複する。速度低下もあり得る。
- `ggml.patch` が上記の分割処理を通常経路と repack 経路に組み込む。対象形状の 1〜8 トークンに適用し、他は既存経路に戻す。モデル名での制限はない。

- `fusion.inc` は `QROX_FUSION=1 ./build.sh` で有効になる。通常配置の独立した Gate と Up が同じ入力と ID を使い、結果が SwiGLU だけで消費される場合に融合する。1〜8 入力で中間結果をスレッド内に保持。結合済みの重みや repack では適用しない。
- `QROX_PACK=1` は実行時の実験設定。VNNI 対応ビルドで CPU_REPACK が選ばれる Q5_K のみを対象に、読み込み時に 2 行を 352 バイト単位に再配置する。Expert ごとに入力をまとめ、同じ重みに対し最大 4 入力を同時計算する。入力処理でも有効。元の GGUF は変更しない。

## 実行

Linux x86_64 の測定ホスト上で Git、CMake、C/C++ コンパイラ、Rust stable、Python 3 を用意する。モデルのダウンロードには Hugging Face CLI を使う。分割ファイルの合計は約 35.2 GB。ソースとビルド分の空き容量も必要。

```sh
./build.sh --verify-only
./build.sh
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad \
  --include 'UD-Q4_K_M/*.gguf' --local-dir build/model
model=build/model/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
QROX_PACK=1 build/qrox/bin/llama-completion -m "$model" -ngl 0 -c 4096 -t 32 -n 64 -p 'The capital of Japan is'
QROX_PACK=1 python3 bench.py "$model"
```

上の実モデル測定は AVX-512 VNNI 向け。再配置を使わない対照実験では `QROX_PACK=1` を外す。bench.py と workload.py は再配置を指定したとき、読み込みログから対象テンソル数を数え、0 件なら測定を中止する。

`--verify-only` はモデル不要。Rust の分割テストに加え、合成データで通常配置の 6 種の行列と 1、2、4、6、8 トークンの出力を、同じ入力の先頭部分を含む 9 トークンの汎用経路と全要素比較する。Q5_K の再配置後も同じ比較を行う。AVX-512 VNNI 非対応環境ではスカラー実装で配置を確認する。絶対誤差の上限は合成グラフで 1e-4。モデル全体での生成一致は別途検証が必要。

## 比較方法

`bench.py` は llama-batched-bench でランダムな入力 256 トークン、生成 128 ステップを使う。系列数 B ごとに S_TG（合計 tokens/s）を比較する。B=1 が単一生成、B=2,4,6,8 が同時生成。実際の HTTP リクエスト、サンプリング、待ち時間は含まない。

両実装の実行順を交互に入れ替え、8、16、24、32 スレッドの各 3 回の中央値から、それぞれ最速の設定を選ぶ。結果は build/results.jsonl に保存する。再測定時は `--out build/second.jsonl` のように別名を指定する。短い動作確認には `--threads 32 --runs 1` を使える。

この変更は routed MoE の一部だけを対象にする。仮に変更対象が元の実行時間の 75% 以下なら、その部分をどれだけ高速化しても全体の 4 倍には届かない。次の判断には EPYC 上の実測とプロファイルが必要。

## MoE のプロファイル

モデルをダウンロードせずに通常配置の CPU 演算を比較できる。下の例では 32 スレッド、各 150 回。先読みを無効に戻すには環境変数を付けずに再ビルドする。

```sh
./build.sh --verify-only
./profile.sh 32 150
QROX_DECODE=1 QROX_PREFETCH=1 ./build.sh --verify-only
./profile.sh 32 150
```

同じ乱数シードで 256 個の expert から各系列 8 個を毎回選び直す。各 expert は別アドレスで、重みの値は 8 パターンを繰り返す。常駐スレッドを使い、初めの 8 回を捨ててグラフ実行時間の中央値と p95 を CSV に出力する。順序は base → qrox → qrox → base。通常配置では出力の累積ハッシュを照合する。再配置した Q5_K と Q4_K は同一ビルド内でハッシュの再現性を確認し、ビルド間では一時保存した参照出力と全測定反復の全要素を比較する。最大絶対誤差の許容値は 0.0001。

集計値は各 2 回の中央値を平均し、MTP を除く 40 層の gate/up/down の出現数で加重した合計。IQ4_XS、Q4_K、Q5_K の gate/up がそれぞれ 16、48、16 回、Q5_K、Q6_K の down が 32、8 回。グラフ呼び出しの費用も含むため、モデル全体での時間配分や tokens/s はこの値だけでは決まらない。特に x86 の repack 経路は別途モデルで測る必要がある。

`QROX_PREFETCH=1` は通常配置の Q5_K down で 2〜8 トークンのときに 4 行先の重みを先読みする実験。対象 CPU での効果は未確認のため既定は無効。

## 長文の合成負荷

```sh
./build.sh
python3 bench.py "$model" --parallel 1 6 --prompt 4096 --generate 128 --out build/long.jsonl
```

入力処理速度、生成速度、両方の合計時間を個別に比較する。各指標が最良になるスレッド数は異なる場合がある。4096 は実験例。実際の抽出評価には同じ文書、プロンプト、生成設定、採点条件が必要になる。

### 手元の計測記録

Apple M1 Pro、通常配置の合成 MoE 演算。倍率は同じ測定セットの base / qrox。CSV は `python3 summarize.py profiles/m1-2` で再集計できる。

| ディレクトリ | スレッド | 反復 | B=1 | B=6 |
|---|---:|---:|---:|---:|
| profiles/m1-2 | 2 | 150 | 1.191× | 1.150× |
| profiles/m1-6 | 6 | 100 | 0.862× | 1.174× |
| profiles/m1-2-prefetch | 2 | 150 | 1.171× | 1.199× |

バックグラウンド負荷が高く、とくに 6 スレッドでは測定のばらつきが大きい。先読みは B=1 では動かず、測定セット間で base の所要時間も変わるため、先読み単体の効果は確定できない。この表は Apple Silicon での結果に限る。

## x86 の測定

[EPYC 9V45](https://github.com/bokuweb/qrox/actions/runs/51926881533) では Q5_K 内積が 1 入力で 1.065〜1.125 倍、4 入力で 1.381〜1.478 倍。Gate と Up の融合は 2 スレッドで 0.978〜1.001 倍のため既定で無効。この実行では B=128 のハッシュ不一致で停止した。以降は上記の要素別検査を実施。

[EPYC 9V74 の再配置テスト](https://github.com/bokuweb/qrox/actions/runs/51927424577) は GitHub Actions、2 スレッド。Expert 演算の加重合計は B=1 で 26.20 → 21.99 ms（1.192 倍）、B=6 で 154.91 → 128.63 ms（1.204 倍）。B=128 の Q5_K のみは 1.582 倍。最大絶対誤差は B=1 と 6 で 0、B=128 で 0.000026703。B は演算の入力数。6 件同時に送信しても全層で B=6 になる保証はない。

[Xeon 6975P-C の再配置テスト](https://github.com/bokuweb/qrox/actions/runs/51927174024) では 2 スレッドで B=1 が 1.024 倍、B=6 が 1.169 倍、B=128 の Q5_K のみで 1.887 倍。Q5_K の最大絶対誤差は B=1 と 6 で 0、B=128 で 0.000026703。いずれも合成演算。出力層、Attention、サーバー処理などは含まない。

[全 5 形状に拡張した Xeon 6975P-C の測定](https://github.com/bokuweb/qrox/actions/runs/51927599973) では B=1 で 1.029 倍、B=6 で 1.181 倍、B=128 で 1.285 倍。B=128 の Q5_K は 1.644〜1.766 倍、他の量子化は 0.994〜1.027 倍。2 スレッド、B=128 は各試行 5 反復。実際の入力長や Expert 選択の偏りで結果は変わる。

[Xeon 6975P-C の結果](https://github.com/bokuweb/qrox/actions/runs/51925882071) では、単一 Expert の同じ重みを反復する Q5_K 内積で、通常の vec_dot 比 1 入力 1.165〜1.168 倍、4 入力 1.510〜1.603 倍。8 条件で最大絶対誤差 0。読み込みや振り分けは計測外。同じ実行で従来の Rust 分割は 2 スレッドの通常配置の加重合計で B=1 が 0.908 倍、B=6 が 0.983 倍だったため、分割は既定で無効。M1 の表は分割を有効にした過去の測定。

```sh
QROX_PACK=1 ./profile.sh 32 150
QROX_TRACE=1 QROX_PACK=1 build/qrox/bin/llama-completion -m "$model" -ngl 0 -t 32 -p 'Hello' -n 128 2>build/trace.log
python3 trace.py build/trace.log
```

B=128 の追加測定は全 5 形状が対象。旧版の Q5_K だけの記録は別表示する。ウォームアップ 2 回、反復数は指定値の 1/16（最低 3 回）。`QROX_TRACE` は演算開始から同期までのスレッド 0 の経過時間をグラフ別に集計する。ログ処理の影響を避けるため速度比較時は変数を外す。Expert の分類は入力幅 512 を down とみなす対象モデル向けの近似。

## 単独生成と 6 件の抽出

[Strata の Qwen での運用](https://github.com/kossum/strata/blob/main/docs/QWEN36.md) を参考に、単独時と並列時の MTP 設定を別々に評価する。MTP には固定版 llama-server の draft-mtp を使う。`cases.json` は `single` に単独用の文字列、`docs` に下記形式の要素を 6 件入れる。各 prompt は必要なチャットテンプレートを適用済みの文字列。サーバーの /completion にそのまま渡す。

```json
{"prompt":"文書と抽出指示","expected":{"a":"東京","b":1,"c":"赤","d":"東","e":true}}
```

```sh
python3 workload.py "$model" cases.json --modes base qrox pack dynamic mtp1 mtp2 mtp4 --runs 3
```

単独は 128 トークン固定。抽出は 6 件同時、各最大 512 トークン。温度 0、プロンプトキャッシュ無効。各条件でサーバー起動後に測定し、ロード時間を除く。出力全体を JSON として解析し、指定 5 項目を型と値で比較する。全反復で 30/30 の設定のみを 6 件の完了時間で順位付けする。元の採点方式が異なる場合は同一条件の比較にはならない。`end_to_end_tps` は全出力トークン数を入力処理込みの完了秒数で割る。単独生成の `single_tps` はサーバーの生成速度。MTP は候補数と採用数を記録し、候補がなければ失敗する。MTP と再配置を併用するには `--pack-mtp` を付ける。ログはローカルの build/workload に保存し、機密文書を含み得るため共有前に確認する。


## CPU Expert の分割方式

[RustingStrata の batch_rows](https://github.com/RustingStudio/RustingStrata/blob/29d5097ca2722f511c42cdb5714675a544079539/src/cpu_moe.rs#L4616-L4646) と [KTransformers の CPU ワーカープール](https://github.com/kvcache-ai/ktransformers/blob/ae67a6b0d5b55a13d557dcd6ee5a8af20e8b7876/kt-kernel/cpu_backend/worker_pool.cpp#L167-L218) の共通点は、処理を終えたスレッドが共有カウンタから次の仕事を取ること。qrox は ggml のスレッドプールと既存の入力変換後の同期を使う。Q5_K の 1 タイルは入力幅 2048 で 64 行、512 で 256 行を基本にし、仕事が少なければ 16 行まで半減する。各タイルは同じ Expert に入った最大 4 入力を処理する。[ik_llama.cpp の AVX-512 K 量子化カーネル](https://github.com/ikawrakow/ik_llama.cpp/blob/34eb4f67b42ef7c61fdc10a561022788bc3c9191/ggml/src/iqk/iqk_gemm_kquants.cpp#L380-L419) にも、展開した重みを複数の入力で使う構造がある。

```sh
QROX_COMPARE_ROWS=1 ./profile.sh 32 150
QROX_PACK=1 QROX_DYNAMIC=1 python3 bench.py "$model" --out build/dynamic.jsonl
```

分割だけを比較する最初のコマンドでは両側とも qrox を使い、base 列が固定、qrox 列が動的。全出力の累積ハッシュ一致を要求する。AVX-512 VNNI 非対応の開発機では `QROX_PACK=test-scalar` を併用して正しさだけ確認する。workload.py は `pack` が固定、`dynamic` が動的。MTP 併用時の再配置は固定分割。

[分割方式の比較結果](https://github.com/bokuweb/qrox/actions/runs/51928258649) は Xeon 6975P-C、2 スレッド、固定 → 動的 → 動的 → 固定。15 条件の出力ハッシュが一致した。

| 入力数 | 固定の加重合計 | 動的の加重合計 | 固定 / 動的 |
|---:|---:|---:|---:|
| 1 | 53.68 ms | 44.44 ms | 1.208 倍 |
| 6 | 201.07 ms | 209.24 ms | 0.961 倍 |
| 128 | 2590.44 ms | 2672.62 ms | 0.969 倍 |

B=1 の改善は主に Q5_K down（597 → 365 µs）。B=6 と 128 で低下したため既定は固定。共有ランナーでの単一測定セットなので、EPYC の 32 スレッドでの採用判断は保留。別の実行で計測した llama.cpp 比と掛け合わせない。

## 文書からの投機候補

`python3 workload.py "$model" cases.json --modes base copy4 copy8 copy16 --runs 3` は固定版 llama.cpp の ngram-simple を使う。直前の 3 トークンと一致する部分を履歴から探し、続く最大 4、8、16 トークンをモデルが検証する。`--pack-copy` で再配置を併用できる。候補が見つからなければ通常生成に戻る。各リクエストの timings と、入力時間＋生成時間が最長のリクエストの内訳を記録する。6 件は重なるので各リクエストの時間を合算しない。

単独比較に base があれば基準と全 128 トークンの ID が一致した設定だけを採用する。複数回の base が異なる場合も判定を保留する。4 倍の目標と残り倍率は同時測定した base から計算する。


## Q4_K の追加比較

`QROX_Q4=1` は `QROX_PACK=1` に加えて指定する。Q4_K の Gate と Up は 2 行分の 256 要素ブロックを 288 バイトに並べ替える。Q5_K の上位ビット処理はコンパイル時に省く。比較用の `pack` は Q5_K のみ、`pack4` は Q5_K と Q4_K の両方を対象とする。Q4_K が一つも再配置されなければ pack4 をエラーにする。

```sh
QROX_Q4=1 ./build.sh --verify-only
QROX_Q4=1 QROX_PACK=1 ./profile.sh 32 150
QROX_Q4=1 QROX_PACK=1 python3 bench.py "$model" --out build/pack4.jsonl
python3 workload.py "$model" cases.json --modes base pack pack4 dynamic copy8 mtp2 --runs 3
python3 -m unittest test_workload
```

## 1 入力だけ動的に分配する設定

`hybrid` は Q5_K を再配置し、各演算で Expert ID の入力列が 1 列のときだけ共有カウンタを使う。長いプロンプトや複数入力の処理は固定分割に戻る。リクエスト数が 6 件でも、最後に 1 件だけ残れば切り替えられる。Xeon の分割比較を基にした実験設定で、既定では無効。

```sh
QROX_COMPARE_ROWS=1 QROX_ROW_MODE=decode ./profile.sh 32 150
python3 workload.py "$model" cases.json --modes base pack hybrid dynamic --runs 3 --out build/scheduling
```

## EPYC 9V74 での Q4_K と Q5_K の同時再配置

[GitHub Actions のログ](https://github.com/bokuweb/qrox/actions/runs/51940711689)。2 スレッドで合成した Expert 演算 120 回分の加重合計。左の 3 列と右の 1 列は別々の測定。最終列は再配置済みの固定分割の時間を動的分割の時間で割った値。

| 入力数 | llama.cpp | 両方再配置・固定 | llama.cpp 比 | 固定 / 動的 |
|---:|---:|---:|---:|---:|
| 1 | 25.12 ms | 21.69 ms | 1.158 倍 | 0.907 倍 |
| 6 | 149.97 ms | 127.02 ms | 1.181 倍 | 0.925 倍 |
| 128 | 2789.26 ms | 2179.05 ms | 1.280 倍 | 0.983 倍 |

Q4_K だけでは順に 0.935、0.952、1.121 倍。128 入力の Q5_K down は 1.730 倍。単独生成では Q5_K のみの固定分割を優先して試す。長文では Q4_K も含む設定と比較する。この測定では動的分割が全条件で遅かった。上記の hybrid はこの測定後に追加したもので、手元のスカラー経路で固定分割と 15 条件の出力ハッシュが一致した。EPYC での hybrid は未測定。

## Q8_0 の重みと演算時間

`python3 weights.py /path/to/UD-Q4_K_M/*.gguf` は全シャードのヘッダーを読む。通常生成の 40 層で各重みを 1 回使い、ルーティング先は各層 256 個のうち 8 個と仮定する。埋め込み参照と MTP 用の blk.40 は除く。対象リビジョンで合計 3,190,034,944 バイト、Q8_0 は 2,401,189,888 バイト（75.27%）。107.2 tok/s なら毎秒約 342 GB の論理データ量になる。キャッシュ、入力間の共有、KV、作業領域を含む実メモリ帯域や演算時間の比率は別に測る。

`QROX_Q8=1` は AVX-512 VNNI 向けに Q8_0 を 16 出力行ずつ同じバイト数に並べ替える。符号付き重みに 128 を加算しておき、入力ブロックごとに補正項を計算する。ロード時間は増える。複数入力で重みを共有し、`QROX_Q8_WIDTH=4` で共有幅を 4 に制限できる。

[初回の Xeon 6975P-C 測定](https://github.com/bokuweb/qrox/actions/runs/51942158753)。2 スレッド、合成した同一行列を反復し、通常の ggml と比較した中央値。共有幅 4。出力層の初回再配置 219.34 ms は演算時間から除外した。

| 入力幅 × 出力行 | 1 入力 | 6 入力 | 128 入力 |
|---|---:|---:|---:|
| 2048 × 248320 出力層 | 1.644 倍 | 1.989 倍 | 未測定 |
| 2048 × 12288 QKV gate | 1.281 倍 | 1.809 倍 | 3.496 倍 |
| 4096 × 2048 出力投影 | 1.241 倍 | 1.272 倍 | 3.704 倍 |
| 256 × 8192 HC | 1.559 倍 | 1.985 倍 | 4.634 倍 |

同じ実行で Q4_K と Q5_K のスケール展開を SIMD 化し、16 ビットの部分和に VNNI の dpwssd を使った Expert 120 演算の加重合計は 1 / 6 / 128 入力で 1.321 / 1.398 / 1.902 倍。どちらもモデル全体や EPYC の速度には換算できない。

```sh
QROX_OUTPUT=1 QROX_Q8=1 build/dense 32 12
python3 workload.py "$model" cases.json --modes base dense pack combined --runs 3 --out build/dense-runs
python3 workload.py "$model" cases.json --modes base combined copy8 mtp2 cascade \
  --dense-spec --pack-copy --pack-mtp --runs 3 --out build/spec-runs
```

`dense` は Q8_0、`combined` は Q8_0 と Q5_K を再配置する。`--dense-spec` は投機生成でも Q8_0 を有効にする。再配置数を起動ログで確認する。`QROX_TRACE=1` の集計は Q8_0 を行列形状と入力行数（1、2〜6、7 以上）で分類する。入力行数はリクエスト数と異なる場合がある。

`cascade` は履歴から最大 8 トークンを提案し、候補がなければ MTP で最大 2 トークンを提案する。qrox の ngram-simple は後続が短すぎる一致を飛ばし、最大 8 箇所の候補を直前の文脈の一致長、次に候補長で選ぶ。MTP 対応の重みが必要。単独生成は 128 トークンの ID 一致、抽出は全反復 30/30 を満たす結果だけを比較する。

### 6 入力の重み共有とカバー範囲

[共有幅の比較](https://github.com/bokuweb/qrox/actions/runs/51942535140) は同一 Xeon 6975P-C の 2 スレッド。6 入力の QKV gate は幅 4 で 1204.3 µs、幅 8 で 771.3 µs。出力層は 34758.7 µs から 29615.5 µs。幅 8 の測定で通常演算比はそれぞれ 2.376 倍と 2.417 倍。幅ごとに順番に計測したため実行時の負荷による差も含む。

その後、8192 × 260 の行列 80 枚について先頭 256 行を再配置し、末尾 4 行は通常の内積で計算するようにした。対象 GGUF の Q8_0 のうちタイルで処理できる重みは 2,398,404,608 バイト（99.884%）。実行時の再配置有無はサーバーログで確認する。

```sh
QROX_OUTPUT=1 QROX_Q8=1 build/dense 32 12 >build/dense-32.log
python3 weights.py /path/to/UD-Q4_K_M/*.gguf --profile build/dense-32.log
```

各形状の測定中央値に GGUF 内の出現回数を掛け、測れた行列に限って合計する。128 入力は出力層を除外する。行列を繰り返し使う合成テストなので、モデル全体を順番に読むときとキャッシュの効き方が異なる。6 入力の合計にもリクエスト待機や文書の読み込みは含まない。

## AMD EPYC 9V74 の Q8_0 全形状

[ad5bbc1 の実行ログ](https://github.com/bokuweb/qrox/actions/runs/51942933594)。GitHub Actions、2 スレッド、合成重み。Q8_0 は幅 8 の中央値を全形状で加重。Expert は別の合成グラフで Q4_K と Q5_K をともに再配置し、固定分割した。入力数は演算に渡す行数であり、文書件数を表さない。

| 入力数 | Q8_0 通常 → 再配置 | Q8_0 倍率 | Expert 通常 → 再配置 | Expert 倍率 |
|---:|---:|---:|---:|---:|
| 1 | 52.22 → 43.99 ms | 1.187 | 26.10 → 27.99 ms | 0.932 |
| 6 | 208.18 → 72.27 ms | 2.881 | 153.99 → 162.05 ms | 0.950 |
| 128 | 1972.37 → 701.67 ms | 2.811 | 2803.98 → 1948.95 ms | 1.439 |

[幅 4](profiles/epyc-9v74-dense/width4.txt) と [幅 8](profiles/epyc-9v74-dense/width8.txt) の生データを保存した。6 入力の加重合計は幅 4 が 70.60 ms、幅 8 が 72.27 ms で、Xeon で見られた短縮が AMD でも得られるとは限らない。

単独生成の出力層は両測定で通常演算の方が速い（再配置で 0.946、0.944 倍）。この結果を受けて追加した `body` は Q8_0 のうち出力層だけ通常演算を維持し、Expert も通常配置を使う。出力層の計算は省略しない。実モデルでの効果は未測定。

```sh
python3 weights.py /path/to/UD-Q4_K_M/*.gguf --profile profiles/epyc-9v74-dense/width8.txt
python3 workload.py "$model" cases.json --modes base body dense combined --runs 3 --out build/epyc
```

### EPYC での Expert 選択と可変長の投機生成

[EPYC 9V74 の再測定](https://github.com/bokuweb/qrox/actions/runs/51943494507) は 2 スレッド、合成 Expert 120 演算の加重合計。入力数 1 / 6 / 128 で Q4_K と Q5_K の両方を再配置すると 0.921 / 0.958 / 1.442 倍、Q4_K だけで 1.019 / 1.029 / 1.114 倍。単独生成と長文では最適な設定が異なる可能性がある。モデル全体の速度は未検証。

`QROX_PACK=1 QROX_Q4=only` は Q5_K を通常配置に保つ。workload.py の `q4only` はこの設定、`body4` はさらに出力層以外の Q8_0 を、`dense4` は出力層を含む Q8_0 を再配置する。

`adaptive` は履歴コピーの候補長をリクエストごとに 4 から始め、上限まで全採用なら倍増、途中で外れれば採用数 + 2 にする（最大 16）。`adaptive-mtp` は最大 8、候補がない時は MTP を最大 2 トークン使う。直接 llama-server を使う場合は ngram-simple と `QROX_ADAPT_COPY=1` を併用する。小型 stories260K の反復入力で固定長 16 と可変長の 128 トークンは base と一致し、採用数 / 候補数は 37 / 102 と 35 / 56。Qwen4 の結果は [M1 Pro の実測](profiles/m1-qwen4/README.md) に記載。

`replay` は `adaptive` と同じ候補を作り、候補長 4 以下では再帰層の状態全体の保存・復元を省く。直接実行する場合は ngram-simple 単独で `QROX_ADAPT_COPY=1 QROX_COPY_REPLAY=1` を指定する。5 以上は通常のチェックポイント処理を使う。workload.py は起動時に巻き戻せる長さが 4 であることを確認する。既定では無効。

`--copy-key-size N` は履歴照合の最小長を変更する（既定 3、各モードの最大候補長以下）。単独生成の比較では `--modes base adaptive replay` のように base を先頭に置く。最初の base 測定以降、先頭から連続で一致した生成 ID 数を `matching_prefix` に記録する。生成 ID 自体はファイルに残さない。順位判定は従来どおり 128 トークン全体のハッシュを使う。


```sh
python3 workload.py "$model" cases.json --modes base q4only body4 dense4 --out build/q4-only
python3 workload.py "$model" cases.json --modes base copy16 adaptive cascade adaptive-mtp --out build/adaptive
```

### 合成プロンプトでの動作確認

`smoke_cases.py` は GGUF の Qwen4 テンプレートで reasoning effort を off にし、日本語の説明文生成と、18 行の台帳から 5 項目を抽出する 6 件を作る。実運用の長文 6 件とは別に集計する。`--single-only` は単独生成 128 トークンだけを比較する。`--six-only` は 6 件同時抽出だけを実行する。`--no-checkpoints` は両サーバーに `--ctx-checkpoints 0` を渡す。独立した入力で、途中状態の保存による分割の影響を調べる際に使う。`--low-memory` は再配置と起動時のウォームアップを無効にするため、初回のページ読み込みも計測に影響する。再配置を要求するモードとは併用できない。

6 件の `estimated_last_prefill_ms` は各回答の受信完了時刻（全体の計測開始からの `completed_ms`）からサーバーの `predicted_ms` を引き、最大値を取ったもの。待ち時間を含めて全件が生成に入るまでの目安で、通信と JSON 読み取りの時間も含む。`critical_prompt_ms` と `critical_decode_ms` は最後に受信した回答のサーバー計測値。リクエストごとに開始時刻が違うため、合計が全体の所要時間に一致するとは限らない。

```sh
python3 smoke_cases.py > build/synthetic.json
python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 --single-only --low-memory --modes base adaptive adaptive-mtp --out build/smoke
python3 workload.py "$model" build/synthetic.json --ctx 2048 --limit 128 --modes base body4 dense4 adaptive-mtp --out build/synthetic-all
```

Q8_0 再配置時の実験フラグ `QROX_CONTIGUOUS=1` は連続するタイルを同じスレッドに割り当てる。`QROX_SPLIT=1` は 1 入力の整数積和を 2 系列に分けて足し、浮動小数点への変換順は維持する。どちらも既定で無効。

### Dense 重みの軽量化を試す場合

[UD-Q4_K_M の再量子化手順と実測](profiles/m1-qwen4/README.md#dense-行列だけを再量子化する実験)。実験用の `--candidate-model` は `base` に元のモデル、他のモードに指定した比較用モデルを渡す。トークン列や抽出結果が変わる可能性があるため、通常の速度ランキングから除外する。単独生成の一致率と速度が低下したため、既定では元の重みを保持する。

### 独立した台帳行を検索してから抽出する

```sh
python3 smoke_cases.py > build/key-source.json
python3 workload.py "$model" build/key-source.json --modes qrox --threads 6 --ctx 2048 --low-memory --runs 1 --six-only --out build/full
python3 workload.py "$model" build/key-source.json --modes qrox --threads 6 --ctx 2048 --low-memory --runs 1 --six-only --key-lookup --out build/retrieved
```

`--key-lookup` は6件の抽出時に入力を短縮するオプション。各文書の `lookup.start` と `lookup.stop` に台帳の直前と直後の一意な文字列を指定する。各行の先頭は空白区切りのIDとし、英数字、下線、ピリオド、ハイフンなどの連続を1つのIDとして照合する。開始位置より前に対象IDが1種類だけあればその行を残す。境界指定がない場合や、ID重複、行形式不正、候補なし、複数候補の場合は全文を送る。検索は正解データを参照しない。

1行だけで回答でき、指示文中のIDが検索対象を指すことを呼び出し側で保証できる場合に限る。例示のIDがある質問、複数行の比較や集計、自由文には使わない。各モードの完了時間に検索時間を含め、`retrieved_docs` と `lookup_seconds` を記録する。全文のままの推論性能とは別に評価する。

[M1 Pro 32 GB、実モデル UD-Q4_K_M、合成台帳6件の測定記録](profiles/m1-qwen4/key-lookup.jsonl)。上記コマンドで全文、検索ありの順に各1回。サーバー起動時間を除く。

| qrox の入力 | 入力トークン合計 | 出力トークン合計 | 6件完了 | 正解 |
| --- | ---: | ---: | ---: | ---: |
| 全18行 | 5,041 | 297 | 565.43秒 | 30/30 |
| 該当1行 | 819 | 297 | 131.68秒 | 30/30 |

6件とも出力テキストの SHA-256 が一致。検索は6件合計で約0.13 ms。所要時間の比は4.29倍だが、全文計測中のシステム全体のスワップ使用量は約11.7 GB、過去の全文計測は232.5秒で、メモリ状態による変動が大きい。入力削減率は83.8%。この所要時間比は AMD での予測や同一入力の llama.cpp 比には使えない。

### UD-Q6_K の Expert

[UD-Q6_K](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q6_K) の 2 分割ヘッダーを確認。MTP を除く 40 層の gate / up / down のうち、Q6_K は 24 / 24 / 40、Q5_K は 16 / 16 / 0。UD-Q4_K_M では Q6_K は down 8 個だけ。

`QROX_PACK=1 QROX_Q6=only` は Q6_K だけを再配置する。`QROX_Q6=1` は Q5_K に Q6_K を追加する。既定は無効。`kernels/q6.hpp` は低位 4 ビットと高位 2 ビットを 2 行ずつ並べ、符号付きスケールを 16 要素ごとに適用する。Q8_K の部分和でゼロ点 32 を補正する。1〜4 入力で展開結果を共有する。

2 行 256 要素ずつで 420 バイト、元の GGUF と同じ。Q6_K 再配置先の合計は UD-Q6_K で 18.047 GiB、UD-Q4_K_M で 1.641 GiB。これは元の重みと同時に常駐する場合の追加容量の目安。起動中の一時領域や KV キャッシュは含まない。ピーク RSS は未測定。

```sh
QROX_Q6=only ./build.sh
PROFILE_Q6=1 QROX_Q6=only QROX_PACK=1 ./profile.sh 32 150
python3 workload.py "$model" cases.json --modes base qrox q6only pack6 body6 dense6 --runs 3 --out build/q6
```

`PROFILE_Q6=1` は gate/up の Q6_K 形状を追加し、同じ入力から通常の Weighted sum（UD-Q4_K_M）と UD-Q6_K weighted を出す。どちらも Expert 120 演算の加重合計。`q6only` は Q6_K のみ、`pack6` は Q5_K と Q6_K、`body6` と `dense6` は Q6_K に出力層を除く / 含む Q8_0 を追加する。

UD-Q4_K_M で Q4_K・Q5_K・Q6_K を一緒に試すには `--modes base pack4 mixed` を指定する。IQ4_XS は元のカーネルを使う。Linux ではサーバーの起動からリクエスト完了までの VmHWM を `peak_rss_kib` に記録する。元のマップや KV キャッシュも含む。6 件の各回答の SHA-256 は `timings[].text_hash` に保存する。

`--modes base mixed all4` の `all4` は IQ4_XS の 16 テンソルにも再配置を適用する（`QROX_IQ4=1`）。隣接する 32 要素のグループを下位・上位のニブルに格納し、AVX-512 のバイトシャッフルで 16 値の表を引く。2 行で元と同じ 272 バイト。`--with-body` は Expert 再配置モードに出力層以外の Q8_0 再配置も追加する。base は変わらない。

### Xeon 6975P-C での合成測定

[CI d1f1f28](https://github.com/bokuweb/qrox/actions/runs/51958756648) の [形状別時間と誤差](profiles/experts-51958756648.txt)。2 スレッド、各回 256 Expert から 8 個を選択。各行は同じ形状での llama.cpp 時間を qrox 時間で割った値。1・6 入力は生成時、128 入力は入力処理時の行列形状を想定。120 演算の加重合計には変更していない Expert も含み、測定のばらつきがある。実モデルの tok/s や 6 リクエストの完了時間には換算できない。

| 対象 | 再配置 | 1 入力 | 6 入力 | 128 入力 |
|---|---|---:|---:|---:|
| Q6_K gate/up 単体 | Q6_K | 1.279x | 1.119x | 1.736x |
| Q6_K down 単体 | Q6_K | 1.090x | 1.343x | 1.870x |
| UD-Q6_K 加重 | Q6_K | 1.090x | 1.120x | 1.426x |
| UD-Q4_K_M 加重 | Q6_K | 0.972x | 1.041x | 1.002x |
| UD-Q4_K_M 加重 | Q4_K | 1.241x | 1.149x | 1.203x |
| UD-Q4_K_M 加重 | Q4_K と Q5_K | 1.380x | 1.309x | 1.717x |

Q6_K の合成プロファイルで、同じ入力の通常経路との差は 1・6 入力とも最大絶対誤差 0。128 入力で gate/up は 1.53e-5、down は 6.68e-6 以下。別の 9 入力グラフと先頭部分を比較する検証では最大 1.34e-5。いずれも許容値 1e-4 以内。UD-Q6_K の実モデル出力は未確認。

### AMD EPYC 9V74 での合成測定

[CI 44257b8](https://github.com/bokuweb/qrox/actions/runs/51959940331) の [全測定値](profiles/experts-51959940331.txt)。AVX-512 VNNI、2 スレッド。Q4 は `all4`、Q6 は `pack6` 相当。全種類を再配置して通常の ggml と比較。いずれも 32 vCPU の EC2 上での実モデル計測は未実施。

| 対象 | 1 入力 | 6 入力 | 128 入力 |
|---|---:|---:|---:|
| IQ4_XS gate/up | 1.316x | 1.329x | 1.606x |
| Q4_K gate/up | 1.110x | 1.141x | 1.549x |
| Q5_K gate/up | 0.643x | 0.666x | 1.438x |
| Q5_K down | 0.910x | 0.955x | 1.824x |
| Q6_K gate/up | 0.945x | 1.006x | 1.602x |
| Q6_K down | 1.596x | 1.721x | 2.268x |
| UD-Q4_K_M 加重 | 0.984x | 1.023x | 1.675x |
| UD-Q6_K 加重 | 1.006x | 1.068x | 1.763x |

Q6_K の gate/up と down は 1・6 入力で最大絶対誤差 0、128 入力でそれぞれ 1.53e-5、6.68e-6 以下。IQ4_XS は 0、0、1.15e-5 以下。Q6_K・IQ4_XS では入力グループごとに符号付き 8 ビットの両端を含む値を与え、元の重みを ggml で復元した整数積和とも完全一致した。

短い入力では Q5_K が遅くなるため、Q5_K だけを標準経路に残す構成も選べる。Q4 版は `selective4`（IQ4_XS、Q4_K、Q6_K）、Q6 版は `q6only`。いずれも起動時に決まり、入力処理と生成で共通。出力の一致、入力時間、生成速度、6 件の完了時間、メモリの増分を比較するには以下を実行する。

```sh
python3 workload.py "$model4" cases.json --modes base qrox selective4 all4 --with-body --runs 3 --out build/q4-body
python3 workload.py "$model6" cases.json --modes base qrox q6only pack6 --with-body --runs 3 --out build/q6-body
```

### AMD EPYC 9V45 での Q5_K 切り替え比較

[CI 18d26e0](https://github.com/bokuweb/qrox/actions/runs/51960286346) の [形状別時間と誤差](profiles/experts-51960286346.txt)。同じ 2 スレッドのランナーで、構成ごとに llama.cpp を測り直した。合成 Expert 120 演算の加重合計のみ。Q8_0 は含まない。

| 構成 | 1 入力 | 6 入力 | 128 入力 |
|---|---:|---:|---:|
| UD-Q4_K_M 全形式 | 1.075x | 1.175x | 1.870x |
| UD-Q4_K_M Q5_K を除外 | 1.163x | 1.207x | 1.402x |
| UD-Q6_K 全形式 | 1.140x | 1.187x | 2.173x |
| UD-Q6_K Q5_K を除外 | 1.337x | 1.319x | 1.894x |

Q5_K を標準経路に残すと短い入力で改善し、128 入力では遅くなった。Q6_K の down 単体は 128 入力で 3.398 倍、gate/up は 2.276 倍（全形式再配置）。Q6_K の最大絶対誤差は 9V74 と同じ。抽出タスクでの有利な設定は、入力処理と生成の比率によって変わる。

### Q5_K を GGUF の行順で計算する構成

`native4` と `native6` はそれぞれ `all4` と `pack6` の Q5_K だけを変更する。Q5_K の 32 要素を 2 グループずつ 512 ビットに展開し、同じ Expert に来た最大 4 入力で共有する。`singleton4` と `singleton6` は、共有相手がいない場合だけ ggml の標準内積を使う。切り替えは Expert ごとなので、6 並列でも標準内積を使うことがある。

どちらも Q5_K の計算用バッファは 256 要素につき 176 バイトで、2 行組と同容量。ロード時に重みをコピーするため、元ファイルの mmap と計算用バッファは共存し得る。実測のピーク RSS は Linux の `peak_rss_kib` を参照。

```sh
python3 workload.py "$model4" cases.json --modes base all4 selective4 native4 singleton4 --with-body --runs 3 --out build/compare-native4
python3 workload.py "$model6" cases.json --modes base pack6 q6only native6 singleton6 --with-body --runs 3 --out build/compare-native6
```

[EPYC 9V74 の CI](https://github.com/bokuweb/qrox/actions/runs/51961055673) と [形状別結果](profiles/experts-51961055673.txt)。2 スレッドの合成 Expert 120 演算の加重速度。各行で測り直した llama.cpp を 1 とする。

| 構成 | 1 入力 | 6 入力 | 128 入力 |
|---|---:|---:|---:|
| all4 | 0.961x | 1.009x | 1.676x |
| selective4 | 1.083x | 1.101x | 1.252x |
| native4 | 1.134x | 1.300x | 1.759x |
| singleton4 | 1.268x | 1.309x | 1.773x |
| pack6 | 0.974x | 0.993x | 1.717x |
| q6only | 1.115x | 1.149x | 1.521x |
| native6 | 1.145x | 1.204x | 1.842x |
| singleton6 | 1.159x | 1.200x | 1.842x |

Q5_K の新しい両経路は 1・6 入力で基準と一致。128 入力で最大絶対誤差は gate/up が 2.68e-5 以下、down が 8.59e-6 以下。singleton6 では Q6_K gate/up が 1・6 入力で 0.928x、0.929x にとどまる。128 入力は長文の一部に相当する合成バッチで、実際の 6 文書の完了時間や生成速度への換算はできない。

### UD-Q6_K の gate/up と down を別々に最適化

`gate6` は Q6_K gate/up を GGUF の行順で計算し、隣接する 2 グループの 64 要素を AVX-512 VNNI で処理する。`gate6-singleton` は同じ Expert に対する入力が 1 件のときだけ Q6_K gate/up に ggml の内積を使う。どちらも Q6_K down は 2 行組、Q5_K は `singleton6` と同じ設定。Q6_K は両配置で 256 要素あたり 210 バイト。再配置用バッファの増分は従来の pack6 比で 0 バイト。

[EPYC 9V74、2 スレッドの CI](https://github.com/bokuweb/qrox/actions/runs/51961720529) と [測定ログ抜粋](profiles/experts-51961720529.txt)。同じランナーで測った llama.cpp に対する合成 Expert 120 演算の加重速度。UD-Q4_K_M は Q6_K の gate/up がないため `singleton4` を比較対象にした。

| 重みと構成 | 1 入力 | 6 入力 | 128 入力 |
|---|---:|---:|---:|
| UD-Q4_K_M all4 | 0.967x | 1.000x | 1.675x |
| UD-Q4_K_M singleton4 | 1.273x | 1.320x | 1.771x |
| UD-Q6_K pack6 | 0.987x | 1.016x | 1.733x |
| UD-Q6_K singleton6 | 1.172x | 1.243x | 1.849x |
| UD-Q6_K gate6 | 1.182x | 1.297x | 2.024x |
| UD-Q6_K gate6-singleton | 1.237x | 1.304x | 1.999x |

gate6-singleton の Q6_K gate/up 単体は 1.059x、1.098x、1.973x、down 単体は 1.539x、1.637x、2.256x。Q6_K の新しい両経路は 1・6 入力で最大絶対誤差 0、128 入力で gate/up は 1.53e-5 以下、down は 6.68e-6 以下。グループごとの整数積和テストも通った。両経路の 128 入力の加重時間は 1399.76 ms と 1394.93 ms で、倍率の差には基準側のばらつきも含まれる。

```sh
python3 workload.py "$model6" cases.json --modes base pack6 singleton6 gate6 gate6-singleton --with-body --runs 3 --out build/compare-gate6
```

### Q8_0 全行列の連続読み出し

`QROX_STREAM=1` は 1 ステップ分の Q8_0 行列を別々のメモリに確保し、各行列を 1 回ずつ計算する。元の形状別ベンチで小さい重みがキャッシュに残る影響を減らすために追加した。入力数 1 と 6 は 413 行列（2,401,189,888 バイト）、128 は最終出力を除く 412 行列。生成した重みと入力を両経路で共有し、グラフ単位で実行順を交互に入れ替え、中央値を採用する。全出力を要素ごとに照合する。行列間の依存、Attention の KV 処理、Expert、サンプリングを含まないので、時間の逆数を生成速度として使うことはできない。

`QROX_Q8_PAIR=1` では、16 行ごとに 512 バイトの重みを 2 組連続で格納し、その後ろに 64 バイトのスケールを置く。64 バイト境界から始まる場合、すべての重みをキャッシュライン内で読み取れる。2 組あたり 1,088 バイトで容量は同じ。積和の順序と末尾 4 行の通常内積は維持する。実モデルの比較では `--pair-q8` を指定し、ログから対象テンソルの配置を確認する。

```sh
for pair in 0 1; do
  QROX_Q8=1 QROX_STREAM=1 QROX_Q8_PAIR=$pair build/dense 32 12
done
python3 workload.py "$model4" cases.json --modes base singleton4 --with-body --pair-q8 --runs 3 --out build/paired-body
```

`QROX_SOLO=1` で単独入力のみ、`QROX_STREAM_BODY=1` で出力層は通常配置、`QROX_STREAM_SMALL=1` で 6 行列の動作確認に限定できる。全量の比較は通常配置と再配置の両方の重み、入力、出力を保持するため、実推論のメモリ使用量とは異なる。

[EPYC 9V74 の全量測定](profiles/stream-51963553911.txt) は 2 スレッドの合成ベンチ。各セルは通常の ggml に対する倍率。交互割当の 2 回分は範囲で記載した。

| Q8_0 の配置と行の割当 | 入力 1 | 入力 6 | 入力 128 |
|---|---:|---:|---:|
| 1 ブロック、交互 | 0.940–0.964 | 2.512–2.526 | 2.708–2.739 |
| 2 ブロック、交互 | 0.887–0.909 | 2.265–2.266 | 2.672–2.684 |
| 1 ブロック、連続 | 1.079 | 3.063 | 2.776 |
| 2 ブロック、連続 | 1.092 | 2.644 | 2.791 |

連続割当で 1 ブロックの処理時間は 73.055 / 82.716 / 748.038 ms。2 ブロックにすると入力 6 で 93.370 ms まで延び、入力 1 と 128 の短縮は 1% 未満だった。2 ブロックは実験用に留める。全設定で最大絶対誤差は 0.000110626 以下で、全要素が許容差 0.0001 + 0.000003 × |参照値| 内。[Xeon の初期測定](profiles/stream-51962749768.txt) はループ展開前の別ビルド。

32 スレッドでは小さい行列の分割数や帯域の影響が変わるため、下記の両条件を同じ入力で比較する。各ディレクトリには基準の結果も残す。

```sh
for contiguous in 0 1; do
  QROX_CONTIGUOUS=$contiguous python3 workload.py "$model4" cases.json \
    --modes base singleton4 --with-body --threads 32 --runs 3 --out build/q4-rows-$contiguous
done
```

### 長文入力時の Expert 重みの共有

`--expert-width auto` は同じ Expert を選んだトークンをまとめ、重みの展開と読み出しを共有する。Q4_K は 6 件、IQ4_XS と Q5_K は 8 件、Q6_K は gate/up が 4 件、down が 6 件。再配置した Expert 経路で有効。グラフに入るトークン数が 8 以下なら従来の幅 4 を使い、単独生成と 6 件の同時デコードには適用しない。重みの格納サイズは同じ。固定の 4、6、8 も指定できる。既定は 4。

[EPYC 9V74 の固定幅比較](profiles/width-51964492682.txt) では、512 トークンで幅 4 から 8 にすると Q5_K down は 1.095 倍、Q6_K gate/up は 0.902 倍。形式ごとに幅を選ぶ根拠とした。2 スレッドでランダムに選んだ Expert を使う合成測定。各試行の全出力のチェックサムが幅 4 と一致することを確認する。

[実モデルで観測したルーティング](profiles/m1-qwen4/routes.txt) は M1 Pro の UD-Q4_K_M、合成台帳 1 件。最後の層は出力位置に絞られるため集計対象外。各層の down で選択回数を Expert 別に数え、幅で割って個別に切り上げてから合計した。

| 入力トークン | 層数 | 幅 4 | 幅 6 | 幅 8 |
|---|---:|---:|---:|---:|
| 512 | 39 | 42,807 | 29,891 | 23,494 |
| 329 | 39 | 27,958 | 19,772 | 15,684 |

この回数は論理的な行列の走査数。キャッシュを考慮した DRAM 読み出し量や速度は表さない。以下で集計元のログを再生成できる。

```sh
python3 -c "from smoke_cases import document; print(document(0)['prompt'],end='')" > build/routes.txt
QROX_ROUTES=1 build/qrox/bin/llama-completion -m "$model4" -t 6 -tb 6 -c 2048 \
  -b 512 -ub 512 -ngl 0 --no-repack --no-warmup -f build/routes.txt -n 1 --temp 0 2>build/routes.log
grep '^QROX_ROUTES ' build/routes.log
```

EPYC での比較例。最初の 2 コマンドは合成測定、最後は実モデルを使う。

```sh
(
  export QROX_Q4=1 QROX_Q6=1 QROX_IQ4=1 QROX_PACK=1 QROX_NATIVE5=stock QROX_NATIVE6_GATE=stock
  QROX_COMPARE_WIDTH=auto ./profile.sh 2 80
  QROX_EXPERT_WIDTH=auto PROFILE_PREFILL=1 PROFILE_Q6=1 ./profile.sh 2 80
)
QROX_CONTIGUOUS=1 python3 workload.py "$model4" cases.json --modes base singleton4 \
  --with-body --expert-width auto --threads 32 --ubatch 512 --runs 3 --out build/auto-width
```

`--expert-width hybrid` は auto から 2 点変更する。Q6_K は全投影で幅 4 を使う。Q5_K は元の配置を保った重み、静的な行分割、タイル演算対応 CPU の組み合わせで、同じ Expert に 12 件以上集まった場合に ggml のタイル演算を使う。それ以外の Q5_K は幅 8 の経路に戻る。試す場合は上の例で `--expert-width auto` を `--expert-width hybrid` に変更する。`--modes hybrid` は別の設定で、デコードの行分割を切り替える。

タイル用作業領域の追加要求は 512 KiB × スレッド数 + 64 バイトと、選択先の記録に 8 バイト × 8 Expert × 入力トークン数。32 スレッド、512 トークンなら約 16.03 MiB。計算グラフ内で再利用されるため実測 RSS 増分とは異なる。

[EPYC 9V45 での auto](profiles/width-51965026103.txt) は 128 / 512 トークンで、幅 4 に対し UD-Q4_K_M が 1.056 / 1.059 倍、UD-Q6_K が 0.998 / 0.990 倍。標準 ggml に対してはそれぞれ 2.420 / 0.899 倍、2.366 / 1.239 倍。512 トークンでは標準 ggml が同じ Expert に集まった入力をタイル演算で処理でき、特に IQ4_XS と Q5_K で優位だった。

[EPYC 9V74 での比較](profiles/width-51965850313.txt) は 2 スレッドの合成 Expert 演算。各形式の中央値をモデル内のテンソル数で加重し、同じ設定で測った標準 ggml の時間を qrox の時間で割った。ルーティングのログ出力あり。実モデルの入力時間や生成速度を示す値ではない。

| Expert 構成 | 入力 | auto | hybrid |
|---|---:|---:|---:|
| UD-Q4_K_M | 128 | 1.854 倍 | 1.855 倍 |
| UD-Q4_K_M | 512 | 0.795 倍 | 0.894 倍 |
| UD-Q6_K | 128 | 2.022 倍 | 2.007 倍 |
| UD-Q6_K | 512 | 1.326 倍 | 1.415 倍 |

512 トークンで Q5_K down は 0.749 倍から 0.993 倍、gate/up は 0.800 倍から 1.060 倍に改善。hybrid でも IQ4_XS が 0.646 倍、Q4_K が 0.829 倍で、UD-Q4_K_M 全体の Expert 時間は標準を上回る。標準 ggml の出力との要素ごとの最大絶対誤差は両設定を通じて 2.29 × 10⁻⁵ 以内。実モデルの抽出精度はこの比較では検証していない。

### 4 ビット Expert のタイル演算

UD-Q4_K_M の gate/up のうち 16 個が IQ4_XS、48 個が Q4_K。この 64 個で短い入力と長い入力の両方を扱うため、次の経路を比較した。

| workload.py の設定 | IQ4_XS と Q4_K の配置 | 同じ Expert に 12 件以上集まった場合 |
|---|---|---|
| `--modes singleton4 --expert-width hybrid` | 2 行ずつ再配置 | 通常の qrox |
| `--modes tiled4 --expert-width hybrid` | 元の GGUF 配置 | 標準 ggml のタイル演算 |
| `--modes singleton4 --expert-width pairs` | 2 行ずつ再配置 | 再配置済みの重みを ggml のタイルへ直接展開 |

いずれも静的な行分割でタイル演算が有効な CPU を想定する。Q5_K は hybrid と同じ扱い。Q6_K の経路は変更しない。tiled4 では 1 件の Expert に標準の内積、複数件に GGUF 配置専用の VNNI カーネルを使う。pairs は 1 件と 6 件のデコードで従来の再配置済みカーネルを使う。各経路とも重みを 2 形式で保持する必要はない。既定の幅は 4 のまま。

[EPYC 9V45 の最初の比較](profiles/native4-51966620366.txt) で 512 トークンの加重時間は singleton4 の 2845.61 ms から tiled4 の 2720.61 ms に短縮した一方、1 トークンは 14.71 ms から 15.26 ms、6 トークンは 81.10 ms から 86.42 ms に増えた。このため pairs を追加した。

```sh
QROX_CONTIGUOUS=1 python3 workload.py "$model4" cases.json --modes base singleton4 tiled4 \
  --with-body --expert-width hybrid --threads 32 --ubatch 512 --runs 3 --out build/layout4
QROX_CONTIGUOUS=1 python3 workload.py "$model4" cases.json --modes base singleton4 \
  --with-body --expert-width pairs --threads 32 --ubatch 512 --runs 3 --out build/pairs4
```

[初版の直接展開の測定](profiles/pairs-51967264348.txt) では EPYC 9V45 の 512 トークンで pairs が 0.932 倍、tiled4 が 1.011 倍。次に pairs で 2 行分の展開とスケール計算をベクトル化した。以下は [EPYC 9V74 の測定](profiles/pairs-51967746426.txt)。CPU が異なるため、この 2 回の差からベクトル化単独の効果は判定できない。

| UD-Q4_K_M の Expert 構成 | 1 | 6 | 128 | 512 |
|---|---:|---:|---:|---:|
| singleton4 / hybrid | 1.284 | 1.338 | 1.857 | 0.887 |
| singleton4 / pairs | 1.252 | 1.315 | 1.844 | 0.936 |
| tiled4 / hybrid | 1.303 | 1.333 | 1.837 | 1.045 |

2 スレッド、合成入力、標準 ggml に対する速度倍率。各列はグラフに与えたトークン数。1 と 6 は生成リクエストの完了時間を測っていない。実行ごとに標準側も再測定するため、倍率の小差で優劣を決められない。512 での加重時間は表の順に 5912、5635、5154 ms。全設定と全バッチの要素ごとの最大絶対誤差は 2.68 × 10⁻⁵ 以内。Q4_K と IQ4_XS の両方で、512 のうち同じルーティング例では 256 Expert 中 224 がタイル演算に入った。長文を重視する場合は tiled4 が比較候補。実モデルの生成と抽出精度を確認するまで既定値は維持する。

### 6 ビット Expert のタイル演算

`--expert-width tiles6` で hybrid の対象に Q6_K を加える。Expert あたり 12 件以上で、gate/up は GGUF 順の重み、down は 2 行ずつ再配置した重みから直接タイルを展開する。8 件以下のデコードでは切り替えない。設定は以下のとおり。

```sh
for width in hybrid tiles6; do
  python3 workload.py "$model6" cases.json --modes base gate6-singleton \
    --with-body --expert-width "$width" --threads 32 --ubatch 512 --runs 3 --out "build/q6-$width"
  python3 workload.py "$model4" cases.json --modes base tiled4 \
    --with-body --expert-width "$width" --threads 32 --ubatch 512 --runs 3 --out "build/q4-$width"
done
```

重みの増分は hybrid 比 0 バイト。タイル用の演算作業領域は 512 KiB × スレッド数 + 64 バイト + 8 バイト × 入力数 × 8。32 スレッド、512 入力で 16 MiB + 32 KiB + 64 バイト。各演算で再利用されるため、プロセスのピーク RSS 増分とは異なる。

[実モデルでの振り分け](profiles/m1-qwen4/README.md)を参考に、合成テストでは 256 個から選ぶ条件と偶数番号の 128 個から選ぶ条件を比較する。後者も各候補は等確率で、実データの頻度分布は再現していない。両条件とも各トークンから異なる 8 個を選ぶ。再測定は `gh workflow run prefill.yml -f q6_tiles=true`。

[EPYC 9V74、2 スレッドの合成比較](profiles/tiles6-51969759164.txt)。数値は標準 ggml 時間を qrox 時間で割った倍率。各形式の Expert 演算だけをモデル内のテンソル数で加重した。単独生成と 6 並列に対応するのは 1、6 入力の演算だけで、生成速度やリクエスト完了時間の倍率ではない。

| Expert 候補 | 入力数 | Q4 hybrid | Q4 tiles6 | Q6 hybrid | Q6 tiles6 |
|---:|---:|---:|---:|---:|---:|
| 256 | 1 | 1.213 | 1.221 | 1.265 | 1.244 |
| 256 | 6 | 1.276 | 1.278 | 1.337 | 1.350 |
| 256 | 128 | 1.843 | 1.836 | 2.065 | 2.053 |
| 256 | 512 | 1.030 | 1.013 | 1.420 | 1.052 |
| 128 | 128 | 1.324 | 1.317 | 1.806 | 1.694 |
| 128 | 512 | 0.997 | 1.013 | 1.046 | 0.999 |

Q6_K の最大絶対誤差は 1.53 × 10⁻⁵ 以下。128 候補、512 入力では Q6_K down が 41.09 → 37.02 ms に短縮したが、gate/up が 32.73 → 39.90 ms に延びた。256 候補では両方とも遅くなった。このため tiles6 は既定では無効。次の `--expert-width down6` は Q6_K のうち down だけを対象にし、切り替え閾値を 24 件にした。これは 16 件と 32 件の中間を試す仮説である。

#### down だけを切り替えた結果

[EPYC 9V45 の合成比較](profiles/tiles6-51971191283.txt)は同一ランナーの 2 スレッドで実施。標準 ggml に対する Expert 加重倍率を示す。9V74 の表とは CPU が異なる。再測定は `gh workflow run prefill.yml -f down_only=true -f epyc_only=true`。EPYC 以外のランナーでは計測ステップがスキップされる。

| Expert 候補 | 入力数 | Q4 hybrid | Q4 down6 | Q6 hybrid | Q6 down6 |
|---:|---:|---:|---:|---:|---:|
| 256 | 1 | 1.458 | 1.452 | 1.342 | 1.360 |
| 256 | 6 | 1.526 | 1.506 | 1.425 | 1.402 |
| 256 | 128 | 2.266 | 2.200 | 2.324 | 2.292 |
| 256 | 512 | 1.056 | 1.027 | 1.360 | 1.345 |
| 128 | 128 | 1.482 | 1.503 | 1.906 | 1.889 |
| 128 | 512 | 0.998 | 1.000 | 1.029 | 1.055 |

512 入力の Q6_K down は、128 候補で 20.95 → 20.73 ms、256 候補で 22.30 → 22.68 ms。前者の UD-Q6_K 加重時間も 2,190.78 → 2,181.40 ms と差は 0.43% に留まる。対照の標準 ggml 自体も試行間で変動しており、安定した改善は確認できない。1、6 入力は同じコードを実行するため、差は測定のばらつき。Q6_K の最大絶対誤差は 1.53 × 10⁻⁵ 以下。24、25 入力を含む境界テストも通過した。

[Xeon 6975P-C](profiles/tiles6-51970495969.txt) の 128 候補、512 入力で down は 36.91 → 33.84 ms。標準 ggml は後者の測定で 33.53 ms。どちらの CPU でも切り替えを常用する根拠が弱いため、長文比較には引き続き `--expert-width hybrid` を優先する。実モデル全体の速度、生成 ID 一致、抽出正解数、ピーク RSS は AMD で未確認。

#### 16 列のタイルからはみ出す 1〜4 列

`--expert-width tail4` は、同じ Expert への入力が例えば 17 件なら、16 件をタイルで処理し、最後の 1 件を少数列用の SIMD で計算する。16 件以下と端数が 5 件以上のときは `tiles6` と同じ。既存の重みと作業領域を使い、追加の重みコピーはない。単独生成と 6 並列の各生成ステップには適用されない。

`gh workflow run prefill.yml -f tail=true` で再測定できる。Q4 実モデルで記録した [Expert 選択列](profiles/m1-qwen4/ledger.routes) から等間隔に 13 層を取り、Q6 にも同じ選択列を使った。128 入力で 1,732 組のうち 76 組、512 入力で 2,250 組のうち 240 組の層と Expert の組み合わせが対象。重みと入力値は合成。2 スレッドで tiles6 → tail4 → tail4 → tiles6 の順に測定し、形状別に各回の中央値を平均してモデル内のテンソル数で加重した。表は Expert 演算だけの時間で、標準 llama.cpp や既定設定との比較は含まない。

| CPU とログ | 入力数 | UD-Q4_K_M（ms） | UD-Q6_K（ms） |
| --- | ---: | ---: | ---: |
| [EPYC 9V74](profiles/tail-52167063076.txt) | 128 | 1173.87 → 1158.99 | 1278.68 → 1248.13 |
| EPYC 9V74 | 512 | 3211.65 → 3162.40 | 3794.95 → 3714.42 |
| [EPYC 9V74 再測定](profiles/tail-52167352478.txt) | 128 | 1168.00 → 1153.03 | 1274.61 → 1249.17 |
| EPYC 9V74 再測定 | 512 | 3194.01 → 3151.99 | 3780.68 → 3714.49 |

再測定時に 7 スレッドの境界テストで IQ4_XS、Q4_K、Q5_K、Q6_K の端数処理を確認。両測定の最大絶対誤差は 2.29 × 10⁻⁵ 以下。生成結果の一致と 6 件の完了時間は未検証のため、既定設定は維持する。

### BF16 の PLE と indexer

[実重みの演算時間](profiles/m1-qwen4/README.md) から、入力幅 2048、出力幅 128、512、2048、8192 の行列を抽出した。16 出力分の重みを入力 2 要素ずつ並べ、AVX-512 BF16 の内積で最大 8 入力をまとめて処理する。22 行列で 65 MiB。永続的な重みのバイト数は同じだが、mmap から再配置用のバッファへコピーするためロード中の RSS は増え得る。入力変換の作業領域は 512 入力で 2 MiB。

```sh
./build.sh --verify-only
QROX_BF16=1 build/dense 2 20
# サーバーをビルドした環境で実モデルを比較
python3 workload.py "$model" cases.json --modes base qrox --bf16 --runs 3
```

[EPYC 9V74、2 スレッドの合成測定](profiles/bf16-51972310637.txt)。同一 ggml ビルドで標準と再配置を交互に測定した。128 行と 512 行を各 10 回、残りを各 1 回として各中央値を加算した。1、6 入力は各 20 回、128、512 入力は各 5 回。ロード時間は除外。

| 入力数 | 標準 µs | 再配置 µs | BF16 部分の倍率 |
|---:|---:|---:|---:|
| 1 | 1024.2 | 946.9 | 1.082 |
| 6 | 2378.6 | 1551.7 | 1.533 |
| 128 | 41557.5 | 20885.8 | 1.990 |
| 512 | 165505.0 | 85194.0 | 1.943 |

23 条件で最大絶対誤差 5.73 × 10⁻⁵ 未満、相対 L2 誤差 1.75 × 10⁻⁷ 未満。8192 行の単独入力は 0.973 倍。実モデル全体の速度や抽出精度は EPYC で未検証のため既定では無効。`--bf16` は base 以外に適用する。起動時に 22 個以上の重みの再配置を確認し `packed_bf16` に記録する。

### 実モデルの選択順を再生した Expert 比較

[合成台帳の経路](profiles/m1-qwen4/README.md) では、512 入力の割り当ての 48.52% が 64 回以上選ばれた Expert に集中した。`--expert-width skew` は Q6_K の down を 32 回以上、gate/up を 64 回以上でタイル演算に切り替える。その他の形式は hybrid と同じ。静的な分割を使い、1、6 入力での処理は変更しない。

[EPYC 9V45、2 スレッドの測定](profiles/ledger-51973061581.txt)。合成重みと合成活性値に対して、実モデル UD-Q4_K_M の 13 層分の選択順を全形式で共通に使った。各形式の実行時間は 13 層の中央値を 2 試行で平均し、モデル内のテンソル数で加重した。各列は同じ条件での標準 ggml 比。モデル全体の速度や Q6 実重みのルーティングは未測定。

| 構成 | 入力 | hybrid | skew | tiles6 |
|---|---:|---:|---:|---:|
| UD-Q4_K_M | 128 | 1.468 | 1.469 | 1.457 |
| UD-Q4_K_M | 512 | 1.126 | 1.138 | 1.123 |
| UD-Q6_K | 128 | 1.599 | 1.606 | 1.520 |
| UD-Q6_K | 512 | 1.077 | 1.187 | 1.130 |

512 入力の Q6_K は hybrid から skew で gate/up が 19.61 → 17.04 ms、down が 21.46 → 19.99 ms。UD-Q6_K の加重時間は 2355.02 → 2182.28 ms（約 7.3% 短縮）。同じ比較で 128 入力は 736.16 → 744.90 ms、UD-Q4_K_M の 512 入力は 1989.11 → 2004.73 ms とわずかに延びた。標準側も変動するため、既定の幅は変更しない。Q6_K の最大絶対誤差は 1.53 × 10⁻⁵ 以下、全形式で 2.29 × 10⁻⁵ 以下。

```sh
gh workflow run prefill.yml -f replay=true -f epyc_only=true
# AVX-512 VNNI 対応環境で実モデルを測る場合
python3 workload.py "$model6" cases.json --modes base gate6-singleton --expert-width skew --with-body --runs 3
```

### 単独生成の入力量子化

`QROX_Q8_PARALLEL=1` で Q8_0 の 1 列入力を 32 要素単位に分割し、補正値の計算も各ワーカーで行う。8192 × 260 の末尾 4 行は既存の同期後に分担する。共有作業領域はこの形状で 8,704 バイト増える。重みの追加コピーは不要。複数列の処理は従来どおり。

[EPYC 9V74、2 スレッドの合成測定](profiles/quant-51974152404.txt)。413 行列、計 2.401 GB を順に走査し、各条件 12 回の中央値を 2 試行で平均。連続分割を有効にして、従来 → 並列 → 並列 → 従来の順で実行した。

| 入力量子化 | 標準 ggml | qrox | 標準との時間比 | 最大絶対誤差 |
|---|---:|---:|---:|---:|
| 従来 | 84.65 ms | 76.12 ms | 1.112 倍 | 8.78 × 10⁻⁵ 未満 |
| 並列 | 85.96 ms | 77.18 ms | 1.114 倍 | 8.78 × 10⁻⁵ 未満 |

標準側にも同程度の変動があり、並列化による改善は確認できなかったため既定は無効。32 コアでの効果は未測定。[実重みでの Expert 選択の重複](profiles/m1-qwen4/README.md) も別途記録した。

### 投機デコードの出力診断

`QROX_VERIFY_DOT=1` は Qwen4 の単一系列で、短い候補検証時に通常の CPU 行列演算を 1 行ずつの内積にそろえる実験オプション。[M1 Pro の実重み試験](profiles/m1-qwen4/README.md) では adaptive と mtp2 の先頭一致が 22 から 128 に伸びた。速度はどちらも標準を下回ったため、既定では無効。

`QROX_VERIFY_DOT=1 QROX_VERIFY_ROWS=1` は未再配置の Q8_0 行列で出力行をスレッドに固定配分し、各行の重みを検証列すべてに続けて使う。積和の順序は維持。対象は単一系列の全位置で logits を出す 2〜17 列の Qwen4 本体。追加の重みコピーは不要。既定では無効。

[EPYC 9V74 の合成測定](profiles/verify-rows-52067439629.txt) では 2 スレッド、Q8_0 全 413 行列、12 回の中央値で、VERIFY_DOT 単独に対して幅 2 / 3 / 4 / 5 が 1.490 / 1.249 / 1.156 / 1.109 倍。全出力がバイト単位で一致。これは候補検証中の行列演算だけの比較。再現には `./build.sh --verify-only` 後に `QROX_STREAM=1 QROX_STREAM_VERIFY_ROWS=1 build/dense 2 12` を使う。

さらに `QROX_VERIFY_FUSED=1` を併用すると AVX-512 VNNI と AVX2 が有効なビルドで、幅 2〜5 の重みブロックとスケール変換を列間で共有する。元の内積と同じ 8 レーンの積和と水平和を使う。幅 6〜17 や非対応環境では行再利用のみ。既定では無効。

[EPYC 9V74、同一ジョブで再測定](profiles/verify-fused-52067950436.txt)。上記のコマンドに `QROX_VERIFY_FUSED=0` と `1` をそれぞれ追加。単位は 413 行列の中央値 ms、全出力がバイト単位で一致。倍率は各測定で対にした VERIFY_DOT 単独との比。

| 検証幅 | 呼び出し回数 | 行再利用のみ | 共有時の比較元 | 共有時 | 倍率 |
|---:|---:|---:|---:|---:|---:|
| 2 | 28 | 86.734 | 131.042 | 76.737 | 1.708 |
| 3 | 11 | 128.913 | 162.136 | 92.849 | 1.746 |
| 4 | 4 | 173.885 | 205.652 | 120.955 | 1.700 |
| 5 | 3 | 217.094 | 241.958 | 141.309 | 1.712 |

[実モデルの単一生成履歴](profiles/m1-qwen4/verify-rows.jsonl) の `target_width_counts` を各中央値に掛けて合計すると、対象 46 回は 7001 → 4078 ms 相当（1.717 倍）。幅 1 の 30 回、Expert、注意機構、候補生成等は含まない。M1 Pro の履歴を EPYC の合成測定に当てはめた試算であり、EPYC での実モデルの時間は未測定。

`workload.py --single-only --modes base adaptive mtp2 --probe-scores` では、最初の base 試行と同じトークン列が続く区間だけを比較する。`first_score_shift` は選択トークンの対数確率の差が 10⁻⁵ を超える最初の位置（1 始まり、該当なしは null）、`max_logprob_delta` はその区間の最大絶対差。先頭一致数は `matching_prefix` で確認する。確率取得には追加コストがあるため、このモードで速度順位は出さない。

### MTP の候補数とキャッシュ更新の計測

`QROX_MTP_TRACE=1` で候補ごとの系列番号、深さ、上位 10 件を使うドラフトサンプラーの先頭確率と検証ごとの採用数を記録する。変数を外すと停止する。MTP 単独、貪欲生成、最小候補数 0 または 1 のログを `python3 mtp_profile.py build/conf0/mtp2-0-1.log` で集計する。しきい値の試算は各検証の開始位置を固定している。候補の打ち切りで次の開始位置が変わるため、速度や採用数は再実行して確認する。

`workload.py --mtp-min 0.8` は draft-mtp で上位 10 件中の先頭確率が 0.8 未満の候補を検証前に破棄し、そこで打ち切る。既定は 0。累積確率で判定し最後の候補も検証する `QROX_MTP_PREFIX` と併用可能。破棄した候補も計算済みなので、`QROX_MTP_DROP` を候補側の投影コストに含める。

`QROX_MTP_TIMING=1` を追加するとドラフト側を同期して時間を記録する。停止時は環境変数を削除する。単一リクエストのトレースで `python3 mtp_profile.py LOG --generated 128 --timing --q8-passes` を実行すると、最初の候補以降のキャッシュ更新、候補計算、CPU 側のサンプル取得の時間を µs で表示する。accepted、rejected、dropped は候補計算と取得の合計の内訳。バックエンドで実行されるサンプリングは候補計算側に含まれる。同期とログ出力が速度に影響する。[実モデルでの比較](profiles/m1-qwen4/README.md#検証前の候補除外)。


- `QROX_MTP_PREFIX=0.5` は貪欲 MTP で、候補列の先頭から各候補の先頭確率を掛け、積が 0.5 未満になったら現在の候補を残して次の計算をやめる。各系列・各ラウンドで積を 1 に戻す。積は打ち切りの目安で、採用確率の推定精度は保証しない。範囲は 0 より大きく 1 以下。既定は無効。CONTINUE と併用すると先に満たした条件で止まる。
- `QROX_MTP_CONTINUE=0.5` は貪欲 MTP で現在の候補を残し、先頭確率が 0.5 未満なら次の候補計算をやめる。範囲は 0 より大きく 1 以下。未指定で無効。
- `QROX_MTP_CACHE_ONLY=1` は Qwen4 の MTP で出力行が 0、かつ次段の埋め込みも出力行に限定する場合、Attention のキャッシュ更新後にグラフを終了する。候補を出すときは通常どおり全層を実行する。

[M1 Pro での試行](profiles/m1-qwen4/README.md) ではいずれも速度向上を確認できていない。どちらも実験用で既定では無効。

### Q8_0 の長文入力での重み共有

`QROX_Q8_PANEL=1` は再配置済み Q8_0 で入力が 16 トークン以上、K が 512 を超え、共有幅 8 のときに使える。16 出力行 × 512 要素（8.5 KiB）の重みを、最大 32 トークンの計算で共有する。行方向のタイル数がスレッド数に満たない場合は最大 16 トークンにする。中間累積用の領域はスレッドあたり 2 KiB。積和順序を保ち、末尾の 8 未満の入力は従来の経路に戻す。単独生成と 6 入力の行列は対象外。既定は無効。

[CI の設定](.github/workflows/panel.yml) では、合成行列の 17 と 128 入力につき通常の ggml と数値誤差を比較する。さらに 7 スレッドで、再配置の 2 種類それぞれで変更前後の出力全バイトを比較する。時間は 2 スレッドで測り、無効 → 有効 → 有効 → 無効の順で各形状の中央値を取得。各設定の中央値を平均し、UD-Q4_K_M の GGUF での出現回数で加重合計する。出力層を除く Q8_0 の 412 演算のみ。実際のモデル速度、入力処理全体の所要時間、32 vCPU の測定値とは異なる。

| CPU と測定ログ | 入力 | ggml | qrox 無効 | qrox 有効 | 変更前 / 変更後 |
|---|---:|---:|---:|---:|---:|
| [Xeon 8573C](profiles/panel-51977315436.txt) | 17 | 417.15 ms | 119.65 ms | 115.03 ms | 1.040 倍 |
| Xeon 8573C | 128 | 2966.73 ms | 684.71 ms | 689.26 ms | 0.993 倍 |
| [EPYC 9V74](profiles/panel-51977693410.txt) | 17 | 305.55 ms | 107.07 ms | 127.74 ms | 0.838 倍 |
| EPYC 9V74 | 128 | 1968.91 ms | 692.06 ms | 712.38 ms | 0.971 倍 |

両 CPU ともバイト比較に合格した。EPYC は 128 入力で従来の qrox が通常 ggml の 2.845 倍、新方式が 2.764 倍。2048 × 12288 は 9.66 → 10.12 ms、4096 × 2048 は 3.14 → 3.25 ms と大きな投影でも低下したため、従来の処理を維持する。

```sh
python3 weights.py /path/to/UD-Q4_K_M/*.gguf --profile profiles/panel-51977693410.txt
```

### Q4_K・Q5_K の補正値を 2 行同時に計算する

`QROX_VECTOR_BIAS=1` で再配置した Q4_K・Q5_K の 2 行分の最小値をまとめて fp32 に変換し、Q8_K の部分和に対する補正を 1 命令の SIMD 負積和で累積する。重みのレイアウトと容量は同じ。既定は無効。実モデルでは `QROX_VECTOR_BIAS=1 python3 workload.py "$model" cases.json --modes base pack4` のように指定する。

AMD EPYC、2 スレッド、入力幅ごとに既存 qrox → 変更版 → 変更版 → 既存 qrox の順で測定。UD-Q4_K_M の Expert 120 演算の加重合計で、変更対象外の IQ4_XS・Q6_K も含む。どちらも合成の重みと入力で測った。各行の時間は 2 試行の中央値の平均から算出した。変更対象の全出力で既存 qrox との最大絶対誤差は 0。実モデル全体の速度や llama.cpp に対する倍率は未測定。

| CPU・Expert 選択 | 入力数 | 既存 qrox (ms) | 2 行同時 (ms) | 倍率 |
|---|---:|---:|---:|---:|
| 9V74・一様 | 1 | 28.30 | 28.19 | 1.004 |
| 9V74・一様 | 6 | 165.56 | 164.58 | 1.006 |
| 9V74・一様 | 128 | 2005.26 | 1964.40 | 1.021 |
| 9V74・一様 | 512 | 5532.31 | 5401.38 | 1.024 |
| 9V45・台帳 | 128 | 1081.44 | 1023.09 | 1.057 |
| 9V45・台帳 | 512 | 3193.91 | 3070.66 | 1.040 |

[一様選択の測定記録](profiles/bias-51981180543.txt) と [台帳の測定記録](profiles/bias-51981687860.txt)。台帳は実モデルで記録した 39 層のうち 13 層の選択順を各形式で再生した。CPU が違うため選択方法同士の直接比較はできない。各記録の形状別の列は入力数、型、K、既存と変更版の時間（µs）、倍率。再現用の [CI](.github/workflows/bias.yml) では replay をオンにすると台帳を使う。

```sh
./build.sh --verify-only
export QROX_PACK=1 QROX_Q4=1 QROX_COMPARE_BIAS=1
PROFILE_ALL_BATCHES=1 ./profile.sh 2 128
PROFILE_ROUTES=profiles/m1-qwen4/ledger.routes PROFILE_PREFILL=1 ./profile.sh 2 208
```

### Q8_0 単独生成で 2 タイルに入力を共有する実験

`QROX_Q8_DUAL=1` は再配置済み Q8_0 の 1 入力で、同じスレッドが担当する 16 行タイル 2 個に 1 回の入力ブロードキャストを共有する。`small` は重みが 8,388,608 要素以下の行列に限定する。どちらも追加の重み領域は不要。端数は元の経路で処理する。`QROX_SPLIT=1` が優先。実測で一貫した改善が得られず既定は無効。

[CI の手順](.github/workflows/dual.yml) で 7 スレッド、連続・巡回割当と 2 種類の重み配置を組み合わせ、出力を既存 qrox とバイト単位で照合した。速度測定は 2 スレッド、連続割当、既定の重み配置。以下は合成データで出力層を含む全 413 行列（2,401,189,888 バイト）を順に処理した時間。各試行 12 回の中央値を使用し、無効、有効、有効、無効の順で各条件の 2 試行を平均した。ggml との最大絶対誤差は 8.78e-5 以下。

| CPU・記録 | 適用範囲 | ggml | 既存 qrox | 2 タイル | 既存 qrox 比 |
|---|---|---:|---:|---:|---:|
| [EPYC 9V74](profiles/dual-51982179092.txt) | 全行列 | 79.100 ms | 72.505 ms | 71.758 ms | 1.010x |
| [EPYC 9V45](profiles/dual-51982626392.txt) | 小さい行列のみ | 60.368 ms | 47.933 ms | 48.647 ms | 0.985x |

行列を個別に繰り返し測り出現数で加重すると順に 0.965x、1.054x で、全行列を順に処理した場合と傾向が逆転した。異なる CPU 間で適用範囲の優劣は判断できない。いずれもモデル全体の生成速度には換算できない。両測定の集計は `python3 weights.py /path/to/UD-Q4_K_M/*.gguf --profile profiles/dual-51982626392.txt` で再現できる。

### 投機デコードの検証幅と Q8_0 のコスト

`QROX_VERIFY_WIDTHS=1` は出力層を含む 413 行列を 1〜9 列で測る。1 系列の検証幅は候補数に 1 を加えた値。入力は乱数で、各行列の出力を次の行列へは渡さない。

```sh
QROX_Q8=1 QROX_CONTIGUOUS=1 QROX_STREAM=1 QROX_VERIFY_WIDTHS=1 build/dense 2 9
python3 mtp_profile.py profiles/m1-qwen4/mtp2.trace --widths profiles/widths-51983369715.txt
```

[EPYC 9V74](profiles/widths-51983369715.txt) と [Xeon 6973P-C](profiles/widths-51983257634.txt) の GitHub Actions、2 スレッド、9 回の中央値。EPYC では 1 列が 64.715 ms、3 列が 67.361 ms、8 列が 89.952 ms、9 列が 102.202 ms。比較対象の ggml はそれぞれ 73.035、130.419、222.461、302.257 ms。9 列目から 8 列タイルをもう一度読む。

M1 Pro の MTP2 採用記録を固定すると 70 回で 126 個分の進捗を得る。EPYC の Q8_0 部分だけで逐次実行に対する比は 126 × 64.715 / (70 × 67.361) = 1.729 倍。しきい値 0.5 で 13 回を 2 列に短縮すると 1.739 倍。候補生成、Expert、Attention、ロールバック、採用履歴の変化は含まない。実機の生成速度はこの比から算出できない。

`QROX_Q8_VERIFY_SPLIT=1` は 2〜4 列で各列の VNNI 積和を 2 系統に分割する。追加の重み領域は不要。7 スレッドの出力ダンプで通常配置とペア配置のそれぞれについて分割前後がバイト一致。[初回](profiles/widths-51983369715.txt) と [残り 3 回](profiles/verify-split-51983369715.txt) を無効・有効・有効・無効の順で測り、各設定の中央値 2 回分を平均すると差は各幅で 1% 未満。既定は無効。

`workload.py --modes adaptive7` はコピー候補を最大 7 個に制限する。単独生成では検証を最大 8 列に収める。複数系列の合計幅には適用しない。

### 長文入力で同じ Expert の行を同じスレッドに割り当てる

`QROX_REUSE_ROWS=1` は入力数が 8 を超え、同じ Expert に処理幅より多くの入力が集まった場合、gate/up は 16 行、down は 64 行ずつ、対象の入力を続けて処理する。`whole` はスレッドの担当範囲を分割せずに処理する。どちらも入力の組ごとに行担当を回す既定動作を Expert ごとの交代に変える。追加の重みや作業領域は不要。動的な行分割とタイル演算が選択された場合はそちらを優先する。

実モデルの合成台帳から記録した 39 層のうち 13 層の経路を使い、乱数の重みと入力で計測した。2 スレッド、処理幅 4、ベクトル補正あり。数値は各 GGUF の Expert 120 演算の加重合計で、列内は既定 → 変更後のミリ秒。各 CPU で既定・変更・変更・既定の順に実行し、各回の中央値を設定ごとに平均した。

| CPU と設定 | 入力 | UD-Q4_K_M | UD-Q6_K |
|---|---:|---:|---:|
| [EPYC 9V74 / 1](profiles/reuse-51984390435.txt) | 128 | 1534.36 → 1570.75 | 1391.12 → 1513.10 |
| 同上 | 512 | 5588.08 → 5682.80 | 4778.41 → 5066.44 |
| [Xeon 8370C / whole](profiles/reuse-51984827831.txt) | 128 | 1754.36 → 1744.45 | 1615.63 → 1588.76 |
| 同上 | 512 | 6294.74 → 6256.36 | 5371.32 → 5317.84 |

いずれも既定経路と比べた全出力の最大絶対誤差は 0。CPU が異なるため、2 方式の優劣は判断できない。32 スレッドなら 512 行と 2048 行が 16 行と 64 行ずつに分かれ、両方式は同じ範囲を処理する。手元の M1 Pro でスカラー版を 32 スレッドに分けた正しさの検証では、両方式とも単一スレッドの ggml との最大絶対誤差が 1.53 × 10⁻⁵ 以下だった。c7a.8xlarge の性能は未確認のため既定は無効。

```sh
export QROX_PACK=1 QROX_Q4=1 QROX_Q6=1 QROX_IQ4=1 QROX_VECTOR_BIAS=1
QROX_REUSE_ROWS=1 build/verify 32
for mode in 1 whole; do
    QROX_COMPARE_REUSE=1 QROX_REUSE_MODE="$mode" PROFILE_Q6=1 PROFILE_PREFILL=1 \
        PROFILE_ROUTES=profiles/m1-qwen4/ledger.routes ./profile.sh 2 208
done
```

### 2 行のスケール変換と加算をまとめる実験

AVX-512 VNNI の再配置済み Expert に対し、`QROX_PAIR_FACTORS=1` は Q4_K と Q5_K の d と dmin、`QROX_Q6_FACTORS=1` は Q6_K の d を 2 行まとめて FP32 に変換する。入力スケールをベクトル乗算し、最後に 4、2、1 レーン離れた値を順に足す。既存の再配置バッファをそのまま使う。どちらも既定は無効。Q4/Q5 ではベクトル補正も有効になる。

以下は 2 スレッドで既存の qrox と比較した合成グラフの時間。各条件を ABBA 順で走らせ、各回の中央値を 2 回分平均し、MTP を除いた 40 層の Expert テンソル数で加重した。B は同じグラフに渡すトークン数。実際の生成速度や 6 リクエストの完了時間への換算はできない。記録経路は M1 Pro の UD-Q4_K_M で台帳を処理した際の 39 層から 13 層を等間隔に選択。重みと入力値は合成。乱択ではトークンごとに 256 個から 8 個を選ぶ。

#### Q4/Q5 の変更による UD-Q4_K_M の Expert 時間

両側ともベクトル補正を使用。IQ4_XS と Q6_K は両側とも標準経路。比較した Q4_K と Q5_K の全出力で最大絶対差 0。

| CPU と経路 | B | 既存 ms | 変更後 ms | 倍率 |
|---|---:|---:|---:|---:|
| [EPYC 9V45 記録](profiles/factors-51985602901.txt) | 128 | 1042.61 | 1046.75 | 0.996× |
| 同上 | 512 | 3190.80 | 2954.46 | 1.080× |
| [Xeon 8370C 乱択](profiles/factors-51985913283.txt) | 1 | 34.80 | 33.98 | 1.024× |
| 同上 | 6 | 208.66 | 206.70 | 1.009× |
| 同上 | 128 | 2338.68 | 2238.93 | 1.045× |
| 同上 | 512 | 6258.14 | 5883.68 | 1.064× |

EPYC の B=512 では Q4_K gate/up が 1.105×、Q5_K gate/up が 1.068×、Q5_K down が 1.099×。B=128 では Q5_K gate/up が 0.929× に低下した。

#### Q6 の変更による UD-Q6_K の Expert 時間

Q6_K は両側で再配置し、Q5_K は両側でベクトル補正を使用。Q6_K gate/up 48 個、down 40 個、Q5_K gate/up 32 個で加重した。記録経路は Q4 モデルからの転用で、Q6 モデルの経路は未取得。比較した Q6_K の出力は全条件で最大絶対差 0。

| CPU と経路 | B | 既存 ms | 変更後 ms | 倍率 | gate/up Q6 倍率 | down Q6 倍率 |
|---|---:|---:|---:|---:|---:|---:|
| [EPYC 9V74 記録](profiles/factors-51986161249.txt) | 128 | 1431.36 | 1343.22 | 1.066× | 1.116× | 1.071× |
| 同上 | 512 | 4961.39 | 4597.26 | 1.079× | 1.086× | 1.145× |
| [Xeon 6973P-C 乱択](profiles/factors-51986203132.txt) | 1 | 43.08 | 41.64 | 1.035× | 0.989× | 1.084× |
| 同上 | 6 | 192.62 | 191.81 | 1.004× | 0.986× | 1.022× |
| 同上 | 128 | 1780.41 | 1804.73 | 0.987× | 0.990× | 1.036× |
| 同上 | 512 | 4815.38 | 4723.82 | 1.019× | 0.973× | 1.134× |

同じ EPYC 9V74 の結果を UD-Q4_K_M の構成で加重すると B=128 で 1.007×、B=512 で 1.008×。Q6_K は down 8 個のみ。変更のない演算の計測揺れも含む。別 CPU で得た Q4/Q5 の倍率と掛け合わせない。

```sh
./build.sh --verify-only
export QROX_PACK=1 QROX_Q4=1 QROX_COMPARE_FACTORS=1
for format in q45 q6; do
    unset PROFILE_Q6 QROX_Q6
    if [ "$format" = q6 ]; then export PROFILE_Q6=1 QROX_Q6=1; fi
    PROFILE_ALL_BATCHES=1 ./profile.sh 2 128
    PROFILE_PREFILL=1 PROFILE_ROUTES=profiles/m1-qwen4/ledger.routes ./profile.sh 2 208
done
```

### 単独生成の先読みと Expert の直接分担

EPYC 9V74、2 スレッドの合成グラフで測定。各変更は別のジョブで比較した。推論全体の速度は未測定。

- [Q8_0 先読み](profiles/prefetch-51986874117.txt) は 413 行列、2,401,189,888 バイトを 1 回ずつ読む。各条件 12 回の中央値を 0、4、8、8、4、0 ブロック先の順に測定して 2 回分を平均した。既存 62.696 ms、4 ブロック先 74.793 ms、8 ブロック先 68.647 ms。既存経路と先読み経路で 7 スレッドの出力ダンプが一致した。両方とも遅いため先読み実装は取り下げた。再現用の実装と手順は [bcc0096](https://github.com/bokuweb/qrox/blob/bcc0096/.github/workflows/prefetch.yml) に残している。
- [直接分担](profiles/direct-51987032374.txt) は B=1 で 8 スロット分の出力行を連結して分担し、各スレッド内で必要な入力を量子化する。256 Expert の集計と同期が不要になり、同じ入力を複数のスレッドで量子化する場合がある。UD-Q4_K_M 加重で 27.07 → 27.75 ms、UD-Q6_K 加重で 27.43 → 28.09 ms。経路が変わらない対照群 B=6 は 0.989× と 0.996×。全要素の最大絶対差は 0。7 および 32 スレッドで参照出力との検査も通過。32 コアでの速度は未測定のため `QROX_DIRECT_DECODE=1` のみで有効。`QROX_DYNAMIC` による動的分担が有効な場合はそちらを優先する。

```sh
./build.sh --verify-only
export QROX_PACK=1 QROX_Q4=1 QROX_Q6=1 QROX_IQ4=1
QROX_DIRECT_DECODE=1 build/verify 32
PROFILE_Q6=1 QROX_COMPARE_DIRECT=1 ./profile.sh 2 384
```

### Q8_0 の可逆圧縮の実測

[UD-Q4_K_M 実重み](profiles/m1-qwen4/storage.txt) の通常生成で読む Q8_0 全 413 行列（2,401,189,888 バイト）を調べた。量子化された値の 19.90% は符号付き 7 ビットに収まらず、スケールが 0 のブロックは 70,623,232 個中 318 個。32,768 ブロックごとに圧縮し、短くならない場合は元データを使った。LZ4 の削減率は 0.0039%、Zstd レベル 1 は 5.49%。M1 Pro の 1 スレッドで圧縮できた部分の展開だけを 3 回ずつ測り、中央値を合計すると Zstd は 1,869 ms。展開後は元のバイト列と照合した。インデックスと未圧縮部分のコピー費用は含まない。転送量に対して展開の負担が大きく、推論経路への組み込みは見送った。

調査用ツールだけが LZ4 と Zstd の開発用ライブラリを使う。両方の GGUF ファイルを渡す。

```sh
mkdir -p build
c++ -std=c++17 -O3 q8-storage.cpp -llz4 -lzstd -o build/q8-storage
python3 q8_storage.py /models/UD-Q4_K_M/*.gguf
```

### 6 件同時生成の Q8_0 行分担

16 行タイルの個数がスレッド数を下回り、入力がちょうど 6 列なら、既定で 4 列と 2 列に分ける。`QROX_Q8_SIX=even` は 3 列ずつ、`QROX_Q8_SIX=once` は 6 列を一括処理する。`QROX_Q8_WIDTH=4` の指定が優先される。32 スレッドの一括処理では 8192 × 256 が 81 回、2048 × 64 が 30 回の計 184,664,064 バイト分の重複読み出しを省ける。260 行の末尾 4 行は従来通り。これはカーネル内での論理バイト数で、DRAM 転送量は未測定。

[EPYC 9V45 の合成測定](profiles/six-51988037693.txt) では 2 スレッドに 1 タイルを割り当てた。各条件 250 回の中央値を順方向と逆方向で取り、2 回の平均を示す。量子化と同期を含む。32 スレッドで実際の行数を含む 4 形状を検証し、各レイアウト内で 3 方式の出力がバイト単位で一致した。

| 入力幅 × 出力行 | 4+2 (µs) | 3+3 (µs) | 6 一括 (µs) |
|---|---:|---:|---:|
| 8192 × 16 | 6.60 | 6.60 | 7.10 |
| 2048 × 16 | 1.90 | 2.05 | 2.10 |

2 スレッドでは 260 行と 64 行は全方式とも同じ経路を通る。260 行の対照群も 30.40〜32.45 µs と揺れており、既定を変える根拠は得られなかった。32 コア実機では以下で再測定できる。

```sh
./build.sh --verify-only
for mode in default even once once even default; do
    echo "$mode"
    QROX_Q8=1 QROX_SHORT_SIX=1 QROX_Q8_SIX="$mode" build/dense 32 250
done
```

### 長文入力の Q8_0 の列配置

`QROX_Q8_INTERLEAVE=1` は量子化時に 8 列を 32 要素のブロックごとに交互に格納する。幅 8192 のとき、演算中の隣接列の参照間隔は 10,240 バイトから 40 バイトになる。`group` はさらに量子化の書き込みを連続する列ごとにスレッドに割り当てる。作業領域の大きさは変わらない。端数の列は既存の配置を保つ。幅 4 固定またはパネル処理との併用時には無効。単独生成と 6 列の生成も対象外。

[測定手順](.github/workflows/interleave.yml) は合成重みを使用し、出力層を除く 412 行列の出現数で加重。2 スレッドで各形状 10 回の中央値を取り、順方向と逆方向の 2 試行を平均した。単位は ms。量子化と同期を含む。各測定内で比較する。異なる実行機の時間や実モデルの完了時間には換算できない。

| CPU | 入力列 | ggml | 既存 qrox | 8 列交互 | 8 列交互＋連続書き込み |
|---|---:|---:|---:|---:|---:|
| [Xeon 8573C](profiles/interleave-51988538328.txt) | 17 | 396.88 | 107.74 | 110.04 | — |
| Xeon 8573C | 128 | 2907.74 | 660.52 | 668.80 | — |
| [EPYC 9V74](profiles/interleave-51988816919.txt) | 17 | 362.05 | 125.38 | 122.40 | — |
| EPYC 9V74 | 128 | 2193.92 | 785.04 | 779.28 | — |
| [Xeon 6975P-C](profiles/interleave-51989068359.txt) | 17 | 322.09 | 82.76 | 85.67 | 81.47 |
| Xeon 6975P-C | 128 | 2251.70 | 512.76 | 527.42 | 499.17 |
| [EPYC 9V74 再測定](profiles/interleave-51989338521.txt) | 17 | 309.17 | 107.55 | 104.51 | 104.20 |
| EPYC 9V74 再測定 | 128 | 1974.68 | 683.60 | 682.67 | 683.67 |

ggml は全比較の中央値を平均した。EPYC 再測定の 17 列では連続書き込みで 3.1% 短縮したが、128 列ではほぼ差がなかった。長文の既定設定は維持する。7 スレッドで通常配置とペア配置のそれぞれについて、既存 qrox と各変更の出力バイトが一致。EPYC 再測定での ggml との差は最大 9.16e-5 以下。7〜17、23、31 列で端数を検査する `QROX_Q8_EDGES=1` は、上記測定後に追加し、M1 Pro のスカラー検証経路でも両配置の出力を照合した。

### MTP が連続で外れたときの休止

`QROX_MTP_BACKOFF=1` は貪欲 MTP で 2 回続けて候補が全て不採用になったら、その系列だけ次の 4 回は候補を計算しない。通常のターゲット生成と MTP キャッシュ更新を続ける。1 件でも採用されるか、新しいリクエストが始まると連続不採用の回数をリセットする。他の投機方式の採用通知は数えない。確率的ドラフトでは無効。`QROX_MTP_TRACE=1` のログの `QROX_MTP_SKIP` を `mtp_profile.py` で集計し、Q8_0 投影の推定にも 1 列分を加算する。

`QROX_MTP_BACKOFF_DROP=1` を併用すると、先頭候補が最低確率に届かず検証に進まなかった場合も 1 回の不採用に数える。2 語目以降の破棄は検証結果だけで判定する。貪欲 MTP で `QROX_MTP_BACKOFF=1` のときだけ有効。[単独生成の測定](profiles/m1-qwen4/mtp-backoff-drop.jsonl) では本体呼び出しが増えたため既定では無効。

[M1 Pro の Q4 実重みでの順序を入れ替えた比較](profiles/m1-qwen4/README.md) ではターゲットの生成 ID 列を照合した。実機の通常生成より遅いため既定で無効。

### Q8 入力の量子化と補正の統合

`QROX_Q8=1 QROX_Q8_FUSED=1` は AVX-512 VNNI 経路で 32 要素ずつ量子化し、同じ符号付きバイト列から補正値を求める。スケールは従来どおり FP16 に丸める。260 行の行列では末尾 4 行のために ggml 形式の入力も残す。重みの配置と作業領域のサイズは変わらない。

[EPYC 9V74 の記録](profiles/fused-52038742685.txt) は合成データで 2 スレッドを使用。無効、有効、有効、無効の順で実行し、それぞれの中央値 2 回分を平均した。全 413 行列の B=1 は各回 20 反復。小行列の抜粋は 6 形状を 1 個ずつ測定した。B は同時に処理する入力列数。

| 対象 | B | 既存 qrox (ms) | 統合後 (ms) | 倍率 |
|---|---:|---:|---:|---:|
| 全 413 行列 | 1 | 67.440 | 66.290 | 1.017× |
| 小行列 6 個 | 1 | 0.253 | 0.270 | 0.939× |
| 小行列 6 個 | 6 | 0.454 | 0.432 | 1.051× |
| 小行列 6 個 | 128 | 6.464 | 6.255 | 1.033× |

全 413 行列の既存値は 64.259～70.621 ms と平均差より変動幅が大きいため既定では無効。[検査](.github/workflows/fused.yml) では 7 スレッド、入力列数 1～8 と 17、ゼロと丸め境界を含む入力で、通常配置と並列量子化・インターリーブの両設定について新旧出力がバイト単位で一致した。実モデルの生成速度、長文 6 件の完了時間はこの測定からは求められない。

### MTP 候補の語彙を絞る実験

`QROX_MTP_VOCAB=ja` は Qwen4 の MTP 側だけ出力行を 125,440 行に制限する。対象は ID 区間 [0,8192)、[94208,110592)、[147456,248320)。区間外を負の無限大で埋めて ID を保つ。`65536` と `131072` は先頭から指定行数を使う。未設定または `0` で全語彙。候補の確率や採用率が変わるため、信頼度による打ち切りにも影響する。最終判定は通常の全語彙のまま。greedy で検証する。

対象はホスト上の通常配置の Q8_0 出力重み、語彙数 248,320、LoRA なし。未対応時は全語彙に戻る。`workload.py` は制限指定時にグラフ構築ログを確認し、適用されない場合は測定を失敗させる。出力層まで再配置する設定は避ける。

`python3 mtp_profile.py --q8-passes LOG` は単独の MTP で、本体 Q8 全 413 行列を各ラウンド 1 回、候補の出力層を候補ごとに 1 回読むと仮定してバイト数を計算する。固定長の単独生成では `--generated 128` のように先頭を含む生成数を指定すると、末尾で候補生成が呼ばれない 1 トークン分も補う。完全なログを使うこと。入力処理、候補側の出力層以外、Expert、再実行、キャッシュの効果は含まない。実際の DRAM 転送量や速度は別途計測が必要。[実重みの結果と再現手順](profiles/m1-qwen4/README.md)。

### Q8_0 の複数候補検証で入力を共有

`QROX_Q8_VERIFY_DUAL=1` は AVX-512 VNNI で、2〜5 列を一度に処理できる場合に同一スレッドが担当する 16 行タイルを 2 枚まとめる。重みは列間で、入力のブロードキャストは 2 タイル間で共有する。列ごとの積和順序、再配置形式と重み容量は同じ。奇数枚の最後は従来のカーネルを使う。既定は無効。`QROX_Q8_VERIFY_SPLIT=1` と併用すると DUAL を止める。1 列には別の `QROX_Q8_DUAL` がある。

```sh
# 413 行列の合成測定
QROX_Q8=1 QROX_CONTIGUOUS=1 QROX_STREAM=1 QROX_VERIFY_WIDTHS=1 \
  QROX_MTP_WIDTHS=1 QROX_Q8_VERIFY_DUAL=1 build/dense 2 9
# 実モデルで比較する場合
for flag in 0 1; do
  QROX_Q8_VERIFY_DUAL=$flag QROX_CONTIGUOUS=1 QROX_MTP_PREFIX=0.95 \
    QROX_MTP_BACKOFF=1 QROX_MTP_CACHE_ONLY=1 python3 workload.py "$model" cases.json \
    --threads 32 --dense-spec --modes base mtp4 --runs 3 --out "build/verify-dual-$flag"
done
```

[AMD EPYC 9V45](profiles/verify-dual-52046124820.txt) と [Xeon Platinum 8573C](profiles/verify-dual-52045573750.txt) で合成重みと入力を使用。7 スレッドでスケールを対にする設定と連続タイル割り当ての有無を組み合わせた 4 条件で従来経路と出力バイトが一致。性能測定は 2 スレッド、連続割り当て、対なし。無効・有効・有効・無効の順で各 9 回の中央値を取り、設定ごとに 2 つの中央値を平均した。数値は 413 行列を通す時間。比較元は qrox の再配置済み Q8_0。

| 検証列 | EPYC 従来 ms | EPYC 2 タイル ms | EPYC 倍率 | Xeon 倍率 |
|---|---:|---:|---:|---:|
| 2 | 51.704 | 50.876 | 1.016 | 1.130 |
| 3 | 52.794 | 53.934 | 0.979 | 1.161 |
| 4 | 53.306 | 56.703 | 0.940 | 1.187 |
| 5 | 59.630 | 62.755 | 0.950 | 1.206 |

[M1 Pro の積 0.95 の記録](profiles/m1-qwen4/width.jsonl) で深さごとの提案回数 55、26、9、3 の差から、検証幅 2〜5 列は 29、17、6、3 回。各列数の時間をこの回数で重み付けした合計の比は EPYC 0.991 倍、Xeon 1.152 倍。候補のない 20 回、MTP 側の処理、Expert、入力処理は除く。EPYC で 2 列の差は試行間の変動より小さく、3〜5 列では悪化したため既定設定を維持する。実モデルの速度比には換算できない。

### MTP の候補生成専用に出力層を再量子化

`QROX_MTP_HEAD=q4_0` または `q5_0` を指定すると、Qwen4 の MTP が最初にグラフを作る際に 2048 × 248320 の Q8_0 出力重みから候補用の行列を作る。本体は従来通り全語彙を元の重みで検証する。既定の `0` は再量子化しない。CPU で直接読める連続した重みが必要で、LoRA 使用時は対象外。`workload.py` は起動時に指定した型の利用と追加テンソルのサイズを検査する。

`QROX_MTP_VOCAB` との併用時は対象の行だけを 64 行ずつ変換し、元の ID 位置にロジットを戻す。追加の重みは全語彙で Q4_0 が 286,064,640 バイト、Q5_0 が 349,634,560 バイト。`ja` では順に 144,506,880、176,619,520 バイト。変換用の作業領域、アロケータ、KV キャッシュ等は含まない。

[実モデルでの出力一致、候補数と速度](profiles/m1-qwen4/README.md#候補専用の出力層)。候補が変わるため、利用するプロンプトで出力 ID と採用率を検証する。起動時の変換時間は生成速度に含まれない。

### 日本語の候補を 8,192〜32,768 語に絞る

`QROX_MTP_VOCAB` の `ja8`、`ja16`、`ja32` はそれぞれ 8,192、16,384、32,768 語を候補生成に使う。トークナイザーの語彙から、ID 0 から指定語数の 1/4 件、仮名や句読点を含む語（U+3000〜30FF）、漢字 1 字（U+4E00〜9FFF）、同範囲の漢字を含む語、残りの順で選ぶ。同じ優先度では ID の小さい語を優先する。プロンプトや正解データは参照しない。選択した行のスコアを元の ID に戻し、それ以外を負の無限大にする。本体は全語彙を使う。

実験用の `QROX_MTP_VOCAB=ctx8` は事前に入力が分かる場合に使う。`workload.py` は対象のプロンプトだけを一時ファイルに書き、サーバー起動時に `QROX_MTP_PROMPT_FILE` で渡す。直接指定する場合は UTF-8、複数入力は NUL 区切り。先頭 2,048 ID を確保し、入力末尾から重複を除いて優先した後、残りを ja8 と同じ順で埋める。起動後は固定で、本体は全語彙で検証する。[M1 Pro の比較](profiles/m1-qwen4/mtp-context.jsonl) では ja8 より検証が 4 回減ったが、速度は安定せず既定では無効。

同じ入力ファイルを使う `QROX_MTP_VOCAB=ctx16` は先頭 4,096 ID と入力語を優先して 16,384 語を選ぶ。仮名・句読点の次に、漢字 1 字と複合語を同順位で ID 順に採用する。追加の重みと ID 配列のサイズは ja16 と同じ。

候補用の重みは `QROX_MTP_HEAD=0` でも選択行を Q8_0 のまま複製する。`ja32` の追加の重みは Q8_0 で 71,303,168 バイト、Q5_0 で 46,137,344 バイト、Q4_0 で 37,748,736 バイト。各設定で ID 配列が別途 131,072 バイト必要。`ja16` は重みと ID 配列がそれぞれ半分、`ja8` は 1/4 になる。変換とスコア復元の一時領域は含まない。出力重みを通常配置に保つこと。既定は無効。[実モデルでの比較](profiles/m1-qwen4/README.md#トークナイザーから選んだ候補語彙)。

### 長文入力での Q8_0 の 32 行同時計算

`QROX_Q8_PREFILL_DUAL=1` は 16 行 × 8 列の代わりに 32 行 × 6 列を使い、入力のブロードキャストとゼロ点補正を 2 枚の重みタイルで共有する。1 枚の重みを使い回す列数は 8 から 6 に減る。再配置済みの重みと入力のサイズ、列ごとの加算順は従来と同じ。連続したタスク範囲をスレッドごとに割り当てる。既定は無効。

AVX-512 VNNI で 16 列以上、幅設定 8、16 行タイルが偶数枚で、パネルと入力のインターリーブが無効な場合に適用。6 列未満の残りは従来の処理に戻す。8192 × 260 の末尾 4 行は通常の内積を使う。単独生成と 6 並列の生成だけを処理するステップには適用しない。

```sh
./build.sh --verify-only
export QROX_Q8=1 QROX_CONTIGUOUS=1 QROX_STREAM=1 QROX_PREFILL_ONLY=1
for flag in 0 1 1 0; do
  QROX_Q8_PREFILL_DUAL=$flag build/dense 2 12
  QROX_Q8_PREFILL_DUAL=$flag QROX_STREAM_512=1 build/dense 2 12
done
```

Qwen4 の通常層から出力層を除いた Q8_0 の 412 行列、重み 1,860,845,568 バイトを合成入力で測定。B=128 は全行列を 1 グラフにする。B=512 は全重みを保持し、最大 16 行列ずつ独立したグラフを作る。各グラフを 1 回暖機してから通常の ggml と再配置版を交互に計測し、反復番号ごとに実行時間を合計して 3 回の中央値を取る。入力生成、グラフ作成と重み再配置は計時外。全要素を通常の ggml と照合し、許容差は 0.0001 + 0.000003 × |基準値|。

M1 Pro の B=512 全行列テストはピーク RSS 5,703,647,232 バイト、最大絶対差 0.0001297 で各要素が許容範囲内。これは計測コードとスカラー経路の検証用。AVX-512 の性能評価には含めない。

2 スレッド、既存 → 変更後 → 変更後 → 既存の順で測定した。既存と変更後は各 2 試行の中央値の平均、標準 ggml は全 4 試行の中央値の平均。B は入力トークン数。

| CPU | B | 標準 ggml ms | 既存 qrox ms | 変更後 ms | 既存比 | 標準比 |
|---|---:|---:|---:|---:|---:|---:|
| [EPYC 9V74](profiles/prefill-dual-52047633012.txt) | 128 | 2077.09 | 747.57 | 715.11 | 1.045× | 2.905× |
| [EPYC 9V74](profiles/prefill-dual-52048464940.txt) | 512 | 8223.43 | 2871.72 | 2719.60 | 1.056× | 3.024× |
| [Xeon 8573C](profiles/prefill-dual-52047573693.txt) | 512 | 12326.22 | 2893.02 | 2381.17 | 1.215× | 5.177× |

標準 ggml との最大絶対差は B=128 で 0.000106812、B=512 で 0.00012207。別途、7 スレッドの境界テストで Q8 のペア処理と連続割り当ての有無を組み合わせた 4 条件すべてで既存 qrox と出力がビット単位で一致した。

この合成測定には Expert、Attention のスコア計算、トークン生成などが含まれない。c7a.8xlarge の実モデルで 6 件の完了時間と抽出精度を比較するには、以下のように同じ入力を使う。変数 model は GGUF の先頭ファイルを指す。結果の q8_prefill_dual は設定上の適用可否を示し、実行した演算の件数は表さない。

```sh
for flag in 0 1; do
  QROX_Q8_PREFILL_DUAL=$flag QROX_CONTIGUOUS=1 python3 workload.py "$model" cases.json \
    --threads 32 --six-only --modes base body --runs 3 --out build/prefill-$flag
done
```

### 6 列の入力配置

`QROX_Q8_PREFILL_DUAL=packed` は AVX-512 VNNI で上記の 32 行 × 6 列を使うときに、同じ 32 要素の位置に対応する量子化済み入力を 6 列分連続で格納する。入力幅 8192 では隣接列の間隔が 10,240 バイトから 40 バイトになる。量子化を担当するスレッドにも連続する列を割り当てる。作業領域と重みのサイズは変わらない。6 列未満の余りは従来の列順で格納する。16 行タイルが奇数枚の場合など 32 行 × 6 列を使えないときは配置も変更しない。比較には `QROX_Q8_PREFILL_DUAL=1` を使う。

```sh
export QROX_Q8=1 QROX_CONTIGUOUS=1 QROX_STREAM=1 QROX_PREFILL_ONLY=1 QROX_STREAM_512=1
for flag in 1 packed packed 1; do
  QROX_Q8_PREFILL_DUAL=$flag build/dense 2 12
done
```

[EPYC 9V45 の測定値](profiles/prefill-packed-52050820461.txt)。B=512、2 スレッド、Q8_0 の 412 行列。上記と同じ各 3 回の中央値を使い、配置ごとに 2 試行を平均した。

| 入力配置 | 標準 ggml 平均 ms | qrox 平均 ms | 標準比 |
|---|---:|---:|---:|
| 列順 | 6143.02 | 1291.94 | 4.755× |
| 6 列連続 | 6125.86 | 1283.94 | 4.771× |

全 4 試行の標準 ggml 平均 6134.44 ms に対して 6 列連続は 4.778×。列順との比は 1.006× で、試行の変動幅より小さいため既定は変更しない。最大絶対差は 0.00012207 で全要素が許容範囲内。7 スレッドで行数 260、48、64、入力数 7〜18、20、21、23、24、31 をテストした。ペア配置と連続割当の有無を組み合わせた 4 条件で、16 行 × 8 列、32 行 × 6 列の列順と 6 列連続の出力がバイト一致した。実モデル全体、単独生成、6 件の完了時間はこの比較に含まない。

### Expert ごとの入力数で長文処理を分担する

`QROX_REUSE_ROWS=local` は 9 入力以上で、Expert の入力数と 16 行ブロック数の積を累積し、スレッド数で等分する。分割境界にかかる Expert だけを複数スレッドが受け持つ。入力グループごとに同じ行を別のコアで読み直す機会を減らすため、担当内では gate/up が 16 行、down が 64 行ごとに全入力を処理する。追加バッファは不要。動的分割とタイル演算が有効な場合はそちらを優先する。単独生成と 6 入力の生成には適用しない。

`python3 routes.py profiles/m1-qwen4/ledger.routes --workers 32` で、実際の UD-Q4_K_M が合成台帳で選んだ 39 層分の Expert を使って分担を試算できる。入力ベクトルは各スレッド内で重複を除いて合計した。gate/up はトークン単位、down は選択スロット単位。負荷は入力数 × 担当行数で近似し、層ごとの最大負荷 / 平均負荷の最大値を示す。キャッシュミスや実行時間の測定値ではない。

| 入力 | 投影 | 参照する入力ベクトル数の既定比 | 最大負荷 / 平均負荷 |
|---:|---|---:|---:|
| 128 | gate/up | 41.74% | 1.078 |
| 128 | down | 5.79% | 1.021 |
| 512 | gate/up | 39.15% | 1.096 |
| 512 | down | 5.47% | 1.026 |

M1 Pro の `QROX_PACK=test-scalar` で `build/verify` を 1、7、32 スレッドで実行した。通常の ggml に対する最大絶対誤差は Q6_K の両投影で 0、全形式で 1.53 × 10⁻⁵ 以下。

```sh
export QROX_PACK=1 QROX_Q4=1 QROX_Q6=1 QROX_IQ4=1 QROX_VECTOR_BIAS=1
export QROX_PAIR_FACTORS=1 QROX_Q6_FACTORS=1
QROX_COMPARE_REUSE=1 QROX_REUSE_MODE=local PROFILE_Q6=1 PROFILE_PREFILL=1 \
    PROFILE_ROUTES=profiles/m1-qwen4/ledger.routes ./profile.sh 2 208
```

`local-whole` は同じ担当範囲で 16 / 64 行ずつに区切る処理を省き、各入力グループで担当行を一括処理する。比較はそれぞれ同一ランナー内の既定 → 変更後のミリ秒。2 スレッドで 39 層から等間隔に取った 13 層の経路を再生し、乱数の重みと入力を使って Expert 120 演算分に換算した。UD-Q6_K も同じ Q4 の経路を使う。

| CPU と設定 | 入力 | UD-Q4_K_M | UD-Q6_K |
|---|---:|---:|---:|
| [EPYC 9V45 / local](profiles/local-52051776302.txt) | 128 | 848.67 → 937.14 | 774.89 → 880.99 |
| 同上 | 512 | 2760.35 → 2948.24 | 2377.99 → 2581.55 |
| [EPYC 9V74 / local-whole](profiles/local-52052100951.txt) | 128 | 1440.99 → 1444.08 | 1280.13 → 1286.50 |
| 同上 | 512 | 5252.03 → 5255.25 | 4459.61 → 4472.23 |

いずれも全出力の最大絶対誤差は既定の再配置経路に対して 0。`local` は遅く、`local-whole` は既定との差が 0.5% 以内。ランナーの CPU が異なるため両方式の時間は直接比較できない。32 vCPU での速度は未確認で、両方式とも既定では無効。

### 単独生成の Q8_0 入力をスレッドごとに量子化する

`QROX_Q8_PARALLEL=private` は再配置済み Q8_0 の 1 入力で、スレッドごとに全入力を量子化し、行列ごとの量子化直後の同期を省く。量子化の重複が増える一方、各スレッドは手元の補正値と量子化入力だけで担当行の内積を開始できる。8192 × 260 の端数 4 行はスレッド 0 が処理する。作業用のローカル配列は 1 スレッドあたり最大 10 KiB で、重み容量は変わらない。複数入力は従来の共有経路を使う。

`private-small` は 8,388,608 要素以下に限定する。対象は 413 行列のうち 372 個。全行列に適用した最初の試行で、個別に 40 回ずつ測った 8192 × 260 は 18.10 → 16.65 µs、2048 × 8192 は 200.30 → 211.10 µs、2048 × 12288 は 404.15 → 417.65 µs だったため、形状で適用範囲を分けて再測定した。

合成ベンチは 2 スレッド、1 入力で出力層を含む 413 行列（2,401,189,888 バイト）を順に走査。全条件で連続割り当て、qrox は補正値と量子化の統合を有効にした。既定 → 変更 → 変更 → 既定の順に各 12 回の中央値を取り、設定ごとに 2 試行を平均した。ggml は同じジョブ内の 4 試行の平均。数値はミリ秒。

| CPU と適用範囲 | ggml | 既存 qrox | 変更後 | 既存 qrox 比 |
|---|---:|---:|---:|---:|
| [EPYC 9V74 全行列](profiles/private-52052609247.txt) | 72.206 | 64.606 | 64.418 | 1.003× |
| [EPYC 9V74 小行列のみ](profiles/private-52053117713.txt) | 74.782 | 67.810 | 68.093 | 0.996× |

既存 qrox との差はどちらも 0.5% 未満で、改善を確認できず既定は共有のまま。各ジョブで再計測した既定を比較対象にした。全行列走査での ggml との最大絶対誤差は 8.78 × 10⁻⁵ 未満。7 スレッドで重み配置 2 通りと行分担 2 通りを組み合わせた B=1 の出力は、どちらも既存 qrox とバイト単位で一致した。M1 Pro ではスカラー経路で両方式の 7 スレッド、全行列に適用する方式の 32 スレッドも照合した。32 コアでの速度と実モデルへの効果は未測定。

```sh
./build.sh --verify-only
export QROX_Q8=1 QROX_CONTIGUOUS=1 QROX_SOLO=1 QROX_Q8_FUSED=1
for mode in private private-small; do
    for flag in 0 "$mode" "$mode" 0; do
        QROX_Q8_PARALLEL=$flag QROX_STREAM=1 build/dense 2 12
    done
done
```

### 長文入力で 18 トークンに Q8_0 の重みを共有する

`QROX_Q8_PREFILL_DUAL=panel` は `packed` と同じ 6 列連続の入力を使う。32 行分の重みを内積方向に 512 要素（16 ブロック、17 KiB）ずつ読み、6 列の計算を最大 3 回続けてから次の重みに進む。各スレッドは 32 行 × 18 列の途中結果を FP32 で保持するため、作業用のスタック領域が 2,304 バイト増える。重みのサイズ、列ごとの積和順序は変わらない。

従来の 32 行 × 6 列の適用条件に加え、入力が 18 トークン以上で内積の長さが 512 を超える場合に使う。6 列単位で処理できる残りは 1〜2 組でも同じ計算を行い、6 列未満は通常の処理に戻す。単独生成や同時 6 件の生成ステップは対象外。既定では無効。

```sh
./build.sh --verify-only
export QROX_Q8=1 QROX_CONTIGUOUS=1 QROX_STREAM=1 QROX_PREFILL_ONLY=1 QROX_STREAM_512=1
for flag in packed panel panel packed; do
  QROX_Q8_PREFILL_DUAL=$flag build/dense 2 12
done
```

[EPYC 9V45、2 スレッドでの合成測定](profiles/prefill-panel-52054552519.txt)。入力 512 トークン、出力層を除いた Q8_0 の 412 行列。各試行は 3 回の中央値、表は各設定の 2 試行の平均。標準 ggml の比較基準は全 4 試行の平均 6,402.62 ms。

| 設定 | 試行 1 ms | 試行 2 ms | 平均 ms | 標準 ggml 比 |
|---|---:|---:|---:|---:|
| packed | 1,316.16 | 1,370.37 | 1,343.26 | 4.766× |
| panel | 1,357.14 | 1,412.40 | 1,384.77 | 4.624× |

18 トークンで共有すると平均時間が 3.1% 増えた。標準 ggml に対する最大絶対差は 0.00012207。別途 7 スレッドで 8192 × 260、256 × 48、2048 × 64、4096 × 96 を使い、入力数 7〜18、20、21、23、24、31、36、37 を検証した。ペア配置と連続分担の有無の全 4 条件で、無効、1、packed、panel の出力がバイト一致した。この比較には Expert、Attention のスコア計算、出力層、生成処理を含まない。実モデルの長文 6 件の完了時間や正解率は未計測。

### Q4_K・Q5_K の最小値補正を行間で共有する

`QROX_FOLD_SUMS=1` で AVX-512 VNNI の再配置済み Expert に適用する。Q8_K 入力にある 16 要素ごとの和を隣同士で足し、Q4_K・Q5_K の最小値が共通な 32 要素ごとの和にする。範囲は −4096〜4064 で int16 に収まる。担当行の先頭で一度だけ計算し、2 行ずつ処理するループで再利用する。作業配列は最大 1,024 バイト／スレッド。重みの追加コピーは不要。再配置しない経路、IQ4_XS、Q6_K は対象外。

```bash
./build.sh --verify-only
export QROX_PACK=1 QROX_Q4=1 QROX_VECTOR_BIAS=1 QROX_PAIR_FACTORS=1
QROX_FOLD_SUMS=1 build/packed
QROX_FOLD_SUMS=1 build/verify
QROX_COMPARE_FOLD=1 PROFILE_ROUTES=profiles/m1-qwen4/ledger.routes PROFILE_ALL_BATCHES=1 ./profile.sh 2 208
```

UD-Q4_K_M の Expert 120 行列を種類別の個数で重み付けした合成測定。B=1・6 はランダムに Expert を選び、B=128・512 は実モデルで記録した長文入力の選択順を 13 層分再生した。重みと入力値は全条件で合成。既存の qrox で係数をペア処理する設定と比較し、既存→共有→共有→既存の順で各 2 回の中央値を平均した。変更対象の 96 行列だけの倍率も併記する。残る 24 行列は両条件とも標準 ggml を使用した。

| 測定 | B | 既存 ms | 共有 ms | 全 120 行列 | 対象 96 行列 |
|---|---:|---:|---:|---:|---:|
| [初回 9V45](profiles/fold-52055393345.txt) | 128 | 945.27 | 926.86 | 1.020× | 1.026× |
| 初回 9V45 | 512 | 2,759.37 | 2,624.48 | 1.051× | 1.062× |
| [再測定 9V74](profiles/fold-52055601191.txt) | 1 | 28.18 | 27.70 | 1.017× | 1.023× |
| 再測定 9V74 | 6 | 163.98 | 161.65 | 1.014× | 1.019× |
| 再測定 9V74 | 128 | 1,490.14 | 1,407.31 | 1.059× | 1.076× |
| 再測定 9V74 | 512 | 4,839.51 | 4,544.63 | 1.065× | 1.078× |

両測定とも GitHub Actions の AMD EPYC、2 スレッド。Q4_K・Q5_K のグラフ出力の最大絶対差は既存の係数ペア処理に対して 0。入力幅 1〜8 の単体テストで標準 ggml の vec_dot に対して最大 0.0000152588。再測定では −128 と 127 の入力およびスケールの各ビットを使う境界値テストも通過した。

B=1・6 の差は小さく、各設定 2 試行ではばらつきの影響を除けないため、既定では無効。B=6 は 6 入力分の Expert 演算であり、長文 6 件の完了時間は測っていない。c7a.8xlarge の実モデルでの生成速度、正解率、RSS は未検証。

### 単独生成で Q8_0 の 4 ブロックをまとめる実験

`QROX_Q8_FOUR=1` で、再配置済み Q8_0 の 1 入力に限り、内積方向の 32 要素 × 4 ブロックを独立に整数積和し、元と同じ順序で浮動小数点の和に加える。ブロック数が 4 の倍数の場合に使う。`QROX_SPLIT=1`、`QROX_Q8_DUAL=1` または `small` を選んだ場合はそちらを優先する。重みの追加領域は不要。既定は無効。

[合成測定の手順](.github/workflows/dual.yml) は `four=true`。7 スレッドで連続・巡回割当と通常・ペア配置の 4 条件を検査し、各条件で既存 qrox と出力がバイト一致した。速度は 2 スレッド、連続割当、通常配置。413 行列（2,401,189,888 バイト）の連続処理は各試行 12 回の中央値。無効、有効、有効、無効の順に測り、各設定の 2 試行を平均した。標準 ggml との最大絶対差は 8.7738e-5。

| 合成測定 | 読み出し順 | 既存 ms | 4 ブロック ms | 連続処理の倍率 | 形状別反復の加重倍率 |
|---|---|---:|---:|---:|---:|
| [EPYC 9V74](profiles/four-52056077641.txt) | [ブロック交互](https://github.com/bokuweb/qrox/commit/4aaa18a) | 65.294 | 96.554 | 0.676× | 0.708× |
| [EPYC 9V45](profiles/four-52056534285.txt) | [アドレス順](https://github.com/bokuweb/qrox/commit/1c0c5c6) | 45.479 | 46.033 | 0.988× | 1.059× |

実装と CPU が同時に変わるため、読み出し順だけの効果は未確定。現行のアドレス順では 2048 × 12288 の反復時のみ 1.207×、他の 9 形状では低下した。全行列を通すと両方式とも既存より遅く、既定設定には採用しない。モデル全体の生成速度はこの結果からは算出できない。

```sh
python3 weights.py /path/to/UD-Q4_K_M/*.gguf --profile profiles/four-52056534285.txt
```

### MTP の検証で重複する Expert の計測

`QROX_ROUTES=verify` と `QROX_MTP_TRACE=1` を併用すると、幅 1〜8 の本体の各層で層番号、行数、選択された Expert の種類数を記録する。Expert ID は記録しない。単独の貪欲 MTP リクエストをスロット 0 で 1 回実行し、`python3 verify_traffic.py LOG SHARD1 SHARD2 --generated 128` で集計する。全 40 層の記録順、検証行数と生成長を照合する。[M1 Pro の実重み比較と再現手順](profiles/m1-qwen4/README.md#休止なしの比較と検証時の-expert-重複) を参照。

### 検証時に 2 個の Q8_0 ブロックの整数積和を並行する

`QROX_Q8_VERIFY_BLOCKS=1` で AVX-512 VNNI 向けの再配置済み Q8_0 のうち、幅 2〜5 列が 1 グループに収まり、内積方向のブロック数が偶数の場合に使う。各重みを列間で共有し、32 要素ずつ隣り合う 2 ブロックの整数積和を独立させる。スケール適用と浮動小数点加算は元と同じ順序。追加の重み領域は不要。`QROX_Q8_VERIFY_SPLIT=1` または `QROX_Q8_VERIFY_DUAL=1` の場合はそちらを優先する。

```sh
./build.sh --verify-only
export QROX_Q8=1 QROX_CONTIGUOUS=1 QROX_STREAM=1 QROX_VERIFY_WIDTHS=1 QROX_MTP_WIDTHS=1
for flag in 0 1 1 0; do
    QROX_Q8_VERIFY_BLOCKS=$flag build/dense 2 9
done
```

Qwen4 相当の合成重み 413 行列、2,401,189,888 バイトを 2 スレッドで走査した。各試行は 9 回の中央値で、表は各設定 2 試行の平均。別に 7 スレッドで通常配置とペア配置、連続分担の有無を組み合わせた 4 条件で出力のバイト列を比較した。

`QROX_Q8_VERIFY_BLOCKS=two` は幅 2 に限定する。上記のループで `0 two two 0` を使うか、GitHub Actions で `gh workflow run verify-dual.yml -f kernel=TWO` を実行する。全幅の試験は `-f kernel=BLOCKS`。倍率は同じランナーの従来の再配置済みカーネルの時間を変更後の時間で割った値。

| 合成 Q8_0 走査 | 2 列 | 3 列 | 4 列 | 5 列 |
|---|---:|---:|---:|---:|
| [EPYC 9V45 全幅](profiles/verify-blocks-52059052289.txt) | 1.0356x | 0.9494x | 1.0058x | 1.0064x |
| [Xeon 6975P-C 幅 2 のみ](profiles/verify-two-52059523675.txt) | 0.9067x | 1.0052x | 0.9904x | 1.0081x |

両試験で 4 条件とも従来の再配置経路と出力バイト列が一致。幅 2 の時間は EPYC で 48.13 → 46.48 ms、Xeon で 81.31 → 89.67 ms。Xeon の幅 3〜5 は同一経路のばらつき。EPYC でも幅 3 は遅く、既定では無効のままとした。

[M1 Pro の実モデル](profiles/m1-qwen4/README.md) で 128 トークンを生成した際の幅 2〜5 の呼び出し数（休止なし 25/12/3/3、休止あり 24/13/2/3）で各列の時間を加重すると、EPYC 全幅は順に 1.006x、1.004x、Xeon 幅 2 のみは 0.947x、0.948x。幅 1、Expert、MTP の候補生成などを含まない合成値。実機の生成速度には換算できない。

### Expert の 8 グループを展開する実験

[実験コミット 579c564](https://github.com/bokuweb/qrox/commit/579c564) で Q4_K と Q5_K の 256 要素を 32 要素ずつ 8 回処理するループを明示的に展開した。両経路で入力和の共有を有効にし、同一 Expert の最大 4 入力で重みの展開を共有。既存経路を上回らなかったため、実験用の分岐とコードは通常ビルドから除いた。再現する場合は上記コミットで実行する。

```sh
./build.sh --verify-only
export QROX_PACK=1 QROX_Q4=1 QROX_VECTOR_BIAS=1 QROX_PAIR_FACTORS=1 QROX_FOLD_SUMS=1
QROX_UNROLL_GROUPS=1 build/packed
QROX_UNROLL_GROUPS=1 build/verify
QROX_COMPARE_UNROLL=1 PROFILE_ALL_BATCHES=1 PROFILE_PREFILL=1 \
  PROFILE_ROUTES=profiles/m1-qwen4/ledger.routes ./profile.sh 2 208
```

[EPYC 9V45、2 スレッドの測定記録](profiles/unroll-52061205210.txt)。UD-Q4_K_M の 120 行列の出現数で加重。入力 1・6 は乱数で Expert を選択、128・512 は実モデルの合成台帳から 13 層分の選択順を再生。重みと入力値は合成。既存 → 展開 → 展開 → 既存の順に測り、各条件の中央値 2 回分を平均した。

| 入力 | 既存 ms | 展開 ms | 全 120 行列の倍率 | 対象 96 行列の倍率 |
|---:|---:|---:|---:|---:|
| 1 | 23.82 | 24.21 | 0.984x | 0.981x |
| 6 | 136.12 | 139.76 | 0.974x | 0.967x |
| 128 | 943.63 | 945.18 | 0.998x | 0.991x |
| 512 | 2683.61 | 2738.39 | 0.980x | 0.980x |

対象グラフの既存経路との最大絶対差は 0。単体試験では入力幅 1〜8 で標準 ggml の vec_dot に対し最大 0.0000152588。変更対象外の行列にも数 % の変動があり、小さな差から性能低下の程度は断定できない。生成速度と長文 6 件の実時間はこの測定に含まない。

### Q8_0 の長文入力で 32 行あたりの列数を比較

[実験コミット b3465ae](https://github.com/bokuweb/qrox/commit/b3465ae) の `prefill-dual.yml` で `widths=true long_prompt=true epyc_only=true` を指定。[EPYC 9V45 での合成測定](profiles/prefill-widths-52061745999.txt) は 2 スレッド、512 トークン、出力層を除く 412 行列。6 → 5 → 7 → 7 → 5 → 6 列の順に実行し、各試行で 3 回の中央値を取った。倍率は同じ列数の試行で計測した標準 ggml の平均時間を再配置後の平均時間で割った値。

| 列数 | 試行 1 ms | 試行 2 ms | 平均 ms | 標準 ggml 平均 ms | 倍率 |
|---:|---:|---:|---:|---:|---:|
| 6 | 1,319.20 | 1,306.08 | 1,312.64 | 6,127.36 | 4.668× |
| 5 | 1,307.34 | 1,296.10 | 1,301.72 | 6,047.15 | 4.646× |
| 7 | 1,333.03 | 1,337.11 | 1,335.07 | 6,059.44 | 4.539× |

5 列で平均時間が 0.83% 短縮した一方、同じ試行の標準 ggml も 1.31% 短縮した。7 列は両試行で遅かった。安定した改善を確認できず、`QROX_Q8_PREFILL_DUAL=packed` の 6 列を維持し、実験用の分岐を削除した。標準 ggml との最大絶対差は全試行で 0.00012207。端数処理の検証では 7 スレッド、ペア配置と連続分担の全 4 組み合わせで、各列数の出力が無効時とバイト一致した。単独生成と長文 6 件の完了時間はこの合成測定からは判断できない。

### 単独生成で Expert の量子化形式別に時間を測る

`QROX_TRACE=types` は通常の演算別トレースで Expert を重みの型ごとに分ける。融合時は先頭の演算の重み型で分類する。無効時は記録しない。複数トークンの入力から投機なしで 128 トークンを生成する場合、最初の出力は入力処理で得るので、残りの 127 グラフを対象にする。

```sh
QROX_TRACE=types python3 workload.py "$model" cases.json --threads 4 --ctx 1024 \
    --single-only --low-memory --modes qrox --runs 1 --out build/types
python3 trace.py --decode-steps 127 build/types/qrox-0-1.log
```

対象は 1 リクエストの Qwen4。直前の複数入力グラフ、各ステップの QKV 30 回、出力投影 40 回、語彙への投影 1 回を照合する。新しいログではグラフの開始・終了も確認する。旧ログは固定版の演算列の先頭 ADD で分割する。通常の `trace.py LOG` は引き続き全グラフを合算する。percent は同期を含むスレッド 0 の計測時間合計に対する割合。step_p50_us と step_p95_us は 1 ステップ内で同じ演算を合算した時間の中央値と第 95 百分位。[M1 Pro での実測](profiles/m1-qwen4/decode-steps.txt)。

### Q4_K と Q5_K で隣接する 2 組のスケールを同時に適用

`QROX_FOLD_SUMS=1 QROX_JOIN_SCALES=1` で再配置済み Q4_K・Q5_K の AVX-512 VNNI 経路に適用する。4 個の整数積の和は絶対値が最大 4 × 31 × 128 = 15,872。隣接する 32 要素グループの結果から符号付き下位 16 ビットを交互に取り、対応する 2 つのスケールを 1 命令で掛けて足す。256 要素あたりの VPDPWSSD を 8 回から 4 回に減らし、代わりに 4 回の並べ替えを行う。FP32 に変換する前の 8 部分和と浮動小数点の加算順は不変。重み配置も変わらず、追加の重み領域は不要。

EPYC 9V74、2 スレッド、幅 4 の合成 Expert グラフ。[1 回目](profiles/join-52063130041.txt) と [2 回目](profiles/join-52063503393.txt) はそれぞれ従来 → 変更 → 変更 → 従来の順に測定。両側で入力和の共有を有効化。1・6 入力は疑似乱数で Expert を選択し、128・512 入力は実モデルの台帳タスクで記録した選択順を再生した。表は UD-Q4_K_M の 120 演算の加重合計。

| 入力数 | 1 回目 従来 → 変更 ms | 倍率 | 2 回目 従来 → 変更 ms | 倍率 |
|---:|---:|---:|---:|---:|
| 1 | 26.63 → 25.44 | 1.047× | 27.98 → 27.53 | 1.017× |
| 6 | 155.61 → 147.56 | 1.055× | 162.90 → 159.32 | 1.022× |
| 128 | 1,397.48 → 1,344.66 | 1.039× | 1,406.63 → 1,355.01 | 1.038× |
| 512 | 4,511.90 → 4,320.68 | 1.044× | 4,542.87 → 4,350.26 | 1.044× |

両試行の Q4_K・Q5_K 全形状で従来の再配置経路との最大絶対差は 0。Q5_K down の 1 入力は 1.051× と 1.032×、Q4_K gate/up は 1.067× と 0.957× で順位が変わる。既定では無効。モデル全体の生成速度、長文 6 件の完了時間、抽出正解数は未検証。

```sh
./build.sh --verify-only
export QROX_PACK=1 QROX_Q4=1 QROX_FOLD_SUMS=1 QROX_JOIN_SCALES=1
build/packed
build/verify
QROX_COMPARE_JOIN=1 PROFILE_ALL_BATCHES=1 PROFILE_PREFILL=1 \
    PROFILE_ROUTES=profiles/m1-qwen4/ledger.routes ./profile.sh 2 208
```

### 2〜6 列の Q8_0 入力量子化を全ワーカーで分担する

`QROX_Q8_BATCH_QUANT=1` で入力列をまたいで 32 要素ずつに区切り、各ワーカーに連続する範囲を配る。8192 × 260 の 6 列では、従来は 6 ワーカーが各 256 ブロックを量子化し、各自で末尾 4 行も計算していた。32 ワーカーなら各 48 ブロックとなり、同期後に末尾 4 行 × 6 列も分担する。共有作業領域はこの形状で 52,224 バイト増える。重みサイズと同期回数は同じ。単独生成と 7 列以上の入力は従来の経路を使う。

[比較手順](.github/workflows/six.yml) の `batch_quant=true`。Xeon 6975P-C の 2 スレッド、合成 Q8_0 行列、6 列。各 250 回の中央値を従来 → 変更 → 変更 → 従来の順に測り、各方式の 2 値を平均した。単位は µs。16 行は 2 ワーカーで 1 タイルを分担するテスト用の形状。

| 入力幅 × 行数 | [1 回目](profiles/batch-quant-52064158137.txt) 従来 → 変更 | [2 回目](profiles/batch-quant-52064393613.txt) 従来 → 変更 |
|---|---:|---:|
| 8192 × 16 | 14.20 → 13.40 | 14.80 → 13.85 |
| 2048 × 16 | 4.35 → 4.25 | 4.65 → 4.60 |
| 8192 × 260 | 50.30 → 52.70 | 54.05 → 55.60 |
| 2048 × 64 | 7.00 → 6.55 | 7.50 → 7.25 |

Xeon の 7・32 スレッドで 1〜6 列、4 形状、通常配置とペア配置のそれぞれで従来経路と出力がバイト単位で一致。32 スレッドの検査は少数コア上で行った。8192 × 260 の低速化と対象 EPYC 32 コアでの測定が残るので既定は無効。実モデルの 6 件完了時間は未測定。

### 単独生成で MTP の先頭候補を破棄したときの KV 再利用

`QROX_MTP_KEEP_FIRST=1` は 1 スロットの貪欲 MTP で、先頭候補が確率下限を満たさず候補列が空になるときだけ使う。候補を計算した時点で直前の確定トークンと本体の隠れ状態を使った KV が既にある。部分削除できるドラフト側のキャッシュで、位置がチェックポイントの直後ならその行を保持する。続く本体処理が同じ位置・同じ ID の 1 行の場合、MTP の KV 更新を省略し、次の候補に使う隠れ状態は本体から取得する。2 語目以降の候補は推定した隠れ状態を使うため対象外。既定は無効。

`QROX_MTP_TRACE=1 QROX_MTP_TIMING=1` で記録し、`python3 mtp_profile.py LOG --timing` で候補計算開始後の KV 更新回数、更新行数、再利用行数を確認できる。[M1 Pro での実モデル測定](profiles/m1-qwen4/README.md#mtp-先頭行の再利用)。

### Q4_K・Q5_K の内積の順序を変えた実験

[実験コミット](https://github.com/bokuweb/qrox/commit/e4eb9fc) で、隣接する 32 要素ずつの内積をトークンごとに連続計算し、先に計算した内積の保持期間を短縮した。両側でスケールのペア化と自動幅を使用。EPYC 9V74、2 スレッドで従来 → 変更 → 変更 → 従来の順に測った。合成 Expert 120 演算の加重合計で、1・6 入力はランダム選択、128・512 入力は実モデルの長文から記録した Expert 選択を再生した。

| 入力数 | [初回](profiles/adj-52065466091.txt) 従来 → 変更 ms | 倍率 | [再測定](profiles/adj-52065840437.txt) 従来 → 変更 ms | 倍率 |
|---:|---:|---:|---:|---:|
| 1 | 27.67 → 27.66 | 1.000× | 24.57 → 24.74 | 0.993× |
| 6 | 162.79 → 155.94 | 1.044× | 143.18 → 143.25 | 1.000× |
| 128 | 1318.72 → 1321.49 | 0.998× | 1274.99 → 1269.87 | 1.004× |
| 512 | 4201.02 → 4180.94 | 1.005× | 4119.25 → 4092.46 | 1.007× |

従来の再配置経路との最大絶対差は各 36 比較で 0。1 入力は同一処理の対照。6 入力の Q4_K gate/up 単体は 1.181× → 0.999× で再現せず、長文でも改善は 1% 未満のため追加のカーネルは採用しなかった。実験コミットの factors.yml で adjacent と replay を指定すると再測定できる。

### 単独生成で Q8_0 の 2 ブロックを並行計算

`QROX_Q8_DECODE_BLOCKS=1` は AVX-512 VNNI で再配置済み Q8_0 の 1 入力を処理するとき、隣り合う 32 要素のブロック 2 個を独立に整数積和し、浮動小数点の加算順序を維持する。追加の重み領域は不要。ブロック数が偶数で、4 ブロック、分割、2 タイルの各モードが無効のときに使う。既定は無効。

EPYC 9V45、2 スレッド、連続割当、ペア配置なし。合成 Q8_0 の 413 行列（2,401,189,888 バイト）を通す時間を無効 → 有効 → 有効 → 無効の順で測り、各 12 回の中央値を設定別に平均した。比較元は再配置済み qrox。

| 試行 | 入力数 | 無効 ms | 有効 ms | 倍率 |
|---|---:|---:|---:|---:|
| [初回](profiles/decode-blocks-52066378984.txt) | 1 | 48.820 | 46.064 | 1.060× |
| 初回 | 6 | 63.565 | 93.402 | 0.681× |
| [単独のみ適用](profiles/decode-blocks-52066747517.txt) | 1 | 56.701 | 52.726 | 1.075× |
| 単独のみ適用、同一処理の対照 | 6 | 69.969 | 66.748 | 1.048× |

6 入力の低下が大きいため [初回の実装](https://github.com/bokuweb/qrox/commit/ad18d23) から 6 入力への適用を削除した。再測定は対照でも 4.8% の差があり、単独の改善幅には不確かさが残る。各試行で 7 スレッドのペア配置と連続割当の有無を組み合わせた 4 条件は既存 qrox と出力バイトが一致。413 行列の標準 ggml との最大絶対差は単独 8.7738e-5、6 入力 1.06812e-4 で、全要素が絶対・相対誤差の許容範囲内。実モデルの生成速度と 6 件の完了時間は未測定。

[測定ワークフロー](.github/workflows/verify-dual.yml) の `kernel=DECODE` で再測定できる。

```sh
./build.sh --verify-only
export QROX_Q8=1 QROX_CONTIGUOUS=1 QROX_STREAM=1 QROX_DECODE_ONLY=1
for flag in 0 1 1 0; do
    QROX_Q8_DECODE_BLOCKS=$flag build/dense 2 12
done
```

### 単独生成の Q8_0 を元の配置で処理する

`QROX_NATIVE_ROWS=1` を指定すると、Qwen4 本体の 1 トークン入力・1 出力で、未再配置の Q8_0 行列を行ごとに格納順で読む。スレッドごとに量子化済み入力の 32 要素を整列させ、FP16 スケールを FP32 に一度だけ変換する。隣接する 2 ブロックの積和順序と最終的な水平和は通常の ggml と同じ。作業配列は各スレッド 9 KiB、重みの追加コピーは不要。AVX-512 VNNI と AVX2 が有効で、内積長が 64 の倍数かつ 8192 以下のときだけ使う。既定は無効。Q8 を再配置する設定では再配置側の処理が優先される。

[2、4、8 行をまたいで入力を共有する試作](profiles/native-rows-52068464983.txt) は EPYC 9V45 で通常の 0.539〜0.708 倍に低下したため削除。[格納順での測定](profiles/native-seq-52068854994.txt) は EPYC 9V74 で 81.266 → 70.661 ms、80.064 → 69.331 ms（1.150、1.155 倍）。各値は 2 スレッド、Q8_0 の全 413 行列、12 回の中央値。7 スレッドの小規模検査と全行列で出力がバイト一致した。

[同じ EPYC 9V45 上での再測定](profiles/native-all-52069145477.txt) では単独の格納順処理は 1.175、1.168 倍。比較用の再配置済み Q8 は 1.204 倍で最大絶対差 8.7738e-5。未再配置の幅 1〜5 は各比較元とバイト一致。測定は [verify-widths](.github/workflows/verify-widths.yml) の `decode=true`。幅 1 の通常・格納順は前後 2 回の中央値の平均を使う。

単独生成の Q8_0 で試した追加の SIMD 最適化。各ジョブで従来 → 試作 → 試作 → 従来の順に測定した。2 スレッド、413 行列、2,401,189,888 バイトの合成重みを使い、各 12 回の中央値を 2 回分平均した。比較元は `QROX_NATIVE_ROWS=1`。各ジョブ内で比較する。

- [符号補正の事前計算](profiles/offset-52169212632.txt) は EPYC 9V45 で 52.288 → 52.963 ms。2 ブロック分の重みを符号なしに変換し、入力から計算した補正値を 512 ビットの `vpdpbusd` の初期値に使った。出力は通常の ggml とバイト一致。短縮できなかったため削除した。
- [隣接スケールの一括変換](profiles/scales-52169621628.txt) は EPYC 9V45 で 52.632 → 54.956 ms。2 個の FP16 をまとめて FP32 に変換。出力は通常の ggml とバイト一致。通常の ggml の測定値も 60.344〜65.621 ms と変動しており、改善を確認できず削除した。

再現には各試作時のコミット 2cd6870（`offset=true`）、f07a1b7（`scales=true`）にある verify-widths.yml の手順を使う。どちらも単独生成の行列積だけの測定で、実モデルのトークン毎秒への換算には使えない。


[M1 Pro の実モデル生成履歴](profiles/m1-qwen4/verify-rows.jsonl) の幅 1〜5 の回数 30、28、11、4、3 に同一ジョブの各時間を掛けた試算。単独は最初のトークンを除く 127 回分。投機時は `QROX_NATIVE_ROWS=1 QROX_VERIFY_DOT=1 QROX_VERIFY_ROWS=1 QROX_VERIFY_FUSED=1` 相当で本体の計 76 回分を合計した。

| 本体 Q8_0 のみ | 合計 ms | 通常比 |
|---|---:|---:|
| 通常の単独生成 | 7230 | 1.00 倍 |
| 格納順の単独生成 | 6172 | 1.17 倍 |
| 再配置済みの単独生成 | 5992 | 1.21 倍 |
| 格納順と複数列の共有を併用した投機生成 | 3959 | 1.83 倍 |

`python3 mtp_profile.py "$trace" --generated 128 --native-sweep profiles/native-all-52069145477.txt` で単一系列の MTP ログから集計できる。入力処理、候補生成、キャッシュ更新、Expert、注意機構などを含まない。AMD 上で同じ候補が採用されるか、モデル全体が高速化するかは未確認。

### 長文の Expert 分割と入力配置の比較

実モデルで記録した [ledger の Expert 選択](profiles/m1-qwen4/ledger.routes) から 39 層のうち等間隔の 13 層を取り、合成した重みと入力で再生した。EPYC 9V74 の 2 スレッド。各投影を A→B→B→A の順に測定し、各方式の中央値 2 個の平均を MTP を除いたテンソル数で加重した。各比較内で出力のチェックサムは一致した。下表は比較元の時間を試作版の時間で割った値。実モデルの生成速度や長文 6 件の完了時間は測っていない。

| 比較元 | UD-Q4_K_M 128 | 512 | UD-Q6_K 128 | 512 |
|---|---:|---:|---:|---:|
| [固定幅 4](profiles/balanced-52069798178.txt) | 1.054 倍 | 1.054 倍 | 1.024 倍 | 1.015 倍 |
| [既存の auto](profiles/auto-bal-52070158442.txt) | 0.998 倍 | 0.998 倍 | 0.997 倍 | 0.998 倍 |

試作版では Q4_K の上限を 6、Q5_K と IQ4_XS を 8 として最後の 2 グループを均等に分けた。Q6_K は gate/up、down ともに 4 に固定したため、auto との比較には Q6_K down の幅の違いも含まれる。既存の `--expert-width auto` を上回らなかったので試作版は削除した。再現には各ログのコミットで prefill.yml の balanced を有効にし、後者では auto_base も有効にする。

別の試作では、Q4_K と Q5_K の内積前に量子化済み入力を 32 要素ごとに並べ直した。[EPYC 9V45 の 2 スレッド](profiles/expert-panel-52069910308.txt) で従来の joined 経路と最大絶対差 0。Q4 構成の加重速度比は 1、6、128、512 入力で 0.986、0.983、0.924、0.953 倍だった。Q5_K down の 128 入力が 8.05 ms から 9.72 ms に増えるなど全サイズの加重時間が延びたため、この変更も削除した。

### 投機検証で Q8_0 の入力を行間で再利用

`QROX_VERIFY_DOT=1 QROX_VERIFY_ROWS=1 QROX_VERIFY_FUSED=1 QROX_VERIFY_CACHE=full` を併用する。未再配置の Q8_0 行列で同じ列の入力を何度も FP16 から FP32 に変換する処理を省き、32 要素の量子化済み入力もブロック順・列順にまとめる。`scales` はスケールだけを変換し、入力値は元の位置から読む。既定は無効。AVX-512 VNNI と AVX2 が使え、内積長が 8192 以下、単一系列の検証幅が 2〜5 の場合に適用。単独の通常デコードと 6 系列の同時処理には適用しない。作業配列はスレッドごとに最大 54 KiB（32 スレッドで 1.69 MiB）、重みの追加コピーは不要。

[EPYC 9V74 の計測ログ](profiles/verify-cache-52070706585.txt) と [実行手順](.github/workflows/verify-widths.yml) の `cache=true`。合成 Q8_0 全 413 行列を 2 スレッドで測定。無効、scales、full、full、scales、無効の順で、各 9 回の中央値 2 個を平均した。全形状で VERIFY_DOT と出力がバイト一致した。別途 7 スレッドで行数が割り切れない形状と検証幅 17 のフォールバックも確認した。

| 検証幅 | 従来の fused (ms) | scales (ms) | full (ms) | full の従来比 |
|---:|---:|---:|---:|---:|
| 2 | 80.46 | 79.67 | 73.13 | 1.100 倍 |
| 3 | 94.61 | 89.28 | 86.12 | 1.099 倍 |
| 4 | 118.62 | 112.30 | 113.89 | 1.042 倍 |
| 5 | 141.91 | 136.14 | 134.74 | 1.053 倍 |

[M1 Pro の 128 トークン生成履歴](profiles/m1-qwen4/verify-rows.jsonl) で各幅の出現回数 28、11、4、3 を掛けると、本体の複数列 Q8_0 検証は 4193.88 → 3854.78 ms（8.1% 短縮）と推計される。幅 1 の 30 回、Expert、候補生成、KV 復元などを除いており、モデル全体の所要時間は未測定。

### 複数リクエストの通常生成で Q8_0 の読み出しを共有する

`QROX_Q8_SEVEN=1` と `QROX_Q8_EIGHT=1` は Qwen4 の 7、8 系列が各 1 トークンを生成するステップで、未再配置の Q8_0 重みを共有する実験用設定。独立に指定でき、既定は両方無効。AVX-512 VNNI 対応の x86_64 で入力幅 2048（出力 8192 / 12288 / 248320 行）と 4096（出力 2048 行）が対象。生成時のログで `Rust Qwen Q8 dense active (7 columns) width=2048` のように列数と入力幅を確認できる。[合成測定と再現手順](profiles/qwen-eight.md)

```sh
QROX_Q8_SEVEN=1 QROX_Q8_EIGHT=1 python3 bench.py "$MODEL" --parallel 1 7 8 \
  --threads 16 32 --runs 3 --require-qwen-q8 --out build/qwen78.jsonl
```

`--require-qwen-q8` は有効にした列数の両方の入力幅についてプロセス内での発動を確認する。再配置で通常経路に戻った場合など、ログが不足すると計測を中断する。JSONL の `qwen_q8_observed_widths` は確認できた入力幅で、各ステップでの利用率は示さない。比較は同じスレッド数の行を使う。

再配置した Q8_0 には別の実験設定を使う。次の例では 7・8 列で 16 行分の重みを共有する Rust カーネルを有効にする。既定は無効。通常の 16 行配置、処理幅 8、AVX-512 VNNI が必要。ペア配置、コンパクト配置、パネル処理、行タイル数がワーカー数より少ない場合は既存経路を使う。[合成測定](profiles/qwen-eight.md) は実モデルの速度と区別する。

```sh
QROX_Q8=1 QROX_CONTIGUOUS=1 QROX_Q8_PACKED_BATCH=1 python3 bench.py "$MODEL" \
  --parallel 1 7 8 --threads 16 32 --runs 3 --require-packed-batch --out build/packed78.jsonl
```

`QROX_Q8_PACKED_BATCH=1` は従来どおり 7・8 列のみを選ぶ。2〜8 の数字を区切りなしで並べると列数を個別に選択できる。例えば `QROX_Q8_PACKED_BATCH=678` は 6〜8 列を対象にする。条件を満たした場合は既存の SIX_DUAL や VERIFY_BLOCKS より優先する。入力を分割量子化し、出力の行数が 16 の倍数でない場合は既存処理を使う。2 列と 4 列では遅い試行もあり、全幅の有効化は推奨しない。

`--require-packed-batch` は選択した列数と `--parallel` の共通部分について、いずれかの実行ログがなければ停止する。`packed_batch_observed` はプロセス内で該当列数が一度でも観測されたことを示す。入力処理や投機検証も同じ列数なら対象になるため、生成中の利用率はこの値からは求められない。

`QROX_NATIVE_BATCH=1` は未再配置の Q8_0 で 2〜6 系列の各 1 トークンを同時に処理する場合に使う。既定は無効。Qwen4 本体、AVX-512 VNNI と AVX2、内積長 8192 以下が対象。検証用の full と同じ作業配列を使う。追加の重みコピーは不要。単独生成には別途 `QROX_NATIVE_ROWS=1` を使う。

[EPYC 9V74 の合成測定](profiles/native-batch-52071390579.txt) は [batch=true](.github/workflows/verify-widths.yml) で再現できる。2 スレッドで全 413 行列を処理し、9 回の中央値を 2 セット平均した。通常 ggml との最大絶対誤差は全幅で 0。別に VERIFY_DOT とバイト一致を確認した。Apple Silicon では専用経路が動かず、小規模試験で通常 ggml と最大絶対誤差 0、VERIFY_DOT とは幅 2 でバイト不一致だった。

| 同時系列 | ggml (ms) | native batch (ms) | 倍率 |
|---:|---:|---:|---:|
| 2 | 118.05 | 73.68 | 1.602 倍 |
| 3 | 131.30 | 85.92 | 1.528 倍 |
| 4 | 142.98 | 111.97 | 1.277 倍 |
| 5 | 220.08 | 133.70 | 1.646 倍 |
| 6 | 234.33 | 161.72 | 1.449 倍 |

同一ジョブの既存再配置版（QROX_Q8=1 QROX_CONTIGUOUS=1）は幅 6 で 240.227 → 78.414 ms、3.064 倍、最大絶対誤差 0.000106812。メモリに余裕があり幅 6 の速度を優先する場合は再配置版が有利。いずれも行列間の依存関係、Expert、長文入力処理を含まず、6 件の完了時間への効果は未測定。

### 6 並列と長文入力での他実装との比較

- [llamafile の tinyBLAS](https://github.com/ggml-org/llama.cpp/blob/525dba5653262812d0a607e9ef1d81a9c74a2fee/ggml/src/ggml-cpu/llamafile/sgemm.cpp#L579-L596) は行数とスレッド数に応じてタイルを選択する。[MNN](https://github.com/alibaba/MNN/blob/2343666eb449f851be5a3adac5d32b0dd00498ac/source/backend/cpu/x86_x64/avx512/GemmInt8_VNNI.cpp#L170-L216) は重みベクトルを複数の積和で使う。qrox では 6 列の通常生成に既存の長文用 32 行カーネルを試した。32 行単位で全員に仕事がある場合に限り、16 行ずつの 2 組で入力を共有する。Q8_0 のスケールと積和順序を維持した。
- [SGLang の CPU INT8](https://github.com/sgl-project/sglang/blob/d8ee227bddec9147f3b52253c59439686012906a/python/sglang/kernels/aot/csrc/cpu/gemm_int8.cpp#L100-L145) には任意の距離で先読みできる分岐がある。参照版の距離は 0。qrox では 32 要素のブロック単位で 0、2、4 を比較した。[oneDNN の入力並べ替え](https://github.com/uxlfoundation/oneDNN/blob/d44b29830184508597a1d66ecc68659fd3d89d63/src/cpu/x64/matmul/brgemm_matmul_copy_utils.cpp#L857) も調べた。今回は既存の 6 列連続配置を固定して先読みの影響を測った。
- [vLLM の CPU MoE](https://github.com/vllm-project/vllm/blob/145e89dc1f975bc133fafb413bda1ffcea8caf44/csrc/cpu/cpu_fused_moe_int8.cpp#L439-L456) の Expert と出力グループを単位とする分担を参考に、同一 Expert の全入力を 1 つの出力範囲ごとにまとめた。qrox では使用回数の多い Expert から処理し、空の Expert は最初から仕事に含めない。
- [Strata Rust の Expert 常駐方針](https://github.com/rabi/strata-rust/blob/42b107ef67033312583459a99d7eb26faeb5f188/crates/strata-core/src/expert_plan.rs) と [FastLLM のキャッシュ割当テスト](https://github.com/ztxz16/fastllm/blob/78e13179c21f34b5a4fd8f0cefb5c4a0bf692ef9/test/basic/test_cpu_moe_cache_layout.cpp) も確認した。CPU メモリに重みが収まる今回の構成では GPU との入れ替えは対象外。Strata の [候補採否と乱数の対応](https://github.com/rabi/strata-rust/blob/42b107ef67033312583459a99d7eb26faeb5f188/crates/strata-core/src/coupled_draft.rs) も貪欲生成の比較には適用していない。

[Expert 分担の測定記録](profiles/queue-52072173541.txt)。c95ec63 の reuse.yml で queue、locality、replay を有効にし、EPYC 9V74 の 2 スレッドで合成重みと実モデルの合成台帳から取得したルーティングを使用。入力幅 2048 で 16 行、512 で 64 行を 1 タスクにした。各形式の中央値を 2 回平均して対象テンソル数で重み付けした。数値検証には通ったが、全形状で遅くなったため取り下げた。

| トークン数 | Q4 既存 → 試作 (ms) | Q6 既存 → 試作 (ms) |
|---:|---:|---:|
| 128 | 1265.60 → 1423.57 | 1250.97 → 1544.74 |
| 512 | 4534.54 → 4793.23 | 4316.77 → 4741.44 |

### 6 列の Q8_0 で重みを先読みする

`QROX_Q8=1 QROX_CONTIGUOUS=1 QROX_Q8_SIX_DUAL=1` で再配置済みの Q8_0 に適用する。既定は無効。AVX-512 VNNI の 6 列、16 行タイルが偶数枚でスレッド数の 2 倍以上あり、通常の幅 8 の処理が選ばれる場合に限る。6 列の入力を連続配置し、32 行の重みを読みながら 4 ブロック先を L1 に先読みする。追加の重みコピーは不要。列数による分岐なので 6 トークンの短い入力も対象になる。単独生成と 128 列の処理は変わらない。

[EPYC 9V45 の試作時の比較](profiles/q8-look-52072078668.txt)。9b0c4aa の prefill-dual.yml で look と epyc_only を有効化。2 スレッドで合成重みを使用。6 列は Q8_0 全 413 行列で 8 回の中央値、128 列は語彙出力を除く 412 行列で 2 回の中央値を取り、各条件を順方向と逆方向で平均した。

| 列数 | 既存 16 行 (ms) | 32 行先読みなし (ms) | 2 ブロック先 (ms) | 4 ブロック先 (ms) |
|---:|---:|---:|---:|---:|
| 6 | 66.96 | 76.44 | 61.17 | 60.49 |
| 128 | — | 414.83 | 467.64 | 465.26 |

6 列は既存再配置版比 1.107 倍。128 列では 4 ブロック先読みで 12.2% 遅くなったので対象から外した。標準 ggml との最大絶対差は 6 列で 0.000106812。端数の行と列を含む出力は両方の重み配置で既存再配置版とバイト一致。

[M1 Pro の実モデルでの 6 件全体の内訳](profiles/m1-qwen4/six-ops.txt) は以前の [合成台帳の計測](profiles/m1-qwen4/README.md) で得た全 66 グラフを `python3 trace.py` で再集計した。ワーカー 0 の同期待ちを含む演算時間合計のうち、Q8_0 の 2〜6 列を合わせて 5511.44 ms（2.94%）、Expert が 53.77%。6 列単独の割合や EPYC の演算時間比率はこのログから分からない。

新規の `QROX_TRACE=1` ログでは Q8 の列数を B1〜B8 と B9_PLUS に分ける。旧 B7_PLUS は 7 列以上をまとめた記録として読み込む。`python3 trace.py <ログファイル>` の B6 で 6 列の合計を確認できる。入力や出力の選択でも列数は変わるため、同時リクエスト数とは限らない。旧ログの B2_6 はそのまま集計する。

[6 列限定版の再検証](profiles/six-dual-52072992493.txt) は Xeon Platinum 8573C、2 スレッド。重みのペア配置と並列量子化の有無を組み合わせた 4 条件すべてで端数を含むテスト出力が従来版とバイト一致。合成 413 行列の 6 列は各 9 回の中央値を順方向と逆方向で平均し、従来版 129.18 ms、限定版 90.84 ms（1.42 倍）。EPYC の結果とは別の測定。

### Q5_K down の短い入力で次の 2 行を先読みする

`QROX_PACK=1 QROX_FOLD_SUMS=1 QROX_JOIN_SCALES=1 QROX_PAIR_LOOK=1` で有効。既定は無効。AVX-512 VNNI の再配置済み Q5_K、内積幅 512、グラフの Expert 選択 ID が 6 トークン以下のときだけ適用する。選択された Expert ごとの入力数で判定すると長文処理中にも発動するため、振り分け前のトークン数を見る。ワーカーが処理する範囲内で次の 2 行を構成する各ブロックの 0、128、256 バイト先を L1 に先読みする。算術と重み配置は変わらず、重みの追加領域は不要。UD-Q4_K_M の down 40 層中 32 層が対象。UD-Q6_K の down は全層 Q6_K のため対象外。

[EPYC 9V74 での初回試作](profiles/pairlook-52073859444.txt) では Q4_K と Q5_K の gate/up にも適用したところ、6 入力の Q5_K down は 1.73 倍、Q5_K gate/up は 0.78 倍だった。[EPYC 9V45 での down 限定版](profiles/pairlook-52074306342.txt) では 1・6 入力の Q5_K down は 1.79・1.80 倍になったが、128・512 入力は 0.88・0.90 倍に低下したため長文入力を除外した。各試行内で先読みの有無を比較している。

[6 入力以下に限定した版の検証](profiles/pairlook-52074689069.txt)。EPYC 9V45、2 スレッド、Expert ごとの処理幅 4、合成重み。1・6 入力は疑似乱数による選択、128・512 入力は実モデルの台帳タスクで得た Expert 選択を再生。既存 qrox → 先読み → 先読み → 既存 qrox の順に測定。Q5_K down の各出力は既存版と最大絶対差 0。合計は UD-Q4_K_M の Expert 120 演算の加重合計で、モデル全体の時間は含まない。

| 入力数 | Q5_K down 倍率 | 既存合計 ms | 先読み設定時の合計 ms | 倍率 |
|---:|---:|---:|---:|---:|
| 1 | 1.535 | 19.22 | 16.51 | 1.164 |
| 6 | 1.557 | 112.23 | 96.21 | 1.167 |
| 128（対象外） | 0.991 | 769.64 | 768.86 | 1.001 |
| 512（対象外） | 1.013 | 2290.01 | 2255.24 | 1.015 |

対象外の 2 行は同じ経路の測定ばらつき。実モデルでは `workload.py` の記録に `q5_down_prefetch_requested` と `q8_six_dual_requested` が残る。設定を記録する項目であり、実行回数を表さない。

```sh
./build.sh --verify-only
export QROX_PACK=1 QROX_Q4=1 QROX_FOLD_SUMS=1 QROX_JOIN_SCALES=1 QROX_PAIR_LOOK=1
build/packed
build/verify
QROX_COMPARE_LOOK=1 PROFILE_ALL_BATCHES=1 PROFILE_PREFILL=1 \
    PROFILE_ROUTES=profiles/m1-qwen4/ledger.routes ./profile.sh 2 208
```

### 長文の Q4_K・Q5_K の補正を 4 入力ずつまとめる

`QROX_PACK=1 QROX_Q4=1 QROX_FOLD_SUMS=1 QROX_JOIN_SCALES=1 QROX_GROUP_BIAS=1` で有効。既定は無効。AVX-512 VNNI の再配置済み Q4_K・Q5_K が対象。グラフの入力が 7 トークン以上で、同じ Expert を使う入力が 1 タイルに 4〜8 個あるときに適用する。1〜6 トークンのグラフは既存経路を使うため、短い入力向けの `QROX_PAIR_LOOK=1` と併用できる。

量子化の最小値による補正を、重み 2 行 × 入力 4 個の 8 レーンで計算する。各入力の 32 要素ごとの和を 2 行分に複製して行ループの外で用意し、グループごとに整数で合計してから従来と同じブロック順で浮動小数点の積和を行う。5〜7 入力は最後の有効な入力を複製し、余ったレーンの結果は書かない。追加の作業配列は最大 2,560 バイト（8 ブロック × 2 組 × 160 バイト）。モデルの重みサイズは変わらない。

合成重み、2 スレッド、台帳タスクの実モデルで記録した Expert 選択順を再生。従来 → 変更 → 変更 → 従来で測定し、UD-Q4_K_M の Expert 120 演算の加重合計を比較した。各行で既存 qrox と同じ幅を使い、Q4_K・Q5_K の出力は最大絶対差 0。CPU が異なる行の絶対時間から処理幅の優劣は判断できない。

| 試行 | 128 入力 ms | 倍率 | 512 入力 ms | 倍率 |
|---|---:|---:|---:|---:|
| [9V45 初版、幅 4](profiles/group-52075157951.txt) | 804.13 → 787.96 | 1.021 | 2380.99 → 2239.32 | 1.063 |
| [9V74 拡張版、自動幅](profiles/group-52075664031.txt) | 1274.97 → 1234.39 | 1.033 | 4109.21 → 3927.81 | 1.046 |
| [9V45 拡張版、幅 4](profiles/group-52075897799.txt) | 781.01 → 753.60 | 1.036 | 2281.37 → 2163.06 | 1.055 |

拡張版の `build/packed` は Q4_K gate/up、Q5_K gate/up、Q5_K down の 3 形状で幅 4〜8 の計 15 条件について、従来の補正経路とバイト単位で一致した（`grouped_exact=1`）。同じ行の `max_abs` は標準 ggml の vec_dot との比較値。実モデルの抽出精度、単独生成速度、6 件の完了時間はこのベンチマークでは測っていない。

```sh
./build.sh --verify-only
export QROX_PACK=1 QROX_Q4=1 QROX_FOLD_SUMS=1 QROX_JOIN_SCALES=1 QROX_GROUP_BIAS=1
build/packed
build/verify
for width in 4 auto; do
    QROX_EXPERT_WIDTH=$width QROX_COMPARE_GROUP=1 PROFILE_PREFILL=1 \
        PROFILE_ROUTES=profiles/m1-qwen4/ledger.routes ./profile.sh 2 208
done
```

### EPYC 用の一括設定と標準 ggml との比較

`epyc4` は UD-Q4_K_M、`epyc6` は UD-Q6_K 用。Linux AVX-512 VNNI 環境で Expert の自動幅、Q4_K と Q5_K の補正共有、短い Q5_K down の先読み、Q6_K の係数処理を組み合わせる。Q8_0 は出力層も再配置し、単独では 2 ブロック、6 列では先読み付き 32 行、それより長い入力では条件を満たす 16 列以上で 6 列連続の配置を使う。両モードは親の QROX_ 環境変数を引き継がない。全体のピークメモリ、速度、抽出精度は EPYC 実モデルで未測定。

`epyc4` で使う `QROX_IQ_OFFSET=1` は再配置済み IQ4_XS の 7 列以上のグラフで、同じ Expert に集まった 3〜8 列に適用する。符号付き入力 x の上位ビットを反転し、VNNI で (x + 128) × q に −128 × q を加える。q は −127〜113 なので符号反転で溢れない。重みだけで決まる補正を列間で共有し、追加の重み領域は不要。単独と 6 列は従来のまま。

[EPYC 9V45 での直接比較](profiles/iqoffset-52077022581.txt) では IQ4_XS の 128 列が 6566.1 → 5588.2 µs、512 列が 24662.5 → 20035.9 µs。両方とも従来の qrox と最大絶対差 0。512 列では依然として標準 ggml より遅い。無変更の Q5_K でも時間の変動があり、Expert 全体の改善幅には不確かさがある。[変更前の別試行](profiles/combined-52076561894.txt) も参照。

以下は合成重み、2 スレッドでの標準 ggml 時間 ÷ qrox 時間。各列は個別の測定で、推論全体の倍率には換算できない。

| 入力列数 | [Q4 Expert](profiles/iqoffset-52077022581.txt) | [Q6 Expert](profiles/iqoffset-52077022581.txt) | [Q8_0 行列](profiles/epycstream-52076910399.txt) |
|---:|---:|---:|---:|
| 1 | 1.525× | 1.480× | 1.126× |
| 6 | 1.543× | 1.338× | 2.603× |
| 128 | 1.569× | 1.586× | 2.934× |
| 512 | 1.040× | 1.135× | 3.042× |

Expert は EPYC 9V45 で 40 層のテンソル数により加重。1、6 列はランダム経路、128、512 列は Q4 の合成台帳で記録した経路を両モデルに使用。Q8_0 は EPYC 9V74 で 1、6 列が 413 行列、128、512 列は出力層を除く 412 行列。標準との最大絶対差はそれぞれ 0.0000228882 と 0.00012207。

```sh
./build.sh --verify-only
./profile-combined.sh 2 208
QROX_COMPARE_IQ=1 QROX_EXPERT_WIDTH=auto PROFILE_PREFILL=1 \
  PROFILE_ROUTES=profiles/m1-qwen4/ledger.routes ./profile.sh 2 208
python3 profile_epyc.py

# 実モデル用。Q4 と Q6 の先頭分割ファイルをそれぞれ指定する
./build.sh
python3 smoke_cases.py >build/synthetic.json
python3 workload.py "$Q4_MODEL" build/synthetic.json --modes base epyc4 --out build/epyc4
python3 workload.py "$Q6_MODEL" build/synthetic.json --modes base epyc6 --out build/epyc6
```

### IQ4_XS の入力変換と 2 行単位の集計

`epyc4` で AVX-512 VNNI の再配置済み IQ4_XS に適用。入力が 7 列以上でタイル経路を使わない場合、量子化直後の作業領域で符号ビットを一度だけ反転する（`QROX_IQ_PREBIAS=1`）。さらに 2 行分の FP16 スケール変換と出力の集計をまとめる（`QROX_IQ_PAIR=1`）。重みと作業領域のサイズは変わらない。6 列以下と `epyc6` ではどちらも適用しない。

合成重み、2 スレッド、台帳の経路を再生。各行は同じマシン上の変更前後で IQ4_XS のみを比較した。CPU が違うため倍率は掛け合わせない。

| 変更 | 128 列 | 512 列 | 変更前との最大絶対差 |
|---|---:|---:|---:|
| [符号変換を量子化直後に移動、EPYC 9V74](profiles/iqpre-52077595692.txt) | 1.116× | 1.127× | 0 |
| [さらに 2 行ずつ集計、EPYC 9V45](profiles/iqpair-52077849482.txt) | 1.089× | 1.085× | 0 |

標準 ggml と各設定の Expert 全体を比較した結果は以下。40 層分のテンソル数で加重した。1、6 列はランダム経路。両測定で最大絶対差は 0.0000228882 以下。512 列では 9V74 で低下し、9V45 でも Q4 はほぼ同速。実モデルの生成速度と長文 6 件の完了時間はこの測定に含まれない。

| EPYC と設定 | 1 列 | 6 列 | 128 列 | 512 列 |
|---|---:|---:|---:|---:|
| 9V74 Q4 符号変換のみ追加 | 1.295× | 1.357× | 1.303× | 0.847× |
| 9V74 Q6 対照 | 1.077× | 1.111× | 1.442× | 0.999× |
| 9V45 Q4 両方追加 | 1.448× | 1.478× | 1.484× | 1.012× |
| 9V45 Q6 対照 | 1.249× | 1.264× | 1.477× | 1.073× |

```sh
./build.sh --verify-only
./profile-combined.sh 2 208
for flag in QROX_COMPARE_PREBIAS QROX_COMPARE_IQ_PAIR; do
  env "$flag=1" QROX_COMPARE_IQ=1 QROX_EXPERT_WIDTH=auto PROFILE_PREFILL=1 \
    PROFILE_ROUTES=profiles/m1-qwen4/ledger.routes ./profile.sh 2 208
done
```

### 高頻度の Expert に限ってタイル計算を使う実験

`workload.py --modes base epyc4 hot4`（Q6 は `base epyc6 hot6`）で比較できる。256 列以上で 32 回以上選ばれた Expert だけを対象にする。重みの追加保持は不要。32 スレッドで一時領域は約 16.03 MiB。既定の auto は維持。

EPYC 9V74 の 2 スレッドで合成重みと台帳の経路を使った 512 列の Expert 部分の比較。[測定1](profiles/hot-52078529180.txt) と [測定2](profiles/hot32-52078708837.txt) の順で、標準 ggml 比は Q4 が 1.095、1.131 倍、Q6 が 1.205、1.219 倍。auto 比は Q4 が 1.254、1.249 倍、Q6 が 1.189、1.187 倍。最大絶対差は 0.0000228882。32 スレッドは正しさのみ検査した。長文 6 件全体の短縮率は未測定。

### 単独生成の Q8_0 内積を 4 本に分割する実験

`QROX_Q8=1 QROX_Q8_DECODE_BLOCKS=1 QROX_Q8_DECODE_ASM=1` で単一列、偶数ブロックの通常の 2 ブロック経路を切り替える。各ブロックの整数内積を偶数と奇数に分け、VNNI のメモリブロードキャストを使う。浮動小数点の積和順は維持する。

`./build.sh --verify-only && python3 profile_decode_asm.py` で再現できる。[EPYC 9V45 の測定](profiles/asm-52079881858.txt) は 2 スレッド、合成 Q8_0 重み 413 行列、約 2.40 GB。旧・新・新・旧の順に各 12 回の中央値を取り、設定ごとに平均した。既存の packed 経路 47.360 ms、新経路 46.740 ms（1.0133 倍）。出力 6,401,792 バイトが完全一致。標準 ggml との最大絶対差は両経路とも 0.000087738。旧経路の 2 回の差が平均短縮分より大きく、既定では無効。c7a.8xlarge でのモデル全体の速度は未測定。

### EPYC での MTP と本体の再配置

`draft4` は UD-Q4_K_M、`draft6` は UD-Q6_K 用。いずれも最大 4 候補。入力を含む 16,384 語の候補用ヘッドを作るため、出力層を元の配置に残す。本体では全語彙を評価し、他の Q8_0 と Expert に EPYC 設定を適用する。候補生成の確率下限は既定で 0.8、累積確率が 0.95 を下回ると延長を止める。先頭で打ち切った候補のキャッシュを再利用する。下限は `--mtp-min` で変更可能。

```sh
python3 workload.py "$model" cases.json --threads 32 --modes base epyc4 draft4 --runs 3 --out build/compare-draft4
python3 workload.py "$model6" cases.json --threads 32 --modes base epyc6 draft6 --runs 3 --out build/compare-draft6
```

[実モデルの確率下限比較](profiles/m1-qwen4/draft-threshold.jsonl) は M1 Pro、4 スレッド、Q4、合成入力 55 トークン、出力 128 トークン、各 1 回。再配置と AVX-512 は無効。両条件とも通常生成と出力 ID 一致。0.9 は 48/64 採用で本体 79 回、0.8 は 51/74 採用で 76 回。生成はそれぞれ 1.40、1.57 tok/s。モデルが RAM に収まらず、試行間で入力処理時間にも 10 秒以上の差がある。速度向上の証拠には使えない。

```sh
for prob in 0.9 0.8; do
  QROX_MTP_KEEP_FIRST=1 QROX_MTP_VOCAB=ctx16 QROX_MTP_CACHE_ONLY=1 QROX_MTP_TIMING=1 \
  QROX_MTP_PREFIX=0.95 QROX_VERIFY_DOT=1 QROX_VERIFY_ROWS=1 QROX_VERIFY_FUSED=1 \
  python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 --single-only \
    --low-memory --modes mtp4 --mtp-min "$prob" --runs 1 --out "build/draft-solo-$prob"
done
```

`python3 profile_draft.py` は 0.8 の本体呼び出し回数（幅 1〜5 が各 30、28、11、4、3 回）を合成 Q8_0 の各幅 11 回の中央値に掛ける。[EPYC 9V45、2 スレッド](profiles/draft-52080405726.txt) では通常の epyc4 が 6083.55 ms、draft4 が 3914.35 ms、1.554 倍。候補生成・Expert・Attention などを含まない。c7a.8xlarge 上の実モデルの単独生成、長文 6 件、抽出精度は未検証。

[別の EPYC 9V45 で再測定](profiles/draft-52080743604.txt) すると 5917.06 → 3846.21 ms（1.538 倍）。幅 1 だけで出力層の行分担を通常→変更→変更→通常の順に比較したところ、413 行列合計の平均は 47.729 → 47.662 ms で差は 0.14%。行分担の変更は採用しなかった。

### 長文入力の Expert 分担を変える wide4 / wide6

`workload.py --modes base hot4 wide4`（Q6 は `base hot6 wide6`）で比較する。
hot と同じく入力256列以上で32回以上選択された Expert が対象。
パック済みの重みで最大128行分の内積に入力の並べ替えを再利用する。
スレッドごとの作業領域は hot と同量。各 Expert の開始スレッドを順にずらし、
32スレッドでは gate/up を32行、down を128行単位で分担する。
`python3 routes.py profiles/m1-qwen4/ledger.routes --workers 32` で
対象 Expert の16×16タイル数を集計できる。39層での gate/up の最大負荷と平均負荷の比は
128行固定の1.645から32行の1.091へ低下した（各層の比の平均、実行時間は含まない）。

EPYC 9V74、2スレッド、合成重み、実モデルから採取した13層の経路を再生。
B=512 の Expert 演算を量子化別のテンソル数で加重した hot 比。
2スレッドではどちらの実装も128行になる。

| 測定 | UD-Q4_K_M | UD-Q6_K |
|---|---:|---:|
| [128行固定](profiles/wide-52081470527.txt) | 1.034× | 1.026× |
| [スレッド数に応じて調整](profiles/adaptive-52081559689.txt) | 1.030× | 1.020× |

再測定の B=128 は Q4 1.006×、Q6 0.998×。このサイズでは両者とも同じ経路を通る。
保存した比較出力は hot と一致。32スレッドの正しさの検証で参照計算との最大絶対誤差は
2.19345e-5。32コアでの速度、実モデルでの生成と長文6件の所要時間は未測定。
再現には VNNI 対応 Linux で `./build.sh --verify-only && ./profile-combined.sh 2 208 wide` を使う。

### MTP と出力層の同時再配置

`gather4` / `gather6` は `draft4` / `draft6` と同じ候補生成条件で、本体の全語彙出力層も AVX-512 用に並べ替える実験モード。最初のグラフ構築時に 16,384 行だけを元の Q8_0 に復元する。候補用の追加重みは従来と同じ 34 MiB。全語彙のコピーを保持しない。起動時間やファイルマッピングを含むピーク RSS は別途測定が必要。

```sh
python3 workload.py "$model" cases.json --threads 32 --modes base epyc4 draft4 gather4 --runs 3 --out build/compare-gather4
python3 workload.py "$model6" cases.json --threads 32 --modes base epyc6 draft6 gather6 --runs 3 --out build/compare-gather6
```

- [出力層のみの合成比較](profiles/logits-52082277600.txt) では EPYC 9V45 の 2 スレッド、各幅 30 回、実測した検証幅の頻度で加重して 914.95 → 802.47 ms。幅 1 で 1.204 倍、幅 5 で 1.410 倍。最大絶対誤差は 3.052e-5 以下。
- [実モデルの動作確認](profiles/m1-qwen4/gather.jsonl) では M1 Pro の Q4 で出力 12 ID が一致し、どちらも 3 候補中 2 採用。検証専用の `QROX_Q8=test-output` はスカラー計算で 17.04 秒、再配置なしは 5.50 秒。各 1 回で EPYC の速度比較には使えない。通常配置と 2 ブロック配置の復元は `build/dense` で境界行と重複 ID を含め元のバイト列と照合する。
- [413 行列の合成比較](profiles/gather-52082701376.txt) は EPYC 9V45、2 スレッド。各幅を 11 回ずつ測定し、draft4 → gather4 → gather4 → draft4 の順で各中央値を設定ごとに平均した。上記の 76 回の検証幅で加重すると 3845.30 → 3738.12 ms（1.029 倍）。通常の epyc4 の 127 回分 5806.69 ms と比べて 1.553 倍。候補生成、Expert、Attention 等を除く Q8_0 本体だけの比較で、実モデル全体の倍率や 6 並列の結果ではない。

### 長文入力の Q6_K で重みの補正計算を省く

`workload.py --modes base wide6 tile6` で UD-Q6_K を比較できる。
UD-Q4_K_M は `--modes base wide4 tile4`。どちらも wide と同じく
入力256列以上、32回以上選ばれた Expert に限定する。
`QROX_TILE_VNNI=1` で AVX-512 VNNI の Q6_K 内積が入力の和を使って補正するとき、
AVX2 用の重みの和を計算しない。重みの保存形式と作業領域のサイズは変わらない。
Q6_K の対象は MTP を除く UD-Q6_K の gate/up 48個と down 40個、
UD-Q4_K_M では down 8個。単独生成や6列の生成ではこの処理を通らない。

合成重み、2スレッド、B=512。台帳6件の入力から採取した13層の経路を再生した。
各行で変更前の所要時間を変更後で割った。右2列は量子化形式別のテンソル数で
加重した Expert 演算全体の値で、変更のない形式の計測の揺れも含む。

| 変更 | EPYC | Q6_K gate/up | Q6_K down | UD-Q4_K_M | UD-Q6_K |
|---|---|---:|---:|---:|---:|
| [閾値32→16](profiles/minimum-52083602826.txt) | 9V45 | 0.919× | 1.009× | 1.010× | 0.973× |
| [2行同時展開](profiles/minimum-52083602826.txt) | 9V45 | 0.995× | 1.009× | 1.008× | 1.011× |
| [2行同時展開で補正省略](profiles/vnni6-52083770384.txt) | 9V74 | 1.067× | 1.052× | 1.004× | 1.043× |
| [wide → tile、1行展開のまま補正省略](profiles/single6-52084844994.txt) | 9V45 | 1.095× | 1.062× | 1.003× | 1.052× |
| [2行同時展開で補正省略](profiles/single6-52084844994.txt) | 9V45 | 1.076× | 1.062× | 0.991× | 1.040× |

39層の割り当てのうち、16〜31回の Expert は15.04%を占めた。
16列単位で処理すると有効な列は24,033/32,608（73.70%）。
閾値変更と2行同時展開は実験用に残し、tile4 / tile6 には補正省略だけを採用した。
同じ経路を使う B=128 の wide → tile は Q4 1.005×、Q6 0.996×。
保存した出力との最大絶対差は0。別途32スレッドで検証した Q6_K の参照計算との
最大絶対誤差は1.52588e-5。c7a.8xlarge での実モデル速度は未測定。

再現には AVX-512 VNNI 対応 Linux でビルド後に
`./profile-combined.sh 2 208 single6`（wide → tile）、
`./profile-combined.sh 2 208 vnni6`（2行展開時の補正省略）を使う。
同じスクリプトの第3引数 `tile6` は2行展開単体の比較を指す。

### MTP キャッシュ更新時の Q と出力投影を省略する

`--mtp-kv-only` は Qwen4 の MTP 層で出力が不要なキャッシュ更新時だけ、K/V と索引の書き込みを実行する。`QROX_MTP_CACHE_ONLY=1` で省略済みの FFN に加え、Q、Attention、ゲート、出力投影を省く。候補生成と本体の検証はそのまま。Q4 実モデルで Q と出力の Q5_K 重みは合計 16.5 MiB。1 回ずつ読むと仮定した場合、46 回の更新で 759 MiB 分の参照を省ける。実際の DRAM 転送量や常駐メモリの削減量ではない。既定では無効。

```sh
for mode in ref kv; do
  opt=""
  if [ "$mode" = kv ]; then opt=--mtp-kv-only; fi
  QROX_MTP_KEEP_FIRST=1 QROX_MTP_VOCAB=ctx16 QROX_MTP_CACHE_ONLY=1 QROX_MTP_TIMING=1 \
  QROX_VERIFY_DOT=1 QROX_VERIFY_ROWS=1 QROX_VERIFY_FUSED=1 \
  python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 --single-only \
    --low-memory --modes mtp4 --mtp-min 0.8 --mtp-prefix 0.95 $opt --runs 1 --out "build/replay-$mode"
done
python3 compare_replay.py build/replay-ref build/replay-kv
```

[実モデルの記録](profiles/m1-qwen4/kv-replay.jsonl) は M1 Pro 4 スレッド、合成入力 55 トークン、出力 128 トークン。各組の前後で出力 ID、ログに記録した確率、採否、更新行数の履歴が一致。キャッシュ時間は入力処理を除く。

確率下限と累積確率の閾値を 0.8 / 0.95 から 0.4 / 0.8 に変更すると、採用は 51/74 → 58/124、本体呼び出しは 76 → 69 回、検証行は 150 → 193 行。[EPYC 2 スレッドでの合成計測](profiles/gather-52082701376.txt) の gather4 の幅別 packed_ms の平均にそれぞれの呼び出し回数を掛けると、Q8_0 の本体投影だけで 3738 → 3495 ms。候補生成や Expert の増加分を含まないため、閾値の既定値は維持した。

| 下限 / 累積 | 実行順 | 更新 1 回の中央値（従来 → KV） | 更新合計（従来 → KV） | 生成 tok/s（従来 → KV） |
|---|---|---:|---:|---:|
| 0.8 / 0.95 | 従来 → KV | 32.32 → 4.62 ms | 2.026 → 0.348 秒 | 1.57 → 4.97 |
| 0.8 / 0.95 | KV → 従来 | 11.37 → 9.85 ms | 0.556 → 0.601 秒 | 5.45 → 4.00 |
| 0.4 / 0.8 | 従来 → KV | 20.14 → 11.46 ms | 1.629 → 0.908 秒 | 1.45 → 2.52 |

表の上から各組を従来、KV の順に JSONL に格納。32 GiB RAM にモデルが収まらず、入力時間だけでも 17〜32 秒と変動した。更新の中央値は 3 組とも短縮したが、実行順を反転すると更新合計と生成速度の優劣が逆転した。全体の高速化は未確認。

### 単独生成の Q8_0 で先読みを採用しなかった理由

合成 Q8_0 重み 413 行列（2,401,189,888 バイト）を 2 スレッドで 1 列ずつ処理。再配置した 16 行 × 2 ブロックの VNNI 内積で、先読み距離を 0、4、8、8、4、0 ブロックの順に変更した。各条件は 12 回の中央値 2 個の平均。単位は ms で、各行内で比較する。

| CPU と実装 | なし | 4 ブロック | 8 ブロック |
|---|---:|---:|---:|
| [EPYC 9V74、2 ラインに 1 回](profiles/ahead-52086447291.txt) | 68.155 | 73.695 | 73.643 |
| [EPYC 9V74、4 ラインに 1 回](profiles/ahead-52087331342.txt) | 68.116 | 69.503 | 71.011 |
| [Xeon 6975P-C、4 ラインに 1 回](profiles/ahead-52086890090.txt) | 80.199 | 77.694 | 78.660 |

後者は 2 ブロックで末尾判定を共有し、範囲外になる場合は現在の組を参照する。全条件で先読みなしの出力 6,401,792 バイトと一致。EPYC では両案とも遅くなり、単独生成への追加は取りやめた。6 列の先読みは従来どおり。c7a.8xlarge の実モデルでの測定は含まない。

再現には別の作業ツリーで [初版](https://github.com/bokuweb/qrox/commit/5d4ce8d) または [修正版](https://github.com/bokuweb/qrox/commit/d2eca7d) を使い、Linux AVX-512 VNNI 環境で `./build.sh --verify-only && python3 profile_decode_asm.py --ahead` を実行する。

### Q4_K / Q5_K の補正を VPDPWSSD にまとめる実験

`workload.py --modes base tile4 mins4`（UD-Q6_K は `base tile6 mins6`）で比較できる。
mins は tile の設定に `QROX_TILE_MINS=1` を追加する。K=2048 の packed Expert
gate/up の標準タイルで、32要素ごとの活性値の和と最小値係数を16ビットずつ
2組にまとめて積和する。既存の作業領域を再利用し、重みと確保するバッファのサイズは同じ。
単独生成用のカーネルは変わらない。

`./profile-combined.sh 2 208 mins` で同じ実行ファイルを ABBA 順に測る。
EPYC 9V45、2スレッド、合成重みと実モデルのルーティング記録を使用。
[初回](profiles/mins-52088269421.txt)に down まで含めると Q5_K down は B=128 で
0.966倍、B=512 で1.000倍だったため除外した。
[gate/up 限定](profiles/mins-52088607189.txt)では packed 経路の比較を memcmp で検証した。

| B | Q4_K gate/up | Q5_K gate/up | UD-Q4_K_M Expert 加重 | UD-Q6_K Expert 加重 |
|---|---:|---:|---:|---:|
| 128 | 0.988x | 1.055x | 1.017x | 1.039x |
| 512 | 1.000x | 1.061x | 1.009x | 1.019x |

変更対象外の Q6_K も最大3.7%変動した。加重値の改善には測定の揺れが含まれる。
実モデル全体の速度や6並列の完了時間への効果は未確認のため、既定にはしていない。

### 単独生成で Q8_0 の 2 ブロック並列と複数タイルを併用した結果

[試作コード](https://github.com/bokuweb/qrox/commit/f5ae227) では 2 ブロックを同時に計算しながら
入力のブロードキャストを 32 行または 64 行で共有した。
[EPYC 9V74、2 スレッドでの比較](profiles/stripe-52118877519.txt) は合成重み 413 行列、
各 12 回の中央値を順序反転して 2 回取り平均した。16 行 65.377 ms、32 行 75.645 ms、
64 行 70.166 ms。6,401,792 バイトの出力は全条件で一致した。
どちらも遅くなったため採用を見送った。

### Q5_K down の部分和の並べ替え

`workload.py` の `--modes base epyc4 align4` で比較できる。実験用の `align4` は
`epyc4` に `QROX_ALIGN_WORDS=1` を追加し、K=512 の Q5_K down で
隣接する部分和の下位16ビットをマスク付き VPALIGNR で組み合わせる。
重みの再配置形式と必要な重みメモリは同じ。UD-Q6_K の down は全層 Q6_K なので対象外。

[全対象での試作](profiles/align-52123327009.txt) は Q5_K gate/up の B=1 が 0.574 倍に低下した。
[down に限定した再測定](profiles/align-52124001999.txt) は EPYC 9V45、2スレッド、
合成重み、ABBA 順。比較対象は同じ qrox の VPERMT2W 版。全出力がビット単位で一致した。

| 入力数 | Q5_K down 変更前 → 後 (µs) | down 速度比 | UD-Q4_K_M の Expert 120演算の加重速度比 |
|---:|---:|---:|---:|
| 1 | 156.5 → 130.4 | 1.200x | 1.072x |
| 6 | 812.8 → 758.7 | 1.071x | 1.031x |
| 128 | 6618.8 → 6439.9 | 1.028x | 1.011x |
| 512 | 19660.6 → 19318.4 | 1.018x | 1.007x |

再現にはビルド後に `./profile-combined.sh 2 208 align` を使う。
B=1,6 はランダムな経路、B=128,512 は台帳の実モデル経路を使う。
変更対象外の演算にも変動がある。長文入力の小さな差は測定の揺れと区別できない。
実モデルの tok/s、6件の完了時間、抽出正解数への影響は未測定。

### Q8_0 の配置と6並列の量子化分担

[EPYC 9V74 の配置比較](profiles/layout-52124559197.txt) は `python3 profile_layout.py` で再現できる。
合成重み413行列、2スレッド、各設定12回の中央値を順序反転して2回取り平均した。
B=1 と B=6 の出力計44,812,544バイトは全条件で一致した。

| 重みの配置 | 単独生成用の積和 | B=1 (ms) | B=6 (ms) |
|---|---|---:|---:|
| 通常 | 2系統 | 69.837 | 110.734 |
| ペア | 2系統 | 74.034 | 111.452 |
| ペア | 手書きASM 4系統 | 74.949 | 113.502 |
| 通常 | 手書きASM 4系統 | 99.711 | 112.296 |

ASM 設定は B=6 には作用しない。各試行で標準 ggml の速度も変動しており、既定設定を維持した。

`workload.py --modes base epyc4 krange4`（Q6 は `base epyc6 krange6`）で
6入力時の量子化だけを分割する実験ができる。各ワーカーが全6列の同じ K 範囲を担当する。
`QROX_Q8_BATCH_QUANT=k6` で有効になる。16行タイルに収まらない行には
既存の並列量子化と同じく、入力6列分の Q8_0 作業領域が加わる（K=8192 で52,224バイト）。
[EPYC 9V74 での検査](profiles/k6-52125605198.txt) で2・7・32スレッドの短い形状の出力が一致した。
全413行列の2スレッド ABBA 比較で B=6 は91.711 ms から91.976 ms となり改善は確認できなかった。
32コアでの速度と実モデルの6件完了時間への効果は未測定。

### 長文入力で同一の PLE 投影を再利用する

`--bf16 --ple-reuse` で、各バッチ内の PLE の key と value を個別に処理する。直近のトークン列が同じ場合などに、BF16 変換後の 2048 要素がすべて一致する入力をまとめて計算する。ハッシュは候補の検索にのみ使用する。8 列未満の末尾は積和順を維持するため元のまま計算する。対象は 16〜1024 入力。追加メモリは最大 4100 バイトの共有作業領域と 1 ワーカーの 8 KiB の一時表。単独生成と 6 件の通常生成には適用しない。

[UD-Q4_K_M の合成台帳から採取した初出位置](profiles/m1-qwen4/ple.routes) を合成入力に適用。最初の 510 入力は 221 種類で、パディングと末尾を含む計算量は 230 列分。[EPYC 9V74 の合成測定](profiles/ple-52126668117.txt) は 2 スレッド、各 9 回の中央値、再利用なし・あり・あり・なしの順。各設定の中央値 2 個を平均した。標準 ggml は再利用ありと交互に測った値を掲載。

| 出力幅 | 標準 ggml | 再配置 | 再配置＋再利用 |
|---|---:|---:|---:|
| 2048 | 23.31 ms | 9.97 ms | 4.88 ms |
| 8192 | 78.24 ms | 39.58 ms | 18.75 ms |
| 合計 | 101.55 ms | 49.55 ms | 23.62 ms |

2・7 スレッド、16・31・127・510 入力で再利用の有無による出力の差は 0 ビット。標準 ggml との比較には BF16 再配置による丸め差がある。[検証ジョブ](https://github.com/bokuweb/qrox/actions/runs/52126668117) では全入力同一とハッシュ衝突も検査した。重複の少ない文章では照合と同期が負担になる。既定は無効。

[別途測った M1 Pro の入力処理](profiles/m1-qwen4/mm-prompt.txt) でこの 2 演算が行列計算時間に占めた割合は 6.52%。この割合が同じと仮定しても、該当箇所だけを 4.30 倍にした場合の行列計算全体は約 1.05 倍。c7a.8xlarge の実モデル全体の倍率は未測定。

```sh
python3 workload.py "$model" cases.json --modes base epyc4 --bf16 --ple-reuse --runs 3
```

[6 件の集計](profiles/m1-qwen4/ple-counts.txt) は M1 Pro の qrox、6 スレッド、`--low-memory --ctx 8192 --six-only`、実重みと合成台帳を使用。PLE の各トークンについて全ヘッドの参照行番号の組を記録し、同一バッチの初出位置に置き換えた。16 入力以上の 14 バッチで 5021 列から 2477 列へ、投影の演算量を計算上 50.7% 削減できる。16 未満のバッチは集計外。再利用無効での採取時は 637.37 秒、30/30。再利用後の実モデルの速度と正解数は未確認。

### 32 ワーカーでの Expert 割り当て

`teams4` と `teams6` はそれぞれ `tile4` と `tile6` に `QROX_TILE_TEAMS=1` を追加した実験用モード。32 ワーカーの長文入力で、32 回以上選ばれた Expert を 16 列単位の計算量が多い順に、割り当て済みの計算量が最小のチームへ渡す。gate/up は 8 人 × 4 チームで 1 人 64 行、down は 16 人 × 2 チームで 1 人 128 行。重みの追加コピーはなく、作業領域は共有 1024 バイトと割り当て時の一時配列 1040 バイトが増える。短い生成には適用しない。

```sh
python3 routes.py profiles/m1-qwen4/ledger.routes --workers 32
python3 workload.py "$model" cases.json --threads 32 --modes base tile4 teams4 --six-only --runs 3
```

実モデル Q4 の合成台帳 512 入力、39 層で計算した、対象 Expert のワーカー別タイル数の最大値を平均値で割った比率。全体のタイル数は同じ。gate/up の入力の並べ替え回数は半減する。同期やキャッシュの影響は含まない。

| 投影 | 従来の層平均 | 変更後の層平均 | 従来の最悪層 | 変更後の最悪層 |
|---|---:|---:|---:|---:|
| gate/up | 1.091 | 1.020 | 1.233 | 1.038 |
| down | 1.091 | 1.006 | 1.233 | 1.015 |

[EPYC 9V74 での正しさの検査](profiles/teams-52128202697.txt) では合成重み、256 入力、32 ワーカーで再配置済みの従来経路と出力がビット一致。gate/up は IQ4_XS・Q4_K・Q5_K・Q6_K、down は Q5_K・Q6_K を確認した。[実行ログ](https://github.com/bokuweb/qrox/actions/runs/52128202697)。利用できる CPU 数よりワーカーが多いため、この実行の所要時間は比較に使っていない。

[EPYC 9V45、2 スレッドの ABBA 比較](profiles/strip-52128617737.txt)。合成重みと台帳の経路で gate/up の処理幅だけを 32 行から 64 行へ変更。512 入力の gate/up は IQ4_XS で 1.088 倍、Q4_K で 1.099 倍、Q5_K で 1.104 倍、Q6_K で 1.074 倍。down を含めた Expert の加重合計は UD-Q4_K_M で 1954.70 → 1835.94 ms、UD-Q6_K で 2076.16 → 1953.74 ms。変更の効かない 128 入力でも加重値が 1.029 倍に動いた。32 コアでのチーム割り当ての時間と実モデル全体の速度は未測定。

### 6 件同時生成での Expert の重複

[実測した経路の集計](profiles/m1-qwen4/six-sharing.txt)。M1 Pro 32 GB、実モデル UD-Q4_K_M、合成台帳 6 件、入力計 5041 トークン、出力計 297 トークン。全 40 層で幅 6 の 47 ステップでは、各層の 48 選択のうち異なる Expert は平均 17.89 個。各 Expert の重みを 1 回だけ読めれば、個別に読む場合から Expert 部分の論理バイト数を 62.68% 減らせる。共通部分も 1 回だけ読む仮定で 1 トークンあたり約 0.662 GB。単独の約 3.190 GB との比には、既存のバッチ処理で得ている分も含む。実メモリ転送量や llama.cpp 比の速度向上を表す値ではない。出力が似た台帳での結果なので他の文章では重複の再測定が必要。

最終層だけ行数が少ない入力処理との混在 3 回を除外。経路採取時は 559.58 秒、30/30。最後に完了した要求の入力処理は 502.83 秒、生成は 56.75 秒。スワップを使用しており、AVX-512 と再配置は無効。EPYC の速度比較には使わない。

```sh
QROX_ROUTES=verify python3 workload.py "$model" build/synthetic.json --threads 6 --ctx 8192 --low-memory --modes qrox --runs 1 --six-only --out build/routes-six
python3 six_routes.py build/routes-six/qrox-0-6.log /path/to/Qwen4-35B-A3B-UD-Q4_K_M-0000?-of-00002.gguf
```

### 5〜6 件の同時生成で重みの再展開を省く

`share4` と `share6` はそれぞれ `epyc4` と `epyc6` に `QROX_SHARE_SIX=1` を追加する。入力が 5〜6 列のとき同じ Expert を使う列を最大 6 列まで 1 組にし、既存の AVX-512 VNNI の 5 列・6 列用関数に渡す。従来は 4 列を超えると重みを再度展開した。単独生成と長文の入力処理は変更しない。追加の重み領域は不要。

[6 列の選択記録](profiles/m1-qwen4/six.routes) は M1 Pro 上の UD-Q4_K_M と合成台帳 6 件の別実行で採取した。再配置無効で 531.92 秒、30/30。入力と生成が混在したステップも含め、実際に 6 列だった各層の down の Expert 番号を 48 バイトずつ保存した。1,958 回のうち同じ Expert が 5 列に現れた組は 1,872、6 列の組は 3,683。投影 1 種類あたりの重みを展開する回数は計 40,272 → 34,717（13.79% 減）。これは層ごとの量子化形式やキャッシュを考慮しない回数の比較。

```sh
# 合成入力だけで採取する。実際の利用者の経路は公開しない。
QROX_ROUTES=six python3 workload.py "$model" build/synthetic.json --threads 6 --ctx 8192 --low-memory --modes qrox --runs 1 --six-only --out build/routes-six-full
python3 capture_six.py build/routes-six-full/qrox-0-6.log profiles/m1-qwen4/six.routes
# Linux AVX-512 VNNI
./profile-combined.sh 2 640 six
./profile-combined.sh 2 640 six-upstream
python3 workload.py "$model" cases.json --threads 32 --modes base epyc4 share4 --six-only --runs 3
```

[EPYC 9V74 の測定](profiles/sixbench-52131162780.txt)。2 スレッド、合成重み、ABBA 順。6 列は上記記録から等間隔に抽出した 640 回（展開 13,175 → 11,337 回）を全形式で再生し、各演算の中央値を 40 層分のテンソル数で加重した。Q6 の集計にも Q4 の選択順を使った。単独の対照実験はランダムな経路を使った。

| 6 列の Expert 合計 | 比較元 | 6 列に変更後 | 倍率 |
|---|---:|---:|---:|
| Q4 従来の qrox | 70.12 ms | 68.30 ms | 1.027 |
| Q6 従来の qrox | 79.68 ms | 77.78 ms | 1.024 |
| Q4 標準 ggml | 139.93 ms | 68.49 ms | 2.043 |
| Q6 標準 ggml | 136.22 ms | 77.74 ms | 1.752 |

従来の qrox と全出力がビット一致。標準 ggml との最大絶対差は 0.0000133514。単独の対照では変更のない qrox 同士でも Q4 は 1.009 倍、Q6 は 1.005 倍。実モデル全体と c7a.8xlarge では未測定。既定の処理幅は維持した。

### 単独生成の短い Q8_0 投影を 8 行ずつ分担する実験

8192 × 260 の主要 256 行を 16 行ずつ分担すると最大 16 ワーカーが処理する。AVX-512VL VNNI で 8 行ずつに分け、最大 32 ワーカーに配る。重みのサイズ、ブロックの加算順、末尾 4 行の格納形式は維持する。どちらも既定は無効。

- `QROX_Q8_HALF=1` は単独生成で 16 行タイル数の 2 倍以上のワーカーがいる場合に既存配置を左右に分ける。[EPYC 9V74 の記録](profiles/half-52132157584.txt) では 8192 × 16、入力並列化ありで 3.8 → 4.0 µs。
- `QROX_Q8_HALF=compact` は 260 行以下の対象行列を 8 行単位で連続配置する。入力処理や 6 並列でもこの配置を使い、列ごとに計算するため、大きなバッチでの性能低下に注意。[EPYC 9V45 の記録](profiles/half-52132513186.txt) は以下の通り。

| 合成行列、単独生成 | 16 行 µs | 8 行連続 µs | 16 行＋入力並列 µs | 8 行連続＋入力並列 µs |
|---|---:|---:|---:|---:|
| 8192 × 16 | 2.9 | 2.6 | 2.1 | 1.9 |
| 8192 × 256 | 11.9 | 13.7 | 11.0 | 12.9 |
| 8192 × 260 | 13.3 | 14.6 | 13.8 | 13.6 |
| 2048 × 64 | 1.3 | 1.5 | 1.1 | 1.4 |

[再現用ワークフロー](.github/workflows/half.yml) は 2 スレッドで各 500 回の中央値を 3 回集計し、その中央値を記載した。8192 × 16 は 32 ワーカーで 256 行を処理する場合の行数比だけを再現する。2 機種の絶対時間は相互比較しない。32 スレッドは少数コア上での正しさの検査専用で、時間は評価に使わない。5 形状、重みペア化と入力並列化の有無で単独出力が従来の qrox とビット一致。連続配置では複数列も標準 ggml との許容誤差内。実モデル全体と c7a.8xlarge での効果は未測定。

### MTP 候補の位置別に確率下限を調整する

`--mtp-later-min 0.95` は貪欲 MTP の 2 個目以降に限り、既存の下限と指定値の大きい方を適用する。既定は変更なし。候補を作った後に判定するので、捨てた候補自体のドラフト計算は発生する。`--mtp-prefix` は候補列をさらに延長するかどうかの判定に使う。

```sh
QROX_MTP_KEEP_FIRST=1 QROX_MTP_VOCAB=ctx16 QROX_MTP_TIMING=1 \
QROX_VERIFY_DOT=1 QROX_VERIFY_ROWS=1 QROX_VERIFY_FUSED=1 \
python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 1024 --single-only \
  --low-memory --modes base mtp4 --mtp-min 0.8 --mtp-prefix 0.95 --mtp-kv-only \
  --mtp-later-min 0.95 --mtp-calibrate --runs 1 --out build/later-min
```

比較元では `--mtp-later-min` を省く。`--mtp-calibrate` は任意。候補 ID をローカルのサーバーログに記録するので、機密データでは無効にする。集計は当該実行の確定 ID と照合し、不一致が起きた後の同じ候補列の残りを除く。各回で採用数と照合結果が一致することも検査する。通常生成との一致は別に確認する。

[M1 Pro 4 スレッド、実モデル UD-Q4_K_M の測定](profiles/m1-qwen4/later-min.jsonl)。合成の日本語説明 55 入力、128 出力。通常生成を 1 回測定し、従来 → 変更 → 変更 → 従来の順に比較。全回で通常生成と 128 ID のハッシュが一致。従来の確率 0.8 以上 0.95 未満の候補は先頭で 8/11、2 個目以降で 0/7 が一致した。同じ入力を調整と評価に使ったため、他の文章への効果は未確認。

| 条件 | 生成 tok/s | 採用 / 提案 | 本体呼び出し | 本体処理行 |
|---|---|---:|---:|---:|
| llama.cpp | 7.46 | — | 127 | 127 |
| 全位置 0.8 | 6.78、7.43 | 51 / 74 | 76 | 150 |
| 先頭 0.8、以降 0.95 | 7.74、7.60 | 51 / 65 | 76 | 141 |

先頭トークンは入力処理から出るため表の回数から除いた。MTP 同士の平均速度比は 1.08 倍。通常生成に対しては 1.03 倍で、試行間のばらつきが大きい。検証用の演算設定を省いた別試行では通常生成との一致が先頭 18 ID に留まった。AMD での速度、長文 6 件の完了時間や精度はこの結果から推定できない。

### Qwen4 の日本語用候補語彙 ctxja

`QROX_MTP_VOCAB=ctxja` は候補用の 16,384 行を選び直す実験設定。先頭 2,048 ID とプロンプトの末尾から重複を除いた ID を確保し、残りを次の順で埋める。各グループ内は ID 順。

1. U+3000〜30FF または U+FF01〜FF60 を含む語
2. 漢字（U+4E00〜9FFF）を含み、ID が 150,000 以上の語
3. ID が 16,384 未満で、先頭の空白を除くと英大文字 2 字以上のみの語
4. その他の漢字を含む語、残りの語

ID 境界は対象モデルのトークナイザーに依存する。Q8_0 候補重み 34 MiB と索引 64 KiB は ctx16 と同量。プロンプトの一時ファイルを使う。本体では全語彙で検証する。既定設定は変更していない。

```sh
for vocab in ctx16 ctxja; do
  QROX_MTP_KEEP_FIRST=1 QROX_MTP_VOCAB="$vocab" QROX_MTP_TIMING=1 \
  QROX_VERIFY_DOT=1 QROX_VERIFY_ROWS=1 QROX_VERIFY_FUSED=1 \
  python3 workload.py "$MODEL" profiles/m1-qwen4/index.json --threads 4 --ctx 1024 \
    --single-only --low-memory --modes base mtp4 --mtp-min 0.8 --mtp-prefix 0.95 \
    --mtp-kv-only --mtp-later-min 0.95 --mtp-calibrate --runs 1 --out "build/index-$vocab"
done
```

[M1 Pro、4 スレッド、UD-Q4_K_M の実測](profiles/m1-qwen4/ctxja.jsonl)。合成した日本語の説明依頼 2 件、各 128 トークンの通常生成と全試行で出力 ID のハッシュが一致。CPU の説明は語彙の調整にも使用。データベースの説明は別入力で、通常生成は 6.17 tok/s。初回の旧設定の終盤にビルドと新設定の起動が重なったため、そのペアはログに残し、表はその後の旧→新→新→旧の直列実行を掲載した。

| 入力 | 候補語彙 | 採用 / 提案 | 本体呼び出し | 本体処理行 | 生成 tok/s |
|---|---|---:|---:|---:|---|
| CPU | ctx16（前回） | 51 / 65 | 76 | 141 | 7.74 |
| CPU | ctxja | 53 / 63 | 74 | 137 | 5.46 |
| データベース | ctx16 | 50 / 66 | 77 | 143 | 4.64、1.42 |
| データベース | ctxja | 53 / 68 | 74 | 142 | 5.35、2.50 |

スワップ使用量は計測中に約 10 GiB。処理行と呼び出しは減ったが、同一条件での速度の変動が大きく、安定した高速化は確認できていない。通常生成の 127 回に対して 74 回なら、候補生成のコストをゼロとしても 4 倍達成には本体 1 回を通常の約 43% 以下の時間で実行する必要がある。長文 6 件と AMD での効果は未測定。

### 6 並列の Expert を連続した行範囲で分担する

`cluster4` / `cluster6` は `share4` / `share6` に `QROX_CLUSTER_SIX=1` を加える実験設定。6 列のときだけ Expert 順に 16 行ずつ並べ、1 区画のコストを「重みの展開 1 ＋ 対象列数」と仮定して等分する。ワーカー間の境界は同じ規則で最寄りの区画境界に丸める。追加の重みや共有作業領域は不要。単独生成と長文の入力処理は従来どおり。

[UD-Q4_K_M の合成台帳で記録した 1,958 経路の集計](profiles/m1-qwen4/cluster.txt)。32 ワーカー、512 行の行列では、各ワーカーが処理する Expert 数の総和は 1,110,944 → 92,715。最も忙しいワーカーの推定負荷は平均負荷の 1.055 倍（各経路の比の平均）。重みの要素数は変わらず、メモリ転送量を測った値ではない。

[EPYC 9V74 の合成ベンチ](profiles/cluster-52135584446.txt)。同じ経路から 640 件を抽出して両形式で再生し、2 スレッドで旧→新→新→旧の順に計測した。各演算の中央値をモデルのテンソル数で加重した 6 列の Expert 合計。32 スレッドはランナーの CPU 数を超えるため一致確認のみに使用。2、32 スレッドとも全比較で出力がビット単位で一致した。

| モデル | share | cluster | 倍率 |
|---|---:|---:|---:|
| UD-Q4_K_M | 70.42 ms | 69.38 ms | 1.015 倍 |
| UD-Q6_K | 80.11 ms | 78.35 ms | 1.022 倍 |

単独の対照条件でも 1.016 倍と 1.009 倍のばらつきがあり、改善幅は小さい。Q5_K の gate/up は 791.3 → 813.8 µs と悪化。既定は変更しない。c7a.8xlarge 上の全体速度と抽出正解数は未測定。

```sh
python3 cluster_routes.py profiles/m1-qwen4/six.routes
./build.sh --verify-only
./profile-combined.sh 32 12 cluster
./profile-combined.sh 2 640 cluster
```

### 単独 greedy 生成で出力層の後半を省略する実験

`screen4` / `screen6` は `epyc4` / `epyc6` に `QROX_GREEDY_HEAD=half` を追加する。
対象は CPU_REPACK の Q8_0 `output.weight`（2048 × 248320）、出力 1 列のみ。
各ワーカーが 16 語単位で先頭 1024 次元を計算し、タイル内の最大値で上位 32 タイルを保持する。
選択したタイルの積和をそのまま再開し、他の語の logit を負の無限大にする。
重みの追加コピーは不要。32 ワーカーで残すのは 16,384 語で、重みの論理読み出しは
540,344,320 → 287,997,952 バイト程度。全体の約 3.19 GB のうち節約できるのは約 8%。
half の選択結果はスレッド数に依存する。

`screen4-832` / `screen6-832` / `head-832` は 832 次元で候補を選ぶ。
末尾には 768、896 も指定できる。これらはスレッド数にかかわらず語彙を 32 分割し、
各区間で 32 タイルずつ保持する。832 次元の論理読み出しは 240,683,008 バイト。

`head-cascade` / `screen4-cascade` / `screen6-cascade` は各区間の485タイルを
512次元で128タイル、832次元で32タイルに絞り、残りの積和だけを計算する。
出力層の重みの論理読み出しは178,536,448バイト。全モデルでは832次元方式から約2%の削減。
単独生成の出力層に限定し、既定は無効。履歴コピーとMTPを併用する `cascade` とは別の設定。

どの方式も全語彙計算時の首位を落とす可能性がある。
確率、制約付き生成、サンプリング、MTP 検証には使わない。速度ランキングからも外す。

```bash
python3 workload.py "$model" profiles/m1-qwen4/code.json --single-only --threads 32 \
    --ctx 1024 --runs 3 --modes base epyc4 screen4 --out build/screen-q4
QROX_Q8=1 QROX_GREEDY_HEAD=half build/head 2 40
```

`head-full` / `head-half` なら出力層だけを再配置して比較できる。
`build/head` は同じ packed 重みと入力で通常計算と候補選択を交互に実行し、
残した全 logit の数値一致と個数を検査する。引数を追加すると実モデルの入力を再生できる。

```bash
QROX_Q8=test-output QROX_GREEDY_HEAD=half build/head 4 128 "$shard" "$offset" "$inputs"
```

`offset` は GGUF 内の output.weight の絶対バイト位置。
`inputs` は出力層の直前の float32 を 2048 要素ずつ並べたローカルファイル。
入力に由来するため公開しない。詳細は [実験記録](profiles/m1-qwen4/greedy-head.md) を参照。

### MTP の候補を生成位置ごとに調べる

`--mtp-survey` は単独の貪欲生成で、各位置から最大4候補（mtp4）または7候補（mtp7）を計算し、本体へ渡す前に破棄する。これにより通常の投機実行で飛ばす位置も記録できる。調査時の tok/s は速度比較に使わない。ログには生のトークン ID が含まれる。

```sh
QROX_VERIFY_DOT=1 QROX_VERIFY_ROWS=1 QROX_VERIFY_FUSED=1 QROX_MTP_VOCAB=ctxja \
python3 workload.py "$model" profiles/m1-qwen4/code.json --threads 4 --ctx 1024 \
  --single-only --low-memory --modes mtp4 --mtp-kv-only --mtp-survey --runs 1 \
  --out build/survey-code
```

`results.jsonl` の `survey.policies` は閾値ごとのシミュレーション。各位置で候補が先頭から連続して当たった長さに本体の1トークンを加えて進む。幅1〜5または1〜8の回数が `widths`、採用されなかった分も含めた候補の計算回数が `attempts`。候補が位置だけで決まると仮定し、検証時の数値差やキャッシュ状態による変動は含めていない。`ideal_rounds` は正解を先に知っていて、次の位置でより長く一致するなら途中で打ち切ることも許した場合の最少呼び出し回数。生成末尾から動的計画法で求める。

[UD-Q4_K_M の実測候補と再生結果](profiles/m1-qwen4/survey.jsonl) は M1 Pro、4スレッド、ctxja で各128トークン。3件とも通常生成と ID 列の SHA-256 が一致。先頭1トークンは入力処理から得る。旧設定と試行設定は順に初回下限・2回目以降の下限・累積確率で 0.8/0.95/0.95 と 0.7/0.98/0.98。

| 入力 | 通常呼び出し | 旧設定 | 試行設定 | 理想値 | 候補計算回数の変化 |
|---|---:|---:|---:|---:|---:|
| CPU の解説 | 127 | 74 | 72 | 64 | 126 → 116 |
| インデックスの解説 | 127 | 74 | 73 | 61 | 126 → 113 |
| コード | 127 | 70 | 72 | 61 | 137 → 130 |

`synthetic_q8_ms` は幅ごとの回数に [EPYC 9V45 の2スレッド合成計測](profiles/gather-52082701376.txt) の gather4 の packed_ms 2回分の平均を掛けた合計。本体 Q8_0 部分のみ。実際の c7a.8xlarge の生成速度は未測定。コード生成では本体呼び出しが増えるため、試行設定を標準化していない。

コード生成を実際に同じ順で各1回実行し、候補計算 137 → 130、提出 89 → 85、採用 57 → 55 を確認。両方とも128トークンのハッシュが通常生成と一致。生成は 4.74 → 4.39 tok/s だった。計測直後のシステム全体のスワップ使用量は約17 GiB で、速度差の再現性は未確認。再現時は上のコマンドから `--mtp-survey` を外し、環境変数に `QROX_MTP_KEEP_FIRST=1 QROX_MTP_TIMING=1` を追加して `--mtp-min`、`--mtp-later-min`、`--mtp-prefix` を上表の設定に合わせる。試行ごとに `--out` は新しいディレクトリを使う。

### 長文入力の Expert 数を減らす実験

`workload.py --prompt-experts 6` または `4` で Qwen4exp の大きな入力バッチの Expert 数を減らせる。既定と base は 8。出力が変わり得るため近似設定は速度ランキングから除外する。[実モデルの条件と全文比較](profiles/m1-qwen4/README.md#入力処理で使う-expert-数の実験)を参照。

[AVX-512 VNNI 合成ベンチ](profiles/prompt-52139321551.txt) は Xeon Platinum 8573C、2 スレッド。Linux で `./build.sh --verify-only` の後に `./profile-combined.sh 2 208 prompt` で再現できる。Q4 の台帳で記録した 39 層から 13 層を選び、各トークンで先頭 k 個の ID を再生した。重みと入力は合成で、Expert 選択の変化が後続層に与える影響は含まない。表は 512 トークンでの Expert 演算の中央値を対象の 120 テンソルの構成で加重合計したもの。上流 ggml と qrox の同じ k での最大絶対誤差は、128 と 512 トークンの全条件で 2.29×10⁻⁵ 以下。異なる k の出力一致を示すものではない。

| 構成 | ggml 8 個 ms | qrox 8 個 ms | qrox 6 個 ms | qrox 4 個 ms |
|---|---:|---:|---:|---:|
| UD-Q4_K_M | 3921.19 | 3255.46 | 2621.36 | 1838.55 |
| UD-Q6_K | 4381.98 | 3558.08 | 2887.14 | 1985.59 |

### 生成時の Expert 選択

`workload.py --decode-mass 90` は各層で上位 8 個の重みの合計の 90% に達するまで Expert を残し、合計を元の値に戻す。70、80、90、95 は出力が変わり得る実験設定で、投機生成と併用できず、速度ランキングから除外する。既定値と base は 100。[単独生成の実測と制約](profiles/m1-qwen4/README.md#生成時の-expert-選択)を参照。

### 重みを再配置せずに PLE の重複を省く

`--ple-reuse` 単独でも Qwen4 の BF16 の key と value 投影を再利用できる。既定は無効で base は常に無効。`--bf16` と一緒に指定した場合は従来の再配置用カーネルを使う。

通常の CPU 経路は 16〜4096 列の連続した F32 入力を対象に、ハッシュで候補を探して 2048 要素を全バイト比較する。同一バッチ内の初出列に絞り、元の ggml の行列積を呼び、出力を後ろから元の位置に戻す。全列が同じ場合も 2 列計算し、1 列専用の積和順への切り替えを避ける。追加の作業領域は 512 列で約 4 MiB。リクエストをまたいで値を保存するキャッシュは使わない。対象の入力に重複が少ないと比較とコピーの負担が増える。

```sh
./build.sh --verify-only
QROX_PLE_REUSE=1 QROX_TRACE=types build/ple-native
```

合成テストは 2、7 スレッドで全列異なる入力、同じハッシュで異なる入力、全列同一、2 列・3 列への縮小、128 列・510 列の投影を検査する。[実モデルの測定条件](profiles/m1-qwen4/README.md#通常の-cpu-経路での-ple-再利用)も参照。

[EPYC 9V74 の合成測定](profiles/native-ple-52142714618.txt) と [M1 Pro の合成測定](profiles/m1-qwen4/ple-native-synthetic.txt) では 14 条件で全要素のビットが一致した。[AMD での検証ジョブ](https://github.com/bokuweb/qrox/actions/runs/52142714618) では 2 スレッド、出力 8192 行、510 列中 221 列が異なる場合に 84.79 → 34.72 ms。7 スレッドでは同じ形状で 94.88 → 72.08 ms、128 列では 34.82 → 39.25 ms。各条件 1 回の投影時間で、スレッド数によっては同期コストが大きい。EC2 のモデル全体の測定ではない。

### 入力処理の FFN を層別に測る

`QROX_FFN_PROFILE=1` で、40 層の Qwen4exp の 0〜38 層について FFN 前後の残差を比較する。層ごとに全対象バッチで差分の二乗和と入力の二乗和をそれぞれ集計し、その比の平方根が小さい順に表示する。診断は単一スレッドで全要素を読むため、速度計測時は外す。値が小さくても省略して安全とは限らない。

```sh
QROX_FFN_PROFILE=1 python3 workload.py "$model" cases.json --single-only --modes qrox --runs 1 --out build/ffn-prof
python3 trace.py --ffn-change build/ffn-prof/qrox-0-1.log
```

`--prompt-skip-ffn 12,18` のように指定すると、その層の FFN と前後の HC 混合を省く。適用条件は 32 トークン以上で出力数がトークン数より少ないバッチ。通常の 1〜6 並列生成では全層を計算する。入力と生成が混在するバッチでは生成側にも省略が適用される。Attention と再帰状態の更新は残るが、後続層のキャッシュと回答は変わり得る。既定と base は省略なし。近似設定は速度ランキングから除外する。

### 少数の Expert だけを走査する実験

`sparse4` / `sparse6` は `share4` / `share6` に `QROX_SPARSE_DISPATCH=1` を追加。最大 48 スロットの通常経路で、Expert ID とスロット番号の組をソートし、各ワーカーはアクティブな ID のみを走査する。入力の量子化、同一 Expert 内の順序、行の分担は従来どおりで、共有作業領域の増分は最大 196 バイト。既定は無効。

[EPYC 9V45 合成ベンチ](profiles/sparse-52145818059.txt) では、2 スレッド、640 回、旧→新→新→旧の順で比較。単独はランダム、6 列は Q4 の合成台帳で記録した経路を両モデルで再生。重みと入力は合成。表は演算の中央値をテンソル数で加重した Expert 部分の合計。32 スレッドは CPU 数を超えるため一致確認にのみ使用。2、32 スレッドとも全比較でビット一致。

| モデル | 列数 | share (ms) | sparse (ms) |
|---|---:|---:|---:|
| UD-Q4_K_M | 1 | 15.94 | 16.26 |
| UD-Q4_K_M | 6 | 48.78 | 49.80 |
| UD-Q6_K | 1 | 18.74 | 18.85 |
| UD-Q6_K | 6 | 57.09 | 57.00 |

Linux AVX-512 VNNI 環境で `./build.sh --verify-only` の後に `./profile-combined.sh 2 640 sparse` で再現できる。全体の速度向上を示す結果は得られなかった。

### 入力処理のディスク読み込みを調べる

`QROX_TRACE=types QROX_TRACE_IO=1` で実行し、`python3 trace.py --io server.log` でグラフ単位の差分を表示する。macOS は proc_pid_rusage の pageins と diskio_bytesread、Linux は getrusage の majflt と inblock。Linux の inblock はバイト数として扱わない。どちらもプロセス全体のカウンタで、特定の演算の待ち時間は分からない。op_us はワーカー 0 が記録した演算時間の合計。通常生成が最大 6 系列で投機なしの場合、B7+ は入力を含むグラフ。other には起動時のグラフも含まれる。

実験用の `QROX_READAHEAD=1` は 128 トークン以上の Expert 演算中に次の Expert 行列の内部ページへ MADV_WILLNEED を発行する。対象は固定版の CPU_Mapped にある連続した 256 Expert、2048×512 と 512×2048 のみ。再配置済みの行列は対象外。advised は呼び出し数、failed は失敗数。成功しても実際の先読み量は OS が決める。先読みと I/O 計測は既定で無効。`workload.py` の EPYC 専用モードは環境変数を除去するため、先読み実験には `--modes qrox --low-memory` を使う。EPYC 専用モードでも `--trace-io` で計測のみ有効化できる。

### 入力時の Expert 数を層別に指定する実験

`workload.py --prompt-plan` は 40 桁の文字列を受け取る。左から層 0〜39 の順で、各桁は 2、4、6、8 のいずれか。`--prompt-experts` と同時には指定できない。対象は 256 Expert から通常 8 個を選ぶ Qwen4 の 40 層モデル。32 トークン以上かつ出力数が列数より少ない層だけを変更する。入力と生成が混じるバッチは影響を受け得る。通常の 1〜6 系列の生成だけのステップと base は元の選択数を保つ。近似設定は速度ランキングから除く。

```sh
QROX_FFN_PROFILE=1 python3 workload.py "$model" build/synthetic.json --threads 4 --ctx 2048 \
  --single-only --low-memory --modes qrox --runs 1 --out build/calibrate
plan=$(python3 trace.py --ffn-plan balanced build/calibrate/qrox-0-1.log)
python3 workload.py "$model" build/synthetic.json --threads 6 --ctx 2048 --limit 128 \
  --six-only --low-memory --modes qrox --runs 1 --ple-reuse --joint-six --no-checkpoints \
  --trace-io --prompt-plan "$plan" --out build/layer-plan-test
```

`balanced` は最終層を 8 に固定し、校正時の FFN 前後の相対 L2 変化が大きい 9 層を 6、残りを 4 にする。`aggressive` はさらに変化の小さい 16 層を 2 に下げる。相対変化は省略時の誤差を保証しない。合成台帳の実験では aggressive の正解が 10/30 に落ちた。いずれも既定では無効。計測中の `QROX_PLAN_LAYER` はグラフ構築時の層番号、選択数、列数を示し、メモリ予約時にも出るため実行回数には使えない。

### 長文入力中に同じバッチで使う Expert に候補を絞る

`--prompt-shared 2` は Qwen4 の各層で、各トークンの上位 2 件を集めて Expert の集合を作る。
各トークンで上位 6 件のうち集合に含まれるものを残し、元の上位 8 件の重みの和を保つよう再正規化する。
集合を作る順位は 1〜4 で変更できる。32 トークン以上、出力数が入力数より少ないバッチに限る。
通常の 1〜6 列の生成には適用しない。`--prompt-experts`、`--prompt-plan` とは併用しない。

**単一の信頼領域でのオフライン実験専用。** 同じバッチの後続トークンや別文書が候補の選択に影響する。
バッチ境界や同時実行する文書により出力が変わり得る。独立した利用者間で共有するサーバーや、
接頭辞キャッシュの再利用、因果的な確率の評価には使わない。既定は無効。通常の速度ランキングから除外する。

```bash
python3 smoke_cases.py >build/synthetic.json
QROX_TRACE=types python3 workload.py "$model" build/synthetic.json \
    --threads 6 --ctx 2048 --limit 128 --six-only --low-memory --modes qrox \
    --runs 1 --ple-reuse --trace-io --joint-six --no-checkpoints \
    --prompt-shared 2 --out build/shared-top2
python3 trace.py --shared-routes build/shared-top2/qrox-0-6.log
```

`experts_before` と `experts_after` は各層で選ばれた異なる Expert 数の合計。
同じ推論中の候補を絞る直前と直後を比較する。`slots_after` はトークンごとの選択数の合計。
実際のメモリ転送量や通常生成との速度比はこの集計からは分からない。

[実モデルのプロファイル](profiles/m1-qwen4/shared-prompt.jsonl)。M1 Pro 32 GB、6 スレッド、
Qwen4 UD-Q4_K_M、合成台帳 6 件を一括送信。各回でサーバーを起動し直し、起動時間は集計外。
全行で PLE 再利用を有効にした。入力計 5041 トークン、出力計 297 トークン。
全行で抽出 30/30、以前の通常生成と出力全文のハッシュが 6/6 件一致。表は実行順。

| 設定 | 完了 秒 | 入力中の Expert 秒 | 入力中の読み出し GB | 絞り込み後の平均選択数 |
|---|---:|---:|---:|---:|
| 共有 2 | 105.92 | 33.97 | 6.95 | 5.29 |
| 上位 6 固定 | 128.46 | 52.98 | 17.30 | 6 |
| 共有 1 | 99.35 | 27.76 | 5.53 | 4.54 |
| 共有 2 再測定 | 110.33 | 36.56 | 7.65 | 5.29 |

入力中は起動後の 7 列以上のグラフ 12 回を集計。Expert 時間はゲート、up、down の
同期を含む。読み出しはプロセスのストレージ I/O で、DRAM 転送量ではない。
共有 1 では対象の 429 層分で Expert 数の合計が 63,813 → 20,067。
Mac のメモリ容量をモデルが超えるため、ページインの減少による効果が含まれる。
64 GiB の EPYC で同じ短縮率になるとは限らない。

[プロファイルを切った直接比較](profiles/m1-qwen4/shared-comparison.jsonl) では、
未改変の llama.cpp `525dba56` が 182.75 秒、qrox の PLE 再利用と共有 1 の組み合わせが
145.87 秒（1.25 倍）。この順で各 1 回。両方とも 30/30、出力全文は 6/6 件一致。
上記のコマンドで `QROX_TRACE=types` と `--trace-io` を外し、
`--modes base qrox --prompt-shared 1` に変更して新しい出力先で実行した。
99.35 秒の記録はこの比較では再現しなかった。単独生成や c7a.8xlarge の速度は未検証。

### 同じ系列の過去の Expert だけを再利用する

`--prompt-history N`（1〜4）は各トークンの上位 N 個を残し、6 位までの残りの候補は
同じ系列でそれまでに上位 N 個に入ったものだけを残す。重みの合計は維持する。
履歴は層、系列、マイクロバッチの境界でリセットする。未来の選択や別の系列の選択を
直接参照しない。バッチの分割位置で結果は変わり得る。等長に分割された 32 トークン以上の
入力が対象で、通常の生成には適用しない。既定は無効。近似なので速度ランキングから除く。

上の測定コマンドの最終行を `--prompt-history 2 --out build/history2` に置き換える。

```bash
python3 trace.py --shared-routes build/history2/qrox-0-6.log
python3 trace.py --prompt-costs build/history2/qrox-0-6.log
```

`--prompt-costs` は投機なし、最大 6 系列で 7 列以上のグラフを集計する。
グループごとにその演算時間だけを半減、またはゼロにした場合の入力処理の倍率を示す。
同期待ちを含み、他の演算時間は固定する。生成時間や実機の速度予測には使えない。

[M1 Pro 32 GB、実モデル UD-Q4_K_M、合成台帳 6 件](profiles/m1-qwen4/history-prompt.jsonl)。
上位 2、上位 1 の順に各 1 回。入力は計 5,041 トークン。上位 1 では入力処理中に
macOS の sample を 3 秒間併用した。全文一致は既存の通常出力のハッシュと比較した。

| 必ず残す数 | 平均選択数 | 入力グラフ秒 | うち Expert 秒 | 完了秒 | 出力トークン | 抽出 | 全文一致 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3.979 | 185.43 | 45.79 | 205.71 | 297 | 30/30 | 6/6 |
| 1 | 2.879 | 97.02 | 25.64 | 148.65 | 691 | 5/30 | 1/6 |

上位 1 は精度不足。上位 2 は Q8 行列が 61.82 秒、Expert が 45.79 秒で、
Expert を半分の時間にしても入力処理は計算上 1.14 倍に留まる。
Q8 行列の時間も試行間で 61.82 秒から 33.02 秒に変動した。
同条件のベースラインとの直接比較は行っておらず、速度の改善は確認できていない。

### Q8_0 の入力行を比較して同一の計算を省く

`--reuse-q8` は通常配置の Q8_0 行列で、同一の F32 入力行をまとめて処理し、出力を元の順に戻す。
ハッシュで候補を見つけ、全バイトが一致した場合にのみ共有する。32〜1024 列の行列が対象で、
列を 1/8 以上減らせないと分かった時点で元の計算に戻る。全入力が同じ場合も複数列の計算経路を
保つため 2 列を計算する。作業領域は最大 32 MiB と行番号用の約 4 KiB。既定は無効。
再配置済みの専用カーネルは対象外。

```bash
for mode in on off; do
    flags=()
    if [[ $mode == on ]]; then flags+=(--reuse-q8); fi
    QROX_TRACE=types python3 workload.py "$model" build/synthetic.json \
        --threads 6 --ctx 2048 --limit 128 --six-only --low-memory --modes qrox \
        --runs 1 --ple-reuse --trace-io --joint-six --no-checkpoints \
        "${flags[@]}" --out "build/reuse-$mode"
done
python3 trace.py --q8-reuse build/reuse-on/qrox-0-6.log
```

[M1 Pro 32 GB、UD-Q4_K_M 実モデル、合成台帳 6 件の比較](profiles/m1-qwen4/reuse-q8.jsonl)。
同じ qrox バイナリで有効、無効の順に各 1 回。入力計 5,041 トークン、出力計 297 トークン。

| Q8 再利用 | 入力中の Q8 秒 | 入力グラフ秒 | 完了秒 | 抽出 | llama.cpp と全文一致 |
|---|---:|---:|---:|---:|---:|
| 有効 | 27.76 | 116.84 | 130.61 | 30/30 | 6/6 |
| 無効 | 28.98 | 119.19 | 130.54 | 30/30 | 6/6 |

対象 4,125 回中 405 回で列を削減。対象行列の積和演算を 4.292% 削減できた。
入力全体への効果は小さく、完了時間の改善は確認できなかった。

[AMD EPYC 7763 の合成試験](profiles/reuse-q8-52155644244.txt)。
[Actions の実行記録](https://github.com/bokuweb/qrox/actions/runs/52155644244)。
`build/ple-native --q8-bench` で 2 スレッド、各 1 回ウォームアップ後 7 回の中央値を測定した。
入力幅 2048、出力幅 12288、510 列の行列では、異なる入力が 72 列のとき
187.30 → 27.15 ms、371 列で 187.27 → 137.42 ms、510 列で 187.43 → 187.46 ms。
いずれも出力はバイト一致。重複の多い行列単体での倍率は推論全体には適用できない。
この CPU は c7a.8xlarge と世代が異なる。

### 単独生成で層ごとに Expert の数を選ぶ

`QROX_PROFILE_TAIL=1` で全8個の Expert の計算を残し、先頭2〜7個に
絞って重みを正規化し直した場合の二乗誤差を記録する。
`QROX_TRACE=types` を併用すると、各層の gate、up、down の所要時間も記録する。
計測は CPU の非融合経路で行い、速度比較では診断を外す。

```sh
python3 smoke_cases.py >build/synthetic.json
QROX_PROFILE_TAIL=1 QROX_TRACE=types python3 workload.py "$model" build/synthetic.json \
  --single-only --low-memory --threads 4 --ctx 2048 --runs 1 --modes qrox --out build/tail-prof
python3 expert_budget.py build/tail-prof/qrox-0-1.log --slots 280 >build/tail-budget.txt
plan=$(awk '/^plan / {print $2}' build/tail-budget.txt)
QROX_TRACE=types python3 workload.py "$model" profiles/m1-qwen4/code.json \
  --single-only --low-memory --threads 4 --ctx 1024 --runs 1 --modes base qrox \
  --decode-plan "$plan" --out build/plan-code
```

`expert_budget.py` は既定で127生成ステップを検査する。各層で Expert 合計の
相対二乗誤差に FFN 前後の残差の相対変化の二乗を掛け、ステップ平均を取る。
この推定値の層合計が最小になるよう、指定した合計数を動的計画法で配分する。
HC 混合や後続層での誤差伝播、各層の処理時間は最適化の式に含まない。
[計測例](profiles/m1-qwen4/expert-budget.txt) の rms 列は各推定値の平方根。
median_us は1ステップの3投影合計の中央値。

`--decode-plan` は40桁、各桁2〜8。1トークンかつ1出力のバッチでのみ適用する。
1トークンだけの入力も対象になる。base は常に無効。投機実行や `--decode-mass` による
削減との併用はできない。出力が変わり得るので既定では無効とし、ランキングから除外する。

M1 Pro 32 GB、実モデル UD-Q4_K_M、4スレッド。日本語のCPU説明で配分を決め、
別の `code.json` で各1回、下記順に qrox を実行した。生成128トークン、
ctx 1024、`--low-memory`、`QROX_TRACE=types`。Expert は127ステップの
全層合計の中央値。出力は同条件の既存 llama.cpp 実行の全トークンハッシュと比較した。

| 合計数 | Expert ms | 生成 tok/s | 出力一致 |
|---:|---:|---:|---|
| 280 | 41.056 | 10.264 | 不一致 |
| 320 | 55.060 | 9.235 | 一致 |
| 304 | 54.496 | 9.422 | 不一致 |
| 316 | 96.454 | 5.039 | 不一致 |

316では全演算の中央値も178.2 msまで増加した（320では101.2 ms）。
ばらつきが大きく、差をExpert数だけに帰属できない。
削減した3条件すべてで出力が変わり、出力一致を保つ高速化は確認できなかった。

### 単独生成で MTP の検証時にも先頭 KV を再利用する

`--mtp-keep-verify`（サーバーでは `QROX_MTP_KEEP_VERIFY=1`）は、候補を1個以上提出したとき、直前の確定トークンと本体の隠れ状態から計算済みの先頭1行を保持する。ドラフト側で部分削除が可能で、位置と ID が一致する単一スロットの貪欲 MTP が対象。後続行は破棄し、本体の隠れ状態を元の位置で参照して更新する。先頭候補を破棄したときの `QROX_MTP_KEEP_FIRST=1` と併用できる。既定は無効。

```sh
QROX_VERIFY_DOT=1 QROX_VERIFY_ROWS=1 QROX_VERIFY_FUSED=1 \
QROX_MTP_VOCAB=ctxja QROX_MTP_KEEP_FIRST=1 QROX_MTP_TIMING=1 \
python3 workload.py "$MODEL" profiles/m1-qwen4/code.json --threads 4 --ctx 1024 \
  --single-only --low-memory --modes mtp4 --mtp-kv-only --mtp-min 0.8 \
  --mtp-later-min 0.95 --mtp-prefix 0.95 --mtp-calibrate --runs 1 \
  --mtp-keep-verify --out build/verify-on
python3 mtp_profile.py build/verify-on/mtp4-0-1.log --timing
```

比較時は `--mtp-keep-verify` を外して出力先を変更する。`--mtp-calibrate` のログには候補 ID が含まれる。
[M1 Pro 32 GB、実モデル UD-Q4_K_M の測定](profiles/m1-qwen4/keep-verify.jsonl)。
各128トークン。コード生成の2回目と日本語のCPU解説は有効側を先に実行した。更新行数と更新時間は入力処理を除く。

| 入力 | 更新行数 無効→有効 | 更新時間 ms 無効→有効 | 生成 tok/s 無効→有効 |
|---|---:|---:|---:|
| コード生成 1 | 142 → 90 | 397 → 199 | 5.98 → 7.81 |
| コード生成 2 | 142 → 90 | 260 → 158 | 7.64 → 8.11 |
| CPU解説 | 104 → 64 | 150 → 195 | 11.01 → 9.69 |

コード生成は各137候補、CPU解説は126候補で位置・深さ・候補IDとログ上の確率（小数8桁）が一致。出力ハッシュも通常生成と一致した。更新行数は37〜38%減少したが、元の更新時間は生成全体の1.3〜1.9%しかない。全体の速度差をこの変更だけで説明できず、安定した高速化は未確認。6並列には適用しない。

### QSA で全候補が収まる場合の順位計算を省く

`--qsa-all`（サーバーでは `QROX_QSA_ALL=1`）は、各トークンから見える完全なブロックが
すべて選択枠に収まるとき、10 層の indexer の Q 投影とスコア計算を省く。既定は無効。
このモデルでは選択枠が 2,048 トークン分。系列ごとの KV セル数の上限と全ブロック数の
小さい方から判定する。パディングによって通常経路に早めに戻ることがある。
系列と因果関係を表すマスクをスコアとして使い、末尾の不完全なブロックは従来どおり扱う。
長い入力で通常の順位計算に戻るため、K 投影、プールとキャッシュへの書き込みは続ける。

```sh
python3 smoke_cases.py > build/qsa-cases.json
python3 smoke_cases.py --qsa-boundary > build/qsa-long.json
python3 workload.py "$model" build/qsa-long.json --threads 6 --ctx 3072 --single-only \
  --low-memory --modes base qrox --runs 1 --trace-io --qsa-all --probe-scores --out build/qsa-long
python3 trace.py --qsa build/qsa-long/qrox-0-1.log
python3 workload.py "$model" build/qsa-cases.json --threads 6 --ctx 2048 --limit 128 \
  --six-only --low-memory --modes qrox --runs 1 --ple-reuse --trace-io --joint-six \
  --no-checkpoints --prompt-shared 1 --qsa-all --out build/qsa-on
```

6 件の比較では `--qsa-all` を外し、出力先を変えて再実行する。
`trace.py --qsa` は BF16 の 2048×128 と 2048×512、LIGHTNING_INDEXER、TOP_K の
時間を µs で集計する。先頭と末尾のグラフ番号は両端を含み、起動時のグラフを 0 とする。
[実測ログの集計](profiles/m1-qwen4/qsa-all.jsonl) の `request_us` はグラフ 0 を除く。

M1 Pro 32 GB、UD-Q4_K_M、6 スレッド。合成台帳 6 件で入力計 5,041、出力計 297 トークン。
有効→無効の順に各 1 回。両条件とも PLE 再利用と近似の `--prompt-shared 1` を併用した。

| QSA 省略 | 6 件完了 秒 | Q 投影 秒 | スコア計算 秒 | K 投影 秒 | ストレージ読み出し GB | 正解 | 基準と全文一致 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 有効 | 88.87 | 0 | 0 | 2.28 | 6.11 | 30/30 | 6/6 |
| 無効 | 96.18 | 9.06 | 0.26 | 2.29 | 5.86 | 30/30 | 6/6 |

qrox 同士で 7.6% 短縮。ストレージ読み出し量にも差があり、EPYC での効果は未測定。

単独生成は近似設定を使わず、未改変の llama.cpp → qrox の順に各 1 回測定した。
短い入力は単独用コマンドの入力を `build/qsa-cases.json`、コンテキストを 2048 に変更する。

| 入力トークン | 全体 秒 llama.cpp → qrox | 生成 tok/s llama.cpp → qrox | 生成 ID 一致 | 選択トークンの最大対数確率差 |
|---:|---:|---:|---:|---:|
| 55 | 17.50 → 14.79 | 12.53 → 13.24 | 128/128 | 0 |
| 2,252 | 76.90 → 73.71 | 11.34 → 14.57 | 128/128 | 0 |

短い入力は全グラフで省略。長い入力ではグラフ 1〜4 で省略し、5〜133 は通常の順位計算を実行した。
長い入力の生成中には省略が効いていないため、生成速度の差をこの変更の効果とは解釈できない。
qrox のみ演算と I/O の計測を有効にした。対数確率はサーバーが返した精度で比較した。

### HC の正規化と残差加算を行単位で処理する

`--hc-rows`（サーバーは `QROX_HC_ROWS=1`）は既定で無効。F32 の幅 2,048、4 ストリームに限定する。

- RMSNorm の従来の分担ではトークンごとに 4 行を配るので、5 番目以降のスレッドが待つ。
  複数トークンのときは全トークンの行をまとめて連続範囲で分担する。各行の二乗和の順序は保つ。
- HC post でストリーム間の混合行列がない場合、同じストリームの係数を行の先頭で読み、
  連続した要素に掛けて残差を加える。担当範囲が行の途中で切れる場合にも対応する。
  M1 Pro の生成コードでは `fmul.4s` と `fadd.4s` を確認した。追加の作業領域は不要。

```sh
./build.sh --verify-only
./hc-rows.sh 2 7 32
```

合成検査では 1、2、6、17、510 トークンで HC post、RMSNorm、RMSNorm と重みの乗算の
出力をバイト単位で比較する。各条件はウォームアップ 2 回後の 9 回の中央値。
実モデルでは直前の QSA の 6 件用コマンドに `--hc-rows` を追加し、出力先を変えて比較する。

[Xeon 6975P-C の合成測定](profiles/hc-rows-52160188986.txt)。
[検証ジョブ](https://github.com/bokuweb/qrox/actions/runs/52160188986) の
2・7・32 スレッド × 5 条件で全出力がバイト一致した。GCC 13.3 では最初の実装で
積和融合により丸めが変わったため、行を処理する関数だけ積和融合を無効にした。

| 2 スレッドの入力数 | HC post 従来 µs | 変更後 µs | RMSNorm 従来 µs | 変更後 µs |
|---:|---:|---:|---:|---:|
| 1 | 72.26 | 37.16 | 39.94 | 39.38 |
| 6 | 238.16 | 38.37 | 56.76 | 52.18 |
| 510 | 17587.13 | 685.21 | 1726.00 | 1545.07 |

[M1 Pro の実モデル測定](profiles/m1-qwen4/hc-rows.jsonl) は UD-Q4_K_M、
合成台帳 6 件、6 スレッド。両側とも qrox の近似設定 `--prompt-shared 1` と
`--qsa-all --ple-reuse` を使用。演算時間は起動時のグラフを除くワーカー 0 の同期込みの合計。
測定したバイナリは d6ab5d5。後続の 5f94a92 で積和融合を抑制する処理を関数に分離した。

| 順番 | hc-rows | 完了秒 | HC post 秒 | RMSNorm 秒 | 読込 GB | 抽出 | 通常出力と全文一致 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | off | 89.36 | 1.766 | 1.985 | 6.28 | 30/30 | 6/6 |
| 2 | on | 87.22 | 0.228 | 1.375 | 6.50 | 30/30 | 6/6 |
| 3 | on | 135.70 | 0.653 | 3.525 | 8.68 | 30/30 | 6/6 |
| 4 | off | 126.57 | 3.631 | 3.070 | 8.25 | 30/30 | 6/6 |

初回の無効時には別の合成試験が約 3 秒重なった。逆順の 3・4 回目はこの試験を外したが、
他のプロセスの負荷があり、システム全体のスワップ使用量は約 18 GiB。
HC post はどちらの比較でも短縮した。RMSNorm と全体の所要時間の優劣は逆転した。
無効時 2 回で Expert と Q8 の合計は 61.36 秒と 85.40 秒。仮にこの 2 種類の演算時間が
ゼロになっても、残りの演算は 27.71 秒と 40.83 秒を占める。
この測定は同一 qrox 内での切り替えであり、AMD の llama.cpp に対する倍率は未測定。

### PLE の投影をバッチ間でも再利用する

`--ple-cache` は `--ple-reuse` を有効化し、通常配置の BF16 PLE で、前のバッチの
入力と出力を CPU スレッドプール内に保持する。既定は無効。`--bf16` で再配置する場合は
バッチ内の再利用だけを行う。サーバーから直接使う場合は `QROX_PLE_REUSE=1 QROX_PLE_CACHE=1`。
**同じスレッドプールで重みを変更しない単一モデルの実行に限定する**。
重みの先頭アドレスが変わると該当する表を破棄するが、同じアドレスへの再ロードは検出しない。
入力と投影結果はリクエスト間でも残るので、分離が必要な環境では有効にしない。

- key と value に各 1,024 エントリ。F32 の入力 2,048 要素を全バイト比較してから使う。
  ハッシュ衝突は未登録として扱う。バッチ内の重複を除いた上で未登録列だけを計算する。
- 全ワーカーが出力を復元してから新しい列を登録する。スレッドプールを解放するときに表も解放する。
  2 表で 56 MiB と管理領域約 2 KiB。確保できない場合は従来のバッチ内の処理を続ける。
- `QROX_TRACE=types` の `QROX_PLE_CACHE` は順に出力次元、元の列数、
  以前のバッチから再利用した異なる入力の数、実際に計算した列数。
  未登録が 1 列のときは従来と同じ積和順を保つため 2 列計算する。

```sh
./build.sh --verify-only
QROX_TRACE=types build/ple-native --cache
```

M1 Pro と [Xeon 6975P-C での合成検査](profiles/ple-cache-52161075522.txt) は
2・7 スレッド、2 種類の出力幅、連続する各 7 グラフで、元の積和結果とバイト一致。
全列ヒット、1 列だけの未登録、ハッシュ衝突、重みのアドレス変更を含む。
[こちらは Xeon の実行ログ](https://github.com/bokuweb/qrox/actions/runs/52161075522)。

[M1 Pro、UD-Q4_K_M、合成台帳 6 件](profiles/m1-qwen4/ple-cache.jsonl) は
前節の HC 最適化を無効にし、`--ple-reuse --qsa-all --prompt-shared 1` を共通で使用。
6 スレッドで有効、無効の順に各 1 回。入力計 5,041、生成計 297 トークン。
PLE と Q8 は起動時を除く 7 トークン以上のグラフで測った。列数は再利用対象の 11 バッチでの各投影の合計。

| バッチ間の再利用 | 計算列数 | PLE 秒 | Q8 秒 | 完了秒 | 抽出 | 通常出力と全文一致 |
|---|---:|---:|---:|---:|---:|---:|
| 有効 | 1,228 | 4.53 | 43.37 | 130.72 | 30/30 | 6/6 |
| 無効 | 2,132 | 7.48 | 29.99 | 104.98 | 30/30 | 6/6 |

各投影の計算列は 42.4% 減少。PLE は約 2.95 秒短縮したが、全体は 25.74 秒延びた。
Q8 など他の演算時間の変動も大きく、全体の高速化は未確認。
実モデル測定後に、同じプールで機能を無効化した際に表を参照しないよう修正し、上記の合成検査を行った。

### 残差の変化から層を選び、入力と生成の両方で省く実験

`QROX_BLOCK_PROFILE=1` は Qwen4 の第 0〜38 層で、PLE・Attention・FFN を含む
ブロック全体の前後の残差を比較する。最後の層は出力位置を選択するため測定しない。
`trace.py --block-change` は全トークンについて差の二乗和を入力の二乗和で割り、
その平方根が小さい順に並べる。この値は層を省いたときの精度を保証しない。

```bash
python3 smoke_cases.py > build/synthetic.json
common=("$model" build/synthetic.json --threads 6 --ctx 2048 --limit 128 --low-memory --modes qrox --runs 1)
QROX_BLOCK_PROFILE=1 QROX_TRACE=types python3 workload.py "${common[@]}" --single-only --out build/blockcal
sed '1,/^QROX_GRAPH_END/d' build/blockcal/qrox-0-1.log | python3 trace.py --block-change

for layers in 27,30,32,35 none 30,32; do
    opt=()
    if [[ $layers != none ]]; then opt=(--skip-blocks "$layers"); fi
    if [[ $layers != 30,32 ]]; then
        QROX_TRACE=types python3 workload.py "${common[@]}" --single-only --trace-io --no-checkpoints \
            "${opt[@]}" --out "build/solo-$layers"
    fi
    QROX_TRACE=types python3 workload.py "${common[@]}" --six-only --trace-io --no-checkpoints \
        --ple-reuse --joint-six --prompt-shared 1 --qsa-all "${opt[@]}" --out "build/six-$layers"
done
python3 trace.py --io --skip-blocks 30,32 build/six-30,32/qrox-0-6.log
```

`--skip-blocks`（サーバーでは `QROX_SKIP_BLOCKS`）は近似実験専用で既定は無効。
40 層のモデルで 1〜38 の指定層を省く。中間出力を要求された層は残す。
実行中は同じ指定を使い、異なる設定の保存状態を読み込まない。
workload.py は投機生成との併用を拒否し、順位付けから外す。

M1 Pro、UD-Q4_K_M の単独生成で [182 トークンの計測](profiles/m1-qwen4/block-change.txt)
から層を選んだ。速度測定は残差の診断を切り、演算と I/O の記録を有効にして各 1 回。
[集計](profiles/m1-qwen4/block-skip.jsonl) の単独生成は入力 55、出力 128 トークン。
4 層を省くと生成 1 ステップの Q8 演算は 413 → 371、Expert 演算は 120 → 108 に減ったが、
速度は 12.33 → 11.04 tok/s となり、出力トークン列も変わった。

6 件は別の合成台帳で計 5041 入力トークン。全条件が近似設定の `--prompt-shared 1` を使う。
B7+ は起動グラフを除いた 7 トークン以上のグラフの演算時間で、同期の待ち時間を含む。

| 省いた層 | ubatch | 完了 秒 | B7+ 秒 | 出力トークン | 抽出正解 | 全層 512 と全文一致 |
|---|---:|---:|---:|---:|---:|---:|
| 27,30,32,35 | 512 | 88.97 | 73.55 | 296 | 20/30 | 0/6 |
| なし | 512 | 88.57 | 76.07 | 297 | 30/30 | 6/6 |
| 30,32 | 512 | 85.48 | 72.12 | 311 | 20/30 | 3/6 |
| なし | 1024 | 92.19 | 76.45 | 311 | 25/30 | 5/6 |

最終行は上の全層 6 件のコマンドに `--ubatch 1024` を追加して別の出力先で実行。
B7+ のグラフ数は 12 から 7 に減ったが、Expert の合計は 26.32 秒から 27.83 秒に増えた。
共有する Expert の候補がバッチ内の入力に依存するので、バッチ幅変更後の出力一致は保証されない。
各条件 1 回で、ストレージからの読み込みも発生している。今回の結果からは層の省略も
バッチ拡大も採用しない。未改変の llama.cpp との比較や EPYC での計測はこの表に含まない。

### 長文の Q8_0 投影で 12 個の累積値をレジスタに保持する実験

`QROX_Q8_PREFILL_DUAL=registers` は `packed` と同じ 32 行 × 6 列の AVX-512 VNNI
内積を使い、FP32 の累積値を個別の変数にした。量子化と積和順は維持する。
`python3 profile_prefill_asm.py --march native` で単体カーネルをコンパイルし、
ZMM と RSP を同時に使うメモリ参照と VNNI 命令を静的に数えられる。
手元の GCC 9.2（Cascade Lake 向け）で前者が 36 → 0、Apple Clang 21（Zen 4 向け）は 0 → 0。
どちらも VPDPBUSD は 96 命令。これは CI の GCC 13.3 が出力したバイナリの命令数ではない。

[EPYC 9V74 の測定記録](profiles/prefill-registers-52162953161.txt) は合成重み、
入力 512、出力層を除く 412 行列、2 スレッド。各試行で 3 回の中央値を取り、
packed → registers → registers → packed の順に測った。

| 設定 | 試行 1 ms | 試行 2 ms | 平均 ms | 標準 ggml 比 |
|---|---:|---:|---:|---:|
| packed | 2734.40 | 2744.77 | 2739.58 | 3.02 倍 |
| registers | 2696.91 | 2701.82 | 2699.36 | 3.06 倍 |

標準 ggml は全 4 試行平均 8269.31 ms。従来比の時間短縮は 1.47% で、既定は変更しない。
両方式とも標準 ggml との最大絶対差は 0.00012207。7 スレッドの境界形状テストでは
ペア配置と連続分担の全 4 条件で出力がバイト一致した。512 入力全体のバイト比較は
この測定後に追加し、対応 CPU で未検証。実モデルの生成や長文 6 件の完了時間は含まない。

```bash
gh workflow run prefill-dual.yml -f registers=true -f long_prompt=true -f epyc_only=true
```

### MTP 検証時の Expert 数を変える実験

`--verify-plan` には層ごとの Expert 数を 2〜8 で 40 桁指定する。
単独の MTP で 2〜5 トークン全ての logits を求めるグラフが対象。
先頭行を含めて変更するため、採用判定や生成結果が変わり得る。
1 トークンに戻ったときは全層 8 のまま。既定では無効で、指定時は順位から除外する。
グラフ側は形状で判定するため、環境変数を汎用サーバーへ直接設定すると同形状の別リクエストにも影響する。

```bash
python3 smoke_cases.py > build/synthetic.json
plan=$(awk '/^plan / {print $2}' profiles/m1-qwen4/expert-budget.txt)
QROX_VERIFY_DOT=1 QROX_VERIFY_ROWS=1 QROX_VERIFY_FUSED=1 \
QROX_MTP_VOCAB=ctxja QROX_MTP_KEEP_FIRST=1 QROX_MTP_TIMING=1 QROX_MTP_TRACE=1 \
python3 workload.py "$model" build/synthetic.json --threads 6 --ctx 1024 --limit 128 \
  --single-only --low-memory --modes mtp4 --mtp-kv-only --mtp-min 0.8 \
  --mtp-later-min 0.95 --mtp-prefix 0.95 --mtp-calibrate --runs 1 --mtp-keep-verify \
  --verify-plan "$plan" --out build/vplan-cpu-280
python3 mtp_profile.py build/vplan-cpu-280/mtp4-0-1.log --generated 128 \
  --timing --expert-slots --q8-passes
```

320 は指定なし、280 は上記、160 は全層 4。
コード生成には `profiles/m1-qwen4/code.json` を使用した。
[実測ログの集計](profiles/m1-qwen4/verify-plan.jsonl) は M1 Pro 32 GB、UD-Q4_K_M、出力 128 トークン。
選択数は最初の出力を返すプロンプト処理を除き、不採用行や単独行も含む本体の論理 Expert 数。
実際のメモリ転送量は測っていない。比較対象は同じ qrox の通常 MTP。

| 入力 | 枠 | tok/s | 採用数 / 候補数 | 本体呼び出し | 選択数 | 320 と出力一致 |
|---|---:|---:|---:|---:|---:|---|
| CPU 説明 | 320 | 7.59 | 53 / 63 | 74 | 43,840 | 基準 |
| CPU 説明 | 280 | 10.52 | 51 / 68 | 76 | 41,680 | 異なる |
| CPU 説明 | 160 | 11.54 | 40 / 59 | 87 | 29,120 | 異なる |
| Rust | 160 | 8.50 | 60 / 81 | 67 | 26,560 | 異なる |
| Rust | 280 | 7.88 | 55 / 78 | 72 | 42,720 | 異なる |
| Rust | 320 | 8.64 | 57 / 89 | 70 | 50,880 | 基準 |
| CPU 説明（再測定） | 320 | 10.57 | 53 / 63 | 74 | 43,840 | 一致 |

測定順は表の上から。CPU 説明の通常設定は同じ出力と採用数でも 7.59〜10.57 tok/s と変動した。
初回との差から速度向上を判断できない。160 枠では本体の Q8 重みを各回 1 回読む仮定で
CPU 説明の論理読取量が 177.7 GB から 208.9 GB に増えた。
Rust は Expert 選択数を 47.8% 削減しても速度は向上しなかった。
両入力で近似した全条件のトークン列が変化したため既定には採用しない。
この試験から EPYC、Q6_K、長文 6 件の速度や正答率は推定できない。

### 小さい Q8 行列を 8 行 × 6 列で処理する実験

`QROX_Q8_HALF=compact6` は `compact` と同一の重み配置で、各 32 バイトの
重みを 6 列で共有する。対象は AVX-512VL と VNNI を使う再配置済み Q8_0 のうち
出力 260 行以下、入力幅が 64 の倍数のもの。FP32 の積和順を各列で維持し、
余った列には元の 8 行カーネル、末尾の 4 行には ggml の内積を使う。
単独生成の 1 列には変更がない。重みや作業領域の追加割り当てはない。

```bash
for half in 0 compact compact6; do
  QROX_Q8_HALF=$half python3 workload.py "$model" cases.json --threads 32 \
    --modes share4 --runs 3 --out "build/six-$half"
done
```

`share6` で UD-Q6_K にも適用できる。単体での確認は
`gh workflow run half.yml -f compact6=true`。VNNI 非対応ホストでは測定をスキップする。
Apple Clang でカーネル部分を `-target x86_64-apple-macos13 -march=znver4 -O3`
でコンパイルしたループには、256 ビットの重みロード 8 命令と `vpdpbusd` 48 命令があり、
スタックへのレジスタ退避はなかった。実行時のキャッシュミス数は未測定。

[Xeon 6975P-C の合成試験](profiles/compact6-52164881954.txt)。
[CI 実行記録](https://github.com/bokuweb/qrox/actions/runs/52164881954)。
2、7、32 スレッドでそれぞれ通常の量子化と `k6` を比較し、6〜37 列の 20 種類で
旧 `compact` と新 `compact6` の全出力がバイト単位で一致した。
次表は 2 スレッド、各設定 2 回の中央値同士の平均（µs）。6 列は 64 反復、128 列は 16 反復。
ggml 列は通常設定と同時に測定した値。通常設定はこの試験での
`QROX_Q8_PAIR=1 QROX_Q8_SIX_DUAL=1 QROX_Q8_HALF=0` を指す。

| 入力幅 × 出力行 | 列 | ggml | 通常 | compact | compact6 |
|---|---:|---:|---:|---:|---:|
| 8192 × 260 | 6 | 136.60 | 53.80 | 125.10 | 69.15 |
| 8192 × 260 | 128 | 2738.60 | 831.55 | 1896.45 | 1369.10 |
| 2048 × 64 | 6 | 11.75 | 9.90 | 7.70 | 9.10 |
| 2048 × 64 | 128 | 205.55 | 83.70 | 136.15 | 117.65 |

8192 × 260 の 6 列は旧 compact 比 1.81 倍だが通常設定の方が速い。
Qwen4 の 413 個の Q8 行列のうち、対象となる 16 行単位の重みは 184,664,064 バイト。
6 列で旧 compact の 6 回分を 1 回にまとめると、論理上のロード減少量は 923,320,320 バイト。
この差にはキャッシュヒットが含まれる。AMD 実機の性能や 6 件の完了時間は未確認のため、
既定設定を維持する。

### 台帳から作った JSON 候補を検証する

`hint16` と `hint48` は、注文番号に一意に対応する行から応答を予想し、最大 16 / 48 トークンずつ Qwen4 で検証する実験。通常は全文を入力する。
[設定例](ledger-hint.json) の `record` は行全体に一致する Python の正規表現、`response` は名前付きキャプチャを参照する string.Template。値はそのまま埋め込む。候補作成に使うのは入力と区切り指定だけで、正解は採点時に参照する。
候補の最初のトークンはモデルが生成し、既に生成した部分が候補と一致している間だけ後続を提案する。不一致以降は通常生成に戻る。候補を作れない入力は既存の ngram-simple を使う。バッチ形状の変化で丸め誤差が生じる可能性があるため、抽出点数と出力ハッシュを確認する。

```sh
python3 smoke_cases.py >build/key-source.json
python3 workload.py "$model" build/key-source.json --hint-schema ledger-hint.json \
  --threads 6 --ctx 2048 --limit 128 --six-only --low-memory --modes qrox hint48 \
  --runs 1 --ple-reuse --trace-io --joint-six --no-checkpoints --qsa-all --out build/full-hint
```

対象行だけで回答できる場合は `--key-lookup` を加え、出力先を変えて別に測る。
直接サーバーを使う場合は `--spec-type ngram-simple --spec-ngram-simple-size-m 48` で起動し、`/completion` の `qrox_candidates` にプロンプトと同じ順序で候補文字列の配列を渡す。単一入力でも長さ 1 の配列を使う。候補は特殊トークンを解釈せずにトークン化する。

`QROX_CANDIDATE_RESUME=1` で、候補と出力が途中でずれた後も、生成済み末尾 8 トークンが候補内で一意に一致すれば、その直後から再提案する。先頭一致時は従来通り。再検索は候補と直前までの履歴がそれぞれ 16,384 トークン以内の場合に限る。内部の穴あきプランは従来の経路を使う。既定は無効。

[M1 Pro の測定記録](profiles/m1-qwen4/ledger-hint.jsonl)。実モデル UD-Q4_K_M、合成台帳 6 件、CPU 6 スレッド、各条件 1 回。全文は hint48 → qrox の順で実行し、ビルドと重なった予備測定は除いた。対象行のみは qrox → hint48 の順。入力と生成はサーバーが報告した各段階の最長時間。リクエスト全体の時間には候補作成と検索を含め、起動を含めない。

| 入力 | モード | 入力秒 | 生成秒 | 完了秒 | 採用 / 提案 | 抽出 |
|---|---|---:|---:|---:|---:|---:|
| 全文 5,041 tokens | qrox | 107.00 | 12.37 | 119.38 | — | 30/30 |
| 同上 | hint48 | 107.87 | 8.18 | 116.07 | 284/284 | 30/30 |
| 検索後 819 tokens | qrox | 38.24 | 11.93 | 50.18 | — | 30/30 |
| 同上 | hint48 | 37.29 | 19.62 | 56.93 | 284/284 | 30/30 |

4 条件で全 6 件の出力 SHA-256 が一致。全文のグラフ実行回数は 62 → 15、生成時間比は 1.51 倍、全体は 1.03 倍。通常経路では入力だけで約 90% を占める。対象行のみの測定ではグラフ内の読み込み量が 8.97 → 13.16 GB と変動し、全採用でも遅くなった。計測値のうちグラフ数、演算時間、読み込み量は起動時のグラフ 0 を除外。AMD や llama.cpp 比の推定には使わない。

誤候補の検証として、検索後の設定でテンプレートの `$units` を全件 `99999` に置換した（hint-reject）。288 提案中 121 採用、52.28 秒、抽出 30/30、全文通常経路と 6 件とも出力ハッシュ一致。

### 文書内の過去の Expert と重みの下限を使う

`--prompt-history 1 --history-mass 50` は各トークンの上位 1 件と、同じ文書の同じマイクロバッチ内で既に選んだ Expert を上位 6 件から残す。合計が元の 8 件の重みの 50% に届かない場合、強い順に追加してから再正規化する。追加した Expert もその文書の後続トークンで再利用できる。下限は 40、50、60% から選ぶ。推論サーバーでは `QROX_PROMPT_HISTORY=1 QROX_HISTORY_MASS=50`。文書ごとに履歴をリセットする。近似のため既定は無効。

```sh
python3 smoke_cases.py >build/key-source.json
QROX_TRACE=types python3 workload.py "$model" build/key-source.json --hint-schema ledger-hint.json \
  --threads 6 --ctx 2048 --limit 128 --six-only --low-memory --modes hint48 --runs 1 \
  --ple-reuse --trace-io --joint-six --no-checkpoints --qsa-all \
  --prompt-history 1 --history-mass 50 --out build/hint-history50
python3 trace.py --shared-routes build/hint-history50/hint48-0-6.log
```

比較用の `--prompt-shared 1` は最後のオプション行を `--prompt-shared 1 --out build/hint-shared1` に変更する。同じバッチの他文書と後続の入力が計算に影響するため、単一の信頼領域でのオフライン実験に限る。

[M1 Pro、UD-Q4_K_M の記録](profiles/m1-qwen4/history-mass.jsonl)。合成台帳 6 件の全文 5,041 トークンを入力。前節の 2 条件に続き、共有、文書内履歴の順で各 1 回。Expert 秒は生成と候補検証を含めたグラフ内の合計。平均選択数は絞り込み対象のみ。完全一致は通常の qrox と出力全文の SHA-256 が一致した件数。

| モード | 平均選択数 | Expert 秒 | 読込 GB | 完了秒 | 抽出 | 完全一致 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qrox | 8 | 57.81 | 12.54 | 119.38 | 30/30 | 6/6 |
| hint48 | 8 | 57.95 | 13.10 | 116.07 | 30/30 | 6/6 |
| hint48 + 共有 1 | 4.536 | 36.12 | 8.15 | 96.45 | 30/30 | 6/6 |
| hint48 + 文書内履歴 1、下限 50% | 4.435 | 36.25 | 9.36 | 89.83 | 30/30 | 6/6 |

文書内履歴では 429 層分の Expert 数の合計が 62,803 → 35,771。候補 284 トークンを全て採用し、入力は最長 81.58 秒、生成は最長 8.23 秒。通常 qrox 比で全体は 1.33 倍。共有 1 と文書内履歴の Expert 時間はほぼ同じ。ストレージ読み込み量と Q8 の実行時間も変化している。

#### 未改変 llama.cpp との直接比較

[計測記録](profiles/m1-qwen4/history-direct.jsonl)。上のコマンドから `QROX_TRACE=types` と `--trace-io` を外し、`--modes base hint48 --out build/history-direct` に変更。M1 Pro 32 GB、CPU 6 スレッドで各 1 回、起動時間を除く。入力と生成はそれぞれ 6 件中の最長時間。

| 実行順 | 入力秒 | 生成秒 | 完了秒 | 抽出 |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp 525dba56 | 122.65 | 10.28 | 132.95 | 30/30 |
| qrox 141e431、hint48 + 文書内履歴 1、下限 50% | 78.74 | 8.99 | 87.74 | 30/30 |

全 6 件の出力ハッシュ一致、候補採用 284/284。合計 297 出力トークン。全体の時間比は 1.52 倍で、この測定の 4 倍目標は 33.24 秒。台帳の書式に依存する候補生成、近似ルーティング、PLE 再利用、QSA の効果を含む。近似のため通常の速度ランキングから除外する。実行順とファイルキャッシュの影響を分離していない。AMD の単独生成やユーザーの長文 6 件の性能は未確認。

#### 文書内履歴の選択数とマイクロバッチの比較

[実測ログ](profiles/m1-qwen4/history-trim.jsonl)。M1 Pro 32 GB、CPU 6 スレッド、UD-Q4_K_M、6 件一括。上のプロファイル用コマンドで `--ubatch` を指定し、対象行だけを読む条件では `--key-lookup` を追加。試作 [e29d9f9](https://github.com/bokuweb/qrox/commit/e29d9f9) の `--history-trim` は、重みの下限と先頭 1 件を維持しながら、選択済みの中から重みの小さい順に除いた。正解数が下がったため削除した。各条件 1 回。全文 512 の削減なしは前節の測定を再掲。実行順はログ順。

| 入力 | ubatch | 下限 | trim | 平均選択数 | グラフ数 | 読込 GB | 入力秒 | 完了秒 | 正解 | 全文出力一致 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 全文 5041 | 512 | 50% | 無 | 4.435 | 15 | 9.36 | 81.58 | 89.83 | 30/30 | 6/6 |
| 対象行 819 | 1024 | 50% | 無 | 4.354 | 6 | 6.51 | 17.11 | 27.55 | 30/30 | 6/6 |
| 対象行 819 | 1024 | 50% | 有 | 3.519 | 132 | 9.89 | 17.09 | 45.11 | 10/30 | 2/6 |
| 対象行 819 | 1024 | 60% | 有 | 4.326 | 134 | 8.87 | 18.41 | 37.55 | 25/30 | 4/6 |
| 全文 5041 | 512 | 60% | 有 | 4.631 | 166 | 10.99 | 84.37 | 102.35 | 20/30 | 3/6 |
| 全文 5041 | 1024 | 50% | 無 | 4.649 | 10 | 9.62 | 81.44 | 89.96 | 30/30 | 6/6 |

グラフ数とストレージ読込量は起動時のグラフ 0 を除く。入力秒は 6 件中の最長。出力は全文を処理した通常の qrox と SHA-256 で比較。対象行のみの条件は入力を変えており、全文での速度比較から除外する。下限 50% の対象行で trim を使うと、入力は 0.02 秒しか変わらず、生成の最長時間が 10.44 → 28.01 秒に増えた。先頭から候補と一致したときだけ続きの一括検証が可能になる。

全文で ubatch を倍にすると、絞り込み対象の各層・各グラフで使う異なる Expert 数の合計は 35,771 → 20,855。Expert 演算時間は 36.25 → 35.76 秒、Q8 演算時間は 27.66 → 28.87 秒。履歴の範囲が広がって平均選択数も増え、全体で短縮を確認できなかった。AMD の性能や別データでの正解数は未確認。

### コード生成の MTP 候補語彙

`QROX_MTP_VOCAB=ctxcode` はコード生成で試すオプション。先頭 8,192 ID と入力末尾から取った重複のない ID を確保する。残りは短い ASCII 記号列、`_.:([` のいずれかで始まる短い ASCII 片、その他の ASCII、残りの順に埋める。最初の2種類は ID 65,536 未満に限定する。候補用 Q8_0 重みは ctxja と同じ 16,384 行（34 MiB）で ID 配列は 64 KiB。本体は全語彙で貪欲検証する。

```sh
for input in code python-code; do
  for vocab in ctxja ctxcode; do
    QROX_VERIFY_DOT=1 QROX_VERIFY_ROWS=1 QROX_VERIFY_FUSED=1 QROX_MTP_VOCAB=$vocab \
    QROX_MTP_KEEP_FIRST=1 QROX_MTP_TIMING=1 QROX_MTP_TRACE=1 \
    python3 workload.py "$MODEL" "profiles/m1-qwen4/$input.json" --threads 6 --ctx 1024 \
      --limit 128 --single-only --low-memory --modes mtp4 --mtp-kv-only --mtp-min 0.8 \
      --mtp-later-min 0.95 --mtp-prefix 0.95 --mtp-calibrate --runs 1 --mtp-keep-verify \
      --out "build/$input-$vocab"
  done
  python3 workload.py "$MODEL" "profiles/m1-qwen4/$input.json" --threads 6 --ctx 1024 \
    --limit 128 --single-only --low-memory --modes base --runs 1 --out "build/$input-base"
done
```

[M1 Pro 32 GiB、UD-Q4_K_M の記録](profiles/m1-qwen4/ctxcode.jsonl)。code は Rust、alt は Python。最初の1トークンは入力処理で得る。各入力で全条件の出力128トークンの SHA-256 が一致した。

| 入力 | 設定 | 採用 / 提出 | 本体呼び出し | 本体処理行 | 生成 tok/s |
|---|---|---:|---:|---:|---:|
| Rust | llama.cpp | — | 127 | 127 | 10.02 |
| Rust | ctxja | 57 / 89 | 70 | 159 | 8.70、7.73 |
| Rust | ctxcode | 69 / 89 | 58 | 147 | 7.97、9.79 |
| Python | llama.cpp | — | 127 | 127 | 10.80 |
| Python | ctxja | 55 / 81 | 72 | 153 | 10.46 |
| Python | ctxcode | 63 / 71 | 64 | 135 | 8.18 |

Rust は ctxcode → ctxja、再試行で逆順。Python は ctxja → ctxcode。システム全体で約16 GiBのスワップを使用。Rust は試行順で優劣が変わり、どちらの入力でも通常生成を超えず、既定値は変更しない。

記録の synthetic_q8_ms は本体の検証幅ごとの回数に [EPYC 9V45、2スレッドの合成測定](profiles/gather-52082701376.txt) の gather4 packed_ms の2回平均を掛けた合計。ctxja → ctxcode で Rust は 3484 → 2922 ms、Python は 3571 → 3173 ms。本体 Q8_0 部分に限る試算で、候補生成や Expert は含まない。c7a.8xlarge の実測は保留中。

### 入力中の Expert 演算と回答検証を分けて計測

`python3 trace.py --shared-routes build/hint-history50/hint48-0-6.log` は各グラフの選択数に加え、Expert、Q8、全演算の時間（µs）を表示する。集計には実際に入力用の絞り込みを実行したグラフだけを含める。候補の検証も7列以上になるため、列数だけで分けると生成の一部を入力時間に含めてしまう。入力と生成が同じグラフに混在する場合はグラフ全体を数える。

[実測記録](profiles/m1-qwen4/history-coverage.jsonl)。上の文書内履歴の条件と同じ M1 Pro、UD-Q4_K_M、6 スレッド、合成台帳6件の全文5,041トークン、hint48、ubatch 512。各1回。通常の下限50%は過去ログを再集計。二乗は各ルータ重みの二乗和で下限を判定し、再正規化は元の重みを使う実験。どの条件も文書内で再利用できる上位6件と先頭1件を残してから、不足分を重み順に追加した。

| 下限 | 平均選択数 | 対象グラフの Expert 秒 | 対象グラフの Q8 秒 | 最長生成秒 | 完了秒 | 抽出 | 通常 qrox と出力一致 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 通常 50% | 4.435 | 31.76 | 25.72 | 8.23 | 89.83 | 30/30 | 6/6 |
| 通常 40% | 3.885 | 27.46 | 26.86 | 23.44 | 103.48 | 25/30 | 3/6 |
| 二乗 60% | 4.670 | 36.93 | 25.87 | 10.86 | 98.42 | 25/30 | 5/6 |
| 二乗 50% | 4.115 | 30.97 | 25.54 | 15.58 | 96.53 | 25/30 | 5/6 |

通常40%では入力中の Expert 演算を 4.30 秒短縮したが、生成で最長 23.44 秒かかり、全体では遅くなった。通常40%の測定中に別ビルドが一部重なったため時間は参考値。二乗方式はどちらも抽出が 25/30 に落ちたため実装を外した。合成台帳での結果であり、元の6件や AMD 実機での速度・精度は未確認。

### Q8_0 の入力を 64 行で共有する

`QROX_Q8_PREFILL_DUAL=quad` は入力 6 列を 3 列ずつ処理し、16 行タイル 4 個で共有する。
`quad256` は入力幅 256、出力 8192 行のときだけこの方式を使い、他は `registers` と同じ。
入力 16 列以上で従来の dual 条件を満たす場合が対象。既定は変更しない。重みや作業領域の追加はない。
`python3 profile_prefill_asm.py --cxx clang++ --target x86_64-linux-gnu` で Apple Clang 21 の
Zen 4 向け単体コードを比較すると、32 × 6 → 64 × 3 でブロードキャスト 60 → 30、
ZMM への明示的なメモリロード 16 → 32。どちらも VPDPBUSD 96、ZMM の RSP 参照 0。
静的な命令数であり、実行時のメモリ転送量は含まない。

合成 Q8_0 重み、出力層を除く 412 行列、入力 512、2 スレッド、GCC 13.3。
同じ形状を最大 16 行列ずつ処理し、各 3 回の中央値を registers → quad → quad → registers の順に取り、方式別に平均した。
`QROX_STREAM_SHAPES=1` で形状別に集計する。形状ごとにグラフを分けるため、従来の混在グラフとの時間比較には使わない。

| EPYC | 256 × 8192 の 81 行列 ms | 全 412 行列 ms | 全体の時間変化 |
|---|---:|---:|---:|
| [9V45](profiles/prefill-quad-52173227096.txt) | 128.16 → 119.85 | 1322.54 → 1326.04 | +0.26% |
| [9V74](profiles/prefill-quad-52173293257.txt) | 276.48 → 268.80 | 2678.25 → 2665.49 | −0.48% |

両機とも全出力 2,769,158,144 バイトが registers と quad で一致し、標準 ggml との最大絶対差は 0.00012207。
7 スレッドの境界テストでもペア配置と連続分担の 4 条件で一致。
この表は全形状に quad を指定した結果。実モデルの速度、正解数、c7a.8xlarge での効果は未計測。

```sh
gh workflow run prefill-dual.yml -f quad=true -f long_prompt=true -f epyc_only=true
gh workflow run prefill-dual.yml -f quad256=true -f long_prompt=true -f epyc_only=true
```

[quad256 の動作確認](profiles/prefill-quad-52174439150.txt) は Xeon 6975P-C、128 入力。
256 × 8192 を加えた境界テスト全 4 条件と、412 行列の全出力 692,289,536 バイトが一致した。
2 スレッドの合計は registers 541.54 ms、quad256 544.17 ms。EPYC での選択切り替え後の合計は未確認。

### MTP の3候補目以降の検証コスト

貪欲生成で `--mtp-deep-min 0.9999`（`QROX_MTP_DEEP_MIN`）を指定すると、3候補目以降は通常の下限と2候補目以降の下限に加えて、この下限も満たす候補だけを本体の検証に回す。既定は無効。本体は全語彙で検証する。追加の重み領域は不要。

上のコード生成の手順で語彙を ctxcode、`--mtp-min 0.95` に固定し、mtp2、mtp4、mtp4 に `--mtp-deep-min 0.9999` を追加した場合を比較した。[M1 Pro、Q4、6スレッド、各1回の記録](profiles/m1-qwen4/mtp-depth.jsonl)。速度は入力処理を除く。各入力で4条件とも128トークンのハッシュが一致した。

| 入力 | 条件 | 本体呼び出し | 本体処理行 | 採用 / 提案 | tok/s |
|---|---|---:|---:|---:|---:|
| Rust | 通常 | 127 | 127 | — | 10.36 |
| Rust | mtp2 | 65 | 135 | 62 / 70 | 9.01 |
| Rust | mtp4 | 60 | 144 | 67 / 84 | 9.15 |
| Rust | mtp4 + 下限 | 62 | 137 | 65 / 75 | 9.60 |
| Python | 通常 | 127 | 127 | — | 8.87 |
| Python | mtp2 | 72 | 129 | 55 / 57 | 10.79 |
| Python | mtp4 | 65 | 129 | 62 / 64 | 11.35 |
| Python | mtp4 + 下限 | 67 | 129 | 60 / 62 | 8.80 |

Rust の余分な検証行は17から10に減った。Python はどちらも2行で、下限を上げる利点は確認できなかった。候補作成とキャッシュ処理の合計は Rust の mtp4 で約0.94秒、下限追加で約1.01秒。呼び出し回数が半減しても、本体の処理行数と候補作成の負荷が残る。各1回なので速度差の再現性は未確認。

`python3 mtp_profile.py build/code-ctxcode/mtp4-0-1.log --generated 128 --confidence --timing` の deep_min 表は、同じラウンドを仮定して省ける行と失う採用数を試算する。実行時にはラウンドの開始位置も変わるため、候補の絞り込みに使い、速度は再実行で確認する。

### コード生成で本体の出力語彙を絞る実験

`code128` は Qwen4 の本体の出力層を 248,320 行から 131,072 行に絞る。単独の貪欲生成専用。MTP と併用せず、速度ランキングから除外する。全語彙の首位を落とす可能性があり、通常設定は変更していない。

- ID 0〜8191、終了トークン、入力の末尾 2,048 トークンを優先し、残りを ctxcode と同じ順で埋める。先頭 61,440 ID を優先して計 65,536 行に絞った試作では Rust、Python とも通常生成と出力が変わった。
- Q8_0 のまま対象行を起動時に複製し、選択外の logit は負の無限大にする。追加領域は重み 272 MiB と索引 512 KiB。出力層の重みの論理読み出しは 540,344,320 → 285,212,672 バイト。1 トークンで約 3.19 GB 読むと仮定すると、全体の削減は約 8%。実際の DRAM 転送量は未計測。
- `workload.py` は入力から一時ファイルを作り、サーバー起動時に読み込ませる。プロンプトごとにサーバーを起動し、対象グラフが組まれたことをログで検査する。起動と重み複製の時間は生成速度に含めない。

```sh
for first in base code128; do
  if [ "$first" = base ]; then
    second=code128
    set -- code python-code
  else
    second=base
    set -- python-code code
  fi
  for task in "$@"; do
    python3 workload.py "$MODEL" "profiles/m1-qwen4/$task.json" --threads 6 --ctx 1024 \
      --limit 128 --single-only --low-memory --modes "$first" "$second" --runs 1 \
      --out "build/$task-$first-first"
  done
done
```

[M1 Pro 32 GiB、UD-Q4_K_M、各128トークンの結果](profiles/m1-qwen4/code128.jsonl)。base は固定版の未改変 llama.cpp。表は入力処理を除いた tok/s。

| 入力 | 実行順 | base | code128 |
|---|---|---:|---:|
| Rust | base → code128 | 9.76 | 8.72 |
| Rust | code128 → base | 9.77 | 8.04 |
| Python | base → code128 | 9.88 | 9.87 |
| Python | code128 → base | 9.90 | 10.35 |

各入力の4試行で出力 ID の SHA-256 は一致。Rust 初回の code128 は検証用ビルドと一部重なった。順序を逆にして単独で測っても Rust は遅く、Python は改善が片方だけだった。2入力以外の出力一致、EPYC での速度は未確認。

### 未選択の Expert の入力を省く実験

`--active-rows` は 16 トークン以上の入力で、未選択のスロットの出力を複数スレッドでゼロにし、down 投影用の Q8_K 量子化を省く。通常配置では入力を行ごとに分担する。Expert の選択自体は変更しない。既定は無効。

[実モデルの記録](profiles/m1-qwen4/active-rows.jsonl)。M1 Pro 32 GB、UD-Q4_K_M、合成台帳 6 件、全文 5,041 トークン、生成 297 トークン。順番に各 1 回。入力の Expert と Q8 は履歴による選択を実行したグラフで集計。読込量は初期化グラフを除く。

| active-rows | 入力の Expert 秒 | 入力の Q8 秒 | 読込 GB | 完了秒 | 正解 | llama.cpp と出力一致 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 無 | 30.89 | 25.25 | 9.09 | 86.46 | 30/30 | 6/6 |
| 有 | 34.98 | 25.57 | 10.84 | 89.54 | 30/30 | 6/6 |

```sh
QROX_TRACE=types python3 workload.py "$model" build/key-source.json --hint-schema ledger-hint.json \
  --threads 6 --ctx 2048 --limit 128 --six-only --low-memory --modes hint48 --runs 1 \
  --ple-cache --trace-io --joint-six --no-checkpoints --qsa-all \
  --prompt-history 1 --history-mass 50 --active-rows --out build/active-ple
python3 trace.py --shared-routes build/active-ple/hint48-0-6.log
```

対照は `--active-rows` を外し出力先を変更する。両方とも近似的な履歴ルーティングを使っている。抽出対象の台帳から作った候補をモデルで検証する設定で、一般の生成速度には換算できない。

[合成重みでの演算時間](profiles/m1-qwen4/active-rows.csv)。通常配置、同じ CPU 6 スレッドで `PROFILE_MASK_HALF=1 PROFILE_Q6=1 PROFILE_PREFILL=1 PROFILE_ROUTES=profiles/m1-qwen4/ledger.routes QROX_ACTIVE_ROWS=0 build/profile-active 6 144` を使用。profile-active は profile.cpp を qrox のライブラリにリンクしたもの。8 枠中後半 4 枠を無効にし、無・有・有・無の順で各 2 回ウォームアップ後に 9 回測定。各形式の中央値の和で比較すると down は 128 トークンで 1.099 倍、512 で 1.070 倍。gate/up はそれぞれ 1.033 倍、0.974 倍。12 条件すべてでチェックサム一致。実モデル全体では改善を確認できなかった。

別途 `verify.cpp` の hot 条件、7 スレッド、256 トークンで通常配置と再配置（test-scalar）を検証。IQ4_XS、Q4_K、Q5_K、Q6_K を含む各配置 50,331,648 バイトが有効化前後で一致。AVX-512 での測定は含まない。

### 入力グラフだけで QKV とゲートを Q4_0 に変える実験

`--prompt-q4` はホスト上の Q8_0 行列 30 個（各 2048 × 12288）から Q4_0 を作る。追加の重みは合計 405 MiB。元の GGUF は更新しない。LoRA なし、32 トークン以上で出力数が入力数より少ないグラフに限定する。全位置の logits を要求する候補検証と単独の生成ステップは元の Q8_0 を使う。混在バッチでは条件がグラフ全体に適用される。型のトレースを有効にし、Q4_0 の実行を確認できない場合は計測を失敗とする。既定では無効で、速度ランキングから除外する。

```sh
python3 smoke_cases.py >build/key-source.json
python3 workload.py "$model" build/key-source.json --hint-schema ledger-hint.json \
  --threads 6 --ctx 2048 --limit 128 --six-only --low-memory --modes hint48 --runs 1 \
  --ple-cache --trace-io --joint-six --no-checkpoints --qsa-all \
  --prompt-history 1 --history-mass 50 --prompt-q4 --out build/prompt-q4
QROX_TRACE=types python3 workload.py "$model" build/key-source.json --threads 6 --ctx 2048 \
  --limit 128 --single-only --low-memory --modes base qrox --runs 1 --ple-cache \
  --trace-io --no-checkpoints --qsa-all --prompt-q4 --out build/prompt-q4-single
```

[M1 Pro 32 GB の測定値とハッシュ](profiles/m1-qwen4/prompt-q4.jsonl)。UD-Q4_K_M、6 スレッド、各 1 回、サーバー起動を除く。入力用の Q4_0 はサーバー起動時に生成済み。合成台帳の全文 5,041 トークンを入力し、直前の active-rows 無効の対照と比較。QKV は履歴ルーティングを行った 11 グラフのみ集計。

| 入力の精度 | QKV 秒 | 生成トークン | 完了秒 | 抽出 | llama.cpp と全文一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 10.37 | 297 | 86.46 | 30/30 | 6/6 |
| Q4_0 | 13.24 | 343 | 103.83 | 25/30 | 5/6 |

単独生成（入力 55、生成 128 トークン）。Q8 対照は上の単独用コマンドから `--prompt-q4` を外し、`--modes qrox --out build/prompt-q8-single` に変更した。Q4 の実行は最初のグラフのみ。残り 127 ステップを Q8 で実行しても生成内容が変わった。

| 実装と入力精度 | 生成 tok/s | 完了秒 | llama.cpp と一致した先頭トークン数 |
| --- | ---: | ---: | ---: |
| llama.cpp Q8_0 | 10.58 | 20.08 | 128 |
| qrox Q8_0 | 11.68 | 18.05 | 128 |
| qrox Q4_0 | 11.38 | 18.82 | 22 |

[EPYC 9V45 の合成ベンチ](https://github.com/bokuweb/qrox/actions/runs/52178011918)。2 スレッド、2048 × 12288 の行列 1 個。各経路でウォームアップ 1 回、交互に 9 回測った中央値。倍率の分母・分子とも同一ビルドの ggml を使用し、通常配置 Q8 の時間を再配置 Q8 の時間で割った。モデル全体および標準設定の llama.cpp との比較は含まない。

| 入力トークン | 通常 Q8 μs | 通常 Q4 μs | 再配置 Q8 μs | 倍率 | Q4 相対 L2 誤差 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 51 | 10131.9 | 11392.1 | 2492.7 | 4.06 | 0.064994 |
| 128 | 21397.9 | 25833.5 | 4888.9 | 4.38 | 0.065099 |
| 510 | 85506.5 | 102972.3 | 16835.5 | 5.08 | 0.065048 |

Linux AVX-512 VNNI 上で次のコマンドを使うと、再配置 Q8 のレジスタ版と Expert の重み共有を有効にしたまま、台帳からの候補検証の効果を分離できる。UD-Q6_K は `registers6 epyc6-hint48` に置き換える。既定の履歴ルーティングを維持する。両モデルともこの組み合わせの c7a 実測は未実施。

```sh
python3 workload.py "$model" build/key-source.json --hint-schema ledger-hint.json \
  --threads 32 --ctx 2048 --limit 128 --six-only --joint-six --runs 1 \
  --ple-cache --trace-io --no-checkpoints --qsa-all \
  --modes base registers4 epyc4-hint48 --out build/epyc-ledger
```

### 対象行を検索し、Expert を 8 個のまま維持した場合

[実測値と出力ハッシュ](profiles/m1-qwen4/lookup-full-experts.jsonl)。M1 Pro 32 GB、UD-Q4_K_M、合成台帳 6 件、各 1 回。検索時間を含み、起動時間を除く。両方に同じ 819 トークンを入力した。入力秒と生成秒は各段階の最長時間。

| 実行順 | 入力秒 | 生成秒 | 完了秒 | 抽出 | 全文を読んだ llama.cpp と出力一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| qrox hint48 | 25.54 | 8.26 | 33.80 | 30/30 | 6/6 |
| llama.cpp | 29.72 | 11.05 | 40.78 | 30/30 | 6/6 |

同じ入力では 1.21 倍。候補を 284/284 採用し、起動後のグラフで 8.49 GB を読み出した。全文 5,041 トークンを処理した以前の llama.cpp（132.95 秒）に対する 3.93 倍には、対象行の検索と ubatch の変更が含まれる。対象 ID が一意で、他の行を参照する必要がない用途に限る。キャッシュ状態や実行順による変動は未評価。

```sh
python3 workload.py "$model" build/key-source.json --hint-schema ledger-hint.json \
  --threads 6 --ctx 2048 --limit 128 --six-only --low-memory --modes hint48 --runs 1 \
  --ple-cache --trace-io --joint-six --no-checkpoints --qsa-all --key-lookup \
  --ubatch 1024 --out build/lookup-full-experts
python3 workload.py "$model" build/key-source.json --threads 6 --ctx 2048 --limit 128 \
  --six-only --low-memory --modes base --runs 1 --joint-six --no-checkpoints \
  --key-lookup --ubatch 1024 --out build/lookup-full-base
```

### 単独生成の Q8_0 でタイルと内積方向の両方を並列化する

`QROX_Q8_DECODE_BLOCKS=1` の下で `QROX_Q8_DECODE_TILES=2` または `4` を指定すると、2 ブロックの整数積和を並行して計算しながら、入力を 32 行または 64 行で共有する。各スレッドの端数は従来の処理に戻す。重みの追加領域なし。既定は無効。split、dual、four、decode asm の既存設定が優先される。

[合成測定](profiles/decode-tiles-52179033686.txt) と [CI](https://github.com/bokuweb/qrox/actions/runs/52179033686)。EPYC 9V45、2 スレッド、単独生成 1 ステップの Q8_0 全 413 行列、約 2.40 GB。各 15 回の中央値を、順序を反転して 2 回測定した。比較元は再配置済みの 2 ブロック版。

| 共有タイル数 | 1 回目 ms | 2 回目 ms | 平均 ms |
| ---: | ---: | ---: | ---: |
| 1 | 48.101 | 47.194 | 47.648 |
| 2 | 50.358 | 50.124 | 50.241 |
| 4 | 50.437 | 51.453 | 50.945 |

全行列の出力は比較元とバイト一致。別に 7 スレッドで 2 種類の配置と連続・巡回分担を組み合わせた 4 条件でも出力一致。入力の共有を増やしても重みの走査量は変わらず、どちらも遅くなった。

### 投機生成で論理的な重み読み出しを 4 分の 1 にする条件

`python3 decode_routes.py profiles/m1-qwen4/single.routes /path/to/UD-Q4_K_M/*.gguf --oracle` で [計算結果](profiles/m1-qwen4/verification-bound.txt) を再現できる。日本語の単独生成 127 ステップについて、各検証回で全共有重みと、その区間で使う Expert の和集合を 1 回ずつ読むと仮定した。区間の長さは本体 1 個と採用候補数の合計。動的計画法で検証回数ごとの読み出し最小値を求めた。候補が全て当たり区切りも事前に分かる楽観的な試算。free は候補生成の負担なし、ctx16 は候補 1 個につき出力層 35,651,584 バイトのみ加算。候補モデルの他の行列、棄却、KV、演算時間、キャッシュは含めていない。

| 最大候補数 | ctx16 の最大削減倍率 | 4 分の 1 に必要な最小採用数 |
| ---: | ---: | ---: |
| 4 | 3.689 | 達成不可 |
| 5 | 4.175 | 104 / 127 |
| 7 | 5.179 | 103 / 127 |
| 15 | 8.260 | 102 / 127 |

この値は特定のルーティングと読み出しモデルでの試算。速度倍率や、他の最適化と組み合わせたときの限界を示すものではない。

### MTP 候補上限を 7 個に広げた場合

[実モデル測定](profiles/m1-qwen4/mtp7.jsonl)。M1 Pro 32 GB、UD-Q4_K_M、Rust コード生成、6 スレッド、上から各 1 回。上の日本語の試算とは入力が異なる。両方とも以前の [code-base](profiles/m1-qwen4/ctxcode.jsonl) と 128 トークンの SHA-256 が一致した。

| モード | 採用 / 提案 | 5 個目以降の採用 / 提案 | 本体の生成ステップ数 | 生成 tok/s |
| --- | ---: | ---: | ---: | ---: |
| mtp7 | 69 / 103 | 0 / 14 | 58 | 8.70 |
| mtp4 | 69 / 89 | 該当なし | 58 | 8.94 |

先頭 4 位置の採用数は順に 36、20、8、5 で両条件とも同じ。検証の回数が減らず、既定の候補上限は変更しない。AVX-512 のネイティブ Q8 融合経路は 5 列までなので、幅 6〜8 の検証には適用されない。

```sh
QROX_VERIFY_DOT=1 QROX_VERIFY_ROWS=1 QROX_VERIFY_FUSED=1 QROX_MTP_VOCAB=ctxcode \
QROX_MTP_KEEP_FIRST=1 QROX_MTP_TIMING=1 QROX_MTP_TRACE=1 \
python3 workload.py "$model" profiles/m1-qwen4/code.json --threads 6 --ctx 1024 \
  --limit 128 --single-only --low-memory --modes mtp7 mtp4 --mtp-kv-only --mtp-min 0.8 \
  --mtp-later-min 0.95 --mtp-prefix 0.95 --mtp-calibrate --runs 1 --mtp-keep-verify \
  --out build/mtp7-rust
```

### Apple Silicon で複数候補の検証を分離して測る

単独の MTP リクエストで `QROX_TRACE=types` を指定し、`python3 trace.py --verify-batches <ログファイル>` で本体が 2〜6 列の全 logits を出すグラフだけを集計する。各幅の QKV と出力投影がそれぞれ 30 個と 40 個あることを確認する。通常の入力処理、候補生成、候補なしの 1 列処理はこの集計に含めない。複数リクエストの同時生成にも同じ形状が現れるため、単独リクエストに限定する。

上の Rust 生成コマンドで `--modes mtp4` のみを使い、出力先を変えて `QROX_VERIFY_NEON=0` と `1` を比較した。`1` の場合、AArch64 の DotProd 対応、SVE 無効、入力幅が 64 の倍数、2〜5 列という条件で Q8_0 の重みのロードを列間で共有する。元の NEON と同じ偶数・奇数ブロックの累積順を使う。`python3 -m unittest test_neon` は入力幅 64、256、2048、8192 と各列数で出力とストライド間の余白をビット単位で比較する。

[実モデルの計測記録](profiles/m1-qwen4/neon.jsonl)。M1 Pro 32 GB で、演算別トレースなしの順序は有効 8.67、無効 8.85、有効 8.28 tok/s。高速化を確認できず、既定は無効。AMD の AVX-512 経路には変更なし。

演算別トレースありの各 1 回。各行とも検証 43 回（2、3、4、5 列が順に 19、11、4、9 回）。ワーカー 0 の同期待ちを含む。全 5 回とも 89 候補から 69 個を採用し、128 トークンのハッシュは code-base と一致した。

| NEON 共有 | 検証中の Q8 全体 | 検証中の Expert | 検証中のその他 | 生成全体 |
| --- | ---: | ---: | ---: | ---: |
| 無効 | 2.159 秒 | 9.283 秒 | 2.490 秒 | 17.622 秒 |
| 有効 | 1.846 秒 | 8.793 秒 | 2.408 秒 | 16.388 秒 |

変更対象外の Expert にも約 0.49 秒の差がある。無効時の検証中 Q8 全体は生成時間の 12.3% で、この部分を仮にゼロにしても他の処理時間が一定なら約 1.14 倍。モデルが物理メモリより大きいこの環境の値を c7a の予測には使わない。

### 選ばれた Expert の down を先読みする

`QROX_READAHEAD=down` は 1〜8 行で各行の Expert 数が 8 のとき、gate/up の最後の行列演算を開始するワーカー 0 が、次に同じ選択 ID を使う down の内部ページに `MADV_WILLNEED` を発行する。選択 ID は層ごとに重複を除き、負の ID を除外する。連続した 512 × 2048 × 256 の CPU_Mapped のみで、重みを再配置した EPYC 経路には適用しない。MTP や入力末尾も条件を満たすと対象になる。既定は無効。

[UD-Q4_K_M の MTP 計測](profiles/m1-qwen4/down-io.jsonl)。M1 Pro 32 GB、Rust コード生成、6 スレッド、入力 45、生成 128。上から実行順。演算と I/O のトレースあり。全 4 回で code-base とトークン列のハッシュが一致し、89 提案のうち 69 個を採用した。

| 先読み | 生成 tok/s | 本体 Expert 秒 | 本体全演算 秒 | 本体実行中の読み込み GB |
| --- | ---: | ---: | ---: | ---: |
| 無効 | 7.69 | 8.88 | 15.03 | 4.23 |
| 有効 | 9.12 | 8.34 | 12.71 | 4.25 |
| 有効 | 8.62 | 8.34 | 13.48 | 4.21 |
| 無効 | 7.28 | 9.39 | 16.03 | 4.13 |

本体の 58 回の実行で選択された Expert の延べ数は 47,040。同じ層の同じ呼び出し内で重複を除くと 32,111。対応する重みの論理サイズは 92.56 GB と 63.23 GB。先読み有効時は本体で各回 32,111 呼び出し、エラー 0。OS が実際に先読みした量は不明。表の GB は本体グラフ実行区間のプロセスのディスク読み込みで、入力処理と候補生成の区間を除く。Expert 以外にも時間差があり、生成速度の差をすべて先読みの効果とは断定できない。

再現には上記の Rust 生成コマンドを使い、`--modes mtp4 --trace-io` に変更し、環境に `QROX_ROUTES=verify` と `QROX_READAHEAD=0` または `QROX_READAHEAD=down` を追加する。通常生成では以下を使う。実行ごとに出力先を変える。

```bash
QROX_ROUTES=verify QROX_READAHEAD=down \
python3 workload.py "$model" profiles/m1-qwen4/code.json --threads 6 --ctx 1024 \
 --limit 128 --single-only --low-memory --modes qrox --trace-io --runs 1 --out build/down-normal-down
python3 verify_traffic.py --ordinary --generated 128 build/down-normal-down/qrox-0-1.log \
  "${model%/*}"/Qwen4-35B-A3B-UD-Q4_K_M-*.gguf
```

MTP ログを集計するときは `--ordinary` を外す。Linux の `majflt` と `inblock` は macOS の `pageins` と `bytes` と単位が異なる。

[通常生成の比較](profiles/m1-qwen4/down-normal.jsonl) は同じ入力で各 1 回。無効 8.92、有効 9.10 tok/s と約 2% の差で、どちらも code-base と 128 トークンが一致。Expert 時間は 8.47 秒と 8.41 秒、ディスク読み込みは 3.86 GB と 3.89 GB。先読みありの通常生成は先読みありの MTP 2 回の平均 8.87 tok/s を上回った。メモリに重みが常駐する環境での効果は未確認。

### 小バッチの Expert 振り分けをビット列で比較

`QROX_SPARSE_DISPATCH=bits` は最大48スロットを対象に、256個の Expert の使用有無を4個の64ビット整数で記録する。使用した Expert ごとにスロットのビット列を作り、下位ビットから取り出す。ID 順と同一 ID 内の入力順を維持する。ワーカー0で一時的に使うマスクは合計2,080バイト。既定は無効。

[EPYC 9V74 の比較記録](profiles/bits-52181154342.txt)。Linux AVX-512 VNNI で `./build.sh --verify-only` の後、`./profile-combined.sh 2 640 bits` を実行。対照は qrox の share6。合成重みと合成入力を使い、単独はランダム、6列は Q4 の合成台帳の経路を再生。旧・新・新・旧の順に実行し、演算時間の中央値をテンソル数で加重した。2スレッドと32スレッド（12回、一致確認用）の全比較で出力はビット一致した。

| モデル | 列数 | share6 (ms) | bits (ms) |
|---|---:|---:|---:|
| UD-Q4_K_M | 1 | 19.57 | 19.88 |
| UD-Q4_K_M | 6 | 67.92 | 67.77 |
| UD-Q6_K | 1 | 24.54 | 25.36 |
| UD-Q6_K | 6 | 75.94 | 76.12 |

6列の差は両モデルとも約0.2%で方向が異なり、単独では両モデルとも悪化した。この測定範囲は Expert 演算のみで、長文の入力処理やモデル全体の生成速度は含まない。

### 符号ビットで出力層の候補を選ぶ実験

`head-sign`、`screen4-sign`、`screen6-sign` は greedy 単独生成向けの近似モード。CPU_REPACK の Q8_0 出力層を読み込む際に、各重みの正負と各語の重みの絶対値平均を保存する。追加領域は 248,320 × (256 + 4) = 64,563,200 バイト。元の Q8 はそのまま保持する。出力層が 1 列のときだけ、入力を RMS に応じて 4 ビット化し、4 枚のビット列と重みの符号列を XOR してビット数を数える。対応 CPU では AVX-512 VPOPCNTDQ または NEON CNT を使う。

語彙を固定の 32 区間に分け、各区間で 16 語ごとの最大推定値が高い 48 組を選ぶ。残した 24,576 語は元の Q8 で全次元を再計算し、それ以外を負の無限大にする。符号表と再計算の論理読み込みは合計 118,040,576 バイト。通常の出力層 540,344,320 バイトに対し約 78% 減、UD-Q4_K_M 全体の 3,190,034,944 バイトに対し約 13% 減。首位の取りこぼしがあり得るため既定は無効。確率・スコアを使う用途や通常の速度ランキングから除外する。

```sh
QROX_TRACE=types python3 workload.py "$MODEL" profiles/m1-qwen4/python-code.json \
  --threads 4 --ctx 1024 --single-only --modes head-full head-sign \
  --limit 128 --runs 1 --out build/sign-python
QROX_Q8=test-output QROX_GREEDY_HEAD=sign build/head 4 256 "$shard" "$offset" "$inputs"
```

[出力層の比較記録](profiles/m1-qwen4/sign-head.md)。オフラインの `sign-head.cpp` は全語彙から直接 1,024 語を選ぶ原型で、推論用のタイル選択とは条件が異なる。

### Q8 の行ごとに候補を再計算する実験

`head-signrows`、`screen4-signrows`、`screen6-signrows` は同じ符号表を使い、各グループで上位 128 語をヒープに残す。CPU_REPACK バッファ内で Q8_0 を元の行順に保ち、選択した 4,096 行だけ ggml の Q8 内積を実行する。出力層の論理読み込みは 73,476,096 バイト。追加領域は符号表とスケールの 64,563,200 バイト。複数列では全行を計算する。単独 greedy 生成専用の近似実験で、4 と 6 はモデルの量子化区分を示す。既定は無効。

```sh
QROX_TRACE=types python3 workload.py "$MODEL" profiles/m1-qwen4/python-code.json \
  --threads 4 --ctx 1024 --single-only --modes base qrox head-signrows \
  --limit 128 --runs 1 --out build/rows-a
QROX_Q8=test-output QROX_GREEDY_HEAD=signrows build/head 4 256 "$shard" "$offset" "$inputs"
```

[行単位の計測結果](profiles/m1-qwen4/sign-rows.md)

### Expert の配置と読み込みを切り分ける

`map-gate` は Gate と Up、`map-down` は Down、`map-all` は両方を通常の GGUF 配置のまま使う。Qwen4 の 256 Expert の IQ4_XS、Q4_K、Q5_K、Q6_K に限定。直接起動では `QROX_MAP_EXPERTS=gate|down|all` を指定する。対応する重みは専用の再配置カーネルも通らなくなる。既定の dense 設定は維持する。丸め方の変化で生成が変わる場合があるため、単独生成の順位には同一試行群での base との生成 ID 一致を要求する。

```sh
python3 workload.py "$MODEL" profiles/m1-qwen4/python-code.json --threads 4 --ctx 1024 \
  --single-only --limit 128 --runs 1 --trace-io --out build/placement \
  --modes base qrox map-gate map-down map-all head-rows head-signrows
python3 trace.py --expert-placement 127 build/placement/map-gate-0-1.log
```

`--expert-placement` には生成数から 1 を引いた数を指定する。対象は Gate、Up、Down が別の 40 層の通常生成。各グラフで `QROX_BANKS` は Gate/Up、Down の順に CPU_Mapped、CPU_REPACK、その他の操作数を記録する。表示時間は 1 ステップ当たりの平均 μs。I/O はプロセス全体の値で、macOS では pageins と bytes、Linux では majflt と inblock。出力層の `head-rows` は `head-signrows` と同じバッファと符号表を作った上で、全語彙を計算する対照実験。

[M1 Pro の配置別プロファイル](profiles/m1-qwen4/placement.md)

### 入力で再利用する Expert の順位を絞った実験

[M1 Pro の測定記録](profiles/m1-qwen4/history-rank.jsonl)。実モデル UD-Q4_K_M、合成台帳6件、6スレッド。文書内履歴の上位1件と重みの下限50%を維持し、既に使った Expert を再利用する範囲だけを上位6件から4件または5件に絞った。下限に届かない場合は順位外からも追加する。出力全文は [llama.cpp の全文処理](profiles/m1-qwen4/history-direct.jsonl) と照合した。表は実行順で、入力 Expert と Q8 は履歴ルーティングを使ったグラフの合計秒。

| 入力 | 再利用順位 | 平均選択数 | 入力 Expert 秒 | 入力 Q8 秒 | 生成トークン | 完了秒 | 抽出 | 全文一致 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 5041 | 4 | 3.875 | 25.59 | 26.71 | 310 | 83.64 | 30/30 | 5/6 |
| 5041 | 6 | 4.435 | 27.06 | 26.97 | 297 | 83.70 | 30/30 | 6/6 |
| 5041 | 5 | 4.161 | 26.27 | 26.93 | 323 | 87.64 | 30/30 | 4/6 |
| 819 | 6 | 4.354 | 6.23 | 4.04 | 297 | 22.23 | 30/30 | 6/6 |
| 819 | 4 | 3.748 | 7.49 | 4.75 | 372 | 31.06 | 20/30 | 1/6 |
| 819 | llama.cpp | — | — | — | 297 | 36.26 | 30/30 | 6/6 |
| 819 | 6 | 4.354 | 7.62 | 4.53 | 297 | 25.26 | 30/30 | 6/6 |

全文で上位4件に絞ると入力の最長時間は75.70秒から73.81秒に短縮したが、生成の最長時間は7.99秒から9.81秒に増えた。対象行だけの場合に精度も低下したため、試作を取り除いた。既存の上位6件は同じ819トークンの llama.cpp 比で1.44〜1.63倍。近似と候補検証を併用している。全文と対象行の速度は直接比較できない。集計では検索で短縮した文書数が違う結果を同じランキングに入れない。

```sh
python3 smoke_cases.py >build/key-source.json
python3 workload.py "$model" build/key-source.json --hint-schema ledger-hint.json \
  --threads 6 --ctx 2048 --limit 128 --six-only --low-memory --modes hint48 --runs 1 \
  --ple-cache --trace-io --joint-six --no-checkpoints --qsa-all \
  --prompt-history 1 --history-mass 50 --key-lookup --ubatch 1024 --out build/rank6key
```

全文は `--key-lookup --ubatch 1024` を外す。llama.cpp は上の lookup-full-base と同じ設定。各実行で出力先を変える。

### MTP の検証で出力層の候補選択を共有する実験

`verify-signrows` は最大5列の検証で 64,563,200 バイトの符号索引を共有する。列ごとに32群から各128行を選び、元の Q8_0 重みで4,096行を再計算する。6列以上は全語彙を計算する。索引の容量は単列版と同じ。候補外の最大値を取り逃がす可能性があり、貪欲生成専用の任意設定とし、速度ランキングから除外する。EPYC 用は `gather4-signrows` と `gather6-signrows`。各々の比較対象は `gather4` と `gather6`。

[M1 Pro 6スレッドの合成計測](profiles/m1-qwen4/verify-head-synthetic.txt) では2〜5列の出力投影が同じ行配置で全語彙を計算する場合の3.26〜3.33倍。1〜5列の最大値の位置は75/75一致した。

[Q4 実モデルでの単独生成](profiles/m1-qwen4/verify-head.jsonl) は各128トークン。比較対象の `verify-rows` は同じ重み配置の全行版。両経路とも生成 ID 列は保存した [llama.cpp の結果](profiles/m1-qwen4/ctxcode.jsonl) と一致した。

|入力と順序|全行 tok/s|候補選択 tok/s|検証の出力投影 ms 全行 → 候補選択|入力後の読込 GB 全行 → 候補選択|
|---|---:|---:|---:|---:|
|Rust、候補選択から|9.18|10.36|未計測|未計測|
|Python、全行から|12.58|9.82|545 → 192|2.24 → 2.52|
|Python、候補選択から|14.71|12.91|528 → 167|1.44 → 1.92|

Python の複数列検証は各41回。全行版で出力投影は検証時間の7.7〜9.0%で、Expert の gate/up だけで38〜43%を占めた。入力後の読込はグラフ内のプロセス読込量の合計。実行ごとの変動が大きく、速度低下の原因までは特定できない。Rust も入力処理込みでは18.52秒から19.44秒に延びた。既定設定は変更していない。

```sh
QROX_VERIFY_DOT=1 QROX_VERIFY_ROWS=1 QROX_VERIFY_FUSED=1 QROX_MTP_VOCAB=ctxcode \
QROX_MTP_KEEP_FIRST=1 QROX_MTP_TIMING=1 QROX_MTP_TRACE=1 \
python3 workload.py "$model" profiles/m1-qwen4/python-code.json --threads 6 --ctx 1024 \
  --limit 128 --single-only --trace-io --modes verify-rows verify-signrows --mtp-kv-only --mtp-min 0.8 \
  --mtp-later-min 0.95 --mtp-prefix 0.95 --mtp-calibrate --runs 1 --mtp-keep-verify \
  --out build/verify-head-b
```

逆順はモードを入れ替えて出力先を変える。Rust は逆順で code.json を使い --trace-io を外す。

参考値の run=low は Python で --modes mtp4 --low-memory を指定。11.71 tok/s、複数列の出力投影は304 ms。重みの再配置とウォームアップも無効になるため、行配置を揃えた比較から外した。通常の mtp4 はこの環境で候補用 Q8 テンソルの初期化チェックを通らず、測定値なし。

[AVX-512 VNNI 合成計測](profiles/verify-head-52186501892.txt) は [GitHub Actions](https://github.com/bokuweb/qrox/actions/runs/52186501892) の Xeon Platinum 8573C、2スレッド、各15回の中央値。2〜5列の出力層で8.61〜9.77倍、1〜5列の最大位置は225/225一致。残した行の値は全行版と完全一致。6列は全行計算に戻り0.997倍。比較対象は行ごとに内積を取る同一配置の全行版で、llama.cpp の最適化済み行列積や EPYC での推論全体への倍率には換算できない。

### 単独生成の MTP 検証で同一 Expert の重みを5列まで共有する

`gather4-share` と `gather6-share` は `gather4` と `gather6` に `QROX_SHARE_SIX=1` を追加する。4候補と現在位置のすべてで同じ Expert が選ばれた場合、4列と1列に分けていた演算を既存の5列 AVX-512 カーネルに渡す。追加の重み領域は不要。候補の生成条件と検証時の語彙は各対照と同一。

[実モデルでの経路記録](profiles/m1-qwen4/mtp5.jsonl) は M1 Pro、UD-Q4_K_M、各128トークン、6スレッド、ctxcode、mtp4。保存した llama.cpp のトークン列と SHA-256 が一致。ここでは経路を記録し、GGUF の層別サイズで論理読込量を計算した。キャッシュやパック時の追加バイトは含まない。

|入力|5列検証 / 本体呼出|5列のExpert時間 / 生成時間|5列でのExpert重みの論理読込量 GB|削減率|
|---|---:|---:|---:|---:|
|Python|6 / 64|1.148 / 9.651 秒|11.843 → 11.461|3.22%|
|Rust|9 / 58|1.458 / 12.152 秒|16.024 → 15.098|5.78%|

5列の Expert 時間はどちらも生成の約12%。仮にこの時間が論理読込量に比例すれば、生成時間の短縮は Python で約0.38%、Rust で約0.69%。実機での改善率は未確認。

前節の Python と Rust のコマンドで環境に `QROX_ROUTES=mtp5` を追加し、両方とも `--modes mtp4 --low-memory --trace-io` を指定する。この記録には Expert ID が含まれるため公開用の合成入力でのみ使用する。出力先をそれぞれ build/route-five-python と build/route-five-rust にした場合の集計例を示す。

```sh
for name in python rust; do
  python3 capture_six.py "build/route-five-$name/mtp4-0-1.log" "build/$name.routes" \
    --width 5 --shards "$model" "$shard2"
done
cat build/python.routes build/rust.routes >build/mtp5.routes
cmp build/mtp5.routes profiles/m1-qwen4/mtp5.routes

# Linux AVX-512 VNNI
./build.sh --verify-only
./profile-combined.sh 32 12 mtp5
./profile-combined.sh 2 600 mtp5
```

実モデルを EPYC で比較する場合は通常のビルド後に次を実行する。gather 系の候補語彙は ctx16 なので、上記 ctxcode の経路と出現頻度が変わりうる。

```sh
python3 workload.py "$model" cases.json --threads 32 --single-only --modes base gather4 gather4-share --runs 3 --out build/mtp5-q4
python3 workload.py "$model6" cases.json --threads 32 --single-only --modes base gather6 gather6-share --runs 3 --out build/mtp5-q6
```

[AVX-512 の合成比較](profiles/mtp5-52187359091.txt) は [Xeon 6973P-C の GitHub Actions](https://github.com/bokuweb/qrox/actions/runs/52187359091) で実施。Q4 実モデルから記録した Python 240 件と Rust 360 件の経路を各量子化形式に同じ順で適用し、入力値と重みは合成した。旧・新・新・旧の順に測定し、各条件の中央値を平均してテンソル数で加重。全比較で出力はビット単位で一致した。32 スレッドは割り当て CPU 数を超えるので正しさの検証にのみ使用した。

2スレッドの5列 Expert 処理は Q4 加重で 105.51 → 110.91 ms、Q6 加重で 126.63 → 134.41 ms。特に Q5_K の gate/up は 960.6 → 1153.8 µs。読込回数の削減に対する速度向上を確認できず、共有は任意設定に留める。Q6 実モデルと c7a.8xlarge の生成速度は未測定。

### 出力層を維持して本体の Q8_0 を Q6_K にする実験

`requant_dense.py --scope body --type q6_k` は UD-Q4_K_M の本体の Q8_0 行列 412 個を Q6_K に変換する。出力層、埋め込み、Expert、MTP の重みは維持する。UD-Q6_K とは別の実験用モデルで、標準設定には使わない。Q6_K の 256 要素ブロックに収まらない行幅は拒否する。M1 Pro で再変換した全バイトと照合済み。1 トークンあたりの論理読み出しは 3,190,034,944 → 2,765,871,616 バイト（13.3% 減）。

```sh
python3 requant_dense.py "$model" build/body6 --scope body --type q6_k
python3 requant_dense.py "$model" build/body6 --scope body --type q6_k --verify-only
python3 smoke_cases.py >build/key-source.json
# m に元モデルと変換後の第1シャードを順に指定し、out は毎回変更する
QROX_TRACE=types python3 workload.py "$m" build/key-source.json --single-only --threads 4 \
  --ctx 2048 --low-memory --runs 1 --limit 128 --modes qrox --out "$out-single"
python3 workload.py "$m" build/key-source.json --hint-schema ledger-hint.json \
  --threads 6 --ctx 2048 --limit 128 --six-only --low-memory --modes hint48 --runs 1 \
  --ple-cache --trace-io --joint-six --no-checkpoints --qsa-all \
  --prompt-history 1 --history-mass 50 --key-lookup --ubatch 1024 --out "$out-key"
```

[M1 Pro 32 GB の測定記録](profiles/m1-qwen4/body6.jsonl)。単独生成は日本語 55 トークン入力、128 生成。同じ qrox のまま実行順を反転した。末尾 127 グラフの各々で本体 412 演算を確認し、各列に 127 ステップの合計秒を示す。出力層は本体の時間に含めない。

| 実行順 | 本体の形式 | 本体 秒 | Expert 秒 | 出力層 秒 | tok/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Q8_0 | 2.740 | 4.943 | 0.709 | 11.82 |
| 2 | Q6_K | 3.172 | 3.859 | 0.730 | 12.32 |
| 3 | Q6_K | 3.040 | 4.815 | 0.712 | 11.62 |
| 4 | Q8_0 | 2.738 | 3.800 | 0.703 | 13.23 |

形式内の生成 ID 列は再現したが、形式間で異なる。本体の平均処理時間は Q6_K で約 13.4% 増加。初回の全体速度の改善は逆順で再現せず、Expert 時間が大きく変動した。測定中にシステム全体で約 19 GB のスワップ使用を確認。EPYC での速度は未測定。

合成台帳 6 件を検索後の同一入力 819 トークンで比較した。各 1 回で Q8_0 は 23.80 秒、297 トークン生成、Q6_K は 35.12 秒、288 トークン生成。抽出はいずれも 30/30、両者の出力全文一致は 5/6。全文入力の 6 件や通常の速度ランキングとは区別する。

### MTP の候補を履歴の続きで補う実験

`--mtp-suffix`（`QROX_MTP_SUFFIX=1`）は単一系列の貪欲 MTP で、信頼度の条件を通った候補まで含む末尾と過去の並びを比較する。過去 4096 位置で最長 16 トークンを調べ、3 個以上一致したら一致長から 2 を引いた個数まで過去の続きを追加する。スロットと候補数の上限を守り、追加分も本体で検証する。既定は無効。確率的な提案、共有メモリ型の補助モデル、連鎖ヘッド、校正、全位置調査は対象外。コピーした位置は候補モデルの確率がないため、信頼度集計から除く。

```sh
QROX_VERIFY_DOT=1 QROX_VERIFY_ROWS=1 QROX_VERIFY_FUSED=1 QROX_MTP_VOCAB=ctxcode \
QROX_MTP_KEEP_FIRST=1 QROX_MTP_TIMING=1 QROX_MTP_TRACE=1 \
python3 workload.py "$model" profiles/m1-qwen4/code.json --threads 6 --ctx 1024 \
  --limit 128 --single-only --low-memory --modes mtp7 --mtp-kv-only --mtp-min 0.8 \
  --mtp-later-min 0.95 --mtp-prefix 0.95 --runs 1 --mtp-keep-verify --mtp-suffix \
  --out build/suffix-rust
python3 mtp_profile.py build/suffix-rust/mtp7-0-1.log --generated 128 --timing
```

[M1 Pro の UD-Q4_K_M 実測](profiles/m1-qwen4/mtp-suffix.jsonl)。対照は同じ mtp7 から履歴補完を外したもの。Python は python-code.json を使用。各 1 回、実行順に記載。全条件で [llama.cpp の同一入力](profiles/m1-qwen4/mtp-depth.jsonl) と 128 トークンのハッシュが一致した。

| 入力 | 履歴補完 | 補完採用 / 提案 | 候補モデル呼び出し | 本体呼び出し | 本体処理行 | tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Rust | 有 | 2 / 3 | 139 | 58 | 158 | 10.71 |
| Rust | 無 | — | 147 | 58 | 161 | 8.94 |
| Python | 無 | — | 125 | 61 | 139 | 13.93 |
| Python | 有 | 2 / 6 | 119 | 63 | 142 | 9.78 |

Rust の候補モデル処理は 655 → 533 ms で、生成全体の差 2336 ms の一部しか説明できない。Python では本体呼び出しが増加した。メモリ負荷の変動もあるため、安定した高速化は確認できていない。

### 実測した候補の順位から検証回数を見積もる

[UD-Q4_K_M の調査結果](profiles/m1-qwen4/survey-seven.jsonl)。M1 Pro、6スレッドで各128トークンを生成し、全3件で通常生成と出力トークン列のハッシュが一致。初回は入力処理で生成するので、残りは逐次生成で127回。各位置で候補を何個採用できるか事前に分かると仮定し、本体の最少呼び出し回数を計算した。

| 入力 | 1候補 | 2候補 | 4候補 | 7候補 | 7候補で最初の不一致だけ上位4件から選択 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust | 73 | 57 | 46 | 42 | 36 |
| Python | 77 | 66 | 56 | 53 | 48 |
| 日本語 | 79 | 72 | 64 | 63 | 52 |

最後の列は分岐の試算。候補を変更した位置で打ち切り、その先の一致は数えない。実際に分岐を実行する機能は含まない。日本語の[順位](profiles/m1-qwen4/cpu-ranks.json)を既存の同じ入力の Expert 選択記録に当てはめると、候補生成と棄却のコストをゼロと置いた論理読み出し量の削減倍率は先頭候補のみで1.873倍、上位4件で2.206倍。実効速度には換算できない。

```sh
python3 smoke_cases.py >build/key-source.json
QROX_VERIFY_DOT=1 QROX_VERIFY_ROWS=1 QROX_VERIFY_FUSED=1 QROX_MTP_VOCAB=ctxja \
python3 workload.py "$model" build/key-source.json --threads 6 --ctx 1024 --single-only \
  --limit 128 --low-memory --modes mtp7 --mtp-kv-only --mtp-survey --runs 1 --out build/survey7
python3 decode_routes.py profiles/m1-qwen4/single.routes /path/to/UD-Q4_K_M/*.gguf \
  --ranks profiles/m1-qwen4/cpu-ranks.json
```

コードでは ctxcode と code.json、python-code.json を使用。`survey.ranks` は各開始位置での確率と正解順位の組。順位0は記録範囲外。`--ranks` は順位のみの二次元配列を受け取る。出力系列が一致する記録を組み合わせること。

[同じ入力で閾値を調整して投機生成を実行した結果](profiles/m1-qwen4/mtp-cut7.jsonl)。履歴補完実験のコマンドから `--mtp-suffix` を外し、初回・以降・累積の閾値を対照 0.8/0.95/0.95、試行 0.85/0.90/0.97 に設定。各1回、実行順に記載。

| 入力 | 設定 | 候補呼び出し | 本体呼び出し | 本体処理行 | tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Rust | 対照 | 147 | 58 | 161 | 8.24 |
| Rust | 試行 | 128 | 57 | 153 | 11.24 |
| Python | 試行 | 122 | 62 | 136 | 11.28 |
| Python | 対照 | 125 | 61 | 139 | 12.15 |

全条件で通常生成と出力ハッシュが一致し、呼び出し回数と処理行数もシミュレーション通り。Rust の候補計算時間は 759 → 500 ms で、生成全体の短縮 4110 ms の一部しか説明できない。Python は遅くなり、調整に使った入力のみでの結果なので、既定値は維持した。

### 32行 × 6列の VNNI 命令を2本ずつ並べる

`kernels/dense.inc` の再配置済み Q8_0 で、入力4バイトを1回ブロードキャストし、16行ずつ異なる重みに対して `vpdpbusd` を2本続けて実行する。GCC / Clang の AVX-512 VNNI 用インラインアセンブリを使用する。6列では4ブロック先読みを併用し、長文では先読みを無効にする。重みの形式、作業領域、積和順は同じ。対象外の列数、行数、端数は既存経路に渡す。

| 比較モード | 変更する設定 | 対象 |
| --- | --- | --- |
| registers4 / registers6 | 対照 | 既存の6列先読みと長文のレジスタ版 |
| sixpair4 / sixpair6 | QROX_Q8_SIX_DUAL=dotpair | 6列のみ |
| dotpair4 / dotpair6 | QROX_Q8_PREFILL_DUAL=dotpair | 16列以上で6列ずつ処理する部分 |

```sh
python3 profile_prefill_asm.py --cxx clang++ --target x86_64-linux-gnu
gh workflow run prefill-dual.yml -f dotpair=true
python3 workload.py "$model" cases.json --threads 32 --runs 3 --six-only \
  --modes base registers4 sixpair4 dotpair4 --out build/epyc-dotpair4
```

UD-Q6_K ではモード末尾を 6 に変更する。命令数は単体関数の静的な集計で、ループの展開度に依存する。Apple Clang 21 の znver4 向け出力では、6列の ZMM と RSP を含む命令は標準配置で 2 → 0、ペア配置で 36 → 0。長文用はともに 0。

Xeon 6975P-C、GCC 13.3、2スレッドの合成測定。各ジョブで対照 → 試作 → 試作 → 対照の順に実行。6列は413行列で各9回の中央値、128列は412行列で各1回を取り、条件ごとに平均した。

| 実装 | 6列 対照 → 試作 (ms) | 128列 対照 → 試作 (ms) |
| --- | ---: | ---: |
| [初回](profiles/dotpair-52189799157.txt) | 80.13 → 88.70 | 560.74 → 1088.25 |
| [GCC で内側を8回展開](profiles/dotpair-52190409527.txt) | 79.07 → 80.86 | 571.30 → 586.21 |

GCC の長文用単体関数では標準配置の ZMM と RSP を含む命令が試作の展開前46か所から展開後12か所に減った。既存版は0か所。展開後も6列で2.27%、128列で2.61%遅いため既定値は維持。両ジョブで対照と試作は端数を含む両配置のテスト、6列を含む出力 44,812,544 バイト、128列の出力 692,289,536 バイトで一致。標準 ggml との最大絶対差は6列・128列とも 0.000106812。EPYC 実機やモデル全体の速度は未測定。

### Q6_K の補正項と倍率の展開を入力列間で共有する実験

`QROX_Q6_FACTORS=1 QROX_Q6_SHARED=1` で、2列以上をまとめる際に符号付きスケールを先に −32 倍し、2行分の浮動小数点倍率を一度だけ展開する。重み形式は同一で追加の重みバッファは 0 バイト。単列は従来の経路を使う。AMD で遅くなったため既定では無効。

合成 Expert グラフ、2スレッド、対照 → 試作 → 試作 → 対照の各中央値を条件別に平均。B1 はランダムな選択、B6 は six.routes、B128 と B512 は ledger.routes の選択を再生。重みと入力値は合成。表は各形式の行列数で重み付けした Expert 処理時間（ms）。出力層や Attention は含まない。対照は既存の qrox。

| CPU | 列数 | UD-Q4_K_M 対照 → 試作 | UD-Q6_K 対照 → 試作 |
| --- | ---: | ---: | ---: |
| EPYC 9V45 | 1 | 16.59 → 15.86 | 18.57 → 18.88 |
| EPYC 9V45 | 6 | 48.86 → 50.46 | 57.15 → 70.37 |
| EPYC 9V45 | 128 | 704.81 → 716.18 | 776.85 → 907.91 |
| EPYC 9V45 | 512 | 2177.64 → 2204.34 | 2312.42 → 2511.65 |
| Xeon 8573C | 1 | 33.02 → 32.95 | 41.11 → 41.01 |
| Xeon 8573C | 6 | 99.22 → 99.69 | 112.42 → 112.48 |
| Xeon 8573C | 128 | 1349.80 → 1349.16 | 1481.25 → 1476.33 |
| Xeon 8573C | 512 | 4494.10 → 4487.27 | 4499.36 → 4433.16 |

[EPYC の記録](profiles/shared6-52191380001.txt) は全出力のバイト一致を検査。[Xeon の記録](profiles/shared6-52191250942.txt) は Q6_K の最大絶対誤差 0。B1 の差は測定の揺れ。EPYC の B6 で Q6_K down は 454.7 → 650.3 µs、gate/up は 384.0 → 483.0 µs。対象外の時間を対照値に固定すると、Q4 での増分は down 8 行列で 1.56 ms、Q6 では down 40 行列と gate/up 48 行列で 12.58 ms。

```sh
./build.sh --verify-only
./profile-combined.sh 2 208 shared6
# 実モデルの比較にはサーバーを含む通常ビルドを使う
./build.sh
python3 workload.py "$model" cases.json --threads 32 --runs 3 \
  --modes base epyc4 shared4 --out build/epyc-shared4
```

UD-Q6_K では epyc6 と shared6 を指定する。

### 入力と回答候補を同時に照合する6件用ランナー

`fused-six.cpp` は6文書を独立した系列として扱う。入力末尾から回答候補の末尾までの各位置でモデルの最大ロジットのトークンを調べ、全候補と生成終了が一致したときだけ採用する。候補を作れない場合や不一致の場合は、投機実行の状態を破棄して該当系列だけを最初から貪欲生成する（最大128トークン）。`--pad` は全系列の最後の照合位置より後ろを、各系列の入力末尾のトークンで埋める。因果マスクを維持し、追加位置の出力を使わない。幅がそろわないときの小さなグラフを省ける。

候補は台帳の一意な行と指定された正規表現、出力テンプレートから作る。期待値は採点だけに使う。既定は全文入力。`--key-lookup` はキーで1行に絞れる独立レコードに限定する。モデルの全出力を計算するため、候補が長いとロジット用のメモリが増える。通常のサーバー、単独生成、自由記述の高速化には使っていない。

```sh
./build.sh
./build-fused.sh
python3 smoke_cases.py >build/key-source.json
export QROX_TRACE=types QROX_PLE_CACHE=1 QROX_PLE_REUSE=1 QROX_QSA_ALL=1
python3 fused_six.py "$model" build/key-source.json --ubatch 1152 --pad --runs 2
python3 fused_six.py "$model" build/key-source.json --ubatch 1152 --key-lookup --compare-padding
python3 fused_six.py "$model" build/key-source.json --ubatch 1152 --key-lookup --pad --test-rejection
```

[M1 Pro 32 GB、UD-Q4_K_M、6スレッド、合成台帳の測定記録](profiles/m1-qwen4/fused-six.jsonl)。モデルのロードを除外。各行は同一プロセスで実行した順に記載。初回はページ読み込みの影響を含み得る。`prep_seconds` が null の箇所は事前に入力と候補を作り、C++ 側の JSON 読み込み以降を計測。他は検索と候補作成も合計に含めた。全文一致は [llama.cpp の全文処理](profiles/m1-qwen4/history-direct.jsonl) と比較した SHA-256 の一致件数。

| 入力 | 履歴下限 | ubatch | 末尾合わせ | 秒 | 再生成件数 | 抽出 | 全文一致 |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| 819 → 5041 | 50% | 2048 | 無 | 37.99 / 90.93 | 1 / 0 | 30/30 | 6/6 |
| 819 | 60% | 1024 | 無 | 42.16 / 25.97 | 2 / 2 | 30/30 | 4/6 |
| 819 | 無 | 1152 | 無 / 有 / 有 / 無 | 38.91 / 22.41 / 20.80 / 23.59 | 0 | 30/30 | 6/6 |
| 819、先頭の候補を意図的に破損 | 無 | 1152 | 有 | 25.48 | 1 | 30/30 | 6/6 |
| 5041 | 無 | 1152 | 有 | 120.03 / 109.49 | 0 | 30/30 | 6/6 |

[演算別の累積時間（µs）](profiles/m1-qwen4/fused-ops.json)。pad は検索後の4試行（各3、1、1、3グラフ）、full は全文2試行（各5グラフ）。検索後の末尾合わせで18トークン増え、追加グラフが2個減った。追加グラフの実測は合計0.26〜0.66秒で、初回を含む速度差の全てを説明できない。全文では122トークン増え、2回目のゲート・アップに24.21秒、ダウンに19.34秒、Q8_ で始まる演算に30.65秒、MM_bf16_2048x8192 に13.17秒を使った。候補が全て採用されても既存の履歴下限50%と hint48 の83.70秒には届かなかった。既定設定は変更していない。

### 長文6件での BF16 投影の再利用

通常の CPU 経路で `QROX_PLE_REUSE=1` の対象を4096列まで拡張した。最大の追加作業領域は32 MiBと約48 KiB。再配置する BF16 カーネルと Q8 の上限は変更していない。`QROX_FUSED_POOL=1` は fused-six で6件ごとに新しいスレッドプールを作る。`QROX_PLE_CACHE=1` で同じ6件内のマイクロバッチをまたいで投影を再利用できる。CPU バックエンドが次のグラフで古いプールを参照するため、前のプールは次の初回処理完了またはコンテキスト破棄まで保持する。キャッシュは1組56 MiB、切り替え中は最大112 MiB。次の6件の計算に前のキャッシュは使わない。

[実測と回答ハッシュ](profiles/m1-qwen4/wide-ple.jsonl)。M1 Pro、6スレッド、実モデル UD-Q4_K_M、smoke_cases.py の合成台帳6件、全文5041トークン。各設定でモデルをロード後に2回実行。表の演算時間は2回目の合計秒数。全試行で候補291トークンと終了を確認し、再生成0件、30/30正解、[llama.cpp の出力](profiles/m1-qwen4/history-direct.jsonl)と6件のハッシュが一致した。

| 設定 | 初回 秒 | 2回目 秒 | BF16 key + value | Expert gate + up | Expert down | Q8 |
|---|---:|---:|---:|---:|---:|---:|
| 変更前 1152 pad | 120.03 | 109.49 | 16.46 | 24.21 | 19.34 | 30.65 |
| 変更後 1152 pad | 109.22 | 89.62 | 4.32 | 20.51 | 17.52 | 28.87 |
| 変更後 2048 履歴50% | 88.29 | 70.56 | 4.22 | 11.27 | 8.96 | 28.68 |

1152 pad では各投影で5454列中1276列を計算した。2回目の約20秒の短縮のうち投影の短縮は約12秒。他の演算の変動も含む。2048 は末尾合わせを外し、Expert 選択を近似するため他の入力で正解率が変わり得る。過去の llama.cpp 132.95秒は1回のみの測定。初回同士で約1.51倍、今回の最短との比較で約1.88倍。EC2 の速度や一般の生成性能を示す値ではない。

```sh
export QROX_TRACE=types QROX_PLE_CACHE=1 QROX_PLE_REUSE=1 QROX_QSA_ALL=1 QROX_FUSED_POOL=1
python3 fused_six.py "$model" build/key-source.json --ubatch 1152 --pad --runs 2
QROX_PROMPT_HISTORY=1 QROX_HISTORY_MASS=50 python3 fused_six.py "$model" build/key-source.json --ubatch 2048 --runs 2
```

[合成テストのログ](https://github.com/bokuweb/qrox/actions/runs/52193687121)では Xeon 6975P-C の6スレッドで 2048×8192 の投影が1152列（330種類）で210.94→68.60 ms、2046列（350種類）で371.40→80.04 ms。1025列がすべて異なる場合と4096列が2049種類の場合も含め、4ケースで出力がバイト単位で一致した。各1回のカーネル測定。

### EPYC での全文6件の候補検証と長文 Q8

`fused_six.py` の既定は省メモリ用で、重みの再配置を使わない。`--epyc registers4`（UD-Q4_K_M）と `--epyc registers6`（UD-Q6_K）は AVX-512 VNNI がある CPU で追加の重みバッファを使う。通常の workload.py と同じ再配置設定、6件内のスレッドプール共有、PLE キャッシュ、QSA 全層を指定する。このモードでは親プロセスの QROX_ 設定を引き継がない。既存ログの上書きを避けるため新しいログ名を指定する。

```sh
./build.sh
./build-fused.sh
python3 smoke_cases.py >build/key-source.json
python3 fused_six.py "$model4" build/key-source.json --threads 32 --ubatch 2048 --runs 3 \
  --epyc registers4 --epyc-log build/q4-fused.log
python3 fused_six.py "$model6" build/key-source.json --threads 32 --ubatch 2048 --runs 3 \
  --epyc registers6 --epyc-log build/q6-fused.log
```

初回のログから Q8、Q6、Q5 の再配置と Q4・IQ4 の有無を検査する。出力 JSON の packed は型別の再配置数、peak_rss_kib は Linux で起動時からの最大常駐メモリ。時間にはモデル読み込みと再配置を含めない。`--history50` で前節の近似を有効にできる。これらの実モデル測定は EPYC では未実施。

`--l2` は QROX_Q8_L2=1 を指定し、32行×6列のレジスタ版で入力を最大384 KiBずつ処理する。入力幅に応じて端数を別処理し、出力ごとの積和順を保つ。初回に QROX_Q8_WINDOW の実行記録がなければ失敗とする。

[AMD EPYC 9V74 の合成試験](https://github.com/bokuweb/qrox/actions/runs/52194884505)と[行列別の記録](profiles/q8-l2-52194884505.txt)。2スレッドで出力層を除く Q8 の9形状を各1個ずつ測定。各行列でウォームアップ後3回計測し、各回の9行列の合計の中央値を使用。通常配置の再配置版（QROX_Q8_PAIR=0）で分割なし、あり、あり、なしの順に実行し、各条件の2回を平均した。比較元の ggml は分割なしと同じ試行の未再配置 Q8。

| 入力列数 | ggml ms | 再配置 ms | 再配置と分割 ms |
|---:|---:|---:|---:|
| 1152 | 607.36 | 196.69 | 196.56 |
| 1194 | 632.42 | 203.82 | 203.52 |
| 2046 | 1088.60 | 350.11 | 349.87 |
| 2047（端数） | 1088.05 | 351.06 | 350.27 |

4幅合計の出力872,098,160バイトが分割前後で両配置とも一致した。2046列で元の ggml との最大絶対差は0.000106812。分割の効果は0.23%以下で、QROX_Q8_PAIR=1 では遅くなったため既定は無効。約3.1倍は再配置済み Q8 と通常の ggml の演算比較。層ごとの出現回数、Expert、生成、入出力依存を含むモデル全体の倍率には換算できない。

JSON Schema などの文法制約がある場合は、サーバー起動時に `QROX_GRAMMAR_ASCII=1` で先頭文字の検査を試せる。既定は無効。[縮小モデルでの比較と回帰テスト](profiles/nano.md#json-schema-の先頭文字による絞り込み)。
