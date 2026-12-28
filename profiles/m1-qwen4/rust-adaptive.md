# 単独生成の先読み幅を残りの出力長と候補数に合わせる

`QROX_DRAFT_ADAPTIVE=1` は Rust の `--generate` 用の試験設定。履歴などから得た候補を5個ずつ連結し、候補数に1を足した数と残り出力長の両方に収まる最大の幅（6、12、18、24、30、36）を使う。候補が途中で尽きた場合も完成した6位置単位の部分を使える。6系列の実行には適用しない。

Attention は6位置ずつ因果順に計算する。グループ処理では層ごとに全位置の Expert 選択をまとめ、語彙行列も同じ範囲で共有する。各位置で全語彙を採点して greedy と照合し、最初に外れた場合はその位置のモデル出力までを確定する。幅12以上で外れたら、そのリクエストの残りは従来の短い検証に戻る。最大幅と投影の保存容量の上限は従来の36位置と同じ。

## 実重みでの短い合成入力

M1 Pro、4スレッド、Qwen4-35B-A3B UD-Q4_K_M。[数字列12トークン](lookup-cycle.ids) から34トークンを生成。先頭1個を除く33個の生成速度。従来は残りが36未満なので幅6で5回、変更後は幅30で1回検証する。各設定で初回を除き ABBA BAAB 順、各4回の中央値。CPU はプロセスの生成区間の合計 CPU 時間。完了には入力処理を含む。

|重み共有の追加設定|幅|生成 tok/s|CPU ms|出力層 ms|完了 ms|
|---|---:|---:|---:|---:|---:|
|なし|6|31.32|3075.68|86.35|1394.13|
|なし|30|30.45|3032.42|95.61|1443.92|
|Q45 と IQ4|6|20.99|3250.97|123.10|2121.55|
|Q45 と IQ4|30|24.96|3007.98|113.75|1858.04|

全18回とも34個の出力IDは[生成記録](replay/lookup-cycle.ids)の先頭34個と一致した。追加設定なしでは生成速度が2.8%低下。追加設定ありでは18.9%上昇したが幅6で16.84〜26.90 tok/sとばらつきが大きい。追加設定の有無は別プロセスで、実行時負荷も異なる。最速の中央値は従来幅であり、既定は変更しない。長文抽出、AMD、llama.cpp 比は測定していない。

```sh
RUSTFLAGS='-C target-cpu=native' cargo build --release --locked --bin qrox
for share in 0 1; do
  QROX_SHARE_Q45=$share QROX_SHARE_IQ4=$share QROX_THREADS=4,4,4,4,4,4,4,4,4 \
  QROX_LOOKUP=1 QROX_DRAFT36=1 QROX_DRAFT_ADAPTIVE=0,0,1,1,0,1,0,0,1 \
  QROX_PREDICT=34 target/release/qrox "$QROX_FIRST_SHARD" --generate profiles/m1-qwen4/lookup-cycle.ids
done
```

## 棄却を伴う実モデル測定

[小包番号](parcel.ids) 97入力、24生成。通常生成と可変幅で24個の出力がすべて一致。可変幅は17個を提案し、最初から外れて1位置を復元した（13.22 ms）。生成区間は通常5.35秒、可変幅9.18秒。各1回のみ。復元時間が短くても外れた候補に対する推論の費用が残る。

```sh
QROX_THREADS=4,4 QROX_DRAFT_ADAPTIVE=0,1 QROX_PREDICT=24 \
  target/release/qrox "$QROX_FIRST_SHARD" --generate profiles/m1-qwen4/parcel.ids
```
