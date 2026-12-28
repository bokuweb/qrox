# 単独生成で5個未満の転記候補を拾う

Rust の `--generate` に `QROX_DRAFT_ADAPTIVE=1 QROX_DRAFT_OVERLAP=1` を指定する。既定は無効。追加のモデルや重みの複製は不要。

候補検索は5個単位、検証は本体が決める最後の1個を含め6位置単位で行う。例えば候補が10個揃い、次の5個が見つからない場合、従来は最初の5個だけを検証に使っていた。ここで4個戻って再検索し、先頭4個が既知の候補と一致すれば、末尾の1個を足して11候補をまとめて検証できる。15、20、25個で止まった場合も同様に2、3、4個を補える。再検索は一度だけで、確定済みの履歴は変更しない。`draft_overlap_fills` は補完に成功した回数で、本体が採用した候補数は `accepted` に出る。

## 再現手順

M1 Pro、4スレッド、Qwen4-35B-A3B UD-Q4_K_M 実重み、公開の合成転記例。各入力で最初の無効・有効をウォームアップとし、続く ABBA と BAAB の各条件4回の中央値を比較する。

```sh
mkdir -p build
unset QROX_DFLASH
for end in 39 46; do
  count=19
  if [ "$end" = 46 ]; then count=25; fi
  awk -v stop="$end" 'NR==1{for(i=1;i<=NF;i++) if(i<=stop||i>=82) printf "%s%s",$i,(i==NF?"\n":" ");exit}' \
    profiles/m1-qwen4/parcel6.ids >build/over.ids
  QROX_THREADS=4,4,4,4,4,4,4,4,4,4 QROX_PREDICT="$count" QROX_MMAP_Q8=1 \
  QROX_TEMPLATE_ONLY=1 QROX_EXAMPLE=1 QROX_DRAFT_ADAPTIVE=1 \
  QROX_DRAFT_OVERLAP=0,1,0,1,1,0,1,0,0,1 \
  target/release/qrox "$QROX_FIRST_SHARD" --generate build/over.ids >"build/over-$end.log"
done
```

## 結果

62入力では無効側に major fault が偏ったため、有効と無効の順序を反転した `QROX_DRAFT_OVERLAP=1,0,1,0,0,1,0,1,1,0` でも繰り返した。時間は ms、左が無効、右が有効。生成は最初の1個を除く。CPU 時間は生成中のスレッドの合計。

| 入力 → 出力 | 生成 | 入力込み | CPU 時間 | 生成中の major fault |
|---|---:|---:|---:|---:|
| 55 → 19 | 702 → 766 | 2,177 → 2,491 | 2,145 → 2,303 | 27 → 622 |
| 62 → 25 | 1,131 → 722 | 4,713 → 2,611 | 2,537 → 2,190 | 12,304 → 106 |
| 62 → 25 逆順 | 731 → 706 | 2,450 → 2,314 | 2,238 → 2,138 | 8 → 4.5 |

両入力とも検証回数は2回から1回になった。検証した位置数はそれぞれ12、24のままで、採用候補は10→11、22→23。ウォームアップを含む全30回で各入力の出力 ID 列は一致した。掲載したログ指標の process_peak_mib はプロセス開始からの最高値で、条件ごとの中央値の差は最大約5 MiB。各実行の追加メモリ量は分離できない。

62入力の短縮率は36.2%から逆順で3.4%まで縮んだ。55入力では9.1%遅くなった。検証回数が半減しても重みを適用する位置数は変わらず、一定の高速化は確認できない。いずれも qrox 内での比較で、EPYC、長文6件、llama.cpp との比較には使えない。
