# 240位置の入力処理

Rust の `--generate` で `QROX_GROUPED=1 QROX_PREFILL240=1` を指定すると、単独または共有接頭辞は最大240トークン、独立した6系列は各40トークンをまとめる。120位置指定より優先する。残りは120、30、6位置、単独の順で処理する。生成時の検証幅は変えない。

重みは複製しない。120位置と比べ、1回の FFN で Expert 出力バッファは7.5から15 MiB、残差と埋め込みの合計は約4.69から9.38 MiBに増える。これらは配列の容量で、プロセス全体のピーク RSS は未計測。

## 実モデルで記録した経路

[合成台帳の Expert 選択](m1-qwen4/ledger.routes) を39層それぞれ512位置に区切った。各タイル内で Expert ごとの入力数を n とし、6入力ずつ処理するときの走査回数を ceil(n/6) の総和で見積もった。gate、up、down の各行列につき以下の回数になる。CPU キャッシュを考慮した DRAM 転送量の実測値ではない。

| 最大位置数 | Expert グループ数 | 6入力ごとの推定走査回数 |
|---:|---:|---:|
| 6 | 96985 | 96985 |
| 30 | 48931 | 57359 |
| 120 | 21781 | 38701 |
| 240 | 14626 | 34536 |

## FFN 単体

4ワーカーで相関のある合成入力240位置を処理し、実行順を回転させて6回のウォームアップ後に18回の中央2値のうち大きい方を記録。全491,520要素について毎回有限値とビット一致を検査。単位は ms。

| M1 Pro の gate/up、down | 6 | 30 | 120 | 240 |
|---|---:|---:|---:|---:|
| 合成 IQ4_XS、Q5_K | 53.043 | 43.039 | 39.131 | 37.654 |
| 合成 Q4_K、Q6_K | 55.132 | 45.913 | 42.199 | 41.914 |
| 合成 Q5_K、Q6_K | 62.630 | 48.959 | 43.372 | 42.665 |
| 合成 Q6_K、Q6_K | 70.035 | 54.422 | 49.795 | 48.957 |
| UD-Q4_K_M 第0層 IQ4_XS、Q5_K | 54.108 | 42.994 | 39.884 | 39.994 |

第0層の実重みでは120位置とほぼ同じで、メモリ使用量も増えるため既定では無効。実モデルの全層での処理時間や生成速度はこの表から推定できない。

GitHub Actions の EPYC 7763 では AVX-512 VNNI がなく、[初回計測](https://github.com/bokuweb/qrox/actions/runs/52293703950) は5分でタイムアウトした。[再試行](https://github.com/bokuweb/qrox/actions/runs/52294644993) では CPU 判定により計測をスキップ。c7a.8xlarge での結果は未取得。

## 再現と一致確認

`QROX_FIRST_SHARD` に UD-Q4_K_M の第1ファイルを指定する。第0層と第3層で単独入力、6系列各40位置とその次の1位置を逐次実行と比較し、残差が一致した。6件の長文を最後まで生成する試験は含まない。

```sh
QROX_PROFILE_WIDTH=1 cargo test --locked --release --bin qrox profile_full_ffn -- --ignored --nocapture
QROX_PROFILE_WIDTH=1 cargo test --locked --release --bin qrox profile_real_ffn -- --ignored --nocapture
cargo test --locked --release --bin qrox prefill_preserves_residuals -- --ignored
```

## 最後の入力ブロックをまとめる実験

`QROX_PREFILL_TAIL=1` は `QROX_PREFILL120=1` または `QROX_PREFILL240=1` と併用する。グループ実行時、7位置以上の端数を層ごとに1回の FFN にまとめる。例えば956位置を240ずつ処理した場合、最後の236位置は従来の120、30×3、6×4、1×2の10回から1回になる。Attention と GDN は従来通り6位置ずつ処理し、単独系列の残り1〜5位置は順次更新する。ダミー入力は追加しない。6系列の場合は6の倍数でまとめる。生成時の検証幅は変わらない。Expert 出力領域は236位置で14.75 MiB、上限は240位置と同じ15 MiB。

### 全40層の測定

M1 Pro、4スレッド、UD-Q4_K_M で最後の236位置に相当する合成入力を**独立したプロンプト**として処理した。956位置の先行文脈は含まない。2トークンの出力 ID は全4回で一致した。最終層では最後の位置だけに FFN を適用するため、従来は39×10+1回、変更後は39×1+1回となる。

| 順 | 端数一括 | FFN 回数 | 入力 FFN 秒 | 初回応答 秒 | 入力 FFN の major faults |
|---|---|---:|---:|---:|---:|
| 1 | 無効 | 391 | 21.04 | 27.32 | 651522 |
| 2 | 有効 | 40 | 20.85 | 25.18 | 653310 |
| 3 | 有効 | 40 | 21.97 | 27.07 | 652833 |
| 4 | 無効 | 391 | 20.59 | 25.39 | 651167 |

初回応答は平均26.35 → 26.13秒、入力 FFN は20.82 → 21.41秒。ページフォルトも減っておらず、全体の改善は確認できなかった。既定では無効。AMD、長文6件の完了時間、llama.cpp との比較は含まない。

```sh
mkdir -p build
python3 -c 'print(" ".join((open("profiles/m1-qwen4/variable.ids").read().split()*10)[-236:]))' >build/tail236.ids
export RUSTFLAGS="-C target-cpu=native"
cargo build --locked --release --bin qrox
QROX_PREFILL240=1 QROX_PREFILL_TAIL=0,1,1,0 QROX_FFN_FAULTS=1 \
  QROX_THREADS=4,4,4,4 QROX_PREDICT=2 target/release/qrox "$QROX_FIRST_SHARD" --generate build/tail236.ids
```

### 第0層の比較

実重みと合成した中間入力で旧分割と一括を交互に実行し、最初の2組を除く各12回の中央値を示す。全14組で FFN 出力の全要素が有限かつビット一致した。右列の設定は Q4/Q5・IQ4 の重み共有、Expert の負荷分散、可逆なルーター圧縮を併用。設定間では実行時の負荷も変わるため、各列内で比較する。

| 位置数 | 追加設定なし 旧 → 一括 ms | 共有等あり 旧 → 一括 ms |
|---:|---:|---:|
| 7 | 1.84 → 1.93 | 3.89 → 3.29 |
| 41 | 9.74 → 9.96 | 14.52 → 10.92 |
| 54 | 12.54 → 13.20 | 15.33 → 10.00 |
| 119 | 27.84 → 32.11 | 25.45 → 19.73 |
| 236 | 56.89 → 66.18 | 44.28 → 37.47 |

236位置で14組分の Expert グループ数は10,318 → 3,277。グループ内で重みを複数回読むことがあり、この数はメモリ転送量を表さない。別の実重みテストで第0層の GDN と第3層の QSA を逐次実行と比較し、単独と6系列の残差、単独の先読み用入力と次の1位置の残差が一致した。

```sh
cargo test --locked --release --bin qrox prefill_preserves_residuals -- --ignored --nocapture
cargo test --locked --release --bin qrox profile_prompt_tail -- --ignored --nocapture
QROX_PROFILE_WIDTH=1 cargo test --locked --release --bin qrox profile_prompt_tail -- --ignored --nocapture
```

### 共有等を併用した全40層の再測定

上記の全40層のコマンドに `QROX_SHARE_Q45=1 QROX_SHARE_IQ4=1 QROX_EXPERT_SPREAD=1 QROX_ROUTER_BF16=1` を追加した。全40層でルーターを圧縮できた。旧、一括、一括、旧の順に初回応答は25.58、26.57、27.27、25.60秒。平均25.59 → 26.92秒で約5.2%遅く、入力 FFN も平均20.93 → 21.78秒。入力 FFN の major faults は順に635365、651166、651166、650324回。追加設定なしの4回を含めて全8回で2個の生成 ID は一致した。単層で得られた短縮を全体に外挿できない。
