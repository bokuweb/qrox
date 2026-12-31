# Qwen4 の短い投機検証での語彙射影

Rust の単独生成で、検証する位置が2〜4個のときに残りの語彙スコア計算を省く。棄却時の補正用スコアは残す。llama-server の8並列には適用されない。

AVX-512 VNNI、VL、F16C、FMA を有効にしたビルドでは、検証プローブを指定せず、6位置のパネルも使わない場合にこの短縮を既定で有効にする。DFlash2 の候補数調整自体は従来通り任意。次の設定で短縮の無効と有効を交互に比較できる。QROX_DRAFT_TRACE=1 で幅別の呼び出し回数と累計時間（混合・量子化込み）を確認できる。

```sh
export QROX_GROUPED=1 QROX_TILED_HEAD=1 QROX_HEAD_PANEL6=0
export QROX_DRAFT_TRIM=1 QROX_DRAFT_HEAD_COLUMNS=0,1
export QROX_DRAFT_TRACE=1
```

PR #1 の MTP と組み合わせる場合も、検証側の短い射影を比較する際は QROX_HEAD_COARSE=0 とする。MTP のドラフト生成側には効かない。実行時の2〜4位置を対象とし、5位置のカーネルは合成比較に含めた。各幅の発生頻度と、同じプロンプトでの出力トークン列の一致を別途確認する。

## 合成ベンチ

```sh
export RUSTFLAGS="-C target-cpu=native"
cargo test --release --locked --bin qrox trimmed_head_matches_six
cargo test --release --locked --bin qrox profile_trimmed_head -- --ignored --nocapture
```

4スレッドで Q8_0 の 248320 行 × 2048 列を走査する。各回で入力を更新し、14方式の順番を巡回する。準備4回を除く14回の中央値を記録する。全方式で6位置の参照結果と各位置の選択トークン ID を照合する。515行のテストで端数も検査する。

[EPYC 9V74 の実行ログ](https://github.com/bokuweb/qrox/actions/runs/52867173113/attempts/4)。3実行の中央値、単位は µs。6位置は通常 35976、入力をパックした場合 27910。

| 位置数 | 通常 | 2行共有 | 3行共有 | パックした6位置 / 通常 |
|---|---:|---:|---:|---:|
| 2 | 14866 | 23857 | 20455 | 1.88倍 |
| 3 | 19715 | 28150 | 22980 | 1.42倍 |
| 4 | 24507 | 29769 | 26032 | 1.14倍 |
| 5 | 30268 | 32360 | 29275 | 0.92倍 |

行共有は2〜4位置で遅く、5位置でもパックした6位置に負けたためテストだけに残した。生成全体の速度、採択率、Agent の精度は未測定。
