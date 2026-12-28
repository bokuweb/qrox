# 単独生成時の残差混合を高速化する実験

Rust の単独生成で Attention と FFN の直前に 4 本の残差を混合する。40 層で計 80 回、語彙射影の前にも 1 回実行する。[M1 Pro の単独生成](m1-qwen4/rust-qsa-values.md) の 956 入力・906 出力の記録では、初回出力後の 59.47 秒中、各層での混合が 9.64 秒（GDN 7.26 秒、QSA 2.38 秒）だった。この割合は EPYC では未確認。

- `QROX_MIX_STREAMS=1` で、4 本の RMS 正規化と Q8 量子化をストリームごとに分担する。各ストリーム内の加算順を維持する。
- `QROX_HC16=1` で、上記と `QROX_FUSE_GATE=1` を有効にし、幅 8192 と 256 の Q8_0 行列を 16 行ずつ再配置する。AVX-512 VNNI 対応ビルドの単独生成用。入力の符号補正を各行に使い回し、2 行を 1 組にして内積を計算する。追加の注入係数 4 行は元のレイアウトで計算する。
- 既定ではどちらも無効。6 位置一括処理には既存の経路を使う。`QROX_HC16` だけを指定すると再配置後も元の重みを保持するため、1 組あたり 4.25 MiB、81 組で 344.25 MiB 増える。一度確保すると同じプロセス内では再利用する。

## 比較方法

Attention 前の残差混合 1 回。生成した入力を毎回変更し、各方式の順序を循環させた。8 回の準備後、160 回ずつの中央値。正規化から混合結果・注入係数の計算までを含み、初回再配置は含まない。結果が有限かつ全方式でビット一致することを調べた。単位は µs。各列は左の方式に変更を追加したもの。

| CPU と重み | スレッド | 従来 | ゲート統合 | 4 本並列 | 16 行再配置 |
|---|---:|---:|---:|---:|---:|
| M1 Pro・第 0 層 UD-Q4_K_M | 2 | 121.33 | 120.69 | 121.40 | — |
| M1 Pro・第 0 層 UD-Q4_K_M | 4 | 122.40 | 121.63 | 122.46 | — |
| M1 Pro・第 0 層 UD-Q4_K_M | 8 | 184.46 | 164.54 | 181.13 | — |
| EPYC 9V74・合成 | 2 | 97.11 | 86.27 | 81.26 | 63.25 |
| EPYC 9V74・合成 | 4 | 120.07 | 96.59 | 86.87 | 64.66 |
| EPYC 9V74・合成 | 8 | 133.70 | 101.56 | 99.24 | 83.89 |

[EPYC 9V74 のログ](https://github.com/bokuweb/qrox/actions/runs/52253987603) では、2 スレッドで 1 組の再配置に 408 µs を要した。4 スレッドで従来版に対して 1.86 倍、ゲート統合と並列化を適用済みの版に対して 1.34 倍。M1 Pro では正規化の並列化による一貫した改善は見られなかった。

## 81 組を順に処理する比較

1 組を繰り返すと重みがキャッシュに残りやすい。そこで同じ合成重みを別領域に 81 組用意し、80 組は 260 行、最後だけ 256 行の下向き射影で測る。各組には異なる入力を渡す。4 ワーカーで 3 回の準備後、各方式 18 回の中央値。出力と注入係数の全要素が有限でビット一致することを確認する。

| CPU と実行ログ | 従来 ms | ゲート統合と 4 本並列 ms | さらに 16 行再配置 ms | 従来比 | 再配置の効果 | 初回再配置 ms |
|---|---:|---:|---:|---:|---:|---:|
| [Xeon 6975P-C](https://github.com/bokuweb/qrox/actions/runs/52254241393) | 18.8605 | 16.814 | 14.615 | 1.29 倍 | 1.15 倍 | 68 |
| [Xeon 6975P-C 再測定](https://github.com/bokuweb/qrox/actions/runs/52254528381) | 19.2645 | 17.342 | 14.4725 | 1.33 倍 | 1.20 倍 | 69 |
| [Xeon 6975P-C 3 回目](https://github.com/bokuweb/qrox/actions/runs/52254748019) | 18.5325 | 16.4905 | 14.0605 | 1.32 倍 | 1.17 倍 | 65 |

各行とも GitHub Actions の合成測定で、初回再配置は計測区間外。Attention 本体、Expert、語彙射影などを含まないため、表の倍率から c7a.8xlarge の生成速度や長文 6 件の所要時間は算出できない。

## 再現手順

AVX-512 VNNI 対応機で次を実行する。合成測定では `QROX_FIRST_SHARD` を設定しない。

```sh
export RUSTFLAGS='-C target-cpu=native'
env -u QROX_FIRST_SHARD cargo test --release --locked --bin qrox -- profile_hc16 --ignored --nocapture --test-threads=1
```

実重みを使う場合は `QROX_FIRST_SHARD` に先頭の GGUF ファイルを指定する。第 0 層の比較には合成入力を使う。全体の比較には同じモデルの残りの分割ファイルと、入力トークン ID 列を保存した `prompt.ids` が必要。

```sh
export QROX_FIRST_SHARD
cargo test --release --locked --bin qrox -- linear::profile_hc16 --exact --ignored --nocapture
cargo build --release --locked
QROX_THREADS=4,4 QROX_HC16=0,1 QROX_PREDICT=906 target/release/qrox "$QROX_FIRST_SHARD" --generate prompt.ids
```

## 6位置の残差混合

`QROX_HC_PANEL6=1` は AVX-512 VNNI ビルドで6位置分を一緒に処理する実験。6並列生成のほか、単独リクエストの入力処理や一括検証でも6位置の混合処理が対象になる。既定は無効。単独生成用の `QROX_HC16` とは独立に指定できる。各層の Attention と FFN の直前に使う計80組の重みを再配置するため、追加メモリは計算上340 MiB。両設定を併用すると再配置済みの重みを共有し、元の重みを解放できる。

- 下向き射影では入力8192要素を32要素単位で量子化し、16ブロックずつ処理する。出力8行と入力3位置をまとめ、4行の注入係数だけ既存の計算を使う。
- 上向き射影では256要素を8ブロックまとめて計算し、64行ごとに sigmoid と残差の重み付き和を計算する。`QROX_FUSE_GATE6=1` が自動で有効になる。
- `profile_hc6` は4スレッド、1回ごとに異なる入力で実行順を循環。8回の準備後に各100回計測。正規化と量子化を含む混合全体の中央値を比較し、全6位置の出力と注入係数の有限性とビット一致を確認する。事前の重み再配置は計測外。

```sh
RUSTFLAGS="-C target-cpu=native" cargo test --release --locked --bin qrox -- linear::profile_hc6 --exact --ignored --nocapture
QROX_THREADS=4,4,4 QROX_MIX_PARALLEL=1 QROX_FUSE_GATE6=0,1,1 QROX_HC_PANEL6=0,0,1 QROX_PREDICT=906 target/release/qrox "$QROX_FIRST_SHARD" --generate6 prompts.ids
```

### 合成重みによる部分測定

単位は µs。入力パックは従来の6位置向けQ8カーネルでの設定。新方式は常に独自に入力をパックするため、同じ処理を2回測ったことになる。

| CPU | 従来の入力パック | 通常 | ゲート融合 | 16行再配置＋ゲート融合 |
|---|---|---:|---:|---:|
| [EPYC 7763](https://github.com/bokuweb/qrox/actions/runs/52333016293) | 有 | 5985.0 | 5814.8 | AVX-512非対応 |
| [Xeon 8573C](https://github.com/bokuweb/qrox/actions/runs/52333261626) | 無 | 783.3 | 748.1 | 562.8 |
| Xeon 8573C | 有 | 682.1 | 621.9 | 537.0 |
| [EPYC 9V45](https://github.com/bokuweb/qrox/actions/runs/52333553371) | 無 | 452.7 | 399.9 | 212.0 |
| EPYC 9V45 | 有 | 335.5 | 293.5 | 205.2 |

EPYC 9V45 の入力パック有では従来のゲート融合比で1.43倍、通常比で1.64倍。全方式の出力がビット一致した。単一の重みを繰り返し使った場合で、全層を通過するときのメモリ帯域や32コアでの同期コストは含まない。単独生成の1位置処理や、実モデルでの6件の完了時間への効果は未測定。

## 1位置と6位置の重みを共用する場合

`QROX_HC16=1 QROX_HC_PANEL6=1` で、6並列時の末尾1件を含め、両方の幅で同じパネルを使う。各層で再配置した直後に元の射影行列を解放し、下向き射影の注入係数4行だけを保持する。出力層の混合には注入係数がない。単一ラウンドでは全81組を二重に保持する必要がない。複数ラウンドでは従来方式に切り替えるために元の行列を保持し、最終ラウンドで両設定が有効なときに解放する。

| 設定 | 再配置した重み | 解放する元の重み | 重みの正味増分 |
|---|---:|---:|---:|
| HC16 のみ | 344.25 MiB | 0 | 344.25 MiB |
| HC_PANEL6 のみ | 340 MiB | 0 | 340 MiB |
| 併用、単一ラウンド | 344.25 MiB | 344.25 MiB | 0 |

行列本体のサイズ。プロセスのRSSや再配置中のピークには一時領域とアロケータの影響もある。再配置したバイト数は `hc16_bytes`、解放したバイト数は `hc16_released_bytes` で確認できる。

```sh
RUSTFLAGS="-C target-cpu=native" cargo test --locked --release --bin qrox -- linear::profile_hc6_stream linear::hc6_release --include-ignored --nocapture --test-threads=1
QROX_THREADS=4 QROX_HC16=1 QROX_HC_PANEL6=1 QROX_PREDICT=906 target/release/qrox "$QROX_FIRST_SHARD" --generate6 prompts.ids
```

### 40層分を順番に読む合成測定

各層で Attention 前と FFN 前の計80組を別領域に用意。各組の重みの値は同じで、入力は組ごとに異なる。出力層と Attention・FFN 本体は計測に含まない。4スレッドで従来の入力パックと SIMD 量子化を有効にし、3回の準備後、実行順を循環して18回ずつ測定した。比較中は元の重みを保持し、時間測定の後で解放して再度出力を比較する。

[Xeon Platinum 8370C の実行ログ](https://github.com/bokuweb/qrox/actions/runs/52334452470) での中央値は、基本経路 58.18 ms、従来の融合経路 51.53 ms、パネル経路 50.39 ms。融合経路からの短縮は 2.2%。80組の再配置に初回 83 ms かかり、再配置後に元の行列 340 MiB を解放した。単独と6位置の解放前後のビット一致テストも通過した。EPYC での単一行列の反復測定とは CPU と重みの読み方が異なる。実モデル全体の速度は未測定。

[同型 Xeon での再測定](https://github.com/bokuweb/qrox/actions/runs/52335122843) は順に 59.85、52.63、50.96 ms。融合経路から 3.2% 短縮した。
