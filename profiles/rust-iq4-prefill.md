# IQ4_XS の入力共有幅を比較する

**実験記録**　両方式とも試作ブランチ限定。EPYC 9V45 では従来の6位置版を維持した。

[120位置のルーター記録](rust-prefill120.md)で、UD-Q4_K_M の第0〜38層の射影112,320件のうち、IQ4_XS は15,360件だった。同一 Expert 内で16位置ずつ処理できるのは8,160件で、全射影の7.3%にあたる。IQ4_XS の行列走査数は最大6位置で3,430回、最大8位置で2,852回、16位置と余り最大6位置で2,562回と推定した。キャッシュから読めた割合や実際の DRAM 転送量は測定していない。

`QROX_IQ4_LANES16=1` は VNNI 対応ビルドで16位置の活性値を転置し、各レーンに1位置を置く。IQ4_XS の表を符号なしに変換し、32要素ごとに部分和から入力和の128倍を引いてから符号付きスケールを適用する。重みの追加コピーは不要。転置用の一時領域は8ブロックで36.5 KiB、2ブロックで9.125 KiB。単独生成や6系列の通常生成には16位置集まらない。`QROX_EXPERT_CHUNKS=1` はグループを最大6位置に分割するので併用時は無効。

## FFN 1層の比較

4ワーカー、gate と up は IQ4_XS、down は Q5_K。相関のある合成入力240位置を30・120・240位置ずつ処理した。各回で順番を回転し、6回ウォームアップ後の18回の中央値を3セット測定。表は3セットの中央値で、単位は ms。全条件で240 × 2,048要素の有限性とビット一致を毎回検査する。AVX-512 VNNI では入力の並べ替えと複数列の同時加算を両側で有効にした。

| CPU・重み | 幅 | 30位置 | 120位置 | 240位置 |
| --- | --- | ---: | ---: | ---: |
| M1 Pro・実モデル第0層 | 6 → 8 | 41.225 → 40.847 | 38.267 → 38.094 | 37.996 → 36.800 |
| [EPYC 9V45・合成](https://github.com/bokuweb/qrox/actions/runs/52358042237) | 6 → 8 | 44.643 → 45.176 | 38.144 → 39.058 | 35.811 → 37.041 |
| [EPYC 9V45・合成再測定](https://github.com/bokuweb/qrox/actions/runs/52358280104) | 6 → 8 | 59.677 → 61.233 | 50.907 → 52.285 | 47.539 → 48.765 |
| 同じ再測定ホスト | 6 → 16 | 60.602 → 60.905 | 51.629 → 52.042 | 48.013 → 48.269 |

EPYC では120位置・240位置の各セットでどちらも遅くなった。各ホストでの比較に限る。実モデル全層の速度や単独生成、6件の完了時間は測定していない。両方式とも main には採用せず、[試作ブランチ](https://github.com/bokuweb/qrox/tree/bench/iq4-prefill) に保存した。

## 試作ブランチで再現

```sh
export RUSTFLAGS='-C target-cpu=native' QROX_PROFILE_WIDTH=1
cargo test --locked --release --bin qrox grouped_projections_match_individual_experts
for i in 1 2 3; do
  QROX_PROFILE_IQ16=1 cargo test --locked --release --bin qrox profile_full_ffn -- --ignored --nocapture
  QROX_PROFILE_IQ8=1 cargo test --locked --release --bin qrox profile_full_ffn -- --ignored --nocapture
done
```

16位置版は AVX-512 VNNI・BW と AVX2 を有効にしたビルドで測定する。実重みで8位置版を測るには `QROX_FIRST_SHARD` に UD-Q4_K_M の第1ファイルを指定し、`profile_full_ffn` を `profile_real_ffn` に置き換える。
