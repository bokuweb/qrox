# Expert の Q8_K 入力量子化

Qwen4 の Expert が読む256要素のブロックについて、絶対値が最大の要素が複数あるときは入力順で最初の符号を使う。16個ずつまとめて最大値と比較し、該当するグループの先頭の一致を選ぶ。丸めは最近接偶数。量子化したバイトを格納するときに16個単位の和も計算する。重みの変換と追加の常駐バッファは不要。

## 再現

```sh
export RUSTFLAGS="-C target-cpu=native" QROX_ROUTES_ONLY=1 QROX_PROFILE_PACK=1
cargo test --locked --release --bin qrox simd_quant_matches_reference
for i in 1 2 3; do
  cargo test --locked --release --bin qrox -- profile_simd_quant profile_full_ffn --ignored --nocapture --test-threads=1
done
```

単体の比較対象は既存の SIMD 最大値探索と Rust の丸め・合計処理。合成入力256ブロックを16周した時間の中央値を1ブロックあたりに換算。ゼロ、非有限値、丸めの境界、同値の最大値を含む2048ケースで、スカラー版とスケールのビット列、256個の整数値、16個の和を照合した。

Expert は実モデルの single.routes と six.routes から各96標本を取り、同じ合成入力と合成重みで旧版と新版の実行順を交互に変更。4スレッドで、各出力の全ビットを照合した。入力の量子化済みブロックは事前に作成するため、測定区間では SiLU の後の量子化が変わる。ルーター、共有 Expert、Attention は含まない。下表は標本ごとの新版時間 / 旧版時間の中央値を3回測り、その中央値を示す。1未満で短縮。6位置は同じ層の6入力で、6リクエストの完了時間は測っていない。

M1 Pro の量子化単体は旧版 81.61 / 82.69 / 82.60 ns、新版 61.73 / 59.53 / 60.12 ns。

[Xeon Platinum 8573C の実行ログ](https://github.com/bokuweb/qrox/actions/runs/52299131993) では旧版 363.45 / 364.31 / 363.80 ns、新版 76.15 / 76.74 / 79.09 ns。上記コマンドの RUSTFLAGS は Xeon で指定し、M1 Pro では未指定。EPYC 向けの試行は AVX-512 非対応の EPYC 7763 または Intel への割り当てでスキップされた。

| gate と up / down | M1 Pro 1位置 | M1 Pro 6位置 | Xeon 1位置 | Xeon 6位置 |
|---|---:|---:|---:|---:|
| IQ4_XS / Q5_K | 0.9578 | 0.9762 | 0.9943 | 0.9966 |
| Q4_K / Q6_K | 0.9896 | 0.9880 | 1.0060 | 0.9972 |
| Q5_K / Q6_K | 1.0119 | 0.9939 | 0.9927 | 0.9933 |
| Q6_K / Q6_K | 0.9845 | 0.9950 | 1.0024 | 1.0015 |

単体の中央値の比は M1 Pro で1.37倍、Xeon で4.74倍。Xeon の Expert 処理は全条件で時間差が1%未満で、一貫した短縮は確認できない。実モデルの生成速度、常駐メモリ量、6件の完了時間は今回未測定。
