# 先読みの棄却後に状態を復元する

## Rust の実モデル測定

M1 Pro 32 GiB、4スレッド、Qwen4-35B-A3B UD-Q4_K_M の実重み。合成入力の `lookup-cycle` 12個から greedy で64個生成した。35個の候補の最後で外れ、その後の短い候補も外れる。採用した位置は計37個。再利用を有効にすると、その37位置について Expert、Attention の射影、出力層を再実行する必要がなくなる。全4回とも出力IDは64個すべて従来幅の記録と一致した。

| 中間結果の再利用 | 復元 ms | 生成 tok/s | 生成 CPU 秒 | 生成中の major faults | 最大 RSS MiB |
|---|---:|---:|---:|---:|---:|
| 無効 | 2811.84 | 3.872 | 13.45 | 158152 | 7344 |
| 有効 | 105.30 | 5.521 | 7.88 | 0 | 7420 |
| 有効 | 139.49 | 6.322 | 7.92 | 2830 | 7422 |
| 無効 | 1838.98 | 6.295 | 11.98 | 5111 | 7422 |

最大 RSS は同一プロセスの累積値。長い検証中は GDN の投影バッファの確保容量だけで約51 MiB（30層 × 6組 × 12288行 × 6列 × 4バイト）を保持する。短い候補でも再利用の有無が切り替わる。ページフォールトの差が大きく、生成全体の倍率は確定できない。

```sh
RUSTFLAGS='-C target-cpu=native' cargo build --release --locked --bin qrox
QROX_THREADS=4,4,4,4 QROX_PREDICT=64 QROX_LOOKUP_REUSE=0,1,1,0 QROX_DRAFT36=1 \
  target/release/qrox "$MODEL" --generate profiles/m1-qwen4/lookup-cycle.ids
```

## Blood の SIMD 復元

Blood 0.0.25 の `std.simd.f32x4.fma` を使用。Rust との境界はヘッド単位で、内積の和を取る順序を維持する。既定は Rust。Blood はネイティブビルド時と実行時の両方で明示的に有効にする。

```sh
export QROX_BLOOD=1 RUSTFLAGS='-C target-cpu=native'
QROX_BLOOD_RECOVER=1 cargo test --release --locked --bin qrox recovery
cargo test --release --locked --bin qrox profile_blood_head -- --ignored --nocapture
for mode in 0 1 1 0; do
  QROX_BLOOD_RECOVER=$mode cargo test --release --locked --bin qrox profile_recovery -- --ignored --nocapture
done
cargo build --release --locked --bin qrox
QROX_BLOOD_RECOVER=1 QROX_THREADS=4 QROX_PREDICT=64 QROX_DRAFT36=1 \
  target/release/qrox "$MODEL" --generate profiles/m1-qwen4/lookup-cycle.ids
```

合成した30層の復元（4スレッド、20回の中央値）では、5位置で Rust が40.48、55.11 ms、Blood が48.56、30.84 ms。1〜5位置で各回とも参照実装の状態とビット単位で一致した。測定ごとの変動が大きく、どちらが速いかを決めるには不十分だった。

### 1ヘッドの比較

1スレッド、同じプロセス内で実行順を交互に変えた。正規化したキーを使い、64回連続更新して全要素が有限かつビット単位で一致することを確認。ウォームアップ2回を除く40回の中央値を1更新あたりに換算した。単位は ns。FFI 呼び出しを含む。最初の試験では未正規化の乱数キーを64回繰り返し、有限性と一致の複合検査に失敗したため、実際の GDN と同様にキーを正規化した。

| 採用位置数 | Rust | Blood |
|---:|---:|---:|
| 1 | 2832 | 3753 |
| 2 | 5884 | 7393 |
| 3 | 9121 | 11047 |
| 4 | 12363 | 14733 |
| 5 | 15605 | 18306 |
| 6 | 18863 | 21984 |

更新ループを4倍に展開した別の試作でも全幅で Rust が速かった。6位置で Rust 21507 ns、Blood 29787 ns。展開版は採用しなかった。

実モデルで Blood の復元を有効にすると、上記の Rust と出力64個が一致した。復元132.13 ms、再計算0位置、生成1.899 tok/s、最大 RSS 6093 MiB。生成時の major faults が200330回あり、ビルドも重なったので生成速度を言語間の比較には使わない。AMD での実測は未実施。
