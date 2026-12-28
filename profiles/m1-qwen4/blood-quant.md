# Blood の Q8_0 量子化と長文の先頭トークン

M1 Pro、CPU 4スレッド、Qwen4-35B-A3B UD-Q4_K_M 実重みで、固定した人工の956トークンから1トークンを生成した。実際の抽出タスクの精度や AMD での速度は測っていない。

llama.cpp 525dba5653262812d0a607e9ef1d81a9c74a2fee の同じ CPU 計測器で `use_extra_bufts` を切り替えた。再配置を許すとログに Q8_0、Q5_K、Q6_K 等の CPU_REPACK が出た。再配置の設定だけで首位が反転し、標準サーバーの25も再現した。個々のカーネルの寄与は未分離。

| 経路 | 首位 ID と logit | 次点 ID と logit | 最終層の相対 L2 |
|---|---|---|---:|
| llama.cpp 再配置なし | 82 (8.527565) | 25 (8.349726) | 基準 |
| llama.cpp 再配置あり | 25 (8.446357) | 82 (8.343023) | 7.29% |
| qrox 既定 | 82 | 未取得 | 8.08% |
| qrox Blood 偶数丸め | 82 | 未取得 | 7.47% |

相対 L2 は最後の入力位置にある4本の残差を連結して、基準との差のノルムを基準のノルムで割った値。層番号15では qrox の誤差が4.83%から9.68%に増えた。全層での改善や数値一致は確認できていない。最初の1トークンまで既定35.46秒、Blood 42.95秒だったが、major fault がそれぞれ231,182回、551,608回で、各1回のため倍率の推定には使えない。

## 再現

固定版の CPU 共有ライブラリを build/base/bin に置き、MODEL に先頭シャードのパスを指定する。参照用 C アダプターは llama.h の評価コールバックから値を取り出すだけで、qrox にはリンクしない。参照ファイルは little endian FP32 の40層×4×2048要素。単一系列、最大2048トークンのみ。生成時の参照ファイルの読み込みと誤差計算は初回時間に含まれる。

```sh
awk 'BEGIN {for(i=0;i<956;i++) printf "%d%s", 100+(7919*i)%32000, (i==955?"\n":" ")}' > build/956.ids
cc -Wno-deprecated-declarations benches/llama-residual.c \
  -Ibuild/upstream/include -Ibuild/upstream/ggml/include \
  -Lbuild/base/bin -Wl,-rpath,"$PWD/build/base/bin" \
  -lllama -lggml-base -o build/reference
for pack in 0 1; do
  build/reference "$MODEL" build/ref-$pack.bin "$pack" < build/956.ids
done
export RUSTFLAGS='-C target-cpu=native'
QROX_BLOOD=1 cargo build --release --locked
for even in 0 1; do
  QROX_REFERENCE=build/ref-0.bin QROX_THREADS=4 QROX_PREDICT=1 QROX_Q8_EVEN=$even \
    target/release/qrox "$MODEL" --generate build/956.ids
done
for blood in 1 0; do
  QROX_BLOOD=$blood cargo test --release --locked --bin qrox profile_even_block -- --ignored --nocapture
done
```

`QROX_Q8_EVEN=1` は Q8_0 の中間値を偶数側に丸める。Blood 0.0.25 でビルドした場合は32要素ごとに Blood を呼び、通常ビルドでは Rust で同じ処理をする。既定値は0。両方の経路でスケールの FP16 保存は Rust が担当する。

## 量子化の単体測定

M1 Pro の単一スレッドで合成512ブロックを2,000周し、前後に既定経路を置いて各方式を2回測った。Blood 呼び出しの時間を含む。偶数丸めは正負の全中間値と Rust で生成した1,024ブロックで検証した。

| 32要素あたり | 1回目 | 2回目 |
|---|---:|---:|
| Blood 初版、条件分岐 | 144.00 ns | 139.74 ns |
| Blood、FP32 の加減算 | 29.50 ns | 29.43 ns |
| Rust、偶数丸め | 8.47 ns | 8.38 ns |

FP32 で 1.5 × 2²³ の近傍は表現できる値の間隔が1になる。有限の正規化済み入力にこの定数を足し、引き戻すことで要素ごとの条件分岐を省いた。Blood 内で約4.8倍だが、この処理は Rust の方が速い。推論全体の倍率には換算できない。

分岐削減後も実モデルで ID 82、全40層の相対 L2 表示値が初版と一致した。初回時間は60.98秒（major fault 138,901回、平均1.57コア相当）で、推論全体の短縮は観測できなかった。参照アダプターの再実行では再配置なしの残差ファイル全体がバイト単位で一致した。
