# qrox

Qwen4-35B-A3B UD-Q4_K_M 用の CPU 推論実験。対象は EC2 c7a.8xlarge（第4世代 AMD EPYC、32 vCPU、64 GiB）。単一系列の生成速度と複数系列の合計生成速度で、それぞれ同じ並列度の llama.cpp 比 4 倍を目標とする。**EPYC での速度は未測定。**

## 実装

[llama.cpp の固定リビジョン](https://github.com/ggml-org/llama.cpp/tree/525dba5653262812d0a607e9ef1d81a9c74a2fee) に Rust の処理分配を組み込む。GGUF 読み込み、グラフ、量子化内積、生成処理には upstream を使う。両ビルドとも実行ホスト向けにコンパイルする。専用の AVX-512 内積はまだ実装していない。

- [対象の GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M) は gate/up が IQ4_XS、Q4_K、Q5_K、down が Q5_K、Q6_K。出力層は Q8_0。
- `src/lib.rs` は 256 個から選ばれた 8 個の expert の出力行を 16 行単位で分割する。たとえば 1 系列、32 スレッド、512 行では各スレッドが 1 expert の 128 行を担当する。
- `decode.inc` は各スレッドのローカル領域で入力を Q8_K に変換し、選択 ID を直接参照する。共有の対応表と演算内の同期を省く代わりに、一部の入力変換が重複する。速度低下もあり得る。
- `ggml.patch` が通常経路と repack 経路に組み込む。対象形状の 1〜8 トークンに適用し、他は既存経路に戻す。モデル名での制限はない。

## 実行

Linux x86_64 の測定ホスト上で Git、CMake、C/C++ コンパイラ、Rust stable、Python 3 を用意する。モデルのダウンロードには Hugging Face CLI を使う。分割ファイルの合計は約 35.2 GB。ソースとビルド分の空き容量も必要。

```sh
./build.sh --verify-only
./build.sh
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad \
  --include 'UD-Q4_K_M/*.gguf' --local-dir build/model
model=build/model/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
build/qrox/bin/llama-completion -m "$model" -ngl 0 -c 4096 -t 32 -n 64 -p 'The capital of Japan is'
python3 bench.py "$model"
```

`--verify-only` はモデル不要。Rust の分割テストに加え、合成データで通常配置の 5 種の行列と 1、2、4、8 トークンの出力を、同じ入力の先頭部分を含む 9 トークンの汎用経路と全要素比較する。repack 後の数値一致、モデル全体の生成一致、性能は別途検証が必要。

## 比較方法

`bench.py` は llama-batched-bench でランダムな入力 256 トークン、生成 128 ステップを使う。系列数 B ごとに S_TG（合計 tokens/s）を比較する。B=1 が単一生成、B=2,4,8 が同時生成。実際の HTTP リクエスト、サンプリング、待ち時間は含まない。

両実装の実行順を交互に入れ替え、8、16、24、32 スレッドの各 3 回の中央値から、それぞれ最速の設定を選ぶ。結果は build/results.jsonl に保存する。再測定時は `--out build/second.jsonl` のように別名を指定する。短い動作確認には `--threads 32 --runs 1` を使える。

この変更は routed MoE の一部だけを対象にする。仮に変更対象が元の実行時間の 75% 以下なら、その部分をどれだけ高速化しても全体の 4 倍には届かない。次の判断には EPYC 上の実測とプロファイルが必要。
