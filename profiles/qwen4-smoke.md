# Qwen4 graph smoke test

Apple M1 Pro, CPU only, four threads, qrox 9112804. The two sparse local GGUF files contained only metadata and tensor descriptors from the target revision. All tensor payloads were zero. No model parameters or user prompts are included here.

The server ran with `QROX_TRACE=1`, `--no-repack --no-warmup -c 512 -np 1 -t 4 -ngl 0 --spec-type draft-mtp --spec-draft-n-max 2`. A greedy /completion request for “Hello” with ignore_eos requested eight tokens.

| Observation | Count |
|---|---:|
| Generated tokens | 8 |
| Draft proposals | 11 |
| Accepted proposals | 0 |
| Fused gate, up and SwiGLU calls in a main graph | 40 |
| Expert down calls in a main graph | 40 |
| Fused calls across all traced graphs | 341 |
| Expert down calls across all traced graphs | 341 |

This checks dispatch and MTP plumbing only. Empty weights, paging, tracing and artificial routes invalidate performance and quality estimates. CPU_REPACK can change which ops are eligible for fusion. Repeat with real weights before choosing a configuration.
