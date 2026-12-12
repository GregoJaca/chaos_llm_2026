# Exponential saturation fits

$L(t)=L_\infty(1-e^{-t/\tau})$ fitted in log space to the median $L(t)=\ln[a_{\rm closed}(t)/a_{\rm replay}(t)]$. The `MA3` columns use an endpoint-preserving centred 3-point moving average; the `raw` columns use the measured median. The universal grid uses one representative prompt per model; the long-horizon rows use the 3000-token prompt-1 runs.

## Universal grid (1600 tokens, one prompt per model)

| model | prompt | dirs | L_inf raw | tau raw | R2 raw | L_inf MA3 | tau MA3 | R2 MA3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-1.5B | 1 | 64 | 5.408 | 28.92 | 0.763 | 5.41 | 30.61 | 0.874 |
| Qwen2.5-3B | 2 | 64 | 4.536 | 20.14 | 0.641 | 4.537 | 21.69 | 0.758 |
| Qwen3-4B | 1 | 64 | 5.828 | 19.91 | 0.760 | 5.827 | 20.59 | 0.894 |
| Qwen3.5-2B | 1 | 64 | 6.581 | 30.41 | 0.824 | 6.583 | 31.44 | 0.876 |
| Phi-4-mini | 1 | 64 | 5.303 | 58.92 | 0.798 | 5.304 | 59.47 | 0.861 |
| DeepSeek-14B | 1 | 64 | 5.949 | 198.9 | 0.778 | 5.948 | 198.9 | 0.802 |
| Qwen3-14B | 5 | 64 | 5.608 | 168.3 | 0.850 | 5.609 | 168.4 | 0.872 |
| Qwen3.5-9B | 5 | 64 | 4.394 | 106.4 | 0.810 | 4.394 | 106.5 | 0.878 |
| Phi-4 | 1 | 64 | 5.866 | 171.6 | 0.760 | 5.866 | 171.6 | 0.799 |
| Mamba-130m | 3 | 64 | 2.435 | 28.93 | 0.669 | 2.437 | 31.16 | 0.781 |
| Pythia-410m | 3 | 64 | 9.98 | 2289 | 0.755 | 9.926 | 2274 | 0.827 |
| randQwen | 1 | 64 | 2.736 | 823.5 | 0.996 | 2.736 | 823.6 | 0.996 |

## Long-horizon runs (3000 tokens, prompt 1, 32 matched dirs)

| model | L_inf raw | tau raw | R2 raw | L_inf MA3 | tau MA3 | R2 MA3 |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek-1.5B | 5.299 | 29.13 | 0.600 | 5.301 | 31.36 | 0.768 |
| randQwen | 3.217 | 1141 | 0.992 | 3.217 | 1141 | 0.992 |
