# Fit-quality comparison

Current paper form: $A(1-e^{-t/\tau})$ (zero at $t=0$). New: per-model selection from Table 1.
`R2g` is evaluated on the same growth window (post-saturation tail removed) for both forms.

| model | old R2 (full) | new R2 (full) | gain | old R2g | new R2g | gain | selected form | k |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| DeepSeek-1.5B | 0.7812 | 0.9795 | +0.198 | 0.8383 | 0.9841 | +0.146 | hill2b | 7 |
| Qwen2.5-3B | 0.6854 | 0.7974 | +0.112 | 0.7714 | 0.8354 | +0.064 | powsat2 | 3 |
| Qwen3-4B | 0.7627 | 0.8211 | +0.058 | 0.9144 | 0.9819 | +0.067 | hill2_fix20 | 5 |
| Qwen3.5-2B | 0.8895 | 0.9593 | +0.070 | 0.8937 | 0.9661 | +0.072 | hill2 | 6 |
| Phi-4-mini | 0.8020 | 0.9556 | +0.154 | 0.7153 | 0.9432 | +0.228 | hill2_fix20 | 5 |
| DeepSeek-14B | 0.8614 | 0.9913 | +0.130 | 0.8417 | 0.9921 | +0.150 | hill2b | 7 |
| Qwen3-14B | 0.9231 | 0.9602 | +0.037 | 0.9166 | 0.9670 | +0.050 | hill2b | 7 |
| Qwen3.5-9B | 0.6279 | 0.6710 | +0.043 | 0.8945 | 0.8949 | +0.000 | rise_decay | 5 |
| Phi-4 | 0.8888 | 0.9280 | +0.039 | 0.9376 | 0.9747 | +0.037 | hill2 | 6 |
| Mamba-130m | 0.7375 | 0.7713 | +0.034 | 0.8750 | 0.9352 | +0.060 | hill1 | 4 |
| Pythia-410m | 0.7180 | 0.9124 | +0.194 | 0.7180 | 0.9124 | +0.194 | hill2b | 7 |
| randQwen | 0.9977 | 0.9999 | +0.002 | 0.9977 | 0.9999 | +0.002 | hill2b | 7 |
| DeepSeek-1.5B (L3000) | 0.6131 | 0.7768 | +0.164 | 0.7668 | 0.8798 | +0.113 | powsat2 | 3 |
