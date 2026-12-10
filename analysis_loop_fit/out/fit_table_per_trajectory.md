# Per-trajectory fits (single Hill, 3 parameters)

Each row fits every matched prompt/chunk trajectory separately with $L(t)=A\,(t-1)^\beta/[\tau^\beta+(t-1)^\beta]$ and summarises the parameter distribution. `frac R2>0.8` is the fraction of trajectories described by the single-channel law.

| model | trajectories | median R2 | min R2 | frac R2>0.8 | median A | median tau | median beta |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-1.5B | 6 | 0.886 | 0.727 | 0.67 | 6.11 | 10.4 | 0.582 |
| Qwen2.5-3B | 4 | 0.603 | 0.298 | 0.00 | 4.77 | 8.68 | 0.826 |
| Qwen3-4B | 4 | 0.765 | 0.699 | 0.00 | 5.83 | 17.3 | 3.2 |
| Qwen3.5-2B | 4 | 0.865 | 0.527 | 0.75 | 7.01 | 35.8 | 2.33 |
| Phi-4-mini | 4 | 0.752 | 0.748 | 0.00 | 5.39 | 35.4 | 1.35 |
| DeepSeek-14B | 9 | 0.960 | 0.556 | 0.78 | 5.69 | 119 | 15 |
| Qwen3-14B | 8 | 0.903 | 0.205 | 0.62 | 5.9 | 103 | 5.72 |
| Qwen3.5-9B | 8 | 0.181 | 0.025 | 0.12 | 3.74 | 9.33 | 3.68 |
| Phi-4 | 7 | 0.610 | 0.174 | 0.43 | 5.68 | 110 | 1.66 |
| Mamba-130m | 4 | 0.506 | 0.170 | 0.50 | 2.71 | 12.2 | 1.02 |
| Pythia-410m | 16 | 0.642 | 0.005 | 0.12 | 50 | 3.99e+04 | 0.694 |
| randQwen | 6 | 0.998 | 0.997 | 1.00 | 3.64 | 798 | 1.06 |
