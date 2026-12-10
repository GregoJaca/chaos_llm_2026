# Fit table: feedback ratio $L(t)=\log(a_{\mathrm{closed}}/a_{\mathrm{replay}})$

Data: phase-2 campaign, $T=1$, last saved layer, all matched loop/replay pairs and all available prompts.
`R2` is in log space on the full saved curve; `R2g` is refit on the growth window (post-saturation tail removed).
`dBIC` is BIC(Hill, 3 par.) - BIC(selected); positive means the selected form is better.

| model | dirs | prompts | t_max | formula | parameters | R2 | R2g | t_cut | k_BIC | dBIC |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| DeepSeek-1.5B | 256 | 4 | 1593 | 2-ch Hill$_{\beta}$ | A1=3.82±0.34, tau1=8.1±0.28, A2=2.28±0.41, tau2=105±36, beta1=3.69±0.88, beta2=0.754±0.12 | 0.9795 | 0.9841 | 994 | 7 | +69.2 |
| Qwen2.5-3B | 256 | 4 | 1593 | sat. power | A=4.39±0.054, beta=0.389±0.02 | 0.7974 | 0.8354 | 578 | 3 | +5.5 |
| Qwen3-4B | 64 | 1 | 1593 | two-step | A1=3.92±0.19, tau1=24.5±0.36, A2=1.86±0.19, tau2=2.14±6.4e+04 | 0.8211 | 0.9819 | 200 | 5 | +46.5 |
| Qwen3.5-2B | 256 | 4 | 1593 | 2-ch Hill | A1=5.89±0.053, tau1=45.8±0.81, A2=1.01±0.055, tau2=334±15, beta=5.63±0.43 | 0.9593 | 0.9661 | 850 | 6 | +128.1 |
| Phi-4-mini | 64 | 1 | 1593 | two-step | A1=2.8±0.054, tau1=97.4±0.91, A2=2.54±0.053, tau2=7.85±0.45 | 0.9556 | 0.9432 | 210 | 5 | +330.8 |
| DeepSeek-14B | 448 | 7 | 1593 | 2-ch Hill$_{\beta}$ | A1=1.36±0.17, tau1=71.3±7.6, A2=4.23±0.17, tau2=116±0.7, beta1=1.71±0.26, beta2=14.6±1.3 | 0.9913 | 0.9921 | 386 | 7 | +86.3 |
| Qwen3-14B | 448 | 7 | 1593 | 2-ch Hill$_{\beta}$ | A1=2.72±0.27, tau1=41.3±0.77, A2=3.27±0.25, tau2=29.8±2.3, beta1=13.4±4.5, beta2=0.984±0.12 | 0.9602 | 0.9670 | 370 | 7 | +91.9 |
| Qwen3.5-9B | 448 | 7 | 1593 | rise--decay | c=-0.0963±0.23, A=3.78±0.22, t1=14.7±1.6, t2=2.12e+04±4.5e+03 | 0.6710 | 0.8949 | 200 | 5 | +24.5 |
| Phi-4 | 448 | 7 | 1593 | 2-ch Hill | A1=3.1±0.092, tau1=110±2.7, A2=1.66±0.09, tau2=9.12±0.88, beta=5.72±0.63 | 0.9280 | 0.9747 | 338 | 6 | +110.4 |
| Mamba-130m | 256 | 4 | 1593 | Hill | A=2.39±0.014, tau=9.64±1.2, beta=1.04±0.1 | 0.7713 | 0.9352 | 226 | 4 | +0.0 |
| Pythia-410m | 256 | 4 | 1593 | 2-ch Hill$_{\beta}$ | A1=6.72±13, tau1=8.51e+03±1.2e+05, A2=1.76±0.22, tau2=955±15, beta1=0.249±0.18, beta2=11.3±2.4 | 0.9124 | 0.9124 | 1593 | 7 | +143.5 |
| randQwen | 256 | 4 | 1593 | 2-ch Hill$_{\beta}$ | A1=2.34±0.059, tau1=356±11, A2=0.741±0.13, tau2=1.55e+03±88, beta1=1.35±0.013, beta2=2.88±0.31 | 0.9999 | 0.9999 | 1593 | 7 | +485.6 |
