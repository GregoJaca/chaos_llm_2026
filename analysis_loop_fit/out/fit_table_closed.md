# Fit table: closed-loop response $\log a_{\mathrm{closed}}(t)$

Data: phase-2 campaign, $T=1$, last saved layer, all matched loop/replay pairs and all available prompts.
`R2` is in log space on the full saved curve; `R2g` is refit on the growth window (post-saturation tail removed).
Forms are defined in `README_results.md`.

| model | dirs | prompts | t_max | formula | parameters | R2 | R2g | t_cut | k_BIC |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| DeepSeek-1.5B | 256 | 4 | 1593 | 2-ch Hill | A1=4.41±0.0055, tau1=7.8±0.15, A2=0.115±0.08, tau2=1.5e+03±5.4e+02, beta=3.6±0.29 | 0.9808 | 0.9872 | 994 | 6 |
| Qwen2.5-3B | 256 | 4 | 1593 | 2-ch Hill | A1=2.25±0.15, tau1=2.13±2.6e+04, A2=1.19±0.15, tau2=20.4±5.2, beta=20±26 | 0.7744 | 0.8118 | 578 | 6 |
| Qwen3-4B | 64 | 1 | 1593 | 2-ch Hill | A1=4.12±0.099, tau1=24.3±0.54, A2=1.26±0.098, tau2=2.09±1.1e+03, beta=15.3±11 | 0.9523 | 0.9833 | 200 | 6 |
| Qwen3.5-2B | 256 | 4 | 1593 | 2-ch Hill | A1=0.74±0.06, tau1=9.47±0.39, A2=4.44±0.061, tau2=51.2±0.33, beta=20±2 | 0.9806 | 0.9816 | 850 | 6 |
| Phi-4-mini | 64 | 1 | 1593 | 2-ch Hill | A1=2.79±0.054, tau1=96.9±0.92, A2=2.29±0.052, tau2=1.99±6.7e+03, beta=20±3.3 | 0.9534 | 0.9274 | 210 | 6 |
| DeepSeek-14B | 448 | 7 | 1593 | 2-ch Hill$_{\beta}$ | A1=4.53±0.11, tau1=119±0.38, A2=1.37±0.11, tau2=74.1±4.7, beta1=20±1.2, beta2=2.32±0.21 | 0.9966 | 0.9960 | 386 | 7 |
| Qwen3-14B | 448 | 7 | 1593 | 2-ch Hill$_{\beta}$ | A1=1.75±0.17, tau1=14.8±3.2, A2=3.81±0.18, tau2=42.5±0.49, beta1=0.874±0.15, beta2=9.82±1.1 | 0.9798 | 0.9819 | 370 | 7 |
| Qwen3.5-9B | 448 | 7 | 1593 | 2-ch Hill | A1=2.45±0.056, tau1=8.19±0.35, A2=0.483±0.056, tau2=53.5±5.4, beta=4.38±1 | 0.8999 | 0.9930 | 200 | 6 |
| Phi-4 | 448 | 7 | 1593 | 2-ch Hill | A1=0.716±0.042, tau1=14.9±1.5, A2=1.76±0.042, tau2=100±1.9, beta=5.23±0.38 | 0.9681 | 0.9840 | 338 | 6 |
| Mamba-130m | 256 | 4 | 1593 | sat. power | A=1.16±0.0034, beta=1.07±0.12 | 0.7922 | 0.8800 | 226 | 3 |
| Pythia-410m | 256 | 4 | 1593 | 2-ch Hill$_{\beta}$ | A1=2.22±0.096, tau1=28.3±4.3, A2=0.764±0.051, tau2=939±12, beta1=0.789±0.13, beta2=20±4.8 | 0.9007 | 0.9007 | 1593 | 7 |
| randQwen | 256 | 4 | 1593 | 2-ch Hill$_{\beta}$ | A1=1.75±0.0099, tau1=410±3.7, A2=0.156±0.018, tau2=1.42e+03±33, beta1=1.39±0.0078, beta2=8.15±0.82 | 0.9999 | 0.9999 | 1593 | 7 |
