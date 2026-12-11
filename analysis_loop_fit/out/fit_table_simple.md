# Simple loop-ratio fits

One prompt per model (a clean representative orbit), one 2- or 3-parameter fit. The plotted quantity is $L(t)=\log(a_{\rm closed}/a_{\rm replay})$; $R^2$ is in log space. `R2 MA3` and `R2 SG` refit the same form to a 3-point moving average and a 5-point quadratic Savitzky-Golay smoothing of the median curve.

| model | prompt | dirs | formula | parameters | R2 raw | R2 MA3 | R2 SG |
|---|---:|---:|---|---|---:|---:|---:|
| DeepSeek-1.5B | 3 | 64 | $A(1-t^{-\beta})$ | A=6.61±0.03, beta=0.395±0.0079 | 0.963 | 0.968 | 0.964 |
| Qwen2.5-3B | 2 | 64 | $A(t-1)/(\tau+t-1)$ | A=4.65±0.024, tau=11.6±1.2 | 0.711 | 0.838 | 0.796 |
| Qwen3-4B | 1 | 64 | $A(1-e^{-t/\tau})$ | A=5.83±0.023, tau=19.9±1.4 | 0.760 | 0.894 | 0.864 |
| Qwen3.5-2B | 1 | 64 | $A(t-1)/(\tau+t-1)$ | A=6.78±0.025, tau=16.5±1 | 0.870 | 0.918 | 0.899 |
| Phi-4-mini | 1 | 64 | $A(1-e^{-t/\tau})$ | A=5.3±0.026, tau=58.9±2.9 | 0.798 | 0.861 | 0.829 |
| DeepSeek-14B | 4 | 64 | $A(t-1)^{\beta}/[\tau^{\beta}+(t-1)^{\beta}]$ | A=5.34±0.019, tau=119±0.92, beta=15±1.5 | 0.969 | 0.992 | 0.987 |
| Qwen3-14B | 5 | 64 | $A(t-1)^{\beta}/[\tau^{\beta}+(t-1)^{\beta}]$ | A=5.49±0.024, tau=150±2, beta=6.04±0.42 | 0.956 | 0.979 | 0.973 |
| Qwen3.5-9B | 5 | 64 | $A(1-e^{-t/\tau})$ | A=4.39±0.035, tau=106±6.2 | 0.810 | 0.878 | 0.846 |
| Phi-4 | 1 | 64 | $A(t-1)^{\beta}/[\tau^{\beta}+(t-1)^{\beta}]$ | A=5.71±0.042, tau=154±2.2, beta=15±2.8 | 0.878 | 0.917 | 0.900 |
| Mamba-130m | 2 | 64 | $A(1-t^{-\beta})$ | A=4.35±0.41, beta=0.0904±0.012 | 0.877 | 0.918 | 0.896 |
| Pythia-410m | 1 | 64 | $A(t-1)^{\beta}$ | A=0.217±0.03, beta=0.427±0.02 | 0.780 | 0.825 | 0.812 |
| randQwen | 1 | 64 | $A(1-e^{-t/\tau})$ | A=2.74±0.018, tau=824±11 | 0.996 | 0.996 | 0.996 |
