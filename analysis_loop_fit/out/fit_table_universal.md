# One 2-parameter formula for every model

One prompt per model (same prompt for every candidate law), 3-point moving average with endpoints preserved, least squares in log space. `R2` is on the smoothed median; the fit parameters are in the second table.

## Candidate laws

All have two parameters: exponential saturation $A(1-e^{-t/\tau})$, saturating power law $A(1-t^{-\beta})$, hyperbolic saturation $A(t-1)/(\tau+t-1)$, logarithmic $A\ln(1+(t-1)/\tau)$, and pure power law $A(t-1)^\beta$.

## Fit quality ($R^2$ on the smoothed median)

| model | prompt | exp | powsat | hyperbolic | log | power |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek-1.5B | 3 | 0.823 | 0.968 | 0.950 | 0.883 | 0.909 |
| Qwen2.5-3B | 2 | 0.758 | 0.821 | 0.838 | 0.749 | 0.740 |
| Qwen3-4B | 1 | 0.894 | 0.699 | 0.801 | 0.463 | 0.560 |
| Qwen3.5-2B | 1 | 0.876 | 0.852 | 0.918 | 0.770 | 0.743 |
| Phi-4-mini | 1 | 0.861 | 0.687 | 0.802 | 0.616 | 0.579 |
| DeepSeek-14B | 1 | 0.802 | 0.538 | 0.742 | 0.657 | 0.577 |
| Qwen3-14B | 5 | 0.872 | 0.615 | 0.804 | 0.696 | 0.613 |
| Qwen3.5-9B | 5 | 0.878 | 0.680 | 0.832 | 0.690 | 0.612 |
| Phi-4 | 1 | 0.799 | 0.596 | 0.759 | 0.685 | 0.621 |
| Mamba-130m | 3 | 0.781 | 0.866 | 0.864 | 0.822 | 0.805 |
| Pythia-410m | 3 | 0.827 | 0.406 | 0.828 | 0.829 | 0.841 |
| randQwen | 4 | 0.999 | 0.614 | 0.999 | 0.995 | 0.975 |

| subset | statistic | exp | powsat | hyperbolic | log | power |
|---|---|---:|---:|---:|---:|---:|
| all12 | mean | 0.848 | 0.695 | 0.845 | 0.738 | 0.714 |
| all12 | median | 0.844 | 0.683 | 0.830 | 0.723 | 0.680 |
| all12 | min | 0.758 | 0.406 | 0.742 | 0.463 | 0.560 |
| clean8 | mean | 0.866 | 0.696 | 0.847 | 0.721 | 0.697 |
| clean8 | median | 0.867 | 0.651 | 0.803 | 0.691 | 0.617 |
| clean8 | min | 0.799 | 0.538 | 0.742 | 0.463 | 0.560 |

`clean8` excludes Qwen2.5-3B, Qwen3.5-9B, Mamba-130m and Pythia-410m (the noisy curves).

## Recommended: exponential saturation

| model | prompt | $A$ | $\tau$ | $R^2$ smoothed | $R^2$ raw |
|---|---:|---:|---:|---:|---:|
| DeepSeek-1.5B | 3 | 6.08 | 17.8 | 0.823 | 0.752 |
| Qwen2.5-3B | 2 | 4.54 | 21.7 | 0.758 | 0.640 |
| Qwen3-4B | 1 | 5.83 | 20.6 | 0.894 | 0.760 |
| Qwen3.5-2B | 1 | 6.58 | 31.4 | 0.876 | 0.824 |
| Phi-4-mini | 1 | 5.3 | 59.5 | 0.861 | 0.798 |
| DeepSeek-14B | 1 | 5.95 | 199 | 0.802 | 0.778 |
| Qwen3-14B | 5 | 5.61 | 168 | 0.872 | 0.850 |
| Qwen3.5-9B | 5 | 4.39 | 106 | 0.878 | 0.810 |
| Phi-4 | 1 | 5.87 | 172 | 0.799 | 0.760 |
| Mamba-130m | 3 | 2.44 | 31.2 | 0.781 | 0.667 |
| Pythia-410m | 3 | 9.93 | 2.27e+03 | 0.827 | 0.755 |
| randQwen | 4 | 2.52 | 572 | 0.999 | 0.999 |
