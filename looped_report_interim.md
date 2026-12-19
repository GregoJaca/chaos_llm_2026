# Looped language models: interim Ouro fine-radius update

This PDF update uses the new \(T=800\), \(K=32\) fine and ultrafine Ouro runs. It replaces the saturated five-mode summary with figures that show where divergence is still developing. The full expanded report will add Huginn, SenseNova, Inkling trained/Base, radius × loop-count, prompt-replication, and temperature results.

## Selected regimes

| Model | selected r | LOOP window fraction | median first flip | median window completion | floor flag |
|---|---|---|---|---|---|
| Ouro-1.4B | 3e-10 | 0.812 | 21 | 50 | 0 |
| Ouro-2.6B | 3e-10 | 0.812 | 45 | 83 | 0 |

The Ouro-2.6B \(r=10^{-10}\) point has 12.5% token divergence but \(dh(0)=0\), so it is flagged as a numerical-floor case and is not selected as a clean slow regime. The selected \(r=3	imes10^{-10}\) point has a resolved first-step response.

![AR horizon-resolved divergence](looped_report/figures/interim_ar_horizon.png)

**Figure 1.** AR window-diverged fraction versus radius at five horizons. Ouro-1.4B transitions between \(r=0.03\) and \(r=1\); Ouro-2.6B transitions between \(r=1\) and \(r=3\). The horizon changes the measured fraction near the threshold.

![LOOP horizon-resolved divergence](looped_report/figures/interim_loop_horizon.png)

**Figure 2.** LOOP window-diverged fraction versus radius. The ultrafine grid resolves the transition that was invisible in the original saturated campaign. Ouro-1.4B has a three-radius identical-response plateau; Ouro-2.6B has a clean partial-divergence point at \(r=3	imes10^{-10}\).

![LOOP latency](looped_report/figures/interim_loop_latency.png)

**Figure 3.** Median first flip and median sustained-window completion. Ouro-2.6B provides the slower regime: at \(r=3	imes10^{-10}\), the median first flip is step 45 and the median 25-in-50 window completes at step 83.

![Selected hidden-state curves](looped_report/figures/interim_selected_dh.png)

**Figure 4.** Hidden-state distance in the selected regimes. LOOP separation grows rapidly in hidden-state space, while token divergence remains partial. This is why token-window fractions and hidden-state growth are reported separately.

![First-flip ECDF](looped_report/figures/interim_first_ecdf.png)

**Figure 5.** Direction-level first-flip distributions. The curves show both when divergence occurs and how many directions ever diverge.

![Window-completion ECDF](looped_report/figures/interim_window_ecdf.png)

**Figure 6.** Direction-level time to sustained divergence. The 50-step window imposes a minimum completion time, so the first-flip ECDF is also shown.

![Pass growth](looped_report/figures/interim_pass_growth.png)

**Figure 7.** Within-token pass amplification across radius. LOOP pass growth is around 1.8 for Ouro-1.4B and around 2 for Ouro-2.6B in the ultrafine grid, while AR remains near one.

![Initial-response plateaus](looped_report/figures/interim_dh0_plateau.png)

**Figure 8.** Initial hidden-state response versus requested radius. Plateaus identify radii that do not produce independently resolved responses and must not be interpreted as a smooth calibration curve.

## What this adds

The new data answer the original criticism directly: the Ouro models do have non-saturated fine-radius regimes, but they occur at extremely small radii and can be separated from numerical-floor artifacts using \(dh(0)\), effective radius, and response signatures. Ouro-2.6B is the clearest example, with 81.25% sustained token divergence at \(r=3	imes10^{-10}\) and a median first flip at step 45. Ouro-1.4B transitions more sharply and includes an unresolved precision plateau. The next PDF update will add the remaining models and the radius × loop-count and temperature phase maps.
