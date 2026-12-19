# Looped language models: slow regimes in temperature and FP32 Inkling

This update adds two results that directly address the saturation problem. Ouro-2.6B has delayed and partial LOOP divergence at intermediate feedback temperature. Inkling-2-Mini in FP32 has slow token divergence at ultrafine radii, while the earlier bfloat16 runs were dominated by a numerical floor.

![Ouro-2.6B temperature win fractions](looped_report/figures/interim_slow_temp_win.png)

**Figure 1.** Ouro-2.6B LOOP window-diverged fraction at \(T=300\) versus temperature. Low temperature suppresses sustained token divergence; intermediate temperature produces delayed or partial divergence; temperature 1.0 is already fast at the larger radii.

![Ouro-2.6B temperature latency](looped_report/figures/interim_slow_temp_latency.png)

**Figure 2.** Ouro-2.6B first-flip and sustained-window latency. At temperature 0.5 and \(r=0.001\), the median first flip is step 252 and the median 25-in-50 window completes at step 278. This is a genuinely slow closed-loop regime.

![Inkling FP32 horizon curves](looped_report/figures/interim_inkling_fp32_horizon.png)

**Figure 3.** Inkling-2-Mini FP32 window divergence versus ultrafine radius. At \(r=10^{-5}\), LOOP reaches 87.5% window divergence and AR reaches 37.5%, but only near the end of the \(T=800\) horizon.

![Inkling FP32 latency](looped_report/figures/interim_inkling_fp32_latency.png)

**Figure 4.** Inkling FP32 latency. At \(r=10^{-5}\), median first flip is step 444 for LOOP and step 657 for AR; LOOP's median sustained window completes at step 471.

![Inkling FP32 hidden-state curves](looped_report/figures/interim_inkling_fp32_dh.png)

**Figure 5.** Inkling FP32 hidden-state distance at \(r=10^{-5}\). The token-level divergence is slow even though hidden-state separation is already substantial.

![Matched Inkling trained and Base](looped_report/figures/interim_inkling_base_compare.png)

**Figure 6.** Matched Inkling trained/Base comparison at identical ultrafine radii. AR remains below the window criterion for Base, while trained Inkling has slow partial AR divergence. In LOOP, Base reaches 100% window divergence with median first flip around 30–48 steps; trained Inkling is much slower at \(r=10^{-5}\), with median first flip 444.

![Matched Inkling latency](looped_report/figures/interim_inkling_base_latency.png)

**Figure 7.** Matched LOOP latency. The Base checkpoint's closed-loop feedback is less stable than the trained checkpoint's in this regime, even though both are evaluated with the same architecture, radius, and horizon.

![Prompt dependence](looped_report/figures/interim_prompt_heatmap.png)

**Figure 8.** Prompt dependence of the Ouro-1.4B temperature grid. Each panel is a fixed radius; rows are prompts and columns are temperatures. The same temperature can produce stable, partial, or saturated divergence depending on the prompt.

![Prompt consistency](looped_report/figures/interim_prompt_scatter.png)

**Figure 9.** Prompt-to-prompt consistency across the temperature grid. Departures from the diagonal show why a single-prompt intermediate fraction should not be treated as a model-wide constant.

## Interpretation

The saturated first report was a property of the chosen precision, radius, and temperature regime, not a universal lack of slow dynamics. FP32 removes the bfloat16 floor in Inkling, and temperature provides a second control axis in Ouro. The expanded data now contain delayed, partial, direction-resolved divergence that can be compared across loop counts and checkpoints.
