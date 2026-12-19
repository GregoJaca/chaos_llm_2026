# Looped language models: temperature creates slow, non-saturated regimes

This PDF update uses the new x11 Ouro-1.4B feedback-temperature sweep. Radius alone often pushed LOOP directly into saturation; lowering the soft-embedding temperature produces measurable delayed and partial token divergence.

![Temperature and window divergence](looped_report/figures/interim_temp_win.png)

**Figure 1.** Window-diverged fraction at \(T=400\) versus feedback temperature. Each curve is a fixed prompt-embedding radius. The interesting region is the transition, not the saturated endpoints.

![Temperature and first flip](looped_report/figures/interim_temp_first.png)

**Figure 2.** Median first top-1 flip versus temperature. Low temperature delays the first token change; at \(T=0.25\), \(r=0.01\), the median first flip is 231 steps.

![Temperature and sustained divergence](looped_report/figures/interim_temp_window.png)

**Figure 3.** Median step completing a 25-in-50 window. At \(T=0.25\), \(r=0.01\), half of the directions reach sustained divergence, with median completion at step 255. At \(T=0.05\), \(r=0.1\), the fraction is 62.5% and median first flip is 232.5 steps.

![Temperature and pass growth](looped_report/figures/interim_temp_pass.png)

**Figure 4.** Within-token pass growth at \(t=0\). Temperature changes the closed-loop embedding geometry, but the token-level transition is not a simple proxy for first-token pass amplification.

![Temperature and hidden-state curves](looped_report/figures/interim_temp_dh.png)

**Figure 5.** Hidden-state distance at fixed \(r=0.1\) for four temperatures. The curves show that slower token divergence is still accompanied by substantial hidden-state growth.

## Why this matters

The original saturated LOOP curves were not evidence that every radius must diverge instantly. They were evidence that temperature 1.0 and the selected radii often lie in the saturated regime. The temperature sweep provides a second control axis and yields the slower, partial, direction-resolved divergence needed for meaningful dynamical comparison. The next update will add the same analysis for Ouro-2.6B and the remaining models.
