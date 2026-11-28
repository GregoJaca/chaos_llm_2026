
## P.9 What Mamba and Pythia are controlling for (and why "control" was the wrong word)

The report calls Mamba-130m, Pythia-410m and randQwen "controls". Only the last one is
a **null**; the other two are *trained* models and control for something else:

| model | what it isolates | answer it gives |
|---|---|---|
| **randQwen** | random weights, same architecture as the Qwen family | the null: everything we see in trained models is absent (alignment at chance, $z=0.3$; loop gain $3.8$ nats but no saturation mechanism) |
| **Mamba-130m** | **no attention** (state-space recurrence) | the effect is not attention-specific: Mamba has the **largest** loop gain of all (11.3 nats) and the **strongest contraction** in replay (decays to 0.1 of its initial response), i.e. a contracting network with an unstable loop |
| **Pythia-410m** | a **different trained family** (GPT-NeoX, public corpus, no instruction tuning) | the effect is not specific to Qwen/DeepSeek/Phi or to instruct tuning; Pythia shows it too, more weakly (6.4 nats, $\tau\approx330$) |

On your specific point: **yes, Mamba is the "contracting network" case.** In the
replay control its response decays faster than in any transformer (to 0.09–0.1 of the
initial value by the end of the run, versus 0.3–0.9), which is what one expects from a
recurrent model whose Jacobian has norm below 1. That makes its **11.3-nat loop gain
the most striking single result in this project**: the network contracts, and yet the
closed loop amplifies by $10^4$. It is direct evidence that the instability is created
by the readout→input feedback rather than by the network's own tangent dynamics.
