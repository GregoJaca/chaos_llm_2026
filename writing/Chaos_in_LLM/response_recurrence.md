# Response to the recurrence-parameter comment

We thank the reviewer. We have replaced the two ad hoc values (0.03 and 0.05)
with a single explicit procedure and a quantitative robustness check.

**Fixed recurrence rate, not a fixed distance.** We choose the distance
threshold as the quantile that fixes the recurrence rate (RR, the fraction of
black entries) at 0.03. With a fixed absolute threshold instead, the actual RR
varies by more than a factor of two between layers (0.022 at layer 0, 0.023 at
the first layer, 0.053 at the last layer for epsilon = 0.30). A fixed epsilon
would therefore produce nearly empty plots for some layers and cluttered plots
for others, and RQA values would not be comparable. Fixing RR removes this
dependence and is standard practice.

**Robustness to RR.** We swept RR from 0.005 to 0.20 on 53 trajectories. The
determinism of the real trajectories remains between 0.46 and 0.55 over the
whole range. Between RR = 0.02 and 0.10 the values are essentially flat (0.468
at 0.02, 0.463 at 0.03, 0.460 at 0.05, 0.460 at 0.07, 0.468 at 0.10), and the
rank ordering of trajectories is preserved (Spearman correlation with the
RR = 0.05 values above 0.9). The separation from time-shuffled surrogates is
strongest at low RR (ROC AUC 0.999 at 0.005, 0.955 at 0.05) and decreases
smoothly as RR grows (0.818 at 0.20). Line-count metrics such as TT increase
with RR by construction; that is precisely why we fix RR and compare like with
like. We use RR = 0.03 because it lies inside this stable, readable band: the
plots retain enough black points to show diagonal and block structure without
being dominated by background.

**Distance metric.** Cosine and Euclidean distances give the same conclusions:
Spearman rank correlation 0.97 for DET and 0.97 for LAM, mean recurrence-plot
Jaccard overlap 0.77. Cosine was kept because it is insensitive to the growth
of the hidden-state norm with depth.

**Theiler window.** Increasing the Theiler window from 1 to 20 changes mean DET
from 0.410 to 0.403 and mean LAM from 0.209 to 0.202; the Spearman correlation
with the w = 1 values is at least 0.99. The results are therefore not an
artefact of the diagonal band.

**New quantitative results.** We added RQA for 674 paired trajectories across
models and generation modes. DET increases from 0.600 at the first layer to
0.640 at the last layer (+6.7%, 62% of trajectories, Wilcoxon p = 2.5e-14).
For autoregressive trajectories, trained Transformers increase by +26.2% (80%
of trajectories, p = 1.5e-10), whereas Mamba changes by -4.1% (not significant)
and randQwen by -28.0%; the untrained Pythia-410M step-0 control is unchanged
(+0.8%, not significant).
The increase persists across AR, teacher-forced, closed-loop, replay and PEC
modes (+10% to +26%). This confirms that the recurrence analysis measures a
property of the network's depth rather than of a particular generation loop.

We have added the new first/last-layer figure, the model-variety figure, and
the RQA tables to the manuscript. The full sweep data and the analysis scripts
are available in the repository.
