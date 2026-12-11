Recurrence-plot figures for the paper (RR = 0.03)
=================================================

PRIMARY FIGURES
  fig_first_last_2pairs.pdf   four panels of DeepSeek-1.5B; left column is
                              the first layer, right column the last layer.
                              Each panel title gives DET/LAM/TT only.
                              Row 1: linguistics/syntax, row 2: PEC trajectory.
  fig_first_last_2pairs_layer0_layerlast.pdf
                              same two trajectories, but left column is layer 0
                              (input embedding) and right column is the last layer.
  fig_last_layer_variety.pdf  four last-layer panels, each titled with the model:
                              (a) DeepSeek-1.5B closed loop T=0.1,
                              (b) Qwen3.5-2B closed loop T=1e-9,
                              (c) Mamba-130M replay T=1.4,
                              (d) randQwen replay T=2.0.

INDIVIDUAL PANELS
  rr003/   16 single-panel PDFs at RR = 0.03 (primary), each with its title.
  rr030/   16 single-panel PDFs at RR = 0.30 (alternate only; see note).

TABLES
  tab_rp_groups.tex        DET, groups: trained Transformer / Mamba / randQwen.
  tab_rp_groups_lam.tex    LAM, same groups.
  tab_rp_groups_tt.tex     TT, same groups.
  tab_rp_groups_delta.tex  relative Delta DET / Delta LAM / Delta TT, same groups.
  tab_rp_modes.tex         DET, by generation mode (no n, no p).
  tab_rp_modes_delta.tex   relative Delta DET / Delta LAM / Delta TT, by mode.
  tab_rp_models_all.tex    optional appendix table, AR only, per model.
  tab_rp_selected.tex      older four-candidate table; NOT included in the paper.

PARAMETERS
  distance        cosine, 1 - cos(x,y)
  threshold       quantile that gives a fixed recurrence rate RR = 0.03
  Theiler window  1 (main diagonal excluded)
  RQA             DET, LAM, TT from src/chaos_llm/rp/metrics.py
  plot style      black/white, no colour, no added guide lines;
                  axes labelled "Step i" and "Step j"; titles as above
  PDF quality     individual panels embed the RP at 2064 px per axis;
                  combined panels at >=1579 px per axis (no downsampling of
                  the 1025-step matrices)

SOURCE TRAJECTORIES
  A  ar_existing/ds15/ar_long_traj4/linguistics_syntax.npz   (N=1000)
  B  ar_existing/ds15/ar_long4k/p5.npz                       (N=2000)
  C  softloop_existing/ds15/softloop__ds15__T0.1__replay.npz (N=600)
  D  pecs_ds15/interstellar_propulsion_review.npz             (N=1025)
  V1 softloop_existing/ds15/softloop__ds15__T0.1.npz          (N=600)
  V2 softloop_existing/qwen35/softloop__qwen3_5__T1e-9.npz    (N=600)
  V3 softloop_existing/mamba130/softloop__mamba130__T1.4__replay.npz
  V4 softloop_existing/randqwen_g1.0/softloop__randqwen__T2.0__replay.npz

NOTE ON RR = 0.30
  The request said "RR = 0.3". At RR = 0.30 the repetition examples saturate:
  the ds15 T=2 replay reaches DET 0.996, LAM 0.997, TT 44; the randQwen panel
  becomes almost solid black. RR = 0.03 lies in the validated 0.02-0.10 band.
  The rr030/ folder is included in case 0.30 was intended.

AR GROUP
  PECs and independent sampling are AR variants and are merged into AR in all
  tables. CRN is a sampling control and is not used in these tables. The AR
  group counts one reference trajectory per file; perturbed ensemble members
  are not counted separately (that would pseudoreplicate the same prompt).

REPRODUCE
  python scripts/rp_paper_figures.py      # individual PDFs + selected_rqa.csv
  python scripts/rp_paper_combined.py     # the two combined figures
  python scripts/rp_make_tables.py        # the six tables above
