Recurrence-plot figures for the paper (RR = 0.03)
=================================================

PRIMARY FIGURES
  fig_first_last_2pairs.pdf   four panels: (a) linguistics/syntax first layer,
                              (b) same last layer, (c) 4k prompt p5 first layer,
                              (d) same last layer.  N = 1000 and 2000.
  fig_last_layer_variety.pdf  four last-layer panels: (a) DeepSeek-1.5B replay T=2.0,
                              (b) Qwen3.5-2B closed loop T=1e-9, (c) Mamba-130M
                              replay T=1.4, (d) randQwen replay T=2.0.

INDIVIDUAL PANELS
  rr003/   16 single-panel PDFs at RR = 0.03 (primary).
  rr030/   16 single-panel PDFs at RR = 0.30 (alternate only; see note).

TABLES
  tab_rp_selected.tex   RQA for the four candidate first/last pairs.
  tab_rp_groups.tex     trained Transformer vs Mamba / randQwen / Pythia step 0.
  tab_rp_modes.tex      layer effect within each generation mode.
  tab_rp_models_all.tex optional appendix table, AR-only, per model.

PARAMETERS
  distance        cosine, 1 - cos(x,y)
  threshold       quantile that gives a fixed recurrence rate RR = 0.03
  Theiler window  1 (main diagonal and immediate neighbours excluded)
  RQA             DET, LAM, TT computed with src/chaos_llm/rp/metrics.py
  plot style      black/white, no title, no colour, no added guide lines,
                  axes labelled "Step i" and "Step j"

SOURCE TRAJECTORIES
  A  ar_existing/ds15/ar_long_traj4/linguistics_syntax.npz   (N=1000)
  B  ar_existing/ds15/ar_long4k/p5.npz                       (N=2000)
  C  softloop_existing/ds15/softloop__ds15__T0.1__replay.npz (N=600)
  D  pecs_ds15/interstellar_propulsion_review.npz             (N=1025)
  V1 softloop_existing/ds15/softloop__ds15__T2.0__replay.npz  (N=600)
  V2 softloop_existing/qwen35/softloop__qwen3_5__T1e-9.npz    (N=600)
  V3 softloop_existing/mamba130/softloop__mamba130__T1.4__replay.npz
  V4 softloop_existing/randqwen_g1.0/softloop__randqwen__T2.0__replay.npz

NOTE ON RR = 0.30
  The request said "RR = 0.3".  At RR = 0.30 the repetition examples saturate:
  the ds15 T=2 replay reaches DET 0.996, LAM 0.997, TT 44; the randQwen panel
  becomes a solid black wedge.  RR = 0.03 lies in the validated 0.02-0.10 band,
  keeps the structures readable, and is the value used in the paper text.
  The rr030/ folder is included in case 0.30 was intended.

REPRODUCE
  python scripts/rp_paper_figures.py      # individual PDFs + selected_rqa.csv
  python scripts/rp_paper_combined.py     # the two combined figures
  python scripts/rp_make_tables.py        # the three main tables
  python scripts/rp_make_supp_table.py    # optional per-model table
