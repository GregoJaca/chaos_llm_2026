"""Aggregate the broad RR=0.03 RQA table into paper-ready layer/mode/model summaries."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "results" / "rp_paper" / "rqa_all_rr003.csv"
OUT = ROOT / "results" / "rp_paper"

rows = list(csv.DictReader(open(IN, encoding="utf-8")))
for r in rows:
    r["N"] = int(r["N"])
    for k in ("det", "lam", "tt", "l_mean"):
        r[k] = float(r[k])

by = {}
for r in rows:
    by.setdefault(r["relpath"], {})[r["layer"]] = r
pairs = [(v["first"], v["last"]) for v in by.values() if "first" in v and "last" in v]
print(f"{len(rows)} rows, {len(pairs)} paired trajectories")


def summarize(pairs, label):
    if len(pairs) < 3:
        return None
    d1 = np.array([a["det"] for a, b in pairs])
    d2 = np.array([b["det"] for a, b in pairs])
    l1 = np.array([a["lam"] for a, b in pairs])
    l2 = np.array([b["lam"] for a, b in pairs])
    t1 = np.array([a["tt"] for a, b in pairs])
    t2 = np.array([b["tt"] for a, b in pairs])
    try:
        p_det = wilcoxon(d2 - d1).pvalue
    except Exception:
        p_det = float("nan")
    frac_up = float(np.mean(d2 > d1))
    return dict(
        group=label, n=len(pairs),
        det_first=float(d1.mean()), det_last=float(d2.mean()),
        det_delta=float((d2 - d1).mean()), det_pct=float(100 * (d2.mean() / d1.mean() - 1)),
        det_up_frac=frac_up, det_p=p_det,
        lam_first=float(l1.mean()), lam_last=float(l2.mean()),
        lam_delta=float((l2 - l1).mean()),
        tt_first=float(t1.mean()), tt_last=float(t2.mean()),
        tt_delta=float((t2 - t1).mean()),
    )


pooled = summarize(pairs, "all")
print("\nPOOLED")
for k, v in pooled.items():
    print(f"  {k}: {v}")

MODE_GROUP = {
    "ar_greedy": "AR", "free_run_ar": "AR", "ar_pecs": "AR", "ind": "AR",
    "teacher_forced": "Teacher-forced",
    "loop": "Closed loop", "soft_loop": "Closed loop",
    "replay": "Replay",
}
by_mode = {}
for a, b in pairs:
    label = MODE_GROUP.get(a["mode"])
    if label is None:
        continue
    by_mode.setdefault(label, []).append((a, b))
mode_rows = [summarize(v, k) for k, v in sorted(by_mode.items()) if len(v) >= 5]
mode_rows = [r for r in mode_rows if r]
print("\nBY MODE")
for r in mode_rows:
    print(f"  {r['group']:18s} n={r['n']:3d} DET {r['det_first']:.3f}->{r['det_last']:.3f} "
          f"(+{r['det_pct']:.0f}%, up {100*r['det_up_frac']:.0f}%, p={r['det_p']:.1e}) "
          f"LAM {r['lam_first']:.3f}->{r['lam_last']:.3f} TT {r['tt_first']:.2f}->{r['tt_last']:.2f}")

AR_SET = {"ar_greedy", "free_run_ar", "ar_pecs", "ind"}
by_model = {}
for a, b in pairs:
    if a["mode"] not in AR_SET:
        continue
    by_model.setdefault(a["model"], []).append((a, b))
model_rows = [summarize(v, k) for k, v in sorted(by_model.items()) if len(v) >= 5]
model_rows = [r for r in model_rows if r]
print("\nBY MODEL")
for r in model_rows:
    print(f"  {r['group']:16s} n={r['n']:3d} DET {r['det_first']:.3f}->{r['det_last']:.3f} "
          f"(+{r['det_pct']:.0f}%, up {100*r['det_up_frac']:.0f}%) "
          f"LAM {r['lam_first']:.3f}->{r['lam_last']:.3f}")

for name, data in (("table_layer_pooled.csv", [pooled]),
                   ("table_layer_by_mode.csv", mode_rows),
                   ("table_layer_by_model.csv", model_rows)):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
        w.writeheader()
        w.writerows(data)
    print("wrote", OUT / name)
