"""Diagnose the independent-sampling runs: how often do rows actually pick a
different token, and what does dh look like when they do?"""
import numpy as np
import os
import glob

for tag in ["ds15", "qwen25", "qwen34", "phi"]:
    p = f"results/longloop/{tag}/T1.0/ind/softloop.npz"
    q = f"results/longloop/{tag}/T1.0/crn/softloop.npz"
    if not os.path.exists(p):
        print(tag, "no ind run"); continue
    z = np.load(p, allow_pickle=True)
    fed = z["fed_ids"]                    # (B, steps)
    dh = z["dh"][:, -1, :].astype(float)  # (B, steps)
    ref = fed[0]
    mism = (fed != ref[None, :])          # (B, steps)
    # per row: fraction of steps sampling a token different from the reference
    frac = mism.mean(axis=1)
    # first step at which each row departs
    first = [int(np.argmax(m)) if m.any() else -1 for m in mism]
    a = dh / np.maximum(dh[:, [1]], 1e-30)
    print("%-8s rows=%d  mean mismatch=%.3f  first departure steps=%s" % (
        tag, fed.shape[0], frac.mean(), first[:8]))
    print("          dh/dh1 at t=50,200,end: median %.2f %.2f %.2f | max %.2f %.2f %.2f" % (
        np.median(a[:, 50]), np.median(a[:, 200]), np.median(a[:, -1]),
        a[:, 50].max(), a[:, 200].max(), a[:, -1].max()))
    # split rows by whether they ever departed
    ever = mism.any(axis=1)
    if ever.any():
        print("          rows that never depart: dh(end)=%.2f ; rows that depart: dh(end)=%.2f (n=%d/%d)" % (
            np.median(a[~ever, -1]) if (~ever).any() else np.nan,
            np.median(a[ever, -1]), ever.sum(), len(ever)))
    if os.path.exists(q):
        zc = np.load(q, allow_pickle=True)
        fc = zc["fed_ids"]
        print("          CRN mismatch (should be 0):", int((fc != fc[0][None, :]).sum()))
