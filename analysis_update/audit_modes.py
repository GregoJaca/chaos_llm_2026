"""Audit CRN and replay for the same class of error that affected 'independent'.

For each mode we check:
  1. is the reference row really unperturbed (row 0 identical in every mode)?
  2. are the *inputs* what the mode says they are?
       replay: every row must receive the SAME recorded e_ref, and that e_ref must
               equal the loop run's e_ref bit for bit (same orbit);
       crn   : every row must receive the SAME hard token, and that token must be
               the one sampled from the reference row's distribution;
  3. does the distance already start large (the 'independent' trap)?
       ||dh_1|| / ||h_1|| and ||dh_1|| / r  per mode.
"""
import numpy as np
import os

MODELS = {"ds15": ("DeepSeek-1.5B", 0.03), "qwen25": ("Qwen2.5-3B", 0.03),
          "qwen34": ("Qwen3-4B", 0.03), "phi": ("Phi-4-mini", 0.1),
          "mamba": ("Mamba-130m", 0.03), "pythia": ("Pythia-410m", 0.1),
          "randqwen": ("randQwen", 0.03)}
MODES = ["loop", "replay", "crn", "ind"]


def load(tag, mode):
    for root in ("results/longloop", "results/longloop_v3b"):
        p = os.path.join(root, tag, "T1.0", mode, "softloop.npz")
        if os.path.exists(p):
            return p, np.load(p, allow_pickle=True)
    return None, None


print("%-9s %-7s %s" % ("model", "mode", "checks"))
for tag, (name, r) in MODELS.items():
    pl, zl = load(tag, "loop")
    if zl is None:
        continue
    for mode in MODES:
        p, z = load(tag, mode)
        if z is None:
            continue
        notes = []
        # 1. reference row identical to the loop's reference row
        if "e_ref" in z.files and "e_ref" in zl.files:
            notes.append("e_ref==loop:%s" % np.array_equal(z["e_ref"], zl["e_ref"]))
        # 2. inputs
        if mode == "replay":
            # every row must get the recorded orbit -> fed tokens are irrelevant,
            # but dh must be identical across rows at t=0 only if the prompt is
            # identical (it is not), so instead check the decay pattern
            dh = z["dh"][:, -1, :].astype(float)
            notes.append("dh(t=1)/dh(t=T)=%.1f" % (dh[:, 1].mean() / max(dh[:, -1].mean(), 1e-30)))
        if mode == "crn" and "fed_ids" in z.files:
            fed = z["fed_ids"]
            same = bool((fed == fed[0][None, :]).all())
            notes.append("all rows same token:%s" % same)
            # the CRN token must be drawn from the *reference* row's distribution,
            # so it should be reasonably frequent under the reference's own argmax:
            if "top1_ref" in z.files:
                hit = float((fed[0] == z["top1_ref"]).mean())
                notes.append("CRN token == ref argmax: %.2f" % hit)
        if mode == "ind" and "fed_ids" in z.files:
            fed = z["fed_ids"]
            notes.append("rows differ: %.2f" % float((fed != fed[0][None, :]).mean()))
        # 3. starting distance
        dhn = z["dh"][:, -1, :].astype(float)
        h0 = z["h0n"][-1].astype(float) if "h0n" in z.files else None
        s = "dh1/r=%.1f" % (np.median(dhn[:, 1]) / r)
        if h0 is not None:
            s += " dh1/|h|=%.4f" % (np.median(dhn[:, 1]) / max(np.median(h0[1]), 1e-30))
        notes.append(s)
        print("%-9s %-7s %s" % (name, mode, "  ".join(notes)))
    print()
