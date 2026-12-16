import sys
import numpy as np

path = sys.argv[1]
d = np.load(path, allow_pickle=True)
for k in d.files:
    a = d[k]
    if a.dtype.kind in "fiu" and a.size:
        print(f"{k}: shape={a.shape} dtype={a.dtype} min={np.nanmin(a):.4g} max={np.nanmax(a):.4g}")
    else:
        print(f"{k}: shape={a.shape} dtype={a.dtype}")
for k in ["dh_read", "hn_read", "dh_pass", "m_ref", "m_rows", "ent_rows", "top1_rows", "flips", "exit_exp_rows", "hn_pass"]:
    if k in d.files:
        a = d[k]
        print(k, "first 4 steps:", a[..., :4] if a.ndim <= 2 else a.reshape(a.shape[0], -1)[:, :4])
