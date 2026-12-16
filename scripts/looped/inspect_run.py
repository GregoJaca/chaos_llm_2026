import sys, json
import numpy as np

for p in sys.argv[1:]:
    print("==", p)
    try:
        print(json.dumps(json.load(open(p + "/meta.json")))[:500])
    except Exception as e:
        print("no meta", e)
    d = np.load(p + "/softloop.npz", allow_pickle=True)
    for k in d.files:
        a = d[k]
        if a.dtype.kind in "fiu" and a.size:
            print(f"  {k}: {a.shape} {a.dtype} min={np.nanmin(a):.4g} max={np.nanmax(a):.4g}")
        else:
            print(f"  {k}: {a.shape} {a.dtype}")
    if "dh_read" in d.files:
        print("  dh_read @0,1,5,-1:", d["dh_read"][:, [0, 1, min(5, d["dh_read"].shape[1]-1), -1]])
        print("  hn_read @0,5,-1:", d["hn_read"][[0, min(5, len(d["hn_read"])-1), -1]])
    if "dh_pass" in d.files:
        print("  dh_pass max over K last step per pass:", np.nanmax(d["dh_pass"][:, :, -1], axis=0))
        print("  hn_pass ref per pass last step:", d["hn_pass"][:, -1])
    if "dh_lp" in d.files and d["dh_lp"].size:
        a = d["dh_lp"]
        print("  layers:", d["layers"], "nan:", int(np.isnan(a).sum()))
        print("  dh_lp max over K,pass,steps per layer:", np.nanmax(a, axis=(0, 2, 3)))
        print("  dh_lp first step max over K,steps per layer:", np.nanmax(a[..., 0], axis=(0, 2)))
    if "top1_ref" in d.files:
        print("  top1_ref[:10]:", d["top1_ref"][:10])
