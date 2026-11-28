import numpy as np, os, sys
sys.path.insert(0, "analysis_update")
from cache import HERE
for tag in ["ds15", "qwen25", "phi", "randqwen"]:
    p = os.path.join(HERE, "results/update", f"topk_{tag}", "topk.npz")
    z = np.load(p, allow_pickle=True)
    a = z["align"]; n = z["norms"]; s = z["sig"]
    print("=" * 60)
    print(tag, "align", a.shape, "norms", n.shape)
    for kk in range(a.shape[-1]):
        v = a[:, :, :, kk]
        print("  k-idx", kk, "mean %.3f median %.3f min %.3f max %.3f frac=1: %.2f" % (
            np.nanmean(v), np.nanmedian(v), np.nanmin(v), np.nanmax(v), np.mean(v > 0.999)))
    print("  sigma_1..3 per layer (first token):",
          np.round(np.median(s[0, :, :3], axis=0), 3))
    print("  norms: median per layer (first token):",
          np.round(np.median(n[0], axis=1)[:8], 4))
    print("  ratio sigma2/sigma1:", np.round(np.median(s[:, :, 1] / s[:, :, 0]), 3),
          " sigma10/sigma1:", np.round(np.median(s[:, :, -1] / s[:, :, 0]), 4))
