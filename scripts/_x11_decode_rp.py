import numpy as np
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("/u0/grego/LLM/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/snapshots/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562")
for name, path in [
    ("linguistics", "/u0/grego/LLM/rp_extracted/ar_existing/ds15/ar_long_traj4/linguistics_syntax.npz"),
    ("p5", "/u0/grego/LLM/rp_extracted/ar_existing/ds15/ar_long4k/p5.npz"),
]:
    d = np.load(path, allow_pickle=True)
    ids = d["gen_ids"]
    print("=" * 20, name, len(ids))
    for lo, hi in [(0, 80), (80, 180), (180, 320), (320, 520), (520, 800), (800, min(1200, len(ids)))]:
        txt = tok.decode(ids[lo:hi], skip_special_tokens=True)
        print(f"--- tokens {lo}:{hi} ---")
        print(txt[:900].replace("\n", "\\n"))
