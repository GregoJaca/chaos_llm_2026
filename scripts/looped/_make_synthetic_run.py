"""Create a synthetic saved-state run to smoke-test analyze_all / rp suite."""
import json
import os

import numpy as np

root = os.path.join("results", "looped", "_synthetic", "toy_fp32", "p0", "main", "loop")
os.makedirs(root, exist_ok=True)
rng = np.random.default_rng(0)
T, K, R, nl = 120, 4, 3, 5
D = 32
# reference trajectory: slow drift + a periodic limit cycle
t = np.arange(T)[:, None]
base = np.concatenate([np.sin(2 * np.pi * t / 17), np.cos(2 * np.pi * t / 17),
                       np.linspace(0, 1, T)[:, None] * 0.1,
                       rng.normal(0, 0.05, (T, D - 3))], axis=1)
h_ref_read = base.astype(np.float16)
h_ref_pass = np.stack([(base * (1 + 0.1 * p)).astype(np.float16) for p in range(R)], 0)
h_ref_layers = np.stack([(base * (1 + 0.05 * li)).astype(np.float16) for li in range(nl)], 0)
dh_read = np.abs(rng.normal(1, 0.2, (K, T))).astype(np.float32)
dh_read[:, 40:] *= 10
dh_pass = np.stack([dh_read * (p + 1) for p in range(R)], 1).astype(np.float32)
dh_lp = np.stack([np.stack([dh_pass[:, p] * (li + 1) * 0.1 for p in range(R)], 1)
                  for li in range(nl)], 1).astype(np.float32)
hn_lp = np.ones((nl, R, T), np.float32) * 10
flips = np.zeros((K, T), np.int64)
flips[:, 40:] = 1
np.savez(os.path.join(root, "softloop.npz"),
         dh_lp=dh_lp, hn_lp=hn_lp, dh_read=dh_read, hn_read=np.ones(T, np.float32) * 10,
         dh_pass=dh_pass, hn_pass=np.ones((R, T), np.float32) * 10,
         m_ref=rng.uniform(1, 3, T), ent_ref=rng.uniform(0, 2, T),
         top1_ref=rng.integers(0, 500, T), top2_ref=rng.integers(0, 500, T),
         top1_rows=rng.integers(0, 500, (K, T)), m_rows=rng.uniform(1, 3, (K, T)),
         ent_rows=rng.uniform(0, 2, (K, T)), flips=flips,
         e_ref=rng.normal(0, 1, (T, D)), fed_ids=rng.integers(0, 500, (K, T)),
         exit_pdf_rows=np.full((K, R, T), 1.0 / R), exit_exp_rows=np.ones((K, T)),
         prompt_ids=rng.integers(0, 500, 8), layers=np.arange(nl), R=np.asarray(R),
         r=np.asarray(1.0, np.float32), dirs=np.asarray(K), steps=np.asarray(T),
         h_ref_read=h_ref_read, h_ref_pass=h_ref_pass, h_ref_layers=h_ref_layers)
json.dump(dict(model="toy", family="ouro", random_init=False, dtype="float32", R=R,
               prompt="toy prompt", steps=T, dirs=K, r=1.0, mode="loop",
               layers=list(range(nl)), hidden_size=D, n_layers=nl, no_lp=False,
               wall_s=1.0, prompt_index=0), open(os.path.join(root, "meta.json"), "w"))
print("wrote", root)
