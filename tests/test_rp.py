import os
import sys
import tempfile
import unittest
import numpy as np
from scipy.spatial.distance import cdist

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from chaos_llm.rp.metrics import (
    compare_rps,
    compute_rqa,
    detect_loop_onset,
    make_surrogate,
    pairwise_distance,
    select_threshold,
    threshold_matrix,
)
from chaos_llm.rp.plotting import save_binary_rp, save_continuous_rp, save_diff_rp


def _brute_force_rqa(R: np.ndarray, theiler: int = 1, l_min: int = 2, v_min: int = 2):
    """Independent scalar reference implementation of Marwan (2007) RQA."""
    n, m = R.shape
    mask = np.zeros((n, m), dtype=bool)
    for i in range(n):
        for j in range(m):
            if abs(i - j) >= theiler:
                mask[i, j] = bool(R[i, j])
    symmetric = (n == m) and bool(np.array_equal(R, R.T))

    # Diagonal runs
    diag_runs = []
    k_start = theiler if symmetric else -(n - 1)
    for k in range(k_start, m):
        cur = 0
        for i in range(n):
            j = i + k
            if 0 <= j < m:
                if abs(i - j) >= theiler and mask[i, j]:
                    cur += 1
                else:
                    if cur >= l_min:
                        diag_runs.append(cur)
                    cur = 0
        if cur >= l_min:
            diag_runs.append(cur)

    # Vertical runs
    vert_runs = []
    for j in range(m):
        cur = 0
        for i in range(n):
            if mask[i, j]:
                cur += 1
            else:
                if cur >= v_min:
                    vert_runs.append(cur)
                cur = 0
        if cur >= v_min:
            vert_runs.append(cur)

    if symmetric:
        valid_upper = sum(1 for i in range(n) for j in range(i + theiler, m))
        rec_upper = sum(1 for i in range(n) for j in range(i + theiler, m) if mask[i, j])
        rr = rec_upper / valid_upper if valid_upper else 0.0
        det = sum(diag_runs) / rec_upper if rec_upper else 0.0
    else:
        valid_full = sum(1 for i in range(n) for j in range(m) if abs(i - j) >= theiler)
        rec_full = int(mask.sum())
        rr = rec_full / valid_full if valid_full else 0.0
        det = sum(diag_runs) / rec_full if rec_full else 0.0

    rec_full = int(mask.sum())
    lam = sum(vert_runs) / rec_full if rec_full else 0.0
    l_mean = float(np.mean(diag_runs)) if diag_runs else 0.0
    l_max = max(diag_runs) if diag_runs else 0
    tt = float(np.mean(vert_runs)) if vert_runs else 0.0
    v_max = max(vert_runs) if vert_runs else 0
    return {"rr": rr, "det": det, "l_mean": l_mean, "l_max": l_max, "lam": lam, "tt": tt, "v_max": v_max}


class TestRPModule(unittest.TestCase):
    def test_pairwise_distance_matches_scipy(self):
        rng = np.random.default_rng(42)
        X = rng.normal(loc=15.0, scale=2.5, size=(64, 128))
        Y = rng.normal(loc=14.5, scale=2.5, size=(48, 128))

        D_cos = pairwise_distance(X, metric="cosine", out_dtype=np.float64)
        ref_cos = cdist(X, X, metric="cosine")
        np.fill_diagonal(ref_cos, 0.0)
        self.assertTrue(np.allclose(D_cos, ref_cos, atol=1e-10))

        D_euc = pairwise_distance(X, metric="euclidean", out_dtype=np.float64)
        ref_euc = cdist(X, X, metric="euclidean")
        np.fill_diagonal(ref_euc, 0.0)
        self.assertTrue(np.allclose(D_euc, ref_euc, atol=1e-10))

        D_cross = pairwise_distance(X, Y, metric="cosine", out_dtype=np.float64)
        ref_cross = cdist(X, Y, metric="cosine")
        self.assertTrue(np.allclose(D_cross, ref_cross, atol=1e-10))

    def test_vectorized_rqa_matches_brute_force(self):
        rng = np.random.default_rng(7)
        for sym in [True, False]:
            if sym:
                A = rng.random((45, 45))
                R = ((A + A.T) * 0.5) < 0.25
                np.fill_diagonal(R, True)
            else:
                R = rng.random((35, 50)) < 0.22

            for theiler in [0, 1, 4]:
                fast = compute_rqa(R, theiler=theiler, symmetric=sym)
                slow = _brute_force_rqa(R, theiler=theiler)
                for k in ["rr", "det", "l_mean", "lam", "tt"]:
                    self.assertAlmostEqual(fast[k], slow[k], places=10, msg=f"sym={sym} w={theiler} k={k}")
                self.assertEqual(int(fast["l_max"]), int(slow["l_max"]))
                self.assertEqual(int(fast["v_max"]), int(slow["v_max"]))

    def test_threshold_methods_and_fan(self):
        rng = np.random.default_rng(123)
        X = rng.normal(size=(80, 32))
        D = pairwise_distance(X, metric="cosine")
        R_q, info_q = threshold_matrix(D, target_rr=0.05, method="quantile", theiler=1)
        self.assertAlmostEqual(info_q["actual_rr_theiler"], 0.05, delta=0.002)
        self.assertTrue(np.all(np.diag(R_q)))

        R_f, info_f = threshold_matrix(D, target_rr=0.05, method="fan", theiler=2)
        self.assertAlmostEqual(info_f["actual_rr_theiler"], 0.05, delta=0.015)

    def test_loop_onset_detection(self):
        prefix = np.arange(100, dtype=np.int32) + 1000
        loop_tail = np.tile([7, 8, 9], 20)
        toks = np.concatenate([prefix, loop_tail])
        res = detect_loop_onset(token_ids=toks)
        self.assertTrue(res["has_loop"])
        self.assertEqual(res["period"], 3)
        self.assertLessEqual(res["onset_idx"], 100)

        # Chaotic / unique token sequence has no loop
        no_loop = detect_loop_onset(token_ids=np.arange(150, dtype=np.int32))
        self.assertFalse(no_loop["has_loop"])

    def test_surrogates_and_compare_rps_and_plotting(self):
        t = np.linspace(0, 12 * np.pi, 120)
        X = np.stack([np.sin(t), np.cos(t), np.sin(2 * t + 0.3)], axis=1)
        X_noise = X + 0.01 * np.random.default_rng(1).normal(size=X.shape)

        S_phase = make_surrogate(X, kind="phase", seed=0)
        self.assertEqual(S_phase.shape, X.shape)
        self.assertTrue(np.allclose(S_phase.mean(0), X.mean(0), atol=1e-10))
        self.assertTrue(np.allclose(np.var(S_phase, axis=0), np.var(X, axis=0), atol=1e-6))

        D1 = pairwise_distance(X, metric="euclidean")
        D2 = pairwise_distance(X_noise, metric="euclidean")
        cmp = compare_rps(D1, D2, target_rr=0.05, X_a=X, X_b=X_noise, metric="euclidean")
        self.assertGreater(cmp["jaccard"], 0.6)
        self.assertIn("D_crp", cmp)

        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "bin.png")
            p2 = os.path.join(tmp, "diff.png")
            p3 = os.path.join(tmp, "cont.png")
            save_binary_rp(cmp["R_a"], p1, title="Test Binary RP", onset_idx=80)
            save_diff_rp(cmp["R_a"], cmp["R_b"], p2, title="Test Diff RP")
            save_continuous_rp(D1, p3, title="Test Cont RP")
            for p in (p1, p2, p3):
                self.assertTrue(os.path.exists(p) and os.path.getsize(p) > 2000)


if __name__ == "__main__":
    unittest.main()
