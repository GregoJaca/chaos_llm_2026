import io
P = "src/chaos_llm/run_topk.py"
s = io.open(P, encoding="utf-8").read()

# 1) guard the per-layer basis: a non-finite JVP (fp16 overflow) must not kill the run
s = s.replace("""                Z = torch.stack(Z, dim=1)
                Q, R = torch.linalg.qr(Z)
                dg = torch.abs(torch.diag(R))
            sig[ti, l] = dg.detach().cpu().numpy()[:k]
            Qc = Q.detach()                      # (D,k) orthonormal basis""",
"""                Z = torch.stack(Z, dim=1)
                if not torch.isfinite(Z).all():
                    break
                Q, R = torch.linalg.qr(Z)
                dg = torch.abs(torch.diag(R))
            if not torch.isfinite(Q).all() or not torch.isfinite(dg).all():
                bases.append(None)
                continue
            sig[ti, l] = dg.detach().cpu().numpy()[:k]
            Qc = Q.detach()                      # (D,k) orthonormal basis""")

# 2) NaN-safe principal angles
s = s.replace("""                C = (A_[:, :kk].T @ B_[:, :kk]).cpu().numpy()
                sv = np.linalg.svd(C, compute_uv=False)
                theta[ti, l, j] = float(np.degrees(np.arccos(np.clip(sv.min(), -1, 1))))""",
"""                C = (A_[:, :kk].T @ B_[:, :kk]).cpu().numpy()
                if not np.all(np.isfinite(C)):
                    continue
                try:
                    sv = np.linalg.svd(C, compute_uv=False)
                except np.linalg.LinAlgError:
                    continue
                theta[ti, l, j] = float(np.degrees(np.arccos(np.clip(sv.min(), -1, 1))))""")

# 3) free the perturbed hidden states layer by layer after their deltas are used
s = s.replace("""            hnorm[ti, l] = float(H[l][0, t].float().norm())""",
"""            hnorm[ti, l] = float(H[l][0, t].float().norm())
            Hp[l] = None""")
s = s.replace("""        for l in range(nL - 1):
            A_ = bases[l]
            B_ = bases[l + 1]""",
"""        for l in range(nL - 1):
            A_ = bases[l]
            B_ = bases[l + 1]
            if A_ is None or B_ is None:
                continue""")

io.open(P, "w", encoding="utf-8").write(s)
print("probe hardened")
