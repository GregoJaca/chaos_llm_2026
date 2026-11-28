import io

P = "analysis_update/pack_loop_sampling.py"
s = io.open(P, encoding="utf-8").read()
s = s.replace('("crn", "#1f77b4", "--", "CRN (same draw)")',
              '("crn", "#1f77b4", "--", "CRN (shared token)")')
s = s.replace('("ind", "#2ca02c", ":", "independent")',
              '("replay", "#2ca02c", ":", "replay (frozen orbit)")')
s = s.replace('("ind", "#2ca02c", "independent")]',
              '("replay", "#2ca02c", "replay")]')
io.open(P, "w", encoding="utf-8").write(s)
print("patched sampling figures")

P2 = "analysis_update/pack_loop_flips.py"
s2 = io.open(P2, encoding="utf-8").read()
s2 = s2.replace('''MODES = [("loop", "#d62728", "soft loop (mean)"), ("replay", "#1f77b4", "replay"),
         ("crn", "#2ca02c", "CRN (shared token)"), ("ind", "#9467bd", "independent")]''',
                '''MODES = [("loop", "#d62728", "soft loop (mean)"), ("crn", "#2ca02c", "CRN (shared token)"),
         ("replay", "#1f77b4", "replay (frozen orbit)")]''')
io.open(P2, "w", encoding="utf-8").write(s2)
print("patched flips figure (independent removed)")
