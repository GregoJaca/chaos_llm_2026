import re
from pathlib import Path

root = Path("writing/Chaos_in_LLM")
s = (root / "main.tex").read_text(encoding="utf-8")

print("brace balance:", s.count("{") - s.count("}"))
print("begin/end:", len(re.findall(r"\\begin\{", s)) - len(re.findall(r"\\end\{", s)))

for m in re.findall(r"\\input\{([^}]+)\}", s):
    p = root / m
    print("INPUT", p.exists(), m)

for m in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", s):
    if "RP/paper_selected" in m:
        print("GRAPHIC", (root / m).exists(), m)

# table column consistency
for tf in sorted((root / "figures_pdf/RP/paper_selected").glob("tab_*.tex")):
    t = tf.read_text(encoding="utf-8")
    spec = re.search(r"\\begin\{tabular\}\{([^}]+)\}", t)
    if not spec:
        print("NO SPEC", tf.name)
        continue
    ncol = len(spec.group(1).replace("|", ""))
    bad = []
    body = t.split("\\midrule", 1)[1] if "\\midrule" in t else t
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith(("\\midrule", "\\bottomrule", "\\end", "\\caption", "\\label")):
            continue
        if "&" in line:
            cells = line.rstrip("\\").count("&") + 1
            if cells != ncol:
                bad.append((cells, line[:80]))
    print("TABLE", tf.name, "cols", ncol, "bad", bad if bad else "ok")
