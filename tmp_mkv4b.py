import io

src = "scripts/queue_v4_x11.sh"
s = io.open(src, encoding="utf-8").read()
iA = s.index("# ---------------- A. prompt 1")
iE = s.index("# ---------------- E. top-k alignment probe")
iF = s.index("# ---------------- F. attention")
pre, AtoD, E, rest = s[:iA], s[iA:iE], s[iE:iF], s[iF:]
E = E.replace("# ---------------- E. top-k alignment probe (32 directions, 3 tokens)",
              "# ---------------- E0. FIRST: top-k alignment probe (32 directions, 3 tokens)")
out = pre + E + AtoD + rest
# force LF endings (the remote bash chokes on CRLF)
out = out.replace("\r\n", "\n").replace("\r", "\n")
io.open("scripts/queue_v4b_x11.sh", "w", encoding="utf-8", newline="\n").write(out)
print("rebuilt v4b, bytes:", len(out))
