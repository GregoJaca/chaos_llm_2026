"""Create x11 queue copies with a separate output root."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "x11_queues"
OUT.mkdir(exist_ok=True)
for name in ["temp_ouro14_fp32.jsonl", "temp_ouro26_fp32.jsonl",
             "rR_ouro14_fp32.jsonl", "rR_ouro26_fp32.jsonl"]:
    rows = [json.loads(x) for x in (HERE / name).read_text(encoding="utf-8").splitlines() if x.strip()]
    for row in rows:
        row["out"] = row["out"].replace("/home/grego/LLM/looped_runs", "/home/grego/LLM/looped_runs_x11")
        row["dirs"] = 8  # T4 memory limit; keeps long-horizon KV cache feasible.
        if "ouro26" in name:
            row["dirs"] = 4
        if name.startswith("temp_"):
            row["steps"] = 400 if "ouro26" in name else 500
        elif "ouro26" in name:
            row["steps"] = 300
    (OUT / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(OUT / name, len(rows))
