"""Persistent inference worker for looped-model experiments.

Loads one model/adapter once, then executes a JSONL queue of generate jobs.
Each queue line is a dict of CLI options (out, mode, prompt, prompt-index, R,
steps, dirs, r, seed, ref-file, temp, sample-seed, no-lp, save-states, ...).

Usage:
  python -m chaos_llm.looped.worker --model PATH --family ouro --dtype float32 \
      --queue jobs.jsonl [--random-init]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import torch

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO not in sys.path and os.path.isdir(os.path.join(_REPO, "src")):
    sys.path.insert(0, os.path.join(_REPO, "src"))

from chaos_llm.looped.generate import build_argparser, load_adapter, run_job, remove_component_hooks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--family", default="auto")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--init-seed", type=int, default=None,
                    help="optional torch seed for random weight initialization")
    ap.add_argument("--queue", required=True)
    ap.add_argument("--skip-existing", action="store_true", default=True)
    args = ap.parse_args()

    t0 = time.time()
    if args.random_init and args.init_seed is not None:
        torch.manual_seed(args.init_seed)
        torch.cuda.manual_seed_all(args.init_seed)
    print(f"[worker] loading {args.model} {args.dtype} family={args.family} "
          f"random_init={args.random_init}", flush=True)
    ad, family = load_adapter(args.model, args.family, args.dtype, None, args.random_init)
    print(f"[worker] loaded in {time.time()-t0:.1f}s; default R={ad.default_R} "
          f"hidden={ad.hidden_size} layers={ad.n_layers}", flush=True)

    parser = build_argparser()
    jobs = []
    with open(args.queue, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                jobs.append(json.loads(line))
    print(f"[worker] {len(jobs)} jobs", flush=True)

    ok = 0
    fail = 0
    for i, job in enumerate(jobs):
        out = job.get("out")
        if args.skip_existing and out and os.path.exists(os.path.join(out, "softloop.npz")) and os.path.exists(os.path.join(out, "meta.json")):
            print(f"[worker] {i+1}/{len(jobs)} skip existing {out}", flush=True)
            continue
        # build a full namespace from parser defaults
        base = ["--model", args.model, "--prompt", job.get("prompt", "@prompts_long2.txt"),
                "--out", out or "/tmp/looped_out"]
        ns = parser.parse_args(base)
        ns.model = args.model
        ns.family = family
        ns.dtype = args.dtype
        ns.random_init = bool(args.random_init)
        for k, v in job.items():
            setattr(ns, k, v)
        if out:
            os.makedirs(out, exist_ok=True)
        print(f"[worker] {i+1}/{len(jobs)} start {ns.mode} r={ns.r} R={ns.R} "
              f"steps={ns.steps} K={ns.dirs} out={ns.out}", flush=True)
        t1 = time.time()
        try:
            run_job(ad, family, ns)
            ok += 1
            print(f"[worker] done {i+1}/{len(jobs)} in {time.time()-t1:.1f}s", flush=True)
        except Exception as e:
            fail += 1
            print(f"[worker] FAILED {i+1}/{len(jobs)}: {e!r}", flush=True)
            traceback.print_exc()
            remove_component_hooks(ad)
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
    print(f"[worker] finished ok={ok} fail={fail} total={time.time()-t0:.1f}s", flush=True)
    # A nonzero status lets the master retry only unfinished/failed jobs; successful
    # outputs are skipped on the next pass. One bad job never kills the queue.
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
