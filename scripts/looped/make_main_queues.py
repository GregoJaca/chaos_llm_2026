"""Generate main-long-horizon queues for calibrated looped-LM runs.

Outputs per model/variant:
  scripts/looped/main_p0_<tag>.jsonl        prompt 0 long horizon (K=16, 400 steps)
  scripts/looped/main_rand_<tag>.jsonl      random-init control (K=8, 250 steps)
  scripts/looped/main_extra_<tag>.jsonl     prompts 1..5 (K=8, 250 steps) [--extra]

Mode order per prompt: ar -> tf (ref ar) -> loop -> replay (ref loop) -> crn.
TF uses --ref-file <ar softloop.npz>; replay uses --ref-file <loop softloop.npz>.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def jobs_for_prompt(tag, m, pi, steps, K, save_layers, save_states, no_lp, root_kind, cfg):
    out_root = cfg["runs_root"]
    if root_kind == "main":
        base = f"{out_root}/{tag}/p{int(pi)}/main"
    elif root_kind == "rand":
        base = f"{out_root}/{tag}/rand/p{int(pi)}/main"
    else:
        raise ValueError(root_kind)
    jobs = []
    for mode in cfg["modes"]:
        job = dict(
            mode=mode,
            prompt=cfg["prompts"],
            prompt_index=int(pi),
            steps=int(steps),
            dirs=int(K),
            R=int(m["R"]),
            r=float(m["r"]),
            seed=int(cfg["seed"]),
            temp=float(cfg["temp"]),
            no_lp=bool(no_lp),
            save_states=bool(save_states),
            out=f"{base}/{mode}",
        )
        if save_layers:
            job["save_layers"] = ",".join(str(x) for x in save_layers)
        if mode == "tf":
            job["ref_file"] = f"{base}/ar/softloop.npz"
        if mode == "replay":
            job["ref_file"] = f"{base}/loop/softloop.npz"
        jobs.append(job)
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "main_config.json"))
    ap.add_argument("--tag", default="", help="only this model tag")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--dirs", type=int, default=16)
    ap.add_argument("--rand-steps", type=int, default=250)
    ap.add_argument("--rand-dirs", type=int, default=8)
    ap.add_argument("--extra-prompts", default="", help="comma list of prompt indices, e.g. 1,2,3")
    ap.add_argument("--extra-steps", type=int, default=250)
    ap.add_argument("--extra-dirs", type=int, default=8)
    args = ap.parse_args()

    cfg = json.load(open(args.config))
    for tag, m in cfg["models"].items():
        if args.tag and tag != args.tag:
            continue
        # trained prompt 0
        p = os.path.join(HERE, f"main_p0_{tag}.jsonl")
        with open(p, "w", newline="\n") as f:
            for j in jobs_for_prompt(tag, m, 0, args.steps, args.dirs, m.get("layers"),
                                     True, False, "main", cfg):
                f.write(json.dumps(j) + "\n")
        # random-init prompt 0 control
        p = os.path.join(HERE, f"main_rand_{tag}.jsonl")
        with open(p, "w", newline="\n") as f:
            for j in jobs_for_prompt(tag, m, 0, args.rand_steps, args.rand_dirs, None,
                                     False, True, "rand", cfg):
                f.write(json.dumps(j) + "\n")
        # extra prompts
        pis = [int(x) for x in args.extra_prompts.split(",") if x.strip() != ""]
        if pis:
            p = os.path.join(HERE, f"main_extra_{tag}.jsonl")
            with open(p, "w", newline="\n") as f:
                for pi in pis:
                    # save states for prompt 1 (for RP diversity), not others
                    for j in jobs_for_prompt(tag, m, pi, args.extra_steps, args.extra_dirs,
                                             m.get("layers") if pi == 1 else None,
                                             pi == 1, True, "main", cfg):
                        f.write(json.dumps(j) + "\n")
        print("wrote", tag, "r=", m["r"], "R=", m["R"], "layers=", m.get("layers"))


if __name__ == "__main__":
    main()
