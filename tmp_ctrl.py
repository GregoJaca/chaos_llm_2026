import json, os
for tag, p in [("mamba", "results/ctrl/mamba130/a1i_txt"),
               ("pythia", "results/ctrl/pythia410/a1i_txt"),
               ("randqwen", "results/ctrl/randqwen_g1.0/a1i_txt")]:
    m = os.path.join(p, "meta.json")
    if os.path.exists(m):
        j = json.load(open(m))
        print(tag, "W", j.get("window"), "layers", j.get("layers"), "steps", j.get("max_new_tokens"),
              "dirs", j.get("num_directions"), "r", j.get("radii"))
    else:
        print(tag, "no meta")
