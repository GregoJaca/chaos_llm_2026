import json, sys, urllib.request

for repo in sys.argv[1:]:
    print("=" * 20, repo)
    try:
        d = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=60))
        files = [s["rfilename"] for s in d["siblings"]]
        print("files:", [f for f in files if f.endswith((".json", ".py", ".md"))][:30])
        big = [s for s in d["siblings"] if s["rfilename"].endswith((".safetensors", ".bin", ".gguf"))]
        print("nbig:", len(big), [b["rfilename"] for b in big[:8]])
    except Exception as e:
        print("ERR", e)
    for fn in ("config.json",):
        try:
            cfg = json.load(urllib.request.urlopen(f"https://huggingface.co/{repo}/raw/main/{fn}", timeout=60))
            print(fn, json.dumps(cfg)[:2500])
        except Exception as e:
            print(fn, "ERR", e)
