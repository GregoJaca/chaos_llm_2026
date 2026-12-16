import os, urllib.request

d = os.path.join(os.path.dirname(__file__), "hf_code")
os.makedirs(d, exist_ok=True)
targets = {
    "ouro": ["ByteDance/Ouro-2.6B", ["configuration_ouro.py", "modeling_ouro.py", "README.md"]],
    "huginn": ["tomg-group-umd/huginn-0125", ["raven_config_minimal.py", "raven_modeling_minimal.py", "README.md"]],
    "sensenova": ["sensenova/SenseNova-Loop-9B", ["modeling_sensenova_loop.py", "README.md", "configuration_sensenova_loop.py"]],
}
for k, (repo, files) in targets.items():
    for f in files:
        out = os.path.join(d, f"{k}__{f}")
        try:
            data = urllib.request.urlopen(f"https://huggingface.co/{repo}/raw/main/{f}", timeout=60).read()
            open(out, "wb").write(data)
            print("OK", out, len(data))
        except Exception as e:
            print("ERR", out, e)
