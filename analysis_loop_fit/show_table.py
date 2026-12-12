import json
D = json.load(open("analysis_loop_fit/fits_l1600.json"))
forms = ["hill1", "weib1", "weib_delay", "hill_delay", "logistic_shift", "exp1", "hill_off", "log1", "exp_creep"]
print("R2")
print("model".ljust(16), " ".join(f"{f[:8]:>9}" for f in forms))
for k, v in D.items():
    r = {f["name"]: f for f in v["fits"]}
    print(k.split("__")[0].ljust(16), " ".join(f"{r[f]['r2']:9.4f}" if f in r else "        -" for f in forms))
print("\nBIC")
for k, v in D.items():
    r = {f["name"]: f for f in v["fits"]}
    print(k.split("__")[0].ljust(16), " ".join(f"{r[f]['bic']:9.1f}" if f in r else "        -" for f in forms))
