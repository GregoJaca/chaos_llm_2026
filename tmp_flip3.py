import io
P = "analysis_update/pack_loop_flips.py"
s = io.open(P, encoding="utf-8").read()
s = s.replace("fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.0))",
              "fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.0))")
extra = r'''
ax = axes[2]
for name, tag in MODELS:
    for mode, c, lab in MODES:
        z = load(tag, mode)
        if z is None:
            continue
        dh = z["dh"][:, -1, :].astype(float)
        m = np.median(dh[1:], axis=0)
        ax.plot(np.arange(len(m))[1:], np.maximum(m[1:], 1e-9), color=c, lw=1.0,
                alpha=0.85, label=lab if name == MODELS[0][0] else None)
ax.set_yscale("log")
ax.set_xlabel("step $t$")
ax.set_ylabel(r"median $\|\delta h_t\|$ (absolute, model units)")
ax.set_title("(c) Absolute divergence: the scales differ by $10^3$", loc="left")
ax.legend(fontsize=7.2)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
save(fig, "pack_loop_flips.png")
'''
s = s.replace('fig.tight_layout()\nsave(fig, "pack_loop_flips.png")', extra, 1)
io.open(P, "w", encoding="utf-8").write(s)
print("added absolute panel")
