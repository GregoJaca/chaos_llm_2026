"""Second-wave and replication queues for the 60-72 hour dual-GPU campaign.

These are launched after the initial master releases its host lock. Outputs are
new except for explicit recovery queues, whose completed cells are skipped.
"""
import json
from pathlib import Path

OUT = Path(r'C:\Users\hjaca\AppData\Local\Temp\opencode\deep_campaign_extension')
OUT.mkdir(parents=True, exist_ok=True)
SPARK = '/home/grego/LLM/looped_runs/deep_campaign'
BROAD = {
    'ouro14_fp32': (16, 600, 8), 'ouro26_fp32': (16, 500, 4), 'huginn_fp32': (24, 600, 8),
    'sensenova_fp32': (12, 600, 8), 'inkling_fp32': (8, 800, 8), 'inkling_base_fp32': (8, 800, 8),
}
KEY = {
    'ouro14_fp32': [2, 5, 8], 'ouro26_fp32': [4, 8, 12], 'huginn_fp32': [4, 8, 16],
    'sensenova_fp32': [2, 4, 8], 'inkling_fp32': [3, 5], 'inkling_base_fp32': [3, 5],
}
STATE_N = {'ouro14_fp32': 800, 'ouro26_fp32': 600, 'huginn_fp32': 800,
           'sensenova_fp32': 800, 'inkling_fp32': 1000, 'inkling_base_fp32': 1000}


def job(tag, phase, *, mode, R, prompt=0, steps=800, dirs=8, seed=7101,
        temp=1.0, alpha=1.0, minimal=True, states=False, all_rows=False,
        no_lp=True, save_layers='', sample_independent=False, save_cache=False,
        resume_from='', resume_allow_temp_change=False, component='', component_scale=1.0,
        component_layers=''):
    suffix = ''
    if 'alpha' in phase:
        suffix += f'/a{alpha:g}'
    if 'temp' in phase:
        suffix += f'/T{temp:g}'
    if 'seed' in phase:
        suffix += f'/s{seed}'
    if resume_from:
        suffix += '/seg1'
    d = dict(mode=mode, prompt='@prompts_long2.txt', prompt_index=prompt,
             steps=steps, dirs=dirs, R=R, r=.001, seed=seed, temp=temp,
             loop_alpha=alpha, no_lp=no_lp, minimal=minimal,
             save_states=states, save_readout_only=True, save_all_rows=all_rows,
             save_layers=save_layers, sample_independent=sample_independent,
             sample_seed=1234 + seed % 1000, save_cache=save_cache,
             component=component, component_scale=component_scale, component_layers=component_layers,
             resume_from=resume_from, resume_allow_temp_change=resume_allow_temp_change,
             out=f'{SPARK}/{tag}/p{prompt}/{phase}/R{R}{suffix}/{mode}')
    return d


def write(name, rows):
    (OUT / name).write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    print(name, len(rows))


# Recover any broad-sweep queue interrupted by a host/model-load failure.
# Outputs are identical to the first wave, so completed cells are skipped.
for tag, (rmax, steps, dirs) in BROAD.items():
    rows = [job(tag, 'R_sweep', mode=m, R=R, prompt=p, steps=steps, dirs=dirs)
            for p in range(3) for R in range(1, rmax + 1) for m in ('ar', 'loop')]
    write(f'ext_R_recover_{tag}.jsonl', rows)

# Prompt-replicated state geometry at the transition cells.
for tag, Rs in KEY.items():
    rows = [job(tag, 'R_states_prompt', mode=m, R=R, prompt=p, steps=STATE_N[tag],
                minimal=False, states=True)
            for p in (1, 2) for R in Rs for m in ('ar', 'loop')]
    write(f'ext_states_prompt_{tag}.jsonl', rows)

# Extend Ouro-1.4B state geometry through R=24 on the faster host.
rows = [job('ouro14_fp32', 'R_states_high', mode=m, R=R, steps=1000,
            minimal=False, states=True) for R in range(17, 25) for m in ('ar', 'loop')]
write('ext_states_high_ouro14_fp32.jsonl', rows)
rows = [job('ouro14_fp32', 'R_sweep_high', mode=m, R=R, prompt=p, steps=600, dirs=4)
        for p in range(3) for R in range(17, 25) for m in ('ar', 'loop')]
write('ext_R_high_ouro14_fp32.jsonl', rows)

# Learned-versus-generic high-temperature fixed points: full T x R maps.
for tag in KEY:
    rows = [job(tag, 'temp_R', mode='loop', R=R, steps=600, dirs=4, temp=T,
                minimal=False, save_cache=(R == 4 and T == 4.0))
            for R in (2, 3, 4, 6, 8) for T in (1.0, 2.0, 4.0, 8.0)]
    write(f'ext_temp_R_{tag}.jsonl', rows)
for tag in ('ouro14_fp32', 'ouro26_fp32'):
    rows = [job(tag, 'temp_R_rand', mode='loop', R=R, steps=600, dirs=4, temp=T,
                minimal=False, save_cache=(R == 4 and T == 4.0))
            for R in (2, 3, 4, 6, 8) for T in (1.0, 2.0, 4.0, 8.0)]
    write(f'ext_temp_R_rand_{tag}.jsonl', rows)

# Causal temperature switches use the exact continuation cache at T=4.
for tag in KEY:
    R = 4
    src = f'{SPARK}/{tag}/p0/temp_R/R{R}/T4/loop'
    rows = [job(tag, 'temp_escape', mode='loop', R=R, steps=800, dirs=4, temp=1.0,
                minimal=False, states=True, resume_from=src + '/trajectory_cache.pt',
                resume_allow_temp_change=True)]
    write(f'ext_temp_escape_{tag}.jsonl', rows)
for tag in ('ouro14_fp32', 'ouro26_fp32'):
    R = 4
    src = f'{SPARK}/{tag}/p0/temp_R_rand/R{R}/T4/loop'
    rows = [job(tag, 'temp_escape_rand', mode='loop', R=R, steps=800, dirs=4, temp=1.0,
                minimal=False, states=True, resume_from=src + '/trajectory_cache.pt',
                resume_allow_temp_change=True)]
    write(f'ext_temp_escape_rand_{tag}.jsonl', rows)

# Independent per-row sampling distinguishes an argmax flip from an emitted-token change.
for tag, Rs in KEY.items():
    rows = [job(tag, 'sample_independent', mode='crn', R=R, steps=600, dirs=8,
                temp=T, minimal=False, sample_independent=True)
            for R in Rs for T in (1.0, 2.0, 4.0)]
    write(f'ext_sample_{tag}.jsonl', rows)
    rows = [job(tag, 'sample_shared', mode='crn', R=R, steps=600, dirs=8,
                temp=T, minimal=False, sample_independent=False)
            for R in Rs for T in (1.0, 2.0, 4.0)]
    write(f'ext_sample_shared_{tag}.jsonl', rows)

# Feedback interpolation replication on two additional prompts.
for tag, Rs in KEY.items():
    rows = [job(tag, 'alpha_prompt', mode='loop', R=R, prompt=p, steps=600, dirs=4,
                alpha=a, minimal=True)
            for p in (1, 2) for R in Rs[:2] for a in (.25, .5, .75)]
    write(f'ext_alpha_prompt_{tag}.jsonl', rows)

# Long-horizon trained/Base comparison with state geometry.
for tag in ('inkling_fp32', 'inkling_base_fp32'):
    rows = [job(tag, 'long_R', mode=m, R=R, steps=3200, dirs=8,
                minimal=False, states=True) for R in (3, 5) for m in ('ar', 'loop')]
    write(f'ext_long_{tag}.jsonl', rows)

# Seed-replicated state geometry at transition cells.
for tag, Rs in KEY.items():
    rows = [job(tag, 'R_states_seed', mode='loop', R=R, steps=STATE_N[tag], seed=s,
                minimal=False, states=True)
            for R in Rs for s in (7102, 7103)]
    write(f'ext_states_seed_{tag}.jsonl', rows)

# Additional direction/seed replication for token-trigger and robustness statistics.
for tag, Rs in KEY.items():
    rows = [job(tag, 'R_key_more', mode=m, R=R, steps=800, dirs=16, seed=s,
                minimal=False) for R in Rs for s in (7104, 7105, 7106, 7107) for m in ('ar', 'loop')]
    write(f'ext_key_more_{tag}.jsonl', rows)

# High-temperature prompt replication (trained, Base, and random architectures).
for tag in KEY:
    rows = [job(tag, 'temp_R_prompt', mode='loop', R=R, prompt=p, steps=600, dirs=4,
                temp=T, minimal=False)
            for p in (1, 2) for R in (3, 4, 6) for T in (1.0, 2.0, 4.0, 8.0)]
    write(f'ext_temp_prompt_{tag}.jsonl', rows)
for tag in ('ouro14_fp32', 'ouro26_fp32'):
    rows = [job(tag, 'temp_R_prompt_rand', mode='loop', R=R, prompt=p, steps=600, dirs=4,
                temp=T, minimal=False)
            for p in (1, 2) for R in (3, 4, 6) for T in (1.0, 2.0, 4.0, 8.0)]
    write(f'ext_temp_prompt_rand_{tag}.jsonl', rows)

# Long-horizon seed/prompt replication around the key transition cells.
for tag, Rs in KEY.items():
    rows = [job(tag, 'long_replicate', mode='loop', R=R, prompt=p, steps=1600, dirs=4,
                seed=s, minimal=False, states=True)
            for p in (1, 2) for R in Rs for s in (7102, 7103)]
    write(f'ext_long_replicate_{tag}.jsonl', rows)

# Reserve queues keep both GPUs occupied through the 66-hour window. These add
# new prompts/seeds rather than repeating completed output paths.
for tag, Rs in KEY.items():
    rows = [job(tag, 'long_more', mode='loop', R=R, prompt=p, steps=1600, dirs=4,
                seed=s, minimal=False, states=True)
            for p in (1, 2) for R in Rs for s in range(7108, 7114)]
    write(f'ext_long_more_{tag}.jsonl', rows)
    rows = [job(tag, 'R_key_more2', mode=m, R=R, steps=800, dirs=16, seed=s,
                minimal=False) for R in Rs for s in range(7108, 7116) for m in ('ar', 'loop')]
    write(f'ext_key_more2_{tag}.jsonl', rows)
    rows = [job(tag, 'R_states_prompt_more', mode=m, R=R, prompt=p, steps=STATE_N[tag],
                minimal=False, states=True)
            for p in (3, 4) for R in Rs for m in ('ar', 'loop')]
    write(f'ext_states_prompt_more_{tag}.jsonl', rows)
    rows = [job(tag, 'temp_R_prompt_more', mode='loop', R=R, prompt=p, steps=600, dirs=4,
                temp=T, minimal=False)
            for p in (3, 4) for R in (3, 4, 6) for T in (1.0, 2.0, 4.0, 8.0)]
    write(f'ext_temp_prompt_more_{tag}.jsonl', rows)
for tag in ('ouro14_fp32', 'ouro26_fp32'):
    rows = [job(tag, 'temp_R_prompt_more_rand', mode='loop', R=R, prompt=p, steps=600, dirs=4,
                temp=T, minimal=False)
            for p in (3, 4) for R in (3, 4, 6) for T in (1.0, 2.0, 4.0, 8.0)]
    write(f'ext_temp_prompt_more_rand_{tag}.jsonl', rows)

# Causal residual-branch interventions after prefill. Layer sweeps localize
# necessity; dose responses at a middle layer distinguish partial from complete loss.
COMP = {
    'ouro14_fp32': ([5, 8], list(range(24)), 12),
    'ouro26_fp32': ([8, 12], [0, 8, 16, 24, 32, 40, 47], 24),
    'inkling_fp32': ([3, 5], list(range(24)), 12),
    'inkling_base_fp32': ([5], list(range(24)), 12),
}
for tag, (Rs, ls, mid) in COMP.items():
    rows = []
    for R in Rs:
        for m in ('ar', 'loop'):
            for comp in ('attention', 'mlp'):
                for l in ls:
                    d = job(tag, 'component', mode=m, R=R, steps=400, dirs=4,
                            component=comp, component_scale=0.0, component_layers=str(l))
                    d['out'] = f'{SPARK}/{tag}/p0/component/R{R}/{comp}/L{l}/s0/{m}'
                    rows.append(d)
    write(f'ext_component_{tag}.jsonl', rows)
    rows = []
    for R in Rs:
        for m in ('ar', 'loop'):
            for comp in ('attention', 'mlp'):
                for scale in (.5, 2.0):
                    d = job(tag, 'component_dose', mode=m, R=R, steps=400, dirs=4,
                            component=comp, component_scale=scale, component_layers=str(mid))
                    d['out'] = f'{SPARK}/{tag}/p0/component_dose/R{R}/{comp}/L{mid}/s{scale:g}/{m}'
                    rows.append(d)
    write(f'ext_component_dose_{tag}.jsonl', rows)
    rows = []
    for comp in ('attention', 'mlp'):
        d = job(tag, 'smoke_component', mode='loop', R=2, steps=10, dirs=2,
                component=comp, component_scale=0.0, component_layers=str(mid))
        d['out'] = f'{SPARK}/{tag}/p0/smoke_component/R2/{comp}/L{mid}/s0/loop'
        rows.append(d)
    write(f'ext_smoke_component_{tag}.jsonl', rows)

