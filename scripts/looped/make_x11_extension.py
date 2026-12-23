"""x11 long-horizon extension: independent Ouro-1.4B replication through R=24."""
import json
from pathlib import Path

OUT = Path(r'C:\Users\hjaca\AppData\Local\Temp\opencode\deep_campaign_extension_x11')
OUT.mkdir(parents=True, exist_ok=True)
ROOT = '/home/grego/LLM/looped_runs_x11/deep_campaign'
TAG = 'ouro14_fp32'


def job(phase, *, mode, R, prompt=0, steps=800, dirs=4, seed=7101, temp=1.,
        alpha=1., minimal=True, states=False, all_rows=False, no_lp=True,
        save_layers='', independent=False, save_cache=False, resume_from='',
        resume_allow_temp_change=False, component='', component_scale=1., component_layers=''):
    suffix = ''
    if 'alpha' in phase: suffix += f'/a{alpha:g}'
    if 'temp' in phase: suffix += f'/T{temp:g}'
    if 'seed' in phase: suffix += f'/s{seed}'
    if resume_from: suffix += '/seg1'
    return dict(mode=mode, prompt='@prompts_long2.txt', prompt_index=prompt,
                steps=steps, dirs=dirs, R=R, r=.001, seed=seed, temp=temp,
                loop_alpha=alpha, no_lp=no_lp, minimal=minimal, save_states=states,
                save_readout_only=True, save_all_rows=all_rows, save_layers=save_layers,
                sample_independent=independent, sample_seed=1234 + seed % 1000,
                save_cache=save_cache, resume_from=resume_from,
                resume_allow_temp_change=resume_allow_temp_change,
                component=component, component_scale=component_scale, component_layers=component_layers,
                out=f'{ROOT}/{TAG}/p{prompt}/{phase}/R{R}{suffix}/{mode}')


def write(name, rows):
    (OUT / name).write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    print(name, len(rows))


write('xext_R_prompt.jsonl', [job('R_sweep_more', mode=m, R=R, prompt=p, steps=600,
      dirs=1 if R >= 13 else (2 if R >= 7 else 4)) for p in (3, 4, 5) for R in range(1, 25) for m in ('ar', 'loop')])
write('xext_states.jsonl', [job('R_states_x11', mode=m, R=R, steps=1000,
      dirs=2 if R >= 13 else (4 if R >= 7 else 8), minimal=False, states=True) for R in range(1, 25) for m in ('ar', 'loop')])
write('xext_long.jsonl', [job('long_R_x11', mode='loop', R=R, steps=1600,
      dirs=1 if R >= 13 else (2 if R >= 7 else 4), minimal=False, states=True) for R in range(1, 25)])
write('xext_temp_R.jsonl', [job('temp_R_x11', mode='loop', R=R, steps=600, temp=T,
      minimal=False, save_cache=(R == 4 and T == 4.)) for R in (2, 3, 4, 6, 8) for T in (1., 2., 4., 8.)])
write('xext_temp_R_rand.jsonl', [job('temp_R_x11_rand', mode='loop', R=R, steps=600, temp=T,
      minimal=False, save_cache=(R == 4 and T == 4.)) for R in (2, 3, 4, 6, 8) for T in (1., 2., 4., 8.)])
write('xext_temp_escape.jsonl', [job('temp_escape_x11', mode='loop', R=4, steps=800, temp=1.,
      minimal=False, states=True, resume_from=f'{ROOT}/{TAG}/p0/temp_R_x11/R4/T4/loop/trajectory_cache.pt',
      resume_allow_temp_change=True)])
write('xext_temp_escape_rand.jsonl', [job('temp_escape_x11_rand', mode='loop', R=4, steps=800, temp=1.,
      minimal=False, states=True, resume_from=f'{ROOT}/{TAG}/p0/temp_R_x11_rand/R4/T4/loop/trajectory_cache.pt',
      resume_allow_temp_change=True)])
key_R = (2, 5, 8, 12, 16, 20, 24)
write('xext_sample.jsonl', [job('sample_x11', mode='crn', R=R, steps=600,
      dirs=2 if R >= 7 else 4, temp=T, minimal=False, independent=True) for R in key_R for T in (1., 2., 4.)])
write('xext_sample_shared.jsonl', [job('sample_shared_x11', mode='crn', R=R, steps=600,
      dirs=2 if R >= 7 else 4, temp=T, minimal=False) for R in key_R for T in (1., 2., 4.)])
write('xext_alpha_prompt.jsonl', [job('alpha_prompt_x11', mode='loop', R=R, prompt=p, steps=600,
      dirs=2 if R >= 7 else 4, alpha=a) for p in (1, 2, 3, 4) for R in key_R for a in (.25, .5, .75)])
write('xext_key_seed.jsonl', [job('R_key_x11', mode=m, R=R, steps=600,
      dirs=1 if R >= 13 else (2 if R >= 7 else 8), seed=s, minimal=False)
      for R in key_R for s in range(7102, 7114) for m in ('ar', 'loop')])
write('xext_states_seed.jsonl', [job('R_states_seed_x11', mode='loop', R=R, steps=1000,
      dirs=2 if R >= 7 else 4, seed=s, minimal=False, states=True) for R in key_R for s in range(7102, 7106)])
write('xext_long_prompt_seed.jsonl', [job('long_prompt_seed_x11', mode='loop', R=R, prompt=p,
      steps=1600, dirs=1 if R >= 13 else (2 if R >= 7 else 4), seed=s, minimal=False, states=True)
      for p in (1, 2, 3, 4, 5) for R in key_R for s in (7102, 7103)])
write('xext_layer.jsonl', [job('layer_x11', mode=m, R=R, steps=400,
      dirs=2 if R >= 7 else 4, no_lp=False, save_layers=','.join(str(i) for i in range(24)))
      for R in key_R for m in ('ar', 'loop')])
write('xext_allrows.jsonl', [job('all_rows_x11', mode=m, R=R, steps=400,
      dirs=2 if R >= 7 else 4, states=True, all_rows=True) for R in range(1, 13) for m in ('ar', 'loop')])
rows = []
for R in (5, 8):
    for m in ('ar', 'loop'):
        for comp in ('attention', 'mlp'):
            for l in range(24):
                d = job('component_x11', mode=m, R=R, steps=400, dirs=2,
                        component=comp, component_scale=0., component_layers=str(l))
                d['out'] = f'{ROOT}/{TAG}/p0/component_x11/R{R}/{comp}/L{l}/s0/{m}'
                rows.append(d)
write('xext_component.jsonl', rows)
rows = []
for R in (5, 8):
    for m in ('ar', 'loop'):
        for comp in ('attention', 'mlp'):
            for scale in (.5, 2.):
                d = job('component_dose_x11', mode=m, R=R, steps=400, dirs=2,
                        component=comp, component_scale=scale, component_layers='12')
                d['out'] = f'{ROOT}/{TAG}/p0/component_dose_x11/R{R}/{comp}/L12/s{scale:g}/{m}'
                rows.append(d)
write('xext_component_dose.jsonl', rows)
rows = []
for comp in ('attention', 'mlp'):
    d = job('smoke_component_x11', mode='loop', R=2, steps=10, dirs=2,
            component=comp, component_scale=0., component_layers='12')
    d['out'] = f'{ROOT}/{TAG}/p0/smoke_component_x11/R2/{comp}/L12/s0/loop'
    rows.append(d)
write('xext_smoke_component.jsonl', rows)
write('xext_highR_retry.jsonl', [job('R_sweep', mode=m, R=R, prompt=p, steps=600,
      dirs=1 if R >= 13 else 2) for p in range(6) for R in range(7, 25) for m in ('ar', 'loop')])
write('xext_reserve_key.jsonl', [job('R_key_reserve_x11', mode=m, R=R, steps=600,
      dirs=1 if R >= 13 else (2 if R >= 7 else 8), seed=s, minimal=False)
      for R in key_R for s in range(7114, 7131) for m in ('ar', 'loop')])
write('xext_reserve_long.jsonl', [job('long_reserve_x11', mode='loop', R=R, prompt=p,
      steps=1600, dirs=1 if R >= 13 else (2 if R >= 7 else 4), seed=s,
      minimal=False, states=True) for p in range(6) for R in key_R for s in range(7104, 7110)])
write('xext_reserve_temp.jsonl', [job('temp_reserve_x11', mode='loop', R=R, prompt=p,
      steps=600, dirs=1 if R >= 13 else (2 if R >= 7 else 4), temp=T, minimal=False)
      for p in range(6) for R in (3, 4, 6) for T in (1., 2., 4., 8.)])
write('xext_reserve_temp_rand.jsonl', [job('temp_reserve_x11_rand', mode='loop', R=R, prompt=p,
      steps=600, dirs=1 if R >= 13 else (2 if R >= 7 else 4), temp=T, minimal=False)
      for p in range(6) for R in (3, 4, 6) for T in (1., 2., 4., 8.)])
