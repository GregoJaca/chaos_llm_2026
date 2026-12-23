"""Assemble the consolidated deep-campaign report and compile looped_report.pdf."""
from __future__ import annotations
import csv
import shutil
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = REPO / 'results' / 'looped_expanded'
DATA = ROOT / 'campaign_analysis'
OLD = ROOT / 'deep_figures'
FINAL = ROOT / 'final_figures'
TEMPLATE = HERE / 'deep_campaign_report_template.md'
OUT_MD = REPO / 'looped_report.md'
OUT_DIR = REPO / 'looped_report'
OUT_FIG = OUT_DIR / 'figures'

TAGS = ['ouro14_fp32', 'ouro26_fp32', 'huginn_fp32', 'sensenova_fp32', 'inkling_fp32', 'inkling_base_fp32']
PRETTY = {'ouro14_fp32': 'Ouro-1.4B', 'ouro26_fp32': 'Ouro-2.6B', 'huginn_fp32': 'Huginn-0125',
          'sensenova_fp32': 'SenseNova-Loop-9B', 'inkling_fp32': 'Inkling trained', 'inkling_base_fp32': 'Inkling Base'}
KEY_R = {'ouro14_fp32': [2, 5, 8], 'ouro26_fp32': [4, 8, 12], 'huginn_fp32': [4, 8, 16],
         'sensenova_fp32': [2, 4, 8], 'inkling_fp32': [3, 5], 'inkling_base_fp32': [3, 5]}
FIGURES = [
    'campaign_R_overview.png', 'campaign_R_phase_maps.png', 'campaign_R_state_geometry.png',
    'campaign_token_state_decoupling.png', 'campaign_return_maps.png', 'campaign_period_horizon.png',
    'campaign_feedback_alpha.png', 'campaign_trigger_conditions.png', 'campaign_trigger_hazard.png',
    'campaign_sampling_controls.png', 'campaign_layer_mechanism.png', 'campaign_component_ablation.png',
    'campaign_component_dose.png', 'campaign_temp_R_learned.png', 'campaign_temp_prompt_robustness.png',
    'campaign_inkling_trained_base.png', 'campaign_long_inkling.png', 'campaign_perturbation_subspace.png',
    'deep_ar_threshold.png', 'deep_powerlaws.png', 'deep_temp_switch.png',
    'final_inkling_zero_radius_floor.png',
]


def read(name):
    with open(DATA / name, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def f(x, nd=2):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return '-'
    return f'{v:.{nd}f}' if np.isfinite(v) else '-'


def fi(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return '-'
    return str(int(v)) if np.isfinite(v) and v.is_integer() else f'{v:.1f}'


def med(values):
    a = np.asarray(values, float); a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else float('nan')


def md(rows, header):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(['---'] * len(header)) + '|']
    out += ['| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows]
    return '\n'.join(out)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True); OUT_FIG.mkdir(parents=True, exist_ok=True)
    for old in OUT_FIG.glob('*.png'): old.unlink()
    missing = [n for n in FIGURES if not ((DATA / n).exists() or (OLD / n).exists() or (FINAL / n).exists())]
    if missing: raise FileNotFoundError(f'Missing report figures: {missing}')
    for name in FIGURES:
        src = next(p for p in (DATA / name, OLD / name, FINAL / name) if p.exists())
        shutil.copy2(src, OUT_FIG / name)
    metrics = OUT_DIR / 'metrics'; metrics.mkdir(exist_ok=True)
    for p in DATA.glob('*.csv'): shutil.copy2(p, metrics / p.name)
    shutil.copy2(REPO / 'looped_expanded_methods.md', OUT_DIR / 'looped_expanded_methods.md')

    runs = read('campaign_runs.csv'); transitions = read('campaign_transitions.csv')
    trig = read('campaign_trigger_events.csv'); comp = read('campaign_component_effects.csv')
    broad = [r for r in runs if r['phase'].startswith('R_sweep')]
    state = [r for r in runs if r['phase'].startswith('R_states')]

    # Inventory and robustness.
    inv = []
    for tag in TAGS:
        rr = [r for r in runs if r['tag'] == tag]
        inv.append((PRETTY[tag], len(rr), len(set(r['prompt'] for r in rr)),
                    len(set(r['seed'] for r in rr)), len(set(r['phase'] for r in rr)),
                    len(set(r['host_root'] for r in rr))))
    inventory = md(inv, ['Checkpoint', 'runs', 'prompts', 'direction seeds', 'phases', 'hosts'])

    # Recurrence-depth transition table.
    trrows = [(PRETTY[r['tag']], r['mode'].upper(), r['R_max'], fi(r['first_win_ge_05']),
               fi(r['first_amp_ge_2']), fi(r['first_period_ge_09']), r['amp_turns'],
               f(r['min_amp'], 1), f(r['max_amp'], 1)) for r in transitions]
    transition_table = '**Table 1.** Finite-horizon recurrence-depth transitions.\n\n' + md(
        trrows, ['Checkpoint', 'mode', 'max R', 'first win≥.5', 'first amp≥2', 'first period≥.9', 'amp turns', 'min amp', 'max amp'])

    # Selected R cells, aggregated over available prompts.
    cells = []
    for tag in TAGS:
        for R in KEY_R[tag]:
            rr = [r for r in broad if r['tag'] == tag and r['mode'] == 'loop' and int(r['R']) == R]
            sr = [r for r in state if r['tag'] == tag and r['mode'] == 'loop' and int(r['R']) == R and r['prompt'] == '0']
            if not rr and not sr: continue
            def value(key, source):
                return med([float(x[key]) for x in source if x.get(key, '') not in ('', 'nan')])
            cells.append((PRETTY[tag], R, f(value('win_frac', rr)), f(value('amp', rr)),
                          fi(value('period', rr)), f(value('period_score', sr or rr), 3),
                          f(value('state_closure', sr), 3)))
    rcell = '**Table 2.** Selected LOOP recurrence-depth cells. Token metrics aggregate prompts; geometry uses prompt-0 state runs.\n\n' + md(
        cells, ['Checkpoint', 'R', 'token win', 'state amp', 'period', 'period score', 'closure'])

    # Trigger summary.
    trows = []
    for tag in TAGS:
        rr = [r for r in runs if r['tag'] == tag and r['phase'].startswith(('R_key', 'sample')) and r['temp'] == '1.0']
        def vm(key): return med([float(r[key]) for r in rr if r.get(key, '') not in ('', 'nan')])
        trows.append((PRETTY[tag], f(vm('flip_margin_med'), 3), f(vm('control_margin_med'), 3),
                      f(vm('flip_entropy_med'), 3), f(vm('flip_a_med'), 1), f(vm('control_a_med'), 1)))
    trigger_table = '**Table 3.** Conditions at first argmax flips versus pre-first-flip controls.\n\n' + md(
        trows, ['Checkpoint', 'flip margin', 'control margin', 'flip entropy', 'flip a(t)', 'control a(t)'])

    # Strongest causal layer effects.
    crows = []
    for tag in ('ouro14_fp32', 'ouro26_fp32', 'inkling_fp32', 'inkling_base_fp32'):
        for branch in ('attention', 'mlp'):
            rr = [r for r in comp if r['tag'] == tag and r['component'] == branch and float(r['scale']) == 0]
            by_layer = defaultdict(list)
            for r in rr: by_layer[int(r['layer'])].append(r)
            ranked = sorted(by_layer.items(), key=lambda kv: med([float(x['delta_log_amp']) for x in kv[1]]))
            for layer, vals in ranked[:2]:
                crows.append((PRETTY[tag], branch, layer,
                              f(med([float(x['delta_log_amp']) for x in vals]), 3),
                              f(med([float(x['delta_win']) for x in vals]), 3)))
    component_table = '**Table 4.** Layers whose complete branch ablation most reduced LOOP amplification, aggregated over tested $R$ and modes.\n\n' + md(
        crows, ['Checkpoint', 'branch', 'layer', 'Δlog10 amp', 'Δ token win'])
    if not crows: component_table = 'Component intervention results are pending.'

    # High-temperature table.
    specs = [('ouro14_fp32', 'temp_R', False, 'Ouro-1.4B trained'), ('ouro14_fp32', 'temp_R_rand', True, 'Ouro-1.4B random'),
             ('ouro26_fp32', 'temp_R', False, 'Ouro-2.6B trained'), ('ouro26_fp32', 'temp_R_rand', True, 'Ouro-2.6B random'),
             ('inkling_fp32', 'temp_R', False, 'Inkling trained'), ('inkling_base_fp32', 'temp_R', False, 'Inkling Base')]
    hrows = []
    for tag, phase, rand, label in specs:
        for T in (1, 2, 4, 8):
            rr = [r for r in runs if r['tag'] == tag and r['phase'].startswith(phase) and r['R'] == '4'
                  and int(r['random_init']) == int(rand) and abs(float(r['temp']) - T) < 1e-8]
            if not rr: continue
            def vm(key): return med([float(r[key]) for r in rr if r.get(key, '') not in ('', 'nan')])
            hrows.append((label, T, len(rr), f(vm('top1_concentration'), 3), f(vm('entropy_end'), 3),
                          f(vm('margin_end'), 3), f(vm('amp'), 1)))
    high_t = '**Table 5.** High-temperature behavior at $R=4$, including prompt replication when available.\n\n' + md(
        hrows, ['Checkpoint', 'T', 'runs', 'top-token concentration', 'late entropy', 'margin/T', 'state amp'])

    # Long-horizon Inkling table.
    lrows = []
    for tag in ('inkling_fp32', 'inkling_base_fp32'):
        for mode in ('ar', 'loop'):
            rr = [r for r in runs if r['tag'] == tag and r['mode'] == mode and r['phase'].startswith('long_R')]
            if not rr:
                rr = [r for r in state if r['tag'] == tag and r['mode'] == mode and r['R'] in ('3', '5')]
            for r in sorted(rr, key=lambda x: int(x['R'])):
                lrows.append((PRETTY[tag], mode.upper(), r['R'], fi(r['last_change']), fi(r['constant_suffix']),
                              f(r['amp'], 1), f(r['log_slope'], 3), fi(r['period']), f(r['period_score'], 3)))
    long_table = '**Table 6.** Long-horizon token and state behavior.\n\n' + md(
        lrows, ['Checkpoint', 'mode', 'R', 'last token change', 'constant suffix', 'final amp', 'late log-slope', 'period', 'period score'])

    # Data-driven executive summary.
    decoupled = []
    seen = set()
    for r in broad:
        if r['mode'] != 'loop': continue
        key = (r['tag'], r['R'])
        if key in seen: continue
        seen.add(key)
        w, a = float(r['win_frac']), float(r['amp'])
        if (w <= .1 and a >= 2) or (w >= .9 and a <= 1.2): decoupled.append((r, w, a))
    nonmono = [r for r in transitions if r['mode'] == 'loop' and int(r['amp_turns']) >= 1]
    horizon_changes = []
    for tag in TAGS:
        for R in sorted(set(int(r['R']) for r in broad if r['tag'] == tag)):
            b = [r for r in broad if r['tag'] == tag and r['mode'] == 'loop' and int(r['R']) == R]
            s = [r for r in state if r['tag'] == tag and r['mode'] == 'loop' and int(r['R']) == R]
            if b and s:
                pb, ps = med([float(r['period']) for r in b]), med([float(r['period']) for r in s])
                if pb > 0 and ps > 0 and pb != ps: horizon_changes.append((tag, R, pb, ps))
    ex = [
        f'- **Campaign scale.** {len(runs)} complete analyzed runs across six looped checkpoints, with up to six prompts, multiple direction seeds, two GPU hosts, and separate trained/Base/random controls.',
        f'- **Recurrence depth is a bifurcation parameter.** {len(nonmono)} of six LOOP transition profiles have at least one amplification turning point; token and state thresholds need not coincide. The transition table reports every checkpoint rather than generalizing from one model.',
        f'- **Token stability is not state stability.** {len(decoupled)} checkpoint-$R$ cells meet the explicit decoupling criterion (token win ≤0.1 with amp ≥2, or token win ≥0.9 with amp ≤1.2). The labeled cell table and Figure 4 show the underlying values.',
        f'- **Horizon matters.** {len(horizon_changes)} checkpoint-$R$ cells change their best token period between the broad and longer state horizons; periodic regimes are not automatically fixed attractors.',
        '- **Mechanisms are tested, not only localized.** Dense layer probes are paired with post-prefill attention/MLP ablations and dose responses. The component table reports the strongest necessary layers without equating ablation with a unique causal decomposition.',
        '- **Learned high-temperature stabilization has proper controls.** The $T\\times R$ maps compare trained Ouro with random Ouro and trained Inkling with pretrained Base. Prompt replication tests whether degenerate argmax fixed points repeat.',
        '- **Emission and argmax are separated.** Independent per-row sampling, shared-token sampling, and argmax flips distinguish feedback sensitivity from stochastic emission noise.',
    ]
    robustness = (f'The final analysis contains {len(runs)} runs, {len(set(r["prompt"] for r in runs))} prompt indices, '
                  f'{len(set(r["seed"] for r in runs))} direction seeds, and {len(set(r["host_root"] for r in runs))} host roots. '
                  'The broad $R$ maps aggregate prompts; state geometry, trigger, component, and long-horizon claims use their matched controls. '
                  'All numerical tables are copied into `looped_report/metrics` beside the PDF.')

    values = {
        '{{GENERATED_UTC}}': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
        '{{EXEC_SUMMARY}}': '\n'.join(ex), '{{INVENTORY_TABLE}}': inventory,
        '{{TRANSITION_TABLE}}': transition_table, '{{R_CELL_TABLE}}': rcell,
        '{{TRIGGER_TABLE}}': trigger_table, '{{COMPONENT_TABLE}}': component_table,
        '{{HIGH_T_TABLE}}': high_t, '{{LONG_TABLE}}': long_table,
        '{{ROBUSTNESS_PARAGRAPH}}': robustness,
    }
    text = TEMPLATE.read_text(encoding='utf-8')
    for key, value in values.items(): text = text.replace(key, value)
    left = [key for key in values if key in text]
    if left: raise RuntimeError(f'Unreplaced placeholders: {left}')
    OUT_MD.write_text(text, encoding='utf-8')
    (OUT_DIR / 'looped_report.md').write_text(text.replace('](looped_report/figures/', '](figures/'), encoding='utf-8')
    subprocess.run(['python', str(REPO / 'scripts' / 'build_looped_pdf.py'), '--src', str(OUT_MD),
                    '--out-dir', str(OUT_DIR), '--title', 'Looped language models III: recurrence depth and token-triggered divergence'], check=True)
    print('updated', OUT_DIR / 'looped_report.pdf')


if __name__ == '__main__':
    main()
