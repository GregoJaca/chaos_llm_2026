"""Mechanism-focused analysis for the deep recurrence-depth campaign.

Usage: python deep_campaign_analysis.py --root RUNS [--root RUNS2] --out RESULTS
The script is incremental: only complete NPZ+meta pairs are read, CSV tables are
rewritten atomically, and figures use aggregate curves/heatmaps rather than
tangled raw trajectories.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

TAGS = ['ouro14_fp32', 'ouro26_fp32', 'huginn_fp32', 'sensenova_fp32',
        'inkling_fp32', 'inkling_base_fp32']
PRETTY = {'ouro14_fp32': 'Ouro-1.4B', 'ouro26_fp32': 'Ouro-2.6B',
          'huginn_fp32': 'Huginn-0125', 'sensenova_fp32': 'SenseNova-Loop-9B',
          'inkling_fp32': 'Inkling trained', 'inkling_base_fp32': 'Inkling Base'}
COLORS = {'ouro14_fp32': '#0072B2', 'ouro26_fp32': '#56B4E9',
          'huginn_fp32': '#D55E00', 'sensenova_fp32': '#CC79A7',
          'inkling_fp32': '#009E73', 'inkling_base_fp32': '#E69F00'}
AR_GRAY = '#777777'


def finite_med(x):
    x = np.asarray(x, float).ravel()
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else float('nan')


def quant(x, q):
    x = np.asarray(x, float).ravel()
    x = x[np.isfinite(x)]
    return float(np.quantile(x, q)) if x.size else float('nan')


def period_score(tokens, max_period=64):
    tokens = np.asarray(tokens)
    n = len(tokens)
    tail = tokens[n // 2:]
    best = (0.0, 0)
    for p in range(1, min(max_period, n // 4) + 1):
        score = float(np.mean(tail[p:] == tail[:-p]))
        if score > best[0] + 1e-12:
            best = (score, p)
    return best


def window_stats(flips, horizon=None):
    fl = np.asarray(flips, bool)
    if horizon is not None:
        fl = fl[:, :horizon]
    K, T = fl.shape
    anyf = fl.any(1)
    first = np.where(anyf, fl.argmax(1), -1)
    if T >= 50:
        c = np.concatenate([np.zeros((K, 1), int), np.cumsum(fl.astype(int), axis=1)], axis=1)
        # c has K x T+1; trailing windows ending at each index.
        counts = c[:, 50:] - c[:, :-50]
        wend = np.where((counts >= 25).any(1), (counts >= 25).argmax(1) + 49, -1)
        win = wend >= 0
    else:
        wend = np.where(fl.sum(1) >= max(1, T // 2), T - 1, -1)
        win = wend >= 0
    return dict(any_frac=float(anyf.mean()), win_frac=float(win.mean()),
                med_first=finite_med(first[first >= 0]),
                q25_first=quant(first[first >= 0], .25),
                q75_first=quant(first[first >= 0], .75),
                med_window_end=finite_med(wend[wend >= 0]))


def random_svd_values(x, k=24, seed=0):
    """Leading singular values without a large D x D covariance."""
    x = np.asarray(x, np.float64)
    x = x - x.mean(0, keepdims=True)
    n, d = x.shape
    k = min(k, n - 1, d - 1)
    if k < 2:
        return np.zeros(1)
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((d, k + 8))
    y = x @ omega
    for _ in range(2):
        q, _ = np.linalg.qr(y, mode='reduced')
        y = x @ (x.T @ q)
    q, _ = np.linalg.qr(y, mode='reduced')
    b = q.T @ x
    return np.linalg.svd(b, compute_uv=False)


def participation(x):
    s = random_svd_values(x)
    e = s ** 2
    e = e[e > 0]
    return float(e.sum() ** 2 / np.sum(e ** 2)) if e.size else float('nan')


def pca_projection(states, k=10):
    x = np.asarray(states, np.float64)
    mean = x.mean(0, keepdims=True)
    xc = x - mean
    rng = np.random.default_rng(0)
    omega = rng.standard_normal((x.shape[1], min(k + 12, x.shape[1])))
    y = xc @ omega
    for _ in range(2):
        q, _ = np.linalg.qr(y, mode='reduced')
        y = xc @ (xc.T @ q)
    q, _ = np.linalg.qr(y, mode='reduced')
    _, _, vt = np.linalg.svd(q.T @ xc, full_matrices=False)
    vt = vt[:k]
    return xc @ vt.T


def state_metrics(z):
    if 'h_ref_read' not in z.files or z['h_ref_read'].size == 0:
        return {}
    h = np.asarray(z['h_ref_read'], np.float64)
    proj = pca_projection(h)
    step = np.linalg.norm(np.diff(proj[:, :3], axis=0), axis=1)
    path = float(step.sum())
    net = float(np.linalg.norm(proj[-1, :3] - proj[0, :3]))
    half = len(h) // 2
    late_step = step[half:]
    late_disp = float(np.linalg.norm(proj[-1, :3] - proj[half, :3]))
    var = np.var(proj, axis=0)
    return dict(state_closure=net / max(path, 1e-30), state_path=path,
                state_net=net, state_late_disp=late_disp,
                state_speed_med=finite_med(step), state_speed_end=finite_med(late_step),
                state_speed_q90=quant(late_step, .9), state_pca2=float(var[:2].sum() / max(var.sum(), 1e-30)),
                state_pr=participation(h))


def pass_metrics(z, R):
    if 'dh_pass' not in z.files:
        return {}
    dp = np.asarray(z['dh_pass'], float)
    out = {}
    if dp.ndim == 3 and dp.shape[1] > 1:
        late = dp[:, :, max(1, dp.shape[2] // 2):]
        early = dp[:, :, :max(1, dp.shape[2] // 4)]
        for name, a in (('early', early), ('late', late)):
            ratios = []
            for p in range(R - 1):
                num, den = a[:, p + 1], a[:, p]
                ok = np.isfinite(num) & np.isfinite(den) & (den > 1e-15)
                ratios.append(finite_med(num[ok] / den[ok]))
            out[f'pass_g_{name}'] = finite_med(ratios)
            out[f'pass_loggain_{name}'] = finite_med(np.log(np.maximum(ratios, 1e-30)))
        num, den = late[:, -1], late[:, 0]
        ok = np.isfinite(num) & np.isfinite(den) & (den > 1e-15)
        out['within_token_loggain'] = finite_med(np.log(num[ok] / den[ok])) / max(R - 1, 1)
    return out


def analyze_run(path, root):
    rel = Path(path).relative_to(root)
    parts = rel.parts
    tag = parts[0]
    phase = parts[2]
    meta_path = Path(path).with_name('meta.json')
    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)
    with np.load(path, allow_pickle=False) as z:
        fl = np.asarray(z['flips'], bool)
        dh = np.asarray(z['dh_read'], float)
        dm = np.median(dh, axis=0)
        a = dm / max(dm[0], 1e-30)
        T = len(a)
        R = int(meta['R'])
        temp = float(meta.get('temp', 1.0))
        ws = window_stats(fl)
        tr = np.asarray(z['top1_ref'])
        period, p = period_score(tr)
        changes = np.flatnonzero(tr[1:] != tr[:-1]) + 1
        suffix = T - (int(changes[-1]) if changes.size else 0)
        row = dict(path=str(path), host_root=str(root), tag=tag, phase=phase,
                   mode=meta['mode'], R=R, r=float(meta['r']), prompt=int(meta['prompt_index']),
                   temp=temp, loop_alpha=float(meta.get('loop_alpha', 1.0)),
                   seed=int(meta.get('seed', 0)), random_init=int(bool(meta.get('random_init', False))),
                   dirs=int(meta['dirs']), T=T, minimal=int(bool(meta.get('minimal', False))),
                   component=meta.get('component', ''), component_scale=float(meta.get('component_scale', 1.0)),
                   component_layers=meta.get('component_layers', ''),
                   flip_rate=float(fl.mean()), unique_frac=float(np.unique(tr).size / T),
                   top1_concentration=float(np.max(np.unique(tr, return_counts=True)[1]) / T),
                   period=p, period_score=period, last_change=int(changes[-1]) if changes.size else 0,
                   constant_suffix=suffix, amp=float(a[-1]), amp_max=float(a.max()),
                   log_slope=float(np.polyfit(np.arange(T // 2, T), np.log(np.maximum(a[T // 2:], 1e-30)), 1)[0]),
                   dh0=float(dm[0]), dh_end=float(dm[-1]), **ws)
        for H in (100, 200, 400, 600, 800, 1600, 3200):
            if H <= T:
                h = window_stats(fl, H)
                row[f'any_T{H}'] = h['any_frac']; row[f'win_T{H}'] = h['win_frac']
                if H <= len(a): row[f'amp_T{H}'] = float(a[min(H, T) - 1])
        if z['m_ref'].size:
            m = np.asarray(z['m_ref'], float) / max(temp, 1e-12)
            ent = np.asarray(z['ent_ref'], float)
            tail = slice(max(0, T // 2), None)
            row.update(margin_end=finite_med(m[tail]), margin_med=finite_med(m),
                       margin_low_frac=float(np.mean(m < 1)), entropy_end=finite_med(ent[tail]),
                       entropy_med=finite_med(ent), entropy_max=float(ent.max()))
        else:
            row.update(margin_end=float('nan'), margin_med=float('nan'), margin_low_frac=float('nan'),
                       entropy_end=float('nan'), entropy_med=float('nan'), entropy_max=float('nan'))
        if 'sampled_rows' in z.files and z['sampled_rows'].size:
            sr = np.asarray(z['sampled_rows'])
            sf = sr[1:] != sr[:1]
            row.update(sampled_flip_rate=float(sf.mean()),
                       sampled_win_frac=window_stats(sf)['win_frac'],
                       sampled_unique_frac=float(np.unique(sr[0]).size / T))
        else:
            row.update(sampled_flip_rate=float('nan'), sampled_win_frac=float('nan'),
                       sampled_unique_frac=float('nan'))
        row.update(state_metrics(z))
        row.update(pass_metrics(z, R))
        if 'h_rows_read' in z.files and z['h_rows_read'].size:
            hr = np.asarray(z['h_rows_read'], np.float64)
            delta = np.diff(hr, axis=1)
            half = delta.shape[1] // 2
            d = delta[:, half:]
            dn = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-30)
            align = np.sum(dn[:, 1:] * dn[:, :-1], axis=-1)
            row['pert_pr'] = participation(delta.reshape(-1, delta.shape[-1]))
            row['pert_alignment'] = finite_med(align)
            row['pert_norm_end'] = finite_med(np.linalg.norm(d[:, -1], axis=-1))
        # First argmax-flip conditions, compared with all pre-first-flip controls.
        events, controls = [], []
        if z['m_ref'].size and temp == 1.0:
            m = np.asarray(z['m_ref'], float)
            ent = np.asarray(z['ent_ref'], float)
            for k in range(fl.shape[0]):
                hit = np.flatnonzero(fl[k])
                if hit.size:
                    t = int(hit[0])
                    events.append(dict(path=str(path), tag=tag, phase=phase, R=R, seed=row['seed'],
                                       direction=k, t=t, margin=m[t], entropy=ent[t], a=a[t]))
                pre = t if hit.size else T
                for tt in range(1, pre):
                    controls.append((m[tt], ent[tt], a[tt]))
        row['flip_margin_med'] = finite_med([e['margin'] for e in events])
        row['flip_entropy_med'] = finite_med([e['entropy'] for e in events])
        row['flip_a_med'] = finite_med([e['a'] for e in events])
        if controls:
            c = np.asarray(controls)
            row['control_margin_med'] = finite_med(c[:, 0]); row['control_entropy_med'] = finite_med(c[:, 1])
            row['control_a_med'] = finite_med(c[:, 2])
        hazard = []
        if z['m_ref'].size and temp == 1.0:
            mb = [-np.inf, .25, .5, 1, 2, 4, 8, np.inf]
            ab = [-np.inf, -1, 0, 1, 2, 3, np.inf]
            em = np.asarray([e['margin'] for e in events]); ea = np.asarray([np.log10(max(e['a'], 1e-30)) for e in events])
            if controls:
                cm, ca, _ = np.asarray(controls).T
                cla = np.log10(np.maximum(ca, 1e-30))
            else:
                cm = cla = np.asarray([])
            for lo, hi in zip(mb[:-1], mb[1:]):
                ne = int(np.sum((em >= lo) & (em < hi))); nc = int(np.sum((cm >= lo) & (cm < hi)))
                hazard.append(dict(tag=tag, kind='margin', lo=lo, hi=hi, event_count=ne, control_count=nc))
            for lo, hi in zip(ab[:-1], ab[1:]):
                ne = int(np.sum((ea >= lo) & (ea < hi))); nc = int(np.sum((cla >= lo) & (cla < hi)))
                hazard.append(dict(tag=tag, kind='loga', lo=lo, hi=hi, event_count=ne, control_count=nc))
            for mlo, mhi in zip(mb[:-1], mb[1:]):
                for alo, ahi in zip(ab[:-1], ab[1:]):
                    ne = int(np.sum((em >= mlo) & (em < mhi) & (ea >= alo) & (ea < ahi)))
                    nc = int(np.sum((cm >= mlo) & (cm < mhi) & (cla >= alo) & (cla < ahi)))
                    hazard.append(dict(tag=tag, kind='joint', margin_lo=mlo, margin_hi=mhi, loga_lo=alo, loga_hi=ahi,
                                       event_count=ne, control_count=nc))
        return row, events, hazard


def layer_metrics(path, root):
    with np.load(path, allow_pickle=False) as z:
        if 'dh_lp' not in z.files or z['dh_lp'].size == 0:
            return []
        a = np.asarray(z['dh_lp'], float)
        layers = np.asarray(z['layers'], int)
        K, L, R, T = a.shape
        out = []
        # Adjacent-layer change in perturbation norm within each recurrent pass.
        for li in range(L - 1):
            for p in range(R):
                num, den = a[:, li + 1, p], a[:, li, p]
                for window, sl in (('early', slice(0, max(1, T // 4))),
                                   ('late', slice(max(1, T // 2), T))):
                    n, d = num[:, sl], den[:, sl]
                    ok = np.isfinite(n) & np.isfinite(d) & (d > 1e-15)
                    val = finite_med(np.log(n[ok] / d[ok])) if ok.any() else float('nan')
                    out.append(dict(path=str(path), tag=Path(path).relative_to(root).parts[0],
                                    layer=int(layers[li]), next_layer=int(layers[li + 1]), pass_index=p,
                                    window=window, log_layer_gain=val))
        # Pass-to-pass gain at each layer.
        for li in range(L):
            for p in range(R - 1):
                num, den = a[:, li, p + 1], a[:, li, p]
                sl = slice(max(1, T // 2), None)
                n, d = num[:, sl], den[:, sl]
                ok = np.isfinite(n) & np.isfinite(d) & (d > 1e-15)
                val = finite_med(np.log(n[ok] / d[ok])) if ok.any() else float('nan')
                out.append(dict(path=str(path), tag=Path(path).relative_to(root).parts[0],
                                layer=int(layers[li]), next_layer=-1, pass_index=p,
                                window='late', log_pass_gain=val))
        return out


def write_csv(path, rows, fields=None):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)


def read_csv(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def fnum(row, key, default=float('nan')):
    try:
        return float(row.get(key, default))
    except (ValueError, TypeError):
        return default


def setup_mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'figure.dpi': 130, 'savefig.dpi': 180, 'font.size': 9,
                         'axes.titlesize': 10, 'axes.labelsize': 9, 'legend.fontsize': 8,
                         'axes.grid': True, 'grid.alpha': .16, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.facecolor': 'white',
                         'axes.facecolor': 'white', 'savefig.facecolor': 'white'})
    return plt


def heat(ax, x, y, c, title, xlabel, ylabel, cmap='viridis', vmin=None, vmax=None, fmt='%.2f'):
    im = ax.imshow(c, aspect='auto', origin='lower', cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(x))); ax.set_xticklabels([f'{v:g}' for v in x])
    ax.set_yticks(range(len(y))); ax.set_yticklabels([f'{v:g}' for v in y])
    ax.grid(False)
    return im


def save(fig, path, plt):
    fig.tight_layout(); fig.savefig(path, bbox_inches='tight'); plt.close(fig)


def select_runs(rows, phase=None, tag=None, mode=None, prompt=None, temp=None, max_prompt=0):
    out = []
    for r in rows:
        if phase is not None and r['phase'] != phase: continue
        if tag is not None and r['tag'] != tag: continue
        if mode is not None and r['mode'] != mode: continue
        if prompt is not None and r['prompt'] != prompt: continue
        if temp is not None and abs(r['temp'] - temp) > 1e-8: continue
        if r['prompt'] > max_prompt: continue
        out.append(r)
    return out


def aggregate(rows, keys, value):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(fnum(r, value))
    return {k: finite_med(v) for k, v in groups.items()}


def make_figures(rows, out, plt):
    # 1. Cross-model R overview: aggregate prompts, AR is an explicit gray control.
    broad = [r for r in rows if r['phase'].startswith('R_sweep')]
    # Deduplicate the overlapping Spark/x11 grid: prefer Spark through R=16.
    dedup = {}
    for r in broad:
        key = (r['tag'], r['mode'], r['R'], r['prompt'], r['seed'])
        old = dedup.get(key)
        if old is None or ('looped_runs_x11' not in r['host_root'] and 'looped_runs_x11' in old['host_root']):
            dedup[key] = r
    broad = list(dedup.values())
    metrics = [('win_frac', 'Sustained argmax divergence'), ('amp', 'Hidden-state amplification'),
               ('period_score', 'Late token periodicity')]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (metric, title) in zip(axes, metrics):
        for tag in TAGS:
            sub = [r for r in broad if r['tag'] == tag]
            if not sub: continue
            for mode in ('ar', 'loop'):
                rr = [r for r in sub if r['mode'] == mode]
                g = aggregate(rr, ['R'], metric)
                xs = sorted(k[0] for k in g)
                ys = [g[(x,)] for x in xs]
                if mode == 'ar':
                    ax.plot(xs, ys, color=AR_GRAY, lw=1.0, ls='--', alpha=.75, label='AR control' if tag == TAGS[0] else None)
                else:
                    ax.plot(xs, ys, color=COLORS[tag], lw=2, marker='o', ms=3, label=PRETTY[tag])
        ax.set_title(title); ax.set_xlabel('Recurrence depth R')
        if metric == 'amp': ax.set_yscale('log'); ax.axhline(1, color='black', lw=.8)
        elif metric == 'win_frac': ax.set_ylim(-.03, 1.03); ax.axhline(.5, color='black', lw=.8, ls=':')
        else: ax.set_ylim(0, 1.03)
    axes[0].legend(ncol=2, frameon=False, loc='upper left')
    save(fig, out / 'campaign_R_overview.png', plt)

    # 2. Per-model phase maps: no overplotted trajectories.
    fig, axes = plt.subplots(5, 6, figsize=(19, 12))
    for j, tag in enumerate(TAGS):
        sub = [r for r in broad if r['tag'] == tag and r['mode'] == 'loop']
        if not sub:
            axes[0, j].axis('off'); continue
        Rs = sorted(set(r['R'] for r in sub))
        specs = [('win_frac', 'token win', 'YlGnBu', 0, 1), ('amp', 'log10 state amp', 'magma', None, None),
                 ('period_score', 'period score', 'YlOrRd', 0, 1), ('top1_concentration', 'token concentration', 'YlGnBu', 0, 1),
                 ('entropy_end', 'entropy end', 'viridis', None, None)]
        for i, (metric, title, cmap, lo, hi) in enumerate(specs):
            g = aggregate(sub, ['R'], metric)
            vals = np.array([g.get((R,), np.nan) for R in Rs])
            if metric == 'amp': vals = np.log10(np.maximum(vals, 1e-12))
            axes[i, j].imshow(vals[None, :], aspect='auto', cmap=cmap, vmin=lo, vmax=hi)
            axes[i, j].set_yticks([])
            tick_idx = list(range(len(Rs))) if len(Rs) <= 17 else list(range(0, len(Rs), 2))
            axes[i, j].set_xticks(tick_idx)
            axes[i, j].set_xticklabels([Rs[k] for k in tick_idx], fontsize=7)
            axes[i, j].grid(False)
            if i == 0: axes[i, j].set_title(PRETTY[tag])
            if j == 0: axes[i, j].set_ylabel(title)
            if i == 4: axes[i, j].set_xlabel('R')
    fig.suptitle('Recurrence-depth phase maps (LOOP; medians over prompts)', y=1.01)
    save(fig, out / 'campaign_R_phase_maps.png', plt)

    # 3. State geometry by model and R.
    state_rows = [r for r in rows if r['phase'].startswith('R_states') and r['prompt'] == 0]
    specs = [('state_closure', 'closure ratio', False), ('state_speed_end', 'late state speed', True),
             ('state_pca2', 'PCA variance (2D)', False), ('state_pr', 'state participation ratio', True)]
    fig, axes = plt.subplots(4, 6, figsize=(19, 11))
    for j, tag in enumerate(TAGS):
        for i, (metric, title, logy) in enumerate(specs):
            ax = axes[i, j]
            for mode in ('ar', 'loop'):
                rr = [r for r in state_rows if r['tag'] == tag and r['mode'] == mode]
                g = aggregate(rr, ['R'], metric)
                xs = sorted(k[0] for k in g); ys = [g[(x,)] for x in xs]
                if not xs: continue
                ax.plot(xs, ys, color=COLORS[tag] if mode == 'loop' else AR_GRAY,
                        lw=2 if mode == 'loop' else 1.1, ls='-' if mode == 'loop' else '--', marker='o' if mode == 'loop' else None, ms=2.5)
            if logy and all(fnum(r, metric) > 0 for r in state_rows if r['tag'] == tag):
                ax.set_yscale('log')
            if i == 0: ax.set_title(PRETTY[tag])
            if j == 0: ax.set_ylabel(title)
            if i == 3: ax.set_xlabel('R')
    fig.suptitle('State geometry: LOOP (color) versus AR (dashed gray)', y=1.01)
    save(fig, out / 'campaign_R_state_geometry.png', plt)

    # 4. Token/state decoupling, one clean panel per model.
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, tag in zip(axes.ravel(), TAGS):
        for mode in ('ar', 'loop'):
            rr = [r for r in broad if r['tag'] == tag and r['mode'] == mode]
            g = aggregate(rr, ['R'], 'amp'); w = aggregate(rr, ['R'], 'win_frac')
            if not g: continue
            Rs = sorted(k[0] for k in g)
            ax.scatter([w[(R,)] for R in Rs], [g[(R,)] for R in Rs], s=32,
                       color=COLORS[tag] if mode == 'loop' else AR_GRAY, marker='o' if mode == 'loop' else 'x',
                       label=mode.upper(), zorder=3)
            for R in Rs:
                if R in (2, 4, 8, 12, 16, 20, 24):
                    ax.annotate(str(R), (w[(R,)], g[(R,)]), xytext=(3, 3), textcoords='offset points', fontsize=7)
        ax.axvline(.5, color='black', ls=':', lw=.8); ax.axhline(1, color='black', ls=':', lw=.8)
        ax.set_xlim(-.03, 1.03); ax.set_yscale('log'); ax.set_title(PRETTY[tag])
        ax.set_xlabel('Sustained argmax divergence'); ax.set_ylabel('Hidden-state amplification')
        ax.legend(frameon=False)
    save(fig, out / 'campaign_token_state_decoupling.png', plt)

    # 5. Return maps in a common PCA basis within each run.
    chosen = {}
    for tag in TAGS:
        cand = [r for r in state_rows if r['tag'] == tag and r['mode'] == 'loop']
        if cand:
            chosen[tag] = max(cand, key=lambda r: fnum(r, 'period_score') + .15 * np.log10(max(fnum(r, 'amp'), 1)))
    fig, axes = plt.subplots(2, 6, figsize=(19, 6.5))
    for j, tag in enumerate(TAGS):
        for i in range(2): axes[i, j].axis('off')
        if tag not in chosen: continue
        r = chosen[tag]
        with np.load(r['path'], allow_pickle=False) as z:
            p = pca_projection(z['h_ref_read'], 3)
        axes[0, j].scatter(p[:, 0], p[:, 1], c=np.arange(len(p)), s=5, cmap='viridis', alpha=.8)
        axes[0, j].set_title(f"{PRETTY[tag]} R={r['R']}"); axes[0, j].set_xlabel('PC 1'); axes[0, j].set_ylabel('PC 2')
        axes[1, j].scatter(p[:-1, 0], p[1:, 0], c=np.arange(len(p) - 1), s=5, cmap='viridis', alpha=.8)
        lo = min(p[:, 0].min(), p[1:, 0].min()); hi = max(p[:, 0].max(), p[1:, 0].max())
        axes[1, j].plot([lo, hi], [lo, hi], 'k--', lw=.8)
        axes[1, j].set_xlabel('PC1 at t'); axes[1, j].set_ylabel('PC1 at t+1')
    save(fig, out / 'campaign_return_maps.png', plt)

    # 6. Horizon dependence of token periodicity.
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, tag in zip(axes.ravel(), TAGS):
        for prefix, color, label in (('R_sweep', COLORS[tag], 'broad horizon'), ('R_states', 'black', 'state horizon')):
            rr = [r for r in rows if r['tag'] == tag and r['mode'] == 'loop' and r['phase'].startswith(prefix) and r['prompt'] == 0]
            g = aggregate(rr, ['R'], 'period_score')
            if g:
                xs = sorted(k[0] for k in g)
                ax.plot(xs, [g[(x,)] for x in xs], color=color, lw=2, marker='o', ms=3, label=label)
        ax.axhline(.9, color='black', ls=':', lw=.8); ax.set_ylim(0, 1.02)
        ax.set_title(PRETTY[tag]); ax.set_xlabel('R'); ax.set_ylabel('Late period score'); ax.legend(frameon=False)
    save(fig, out / 'campaign_period_horizon.png', plt)

    # 7. Feedback interpolation: include alpha=1 LOOP and alpha=0 AR controls.
    fig, axes = plt.subplots(4, 6, figsize=(19, 11))
    for j, tag in enumerate(TAGS):
        rr = [r for r in rows if r['tag'] == tag and r['phase'].startswith('alpha_sweep') and r['prompt'] == 0]
        if not rr:
            for i in range(4): axes[i, j].axis('off')
            continue
        alphas = [0, .25, .5, .75, 1]
        Rs = sorted(set(r['R'] for r in rr))
        for mode in ('ar', 'loop'):
            for r in rows:
                if r['tag'] == tag and r['mode'] == mode and r['phase'].startswith('R_sweep') and r['prompt'] == 0:
                    rr.append(r)
        for i, metric in enumerate(('win_frac', 'amp', 'entropy_end', 'margin_end')):
            c = np.full((len(Rs), len(alphas)), np.nan)
            for a in alphas:
                sub = [r for r in rr if r['mode'] == ('ar' if a == 0 else 'loop')
                       and (a == 0 or abs(r['loop_alpha'] - a) < 1e-8)]
                g = aggregate(sub, ['R'], metric)
                for ri, R in enumerate(Rs): c[ri, alphas.index(a)] = g.get((R,), np.nan)
            if metric == 'amp': c = np.log10(np.maximum(c, 1e-12))
            im = axes[i, j].imshow(c, aspect='auto', origin='lower', cmap='viridis')
            axes[i, j].set_xticks(range(len(alphas))); axes[i, j].set_xticklabels(['0*', '.25', '.5', '.75', '1'])
            axes[i, j].set_yticks(range(len(Rs))); axes[i, j].set_yticklabels(Rs, fontsize=7); axes[i, j].grid(False)
            if i == 0: axes[i, j].set_title(PRETTY[tag])
            if j == 0: axes[i, j].set_ylabel(metric + '\nR')
            if i == 3: axes[i, j].set_xlabel('feedback alpha')
    fig.suptitle('Feedback interpolation (0* = hard/AR control; 1 = expected embedding)', y=1.01)
    save(fig, out / 'campaign_feedback_alpha.png', plt)

    # 8. Trigger hazard: event versus pre-event control density.
    event_rows = read_csv(out / 'campaign_trigger_events.csv') if (out / 'campaign_trigger_events.csv').exists() else []
    # Reconstruct controls from run summaries is not sufficient for joint bins;
    # use per-run event/control summaries here and detailed joint hazard when available.
    trig = [r for r in rows if r['phase'].startswith(('R_key_seed', 'R_key_more', 'R_key_x11')) and r['temp'] == 1.0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    labels = ['margin at argmax flip', 'entropy at argmax flip', 'log10 amplification at flip']
    keys = ['flip_margin_med', 'flip_entropy_med', 'flip_a_med']
    for ax, key, label in zip(axes, keys, label):
        for tag in TAGS:
            vals = [np.log10(fnum(r, key)) if key == 'flip_a_med' else fnum(r, key)
                    for r in trig if r['tag'] == tag and np.isfinite(fnum(r, key))]
            if vals:
                ax.scatter(np.full(len(vals), list(TAGS).index(tag)) + np.linspace(-.12, .12, len(vals)), vals,
                           color=COLORS[tag], s=18, alpha=.8)
        ax.set_xticks(range(len(TAGS))); ax.set_xticklabels([PRETTY[t] for t in TAGS], rotation=25, ha='right')
        ax.set_ylabel(label); ax.axhline(1 if key == 'flip_margin_med' else 0, color='black', ls=':', lw=.8)
    save(fig, out / 'campaign_trigger_conditions.png', plt)

    # 8b. Joint trigger hazard: first-flip events versus pre-first-flip controls.
    hrows = read_csv(out / 'campaign_trigger_hazard.csv') if (out / 'campaign_trigger_hazard.csv').exists() else []
    fig, axes = plt.subplots(2, 6, figsize=(19, 7))
    for j, tag in enumerate(TAGS):
        jr = [r for r in hrows if r['tag'] == tag and r['kind'] == 'joint']
        mr = [r for r in hrows if r['tag'] == tag and r['kind'] == 'margin']
        if not jr:
            for i in range(2): axes[i, j].axis('off')
            continue
        mkeys = sorted(set((float(r['margin_lo']), float(r['margin_hi'])) for r in jr))
        akeys = sorted(set((float(r['loga_lo']), float(r['loga_hi'])) for r in jr))
        te = sum(int(r['event_count']) for r in jr); tc = sum(int(r['control_count']) for r in jr)
        c = np.full((len(akeys), len(mkeys)), np.nan)
        for r in jr:
            ai = akeys.index((float(r['loga_lo']), float(r['loga_hi'])))
            mi = mkeys.index((float(r['margin_lo']), float(r['margin_hi'])))
            ne, nc = int(r['event_count']), int(r['control_count'])
            if ne + nc >= 5:
                c[ai, mi] = np.log10(((ne + .5) / max(te, 1)) / ((nc + .5) / max(tc, 1)))
        im = axes[0, j].imshow(c, aspect='auto', origin='lower', cmap='RdBu_r', vmin=-2, vmax=2)
        axes[0, j].set_xticks(range(len(mkeys))); axes[0, j].set_xticklabels(['<.25', '.25-.5', '.5-1', '1-2', '2-4', '4-8', '8+'], rotation=45, fontsize=7)
        axes[0, j].set_yticks(range(len(akeys))); axes[0, j].set_yticklabels(['<-1', '-1-0', '0-1', '1-2', '2-3', '3+'], fontsize=7)
        axes[0, j].grid(False); axes[0, j].set_title(PRETTY[tag])
        if j == 0: axes[0, j].set_ylabel('log10 a(t) at first flip')
        # Marginal event/control densities in margin.
        for key, color, label in (('event_count', COLORS[tag], 'first flip'), ('control_count', AR_GRAY, 'pre-flip control')):
            vals = np.array([int(r[key]) for r in mr], float); vals /= max(vals.sum(), 1)
            axes[1, j].plot(range(len(vals)), vals, color=color, marker='o', ms=3, lw=1.8, label=label)
        axes[1, j].set_xticks(range(len(mkeys))); axes[1, j].set_xticklabels(['<.25', '.25-.5', '.5-1', '1-2', '2-4', '4-8', '8+'], rotation=45, fontsize=7)
        axes[1, j].set_xlabel('reference margin at T=1')
        if j == 0: axes[1, j].set_ylabel('fraction'); axes[1, j].legend(frameon=False)
    fig.suptitle('When hidden amplification becomes an argmax change (red = event-enriched)', y=1.02)
    save(fig, out / 'campaign_trigger_hazard.png', plt)

    # 9. Layer-localized mechanism: adjacent-layer log gain, early and late.
    lrows = read_csv(out / 'campaign_layer_gain.csv') if (out / 'campaign_layer_gain.csv').exists() else []
    fig, axes = plt.subplots(4, 6, figsize=(19, 11))
    for j, tag in enumerate(TAGS):
        for i, (mode, window) in enumerate((('ar', 'early'), ('loop', 'early'), ('ar', 'late'), ('loop', 'late'))):
            rr = [r for r in lrows if r['tag'] == tag and 'log_layer_gain' in r and r['window'] == window
                  and Path(r['path']).parts[-2] == mode]
            if not rr:
                axes[i, j].axis('off'); continue
            paths = sorted(set(r['path'] for r in rr))
            # Use the first selected transition cell; layer ordering is the mechanism.
            rr = [r for r in rr if r['path'] == paths[0]]
            layers = sorted(set(int(r['layer']) for r in rr))
            vals = [finite_med([float(r['log_layer_gain']) for r in rr if int(r['layer']) == l and r.get('log_layer_gain', '') not in ('', 'nan')]) for l in layers]
            axes[i, j].plot(np.array(layers) / max(layers), vals, color=COLORS[tag] if mode == 'loop' else AR_GRAY,
                            lw=2 if mode == 'loop' else 1.2, ls='-' if mode == 'loop' else '--')
            axes[i, j].axhline(0, color='black', lw=.8)
            axes[i, j].set_ylim(-1.5, 1.5)
            if i == 0: axes[i, j].set_title(PRETTY[tag])
            if j == 0: axes[i, j].set_ylabel(f'{mode.upper()} {window}\nadjacent-layer log gain')
            if i == 3: axes[i, j].set_xlabel('normalized depth')
    fig.suptitle('Where perturbation norm grows inside the architecture (zero = neutral)', y=1.01)
    save(fig, out / 'campaign_layer_mechanism.png', plt)

    # 9b. Causal component ablations, normalized to the matched no-intervention run.
    comp_specs = [('ouro14_fp32', 5), ('ouro14_fp32', 8), ('ouro26_fp32', 8), ('ouro26_fp32', 12),
                  ('inkling_fp32', 3), ('inkling_fp32', 5), ('inkling_base_fp32', 5)]
    fig, axes = plt.subplots(2, len(comp_specs), figsize=(22, 5.5))
    baseline = {}
    for r in rows:
        if r['phase'].startswith(('R_sweep', 'R_states')) and r['prompt'] == 0 and 'amp_T400' in r:
            key = (r['tag'], r['mode'], r['R'])
            old = baseline.get(key)
            priority = (r['phase'].startswith('R_sweep'), r['seed'] == 7101)
            old_priority = (old['phase'].startswith('R_sweep'), old['seed'] == 7101) if old else (-1, -1)
            if old is None or priority > old_priority:
                baseline[key] = r
    for j, (tag, R) in enumerate(comp_specs):
        rr = [r for r in rows if r['tag'] == tag and r['R'] == R and r['mode'] == 'loop'
              and r['phase'] == 'component']
        if not rr or (tag, 'loop', R) not in baseline:
            for i in range(2): axes[i, j].axis('off')
            continue
        b = baseline[(tag, 'loop', R)]
        layers = sorted(set(int(r['component_layers']) for r in rr))
        for i, (metric, basekey, title, vmax) in enumerate((('amp_T400', 'amp_T400', 'Δlog10 amplification', 2),
                                                             ('win_T400', 'win_T400', 'Δ sustained token win', 1))):
            c = np.zeros((2, len(layers)))
            for ci, comp in enumerate(('attention', 'mlp')):
                for li, l in enumerate(layers):
                    vals = [r for r in rr if r['component'] == comp and int(r['component_layers']) == l]
                    if metric == 'amp_T400':
                        eff = [np.log10(max(fnum(r, metric), 1e-12)) - np.log10(max(fnum(b, basekey), 1e-12)) for r in vals]
                    else:
                        eff = [fnum(r, metric) - fnum(b, basekey) for r in vals]
                    c[ci, li] = finite_med(eff)
            lim = vmax
            axes[i, j].imshow(c, aspect='auto', cmap='RdBu_r', vmin=-lim, vmax=lim)
            axes[i, j].set_yticks([0, 1]); axes[i, j].set_yticklabels(['attention', 'MLP'])
            axes[i, j].set_xticks(range(len(layers))); axes[i, j].set_xticklabels(layers, rotation=90, fontsize=7)
            axes[i, j].grid(False)
            if i == 0: axes[i, j].set_title(f'{PRETTY[tag]} R={R}')
            if j == 0: axes[i, j].set_ylabel(title)
            if i == 1: axes[i, j].set_xlabel('ablated layer')
    fig.suptitle('Causal branch ablations after prefill (zero = no effect; blue = reduced)', y=1.02)
    save(fig, out / 'campaign_component_ablation.png', plt)

    # 9c. Dose response at a middle recurrent layer.
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for j, tag in enumerate(('ouro14_fp32', 'ouro26_fp32', 'inkling_fp32', 'inkling_base_fp32')):
        rr = [r for r in rows if r['tag'] == tag and r['mode'] == 'loop' and r['phase'] == 'component_dose']
        R = max((r['R'] for r in rr), default=0)
        rr = [r for r in rr if r['R'] == R]
        for comp, color in (('attention', COLORS[tag]), ('mlp', 'black')):
            for i, metric in enumerate(('amp_T400', 'win_T400')):
                scales = sorted(set(r['component_scale'] for r in rr if r['component'] == comp))
                vals = [finite_med([fnum(r, metric) for r in rr if r['component'] == comp and r['component_scale'] == s]) for s in scales]
                if scales:
                    if metric == 'amp_T400': axes[i, j].semilogy(scales, vals, marker='o', color=color, ls='-' if comp == 'attention' else '--', label=comp)
                    else: axes[i, j].plot(scales, vals, marker='o', color=color, ls='-' if comp == 'attention' else '--', label=comp)
        if j == 0:
            axes[0, j].set_ylabel('amplification at t=400'); axes[1, j].set_ylabel('sustained token win')
            axes[0, j].legend(frameon=False)
        axes[0, j].set_title(f'{PRETTY[tag]} R={R}')
        axes[1, j].set_xlabel('branch output scale')
    save(fig, out / 'campaign_component_dose.png', plt)

    # 10. The learned-stabilization figure: T x R maps for trained/Base/random.
    temp_specs = [('ouro14_fp32', 'temp_R', False, 'Ouro-1.4B trained'),
                  ('ouro14_fp32', 'temp_R_rand', True, 'Ouro-1.4B random'),
                  ('ouro26_fp32', 'temp_R', False, 'Ouro-2.6B trained'),
                  ('ouro26_fp32', 'temp_R_rand', True, 'Ouro-2.6B random'),
                  ('inkling_fp32', 'temp_R', False, 'Inkling trained'),
                  ('inkling_base_fp32', 'temp_R', False, 'Inkling Base')]
    metrics = [('top1_concentration', 'top-token concentration', 'YlGnBu', 0, 1),
               ('entropy_end', 'late entropy', 'viridis', None, None),
               ('margin_end', 'late margin / T', 'magma', None, None),
               ('amp', 'log10 state amp', 'magma', None, None)]
    fig, axes = plt.subplots(4, 6, figsize=(19, 11))
    Ts = [1, 2, 4, 8]; Rs = [2, 3, 4, 6, 8]
    for j, (tag, phase, rand, title) in enumerate(temp_specs):
        rr = [r for r in rows if r['tag'] == tag and r['phase'].startswith(phase) and r['prompt'] == 0 and int(r['random_init']) == int(rand)]
        for i, (metric, label, cmap, lo, hi) in enumerate(metrics):
            c = np.full((len(Rs), len(Ts)), np.nan)
            for ri, R in enumerate(Rs):
                for ti, T in enumerate(Ts):
                    vals = [fnum(r, metric) for r in rr if r['R'] == R and abs(r['temp'] - T) < 1e-8]
                    if vals: c[ri, ti] = finite_med(vals)
            if metric == 'amp': c = np.log10(np.maximum(c, 1e-12))
            im = axes[i, j].imshow(c, aspect='auto', origin='lower', cmap=cmap, vmin=lo, vmax=hi)
            axes[i, j].set_xticks(range(len(Ts))); axes[i, j].set_xticklabels(Ts)
            axes[i, j].set_yticks(range(len(Rs))); axes[i, j].set_yticklabels(Rs); axes[i, j].grid(False)
            if i == 0: axes[i, j].set_title(title)
            if j == 0: axes[i, j].set_ylabel(label + '\nR')
            if i == 3: axes[i, j].set_xlabel('Temperature T')
    fig.suptitle('Learned high-temperature stabilization is architecture-specific, not generic randomness', y=1.01)
    save(fig, out / 'campaign_temp_R_learned.png', plt)

    # 11. Inkling trained versus Base across R.
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    specs = [('win_frac', 'sustained argmax divergence'), ('amp', 'state amplification'),
             ('entropy_end', 'late entropy'), ('period_score', 'late period score'),
             ('med_first', 'median first argmax flip'), ('state_closure', 'state closure ratio')]
    for ax, (metric, title) in zip(axes.ravel(), specs):
        for tag in ('inkling_fp32', 'inkling_base_fp32'):
            rr = [r for r in rows if r['tag'] == tag and r['mode'] == 'loop' and r['phase'].startswith('R_sweep')]
            g = aggregate(rr, ['R'], metric)
            if g:
                xs = sorted(k[0] for k in g)
                ax.plot(xs, [g[(x,)] for x in xs], color=COLORS[tag], lw=2, marker='o', ms=4, label=PRETTY[tag])
        if metric == 'amp': ax.set_yscale('log'); ax.axhline(1, color='black', lw=.8)
        ax.set_title(title); ax.set_xlabel('R'); ax.legend(frameon=False)
    save(fig, out / 'campaign_inkling_trained_base.png', plt)

    # 12. Long-horizon response with a token-change raster, not tangled gray lines.
    fig, axes = plt.subplots(3, 2, figsize=(13, 10))
    for j, tag in enumerate(('inkling_fp32', 'inkling_base_fp32')):
        ax = axes[0, j]
        rr = [r for r in rows if r['tag'] == tag and r['mode'] == 'loop' and r['phase'].startswith('long_R') and r['R'] in (3, 5)]
        if not rr:
            rr = [r for r in rows if r['tag'] == tag and r['mode'] == 'loop' and r['phase'] == 'R_states' and r['R'] in (3, 5)]
        for r in sorted(rr, key=lambda q: q['R']):
            with np.load(r['path'], allow_pickle=False) as z:
                a = np.median(np.asarray(z['dh_read'], float), axis=0)
                a = a / max(a[0], 1e-30)
                tr = z['top1_ref']
            ax.plot(np.arange(1, len(a) + 1), median_filter(a, size=31, mode='nearest'),
                    color=COLORS[tag], lw=1.8, ls='-' if r['R'] == 3 else '--', label=f"R={r['R']}")
            change = np.r_[0, np.flatnonzero(tr[1:] != tr[:-1]) + 1]
            axes[1, j].scatter(change, np.full(len(change), r['R']), marker='|', s=35,
                               color=COLORS[tag], alpha=.8)
        ax.set_yscale('log'); ax.axhline(1, color='black', lw=.8); ax.set_title(PRETTY[tag]); ax.set_ylabel('a(t)'); ax.legend(frameon=False)
        axes[1, j].set_ylim(2.5, 5.5); axes[1, j].set_yticks([3, 5]); axes[1, j].set_ylabel('R'); axes[1, j].set_xlabel('token index t')
        axes[2, j].axis('off')
    save(fig, out / 'campaign_long_inkling.png', plt)

    # 13. Independent versus shared sampling: separate emission noise from feedback.
    fig, axes = plt.subplots(2, 6, figsize=(19, 6.5))
    for j, tag in enumerate(TAGS):
        for i, phase in enumerate(('sample_independent', 'sample_shared')):
            rr = [r for r in rows if r['tag'] == tag and r['phase'].startswith(phase) and r['prompt'] == 0]
            if not rr:
                axes[i, j].axis('off'); continue
            Ts = sorted(set(r['temp'] for r in rr)); Rs = sorted(set(r['R'] for r in rr))
            c = np.full((len(Rs), len(Ts)), np.nan)
            for ri, R in enumerate(Rs):
                for ti, T in enumerate(Ts):
                    vals = [fnum(r, 'sampled_flip_rate') for r in rr if r['R'] == R and abs(r['temp'] - T) < 1e-8]
                    if vals: c[ri, ti] = finite_med(vals)
            heat(axes[i, j], Ts, Rs, c, PRETTY[tag] if i == 0 else '', 'T', 'R', 'YlGnBu', 0, 1)
            if i == 0: axes[i, j].set_title(PRETTY[tag] + '\nindependent sampling')
            elif i == 1: axes[i, j].set_title('shared-token control')
    save(fig, out / 'campaign_sampling_controls.png', plt)

    # 14. Perturbation-subspace geometry from all-row states.
    fig, axes = plt.subplots(2, 6, figsize=(19, 6.5))
    for j, tag in enumerate(TAGS):
        for i, metric in enumerate(('pert_pr', 'pert_alignment')):
            for mode in ('ar', 'loop'):
                rr = [r for r in rows if r['tag'] == tag and r['mode'] == mode and r['phase'].startswith('all_rows')]
                g = aggregate(rr, ['R'], metric)
                if g:
                    xs = sorted(k[0] for k in g)
                    axes[i, j].plot(xs, [g[(x,)] for x in xs], color=COLORS[tag] if mode == 'loop' else AR_GRAY,
                                    lw=2 if mode == 'loop' else 1.1, ls='-' if mode == 'loop' else '--', marker='o' if mode == 'loop' else None, ms=3)
            if i == 0: axes[i, j].set_title(PRETTY[tag])
            if j == 0: axes[i, j].set_ylabel('perturbation PR' if i == 0 else 'successive-delta alignment')
            if i == 1: axes[i, j].set_xlabel('R')
    save(fig, out / 'campaign_perturbation_subspace.png', plt)

    # 15. Prompt robustness of the high-temperature result.
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    specs = [('ouro14_fp32', 'temp_R', False, 'Ouro-1.4B trained'), ('ouro14_fp32', 'temp_R_rand', True, 'Ouro-1.4B random'),
             ('ouro26_fp32', 'temp_R', False, 'Ouro-2.6B trained'), ('ouro26_fp32', 'temp_R_rand', True, 'Ouro-2.6B random'),
             ('inkling_fp32', 'temp_R', False, 'Inkling trained'), ('inkling_base_fp32', 'temp_R', False, 'Inkling Base')]
    for ax, (tag, phase, rand, title) in zip(axes.ravel(), specs):
        rr = [r for r in rows if r['tag'] == tag and r['phase'].startswith(phase)
              and r['R'] == 4 and int(r['random_init']) == int(rand)]
        for T in (1, 2, 4, 8):
            vals = [fnum(r, 'top1_concentration') for r in rr if abs(r['temp'] - T) < 1e-8]
            if vals:
                x = np.full(len(vals), list((1, 2, 4, 8)).index(T)) + np.linspace(-.1, .1, len(vals))
                ax.scatter(x, vals, color=COLORS[tag], s=22, alpha=.8)
        ax.set_xticks(range(4)); ax.set_xticklabels([1, 2, 4, 8]); ax.set_ylim(0, 1.02)
        ax.set_title(title); ax.set_xlabel('T at R=4'); ax.set_ylabel('top-token concentration')
    save(fig, out / 'campaign_temp_prompt_robustness.png', plt)


def transition_table(rows):
    out = []
    for tag in TAGS:
        for mode in ('ar', 'loop'):
            rr = [r for r in rows if r['tag'] == tag and r['mode'] == mode and r['phase'].startswith('R_sweep')]
            gwin = aggregate(rr, ['R'], 'win_frac'); gamp = aggregate(rr, ['R'], 'amp'); gper = aggregate(rr, ['R'], 'period_score')
            Rs = sorted(k[0] for k in gwin)
            def crossing(g, threshold, above=True):
                for R in Rs:
                    v = g.get((R,), np.nan)
                    if np.isfinite(v) and ((v >= threshold) if above else (v <= threshold)): return R
                return ''
            amps = [gamp.get((R,), np.nan) for R in Rs]
            signs = np.sign(np.diff(amps)); signs = signs[np.isfinite(signs)]
            turns = int(np.sum(signs[1:] * signs[:-1] < 0))
            out.append(dict(tag=tag, mode=mode, R_max=max(Rs) if Rs else '',
                            first_win_ge_05=crossing(gwin, .5), first_amp_ge_2=crossing(gamp, 2),
                            first_period_ge_09=crossing(gper, .9), amp_turns=turns,
                            min_amp=finite_med(amps), max_amp=finite_med(amps)))
    return out


def component_effects(rows):
    baseline = {}
    for r in rows:
        if r['phase'].startswith(('R_sweep', 'R_states')) and r['prompt'] == 0 and 'amp_T400' in r:
            key = (r['tag'], r['mode'], r['R'])
            old = baseline.get(key)
            priority = (r['phase'].startswith('R_sweep'), r['seed'] == 7101)
            old_priority = (old['phase'].startswith('R_sweep'), old['seed'] == 7101) if old else (-1, -1)
            if old is None or priority > old_priority:
                baseline[key] = r
    out = []
    for r in rows:
        if not r['phase'].startswith('component'): continue
        b = baseline.get((r['tag'], r['mode'], r['R']))
        if b is None: continue
        ba, wa = fnum(b, 'amp_T400'), fnum(b, 'win_T400')
        a, w = fnum(r, 'amp_T400'), fnum(r, 'win_T400')
        out.append(dict(tag=r['tag'], mode=r['mode'], R=r['R'], component=r['component'],
                        layer=int(r['component_layers'].split(',')[0]), scale=r['component_scale'],
                        baseline_amp=ba, amp=a, delta_log_amp=np.log10(max(a, 1e-12)) - np.log10(max(ba, 1e-12)),
                        baseline_win=wa, win=w, delta_win=w - wa))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', action='append', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--no-figures', action='store_true')
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    runs, events, layers, hazards = [], [], [], []
    seen = set()
    for root_s in args.root:
        root = Path(root_s)
        for path in sorted(root.glob('*/p*/**/softloop.npz')):
            if not path.with_name('meta.json').exists(): continue
            key = str(path)
            if key in seen: continue
            seen.add(key)
            try:
                row, ev, haz = analyze_run(path, root)
                runs.append(row); events.extend(ev); layers.extend(layer_metrics(path, root)); hazards.extend(haz)
            except Exception as e:
                print('FAILED ANALYSIS', path, repr(e), flush=True)
    write_csv(out / 'campaign_runs.csv', runs)
    write_csv(out / 'campaign_trigger_events.csv', events)
    write_csv(out / 'campaign_layer_gain.csv', layers)
    write_csv(out / 'campaign_trigger_hazard.csv', hazards)
    write_csv(out / 'campaign_transitions.csv', transition_table(runs))
    write_csv(out / 'campaign_component_effects.csv', component_effects(runs))
    print(f'analyzed {len(runs)} runs, {len(events)} trigger events, {len(layers)} layer rows', flush=True)
    if not args.no_figures:
        plt = setup_mpl(); make_figures(runs, out, plt)
        print('figures complete', flush=True)


if __name__ == '__main__':
    main()
