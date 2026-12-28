#!/usr/bin/env python3
"""Recompute the statistics of the paper from the per-epoch CSV files.

Prints means, standard deviations, paired differences, 95% confidence intervals,
p-values and Holm-adjusted p-values, and optionally saves them as a CSV file.

Checkpoint rules: best  = epoch 51-80 with the highest entire-area R11 mAP
                          (mAP3D on TJ4DRadSet), earliest epoch on ties; R40 and
                          mAPBEV are read at that same epoch;
                  final = epoch 80;  last5 = mean of epochs 76-80.
Tests: paired two-sided t-test over seeds 0-3 (3 degrees of freedom); the
comparison with all baseline runs uses Welch's t-test.

Usage: python tools/analysis/paper_statistics.py [--out statistics.csv]
Requires numpy and scipy. No GPU.
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
RULES = ('best', 'final', 'last5')

# name used below -> model name in the CSV files
MODELS = {
    '4D-MambaNet': 'MambaNet-B',
    'M3-Net repro': 'M3-Net',
    'M3-Net repro, set 2': 'E2_rcs_only',  # extra BEV branch, output not used by the heads
    '4D-MambaNet w/o RCS': 'E4c_no_input_rcs_no_prior',
    'M3-Net w/o RCS': 'M3-Net_no_rcs',
    'No mixer': 'M3-Net_no_mixer',
    'Mamba xcout': 'E6_xcout',
    'Mamba xc4+xcout': 'E6_xc4_xcout',
    'Per-frame': 'E0_per_frame',
    'Shuffle': 'E1_shuffle',
    'Hilbert': 'E1_hilbert',
    'Bidirectional': 'E1_bidir',
    'Global attention': 'E3_attention',
    'Local PTv3, 3 stages': 'M3-Net_local_attn_3st',
    '4D-MambaNet + BEV prior': 'BEVprior_mamba',
    '4D-MambaNet w/o RCS + BEV prior': 'BEVprior_mamba_no_rcs',
    'M3-Net + BEV prior': 'BEVprior_m3net',
}

# (table, comparison, model A, model B): difference A - B
PAIRS = [
    ('1/10/A3', '4D-MambaNet - M3-Net repro', '4D-MambaNet', 'M3-Net repro'),
    ('10', 'Per-frame - M3-Net repro', 'Per-frame', 'M3-Net repro'),
    ('A3', 'Mamba without RCS', '4D-MambaNet w/o RCS', 'M3-Net w/o RCS'),
    ('A3', 'RCS in M3-Net', 'M3-Net repro', 'M3-Net w/o RCS'),
    ('A3', 'RCS in 4D-MambaNet', '4D-MambaNet', '4D-MambaNet w/o RCS'),
    ('4', 'Shuffle - native', 'Shuffle', 'Per-frame'),
    ('4', 'Hilbert - native', 'Hilbert', 'Per-frame'),
    ('4', 'Bidirectional - native', 'Bidirectional', 'Per-frame'),
    ('5', 'Mamba - global attention', 'Per-frame', 'Global attention'),
    ('4.5.2', 'Mamba - local PTv3 (3 stages)', '4D-MambaNet', 'Local PTv3, 3 stages'),
    ('6', 'No mixer - M3-Net repro', 'No mixer', 'M3-Net repro'),
    ('6', 'xcout - M3-Net repro', 'Mamba xcout', 'M3-Net repro'),
    ('6', 'xc4+xcout - M3-Net repro', 'Mamba xc4+xcout', 'M3-Net repro'),
    ('6', 'xcout - no mixer', 'Mamba xcout', 'No mixer'),
    ('6', 'xc4+xcout - no mixer', 'Mamba xc4+xcout', 'No mixer'),
    ('6', 'three stages - no mixer', '4D-MambaNet', 'No mixer'),
    ('6', 'xcout - three stages', 'Mamba xcout', '4D-MambaNet'),
    ('6', 'xc4+xcout - three stages', 'Mamba xc4+xcout', '4D-MambaNet'),
    ('7a', 'RCS removed', '4D-MambaNet w/o RCS', '4D-MambaNet'),
    ('7b', 'BEV prior added', '4D-MambaNet + BEV prior', '4D-MambaNet'),
    ('7c', 'BEV prior added, no RCS in points', '4D-MambaNet w/o RCS + BEV prior', '4D-MambaNet w/o RCS'),
    ('7d', 'BEV prior added to M3-Net', 'M3-Net + BEV prior', 'M3-Net repro'),
    ('4.5.4', 'RCS only in BEV prior - 4D-MambaNet', '4D-MambaNet w/o RCS + BEV prior', '4D-MambaNet'),
    ('4.5.4', 'M3-Net + BEV prior - 4D-MambaNet', 'M3-Net + BEV prior', '4D-MambaNet'),
    ('4.5.1', 'Per-frame - submitted', 'Per-frame', '4D-MambaNet'),
]


def read_vod(path, column):
    """(model, seed) -> {epoch: mAP}. Seeds encoded as a '_s<k>' suffix are removed."""
    out = defaultdict(dict)
    with open(path) as f:
        for row in csv.DictReader(f):
            if row[column] == '':
                continue
            key = (re.sub(r'_s\d+$', '', row['model']), int(row['seed']))
            epoch, value = int(row['epoch']), float(row[column])
            if abs(out[key].get(epoch, value) - value) > 1e-6:
                raise ValueError(f'conflicting rows for {key}, epoch {epoch} in {path}')
            out[key][epoch] = value
    return out


def by_rule(select, values):
    """Values of one run under the three checkpoint rules; `select` picks the best epoch."""
    best = max(sorted(select), key=select.get)
    last = [values.get(e, np.nan) for e in range(76, 81)]
    return {'best': values.get(best, np.nan), 'final': values.get(80, np.nan),
            'last5': float(np.mean(last))}


def paired(d):
    """Mean, 95% CI and two-sided p-value of paired differences."""
    d = np.asarray(d, float)
    n = len(d)
    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return d.mean(), d.mean() - half, d.mean() + half, stats.ttest_1samp(d, 0).pvalue


def holm(p):
    order = np.argsort(p)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', type=Path, default=REPO / 'results')
    ap.add_argument('--out', type=Path, help='save all statistics as a CSV file')
    args = ap.parse_args()
    r11 = read_vod(args.results / 'per_epoch_vod.csv', 'entire_mAP')
    r40 = read_vod(args.results / 'per_epoch_vod_r40.csv', 'r40_entire_mAP')
    records = []

    # ---- VoD: per-seed values under every rule ----
    val = {}
    print('VoD entire-area mAP, mean +- std (seeds)')
    for name, model in MODELS.items():
        seeds = sorted(s for m, s in r11 if m == model)
        if not seeds:
            print(f'  {name}: no rows for model "{model}"')
            continue
        for s in seeds:
            if len(r11[model, s]) != 30:
                raise ValueError(f'{model} seed {s}: {len(r11[model, s])} epochs instead of 30')
        for ap_name, table in (('R11', r11), ('R40', r40)):
            runs = [by_rule(r11[model, s], table.get((model, s), {})) for s in seeds]
            for rule in RULES:
                v = np.array([x[rule] for x in runs])
                val[name, ap_name, rule] = v
                # R40 of the local-attention runs exists for the best epoch of seeds 0-3 only
                w = v[~np.isnan(v)]
                if len(w) < 2:
                    continue
                records.append(['VoD', 'mean', name, ap_name, rule, len(w), w.mean(), '', '', '', w.std(ddof=1)])
        cells = [f'{ap_name} {r}: {x.mean():.2f} +- {x.std(ddof=1):.2f} (n={len(x)})' for ap_name in ('R11', 'R40')
                 for r in RULES for x in [val[name, ap_name, r][~np.isnan(val[name, ap_name, r])]] if len(x) > 1]
        print(f'  {name}\n    ' + '\n    '.join(cells))

    # ---- VoD: paired differences over seeds 0-3 ----
    print('\nVoD paired differences: mean [95% CI] p')

    def report(dataset, table, label, metric, rule, d):
        m, lo, hi, p = paired(d)
        records.append([dataset, f'Table {table}' if table[0] != '4' or table == '4' else f'Section {table}',
                        label, metric, rule, len(d), m, lo, hi, p, ''])
        print(f'  {table:8s} {label:34s} {metric:6s} {rule:5s} {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  p={p:.4f}')
        return m, lo, hi, p

    res = {}
    for table, label, a, b in PAIRS:
        for metric in ('R11', 'R40'):
            for rule in RULES:
                if (a, metric, rule) not in val or (b, metric, rule) not in val:
                    continue
                d = val[a, metric, rule][:4] - val[b, metric, rule][:4]
                if not np.isnan(d).any():
                    res[label, metric, rule] = report('VoD', table, label, metric, rule, d)
    for metric in ('R11', 'R40'):
        for rule in RULES:
            if ('M3-Net w/o RCS', metric, rule) in val:
                d = (val['4D-MambaNet', metric, rule] - val['M3-Net repro', metric, rule]) - \
                    (val['4D-MambaNet w/o RCS', metric, rule] - val['M3-Net w/o RCS', metric, rule])
                res['Interaction', metric, rule] = report('VoD', 'A3', 'Interaction', metric, rule, d)

    # ---- Section 4.3: driving corridor, 2x2 design (epochs selected by the entire-area R11 mAP) ----
    corridor = [('corridor mAP', 'R11', read_vod(args.results / 'per_epoch_vod.csv', 'corr_mAP')),
                ('corridor car AP', 'R11', read_vod(args.results / 'per_epoch_vod.csv', 'corr_car')),
                ('corridor mAP', 'R40', read_vod(args.results / 'per_epoch_vod_r40.csv', 'r40_corr_mAP'))]
    for item, metric, table in corridor:
        c = {n: [by_rule(r11[MODELS[n], s], table[MODELS[n], s]) for s in range(4)]
             for n in ('4D-MambaNet', 'M3-Net repro', '4D-MambaNet w/o RCS', 'M3-Net w/o RCS')}
        for rule in RULES:
            x = {n: np.array([run[rule] for run in runs]) for n, runs in c.items()}
            with_rcs = x['4D-MambaNet'] - x['M3-Net repro']
            without = x['4D-MambaNet w/o RCS'] - x['M3-Net w/o RCS']
            report('VoD', '4.3', f'{item}, Mamba with RCS', metric, rule, with_rcs)
            report('VoD', '4.3', f'{item}, Mamba without RCS', metric, rule, without)
            report('VoD', '4.3', f'{item}, interaction', metric, rule, with_rcs - without)

    # ---- Section 4.5.3: driving corridor, comparison with the control without a sequence mixer ----
    for item, metric, table in corridor[::2]:
        x = {n: [by_rule(r11[MODELS[n], s], table[MODELS[n], s]) for s in range(4)]
             for n in ('4D-MambaNet', 'Mamba xcout', 'No mixer')}
        for name in ('4D-MambaNet', 'Mamba xcout'):
            for rule in RULES:
                report('VoD', '4.5.3', f'{item}, {name} - no mixer', metric, rule,
                       np.array([u[rule] - v[rule] for u, v in zip(x[name], x['No mixer'])]))

    # ---- Section 4.3: all completed baseline runs (R11) ----

    extra = read_vod(args.results / 'per_epoch_vod_extra_runs.csv', 'entire_mAP')
    print()
    for rule in RULES:
        a = val['4D-MambaNet', 'R11', rule]
        seeded = list(val['M3-Net repro', 'R11', rule]) + \
                 [by_rule(extra[k], extra[k])[rule] for k in sorted(extra) if k[0] in ('M3-Net_seeds4to9', 'M3-Net_second_sweep')]
        b = np.array(seeded + [by_rule(extra[k], extra[k])[rule] for k in sorted(extra) if k[0] == 'M3-Net_no_fixed_seed'])
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
        d, half = a.mean() - b.mean(), stats.t.ppf(0.975, df) * np.sqrt(va + vb)
        p = stats.ttest_ind(a, b, equal_var=False).pvalue
        records.append(['VoD', 'mean', f'all {len(b)} baseline runs', 'R11', rule, len(b), b.mean(), '', '', '', b.std(ddof=1)])
        records.append(['VoD', 'Section 4.3', f'4D-MambaNet - all {len(b)} baseline runs (Welch)', 'R11', rule,
                        len(a) + len(b), d, d - half, d + half, p, ''])
        print(f'{rule}: baseline runs with a fixed seed: n={len(seeded)}, {np.mean(seeded):.2f} +- {np.std(seeded, ddof=1):.2f}, '
              f'best {max(seeded):.2f}')
        print(f'{rule}: all completed baseline runs: n={len(b)}, {b.mean():.2f} +- {b.std(ddof=1):.2f}, best {b.max():.2f}')
        print(f'{rule}: 4D-MambaNet - all baseline runs (Welch): {d:+.2f} [{d - half:+.2f}, {d + half:+.2f}]  p={p:.2g}')

    # ---- TJ4DRadSet ----
    tj = defaultdict(dict)
    with open(args.results / 'per_epoch_tj4d.csv') as f:
        for row in csv.DictReader(f):
            m = re.sub(r'_s\d+$', '', row['model'])
            m = {'Baseline': 'M3-Net repro', 'E5_tj4d_baseline': 'M3-Net repro', 'MambaNet-B': '4D-MambaNet'}.get(m, m)
            tj[m, int(row['seed'])][int(row['epoch'])] = (float(row['mAP3D']), float(row['mAPBEV']))
    with open(args.results / 'per_epoch_tj4d_extra_runs.csv') as f:  # second set of 4D-MambaNet runs
        for row in csv.DictReader(f):
            tj[row['model'], int(row['seed'])][int(row['epoch'])] = (float(row['mAP3D']), float(row['mAPBEV']))
    print('\nTJ4DRadSet')
    for j, metric in enumerate(('mAP3D', 'mAPBEV')):
        v = {}
        for m in ('4D-MambaNet', 'M3-Net repro', 'MambaNet-B_second_set'):
            runs = [by_rule({e: x[0] for e, x in tj[m, s].items()}, {e: x[j] for e, x in tj[m, s].items()}) for s in range(4)]
            for rule in RULES:
                v[m, rule] = np.array([x[rule] for x in runs])
                x = v[m, rule]
                records.append(['TJ4DRadSet', 'mean', m, metric, rule, 4, x.mean(), '', '', '', x.std(ddof=1)])
                print(f'  {m:22s} {metric:6s} {rule:5s} {x.mean():.2f} +- {x.std(ddof=1):.2f}')
        for rule in RULES:
            res['TJ4D', metric, rule] = report('TJ4DRadSet', '9', '4D-MambaNet - M3-Net repro', metric, rule,
                                               v['4D-MambaNet', rule] - v['M3-Net repro', rule])
            report('TJ4DRadSet', '4.4', 'second set - M3-Net repro', metric, rule,
                   v['MambaNet-B_second_set', rule] - v['M3-Net repro', rule])
            report('TJ4DRadSet', '4.4', 'both sets - M3-Net repro', metric, rule,
                   (v['4D-MambaNet', rule] + v['MambaNet-B_second_set', rule]) / 2 - v['M3-Net repro', rule])

    # ---- Section 4.4: AP per class on TJ4DRadSet ----
    per_class = defaultdict(dict)
    for name in ('per_epoch_tj4d.csv', 'per_epoch_tj4d_extra_runs.csv'):
        with open(args.results / name) as f:
            for row in csv.DictReader(f):
                m = re.sub(r'_s\d+$', '', row['model'])
                m = {'Baseline': 'M3-Net repro', 'E5_tj4d_baseline': 'M3-Net repro'}.get(m, m)
                per_class[m, int(row['seed'])][int(row['epoch'])] = row

    def class_ap(m, column, rule):
        return np.array([by_rule({e: float(x['mAP3D']) for e, x in per_class[m, s].items()},
                                 {e: float(x[column]) for e, x in per_class[m, s].items()})[rule] for s in range(4)])

    for column in ('car_3d', 'ped_3d', 'cyc_3d', 'truck_3d', 'car_bev'):
        for m, label in (('MambaNet-B', '4D-MambaNet'), ('MambaNet-B_second_set', 'second set')):
            for rule in RULES:
                report('TJ4DRadSet', '4.4', f'{label} - M3-Net repro', column, rule,
                       class_ap(m, column, rule) - class_ap('M3-Net repro', column, rule))

    # ---- Table A4: five main hypotheses at the final epoch, Holm's correction ----
    # The paper uses R40 for VoD; the same family over the last five epochs and under R11 is given in Appendix A.
    for ap_name in ('R40', 'R11'):
        family = [('H1', '4D-MambaNet - M3-Net repro', ap_name), ('H2', 'TJ4D', 'mAP3D'), ('H3', 'RCS in 4D-MambaNet', ap_name),
                  ('H4', 'xcout - no mixer', ap_name), ('H5', 'Mamba without RCS', ap_name)]
        for rule in ('final', 'last5'):
            raw = np.array([res[label, metric, rule][3] for _, label, metric in family])
            print(f'\nMain hypotheses, VoD {ap_name}, {rule}: raw p and Holm-adjusted p' + (' (Table A4)' if ap_name == 'R40' and rule == 'final' else ''))
            for (h, label, metric), p, q in zip(family, raw, holm(raw)):
                m, lo, hi, _ = res[label, metric, rule]
                records.append(['A4', 'Holm', f'{h}: {label}', metric, rule, 4, m, lo, hi, q, ''])
                print(f'  {h}  {label:28s} {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  p={p:.4f}  Holm p={q:.4f}')

    if args.out:
        with open(args.out, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['dataset', 'source', 'item', 'metric', 'rule', 'n', 'mean', 'ci_low', 'ci_high', 'p', 'std'])
            w.writerows(records)
        print(f'\nSaved {args.out}')


if __name__ == '__main__':
    main()
