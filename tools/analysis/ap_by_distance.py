#!/usr/bin/env python3
"""AP by forward distance on the VoD validation set (Table 11) from saved predictions. CPU only.

Give one result.pkl per seed (saved by tools/test.py, best epoch of each seed) for each model:

  python tools/analysis/ap_by_distance.py \
      --run Repro  m3net_s0.pkl m3net_s1.pkl m3net_s2.pkl m3net_s3.pkl \
      --run 4D-MambaNet mamba_s0.pkl mamba_s1.pkl mamba_s2.pkl mamba_s3.pkl [--out distance.csv]

The AP is the 11-point 3D AP of the VoD evaluator (IoU: car 0.5, pedestrian 0.25, cyclist 0.25).
The region filter is that of the driving corridor (clean_data with roi_clean=True), with the
region changed to a bin of the forward distance z of the box center: [0,10), [10,20), [20,30)
and [30,51.2] m. For this, a copy of the location is moved to a point inside or outside the
corridor; the IoU uses the original boxes. Boxes outside the bin are ignored: they count neither
as false positives nor as false negatives. GT is the number of valid ground-truth boxes in the
bin; mean and standard deviation (ddof=1) are over the seeds.
"""
import argparse
import csv

import numpy as np

from compute_r40 import DEFAULT_INFOS, load_det, load_gt, load_vod_eval, min_overlaps

BINS = (('0-10', 0.0, 10.0), ('10-20', 10.0, 20.0), ('20-30', 20.0, 30.0), ('30-51.2', 30.0, 51.2))
CLASSES = ('Car', 'Pedestrian', 'Cyclist')


def relocate(anno, lo, hi):
    loc = np.array(anno['location'], dtype=np.float64).reshape(-1, 3)
    z = loc[:, 2]
    inside = (z >= lo) & ((z <= hi) if hi == BINS[-1][2] else (z < hi))
    loc[inside, 0] = loc[inside, 2] = 0.0
    loc[~inside, 0] = 100.0
    return {**anno, 'location': loc}


def bin_filter(original, lo, hi):
    def clean_data(gt_anno, dt_anno, current_class, difficulty, roi_clean=False):
        return original(relocate(gt_anno, lo, hi), relocate(dt_anno, lo, hi), current_class, difficulty, roi_clean=True)
    return clean_data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', nargs='+', action='append', required=True, metavar=('NAME', 'PKL'))
    parser.add_argument('--infos', default=DEFAULT_INFOS)
    parser.add_argument('--out', help='also save the values as a CSV file')
    args = parser.parse_args()
    vod_eval = load_vod_eval()
    original = vod_eval.clean_data
    gt, gt_ids = load_gt(args.infos)
    empty = {'name': np.array([]), 'bbox': np.zeros((0, 4)), 'location': np.zeros((0, 3))}
    rows = []
    for name, *files in args.run:
        dets = [load_det(p, gt_ids) for p in files]
        for label, lo, hi in BINS:
            vod_eval.clean_data = bin_filter(original, lo, hi)
            aps = np.array([vod_eval.get_m_ap(vod_eval.eval_class(
                gt, det, [0, 1, 2], [0], metric=2, min_overlaps=min_overlaps(), compute_aos=False,
                num_parts=50, custom_method=3)['precision'])[:, 0, 0] for det in dets])
            for c, cls in enumerate(CLASSES):
                n_gt = sum(vod_eval.clean_data(g, empty, c, 0)[0] for g in gt)
                std = aps[:, c].std(ddof=1) if len(dets) > 1 else float('nan')
                rows.append({'model': name, 'class': cls, 'range_m': label, 'n_gt': n_gt,
                             'mean': aps[:, c].mean(), 'std': std, 'per_run': ' '.join(f'{x:.6f}' for x in aps[:, c])})
                print(f'{name:14s} {cls:10s} {label:8s} GT {n_gt:5d}  {aps[:, c].mean():.2f} +- {std:.2f}', flush=True)
        vod_eval.clean_data = original
    if args.out:
        with open(args.out, 'w', newline='') as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
