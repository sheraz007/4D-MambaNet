#!/usr/bin/env python3
"""R11 and R40 3D AP on the VoD validation set from saved predictions (result.pkl). CPU only.

tools/test.py saves the predictions of a checkpoint as result.pkl. This script reads one or
more of these files and prints the AP of the entire area and of the driving corridor. It uses
the evaluator in pcdet/datasets/kitti/vod_evaluation (metric=2, i.e. 3D; IoU: car 0.5,
pedestrian 0.25, cyclist 0.25). R11 is get_m_ap and R40 is get_m_ap_r40.

  python tools/analysis/compute_r40.py path/to/result.pkl [more.pkl ...] [--out r40.csv]

The ground truth is data/vod/radar_5frames/vod_infos_val_temporal.pkl, or the file given by
--infos or by the environment variable VOD_VAL_INFO.
The values used in the paper are in results/per_epoch_vod_r40.csv.
"""
import argparse
import csv
import importlib.util
import os
import pickle
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
VOD_EVAL_DIR = REPO / 'pcdet' / 'datasets' / 'kitti' / 'vod_evaluation'
DEFAULT_INFOS = os.environ.get('VOD_VAL_INFO', str(REPO / 'data/vod/radar_5frames/vod_infos_val_temporal.pkl'))
COLUMNS = [f'{ap}_{area}_{c}' for ap in ('r11', 'r40') for area in ('entire', 'corr') for c in ('car', 'ped', 'cyc', 'mAP')]


def load_vod_eval():
    """Load the evaluator without importing pcdet, which would need the compiled CUDA ops."""
    pkg = types.ModuleType('vod_eval_pkg')
    pkg.__path__ = [str(VOD_EVAL_DIR)]
    sys.modules['vod_eval_pkg'] = pkg
    for name in ('rotate_iou_cpu', 'kitti_official_evaluate'):
        spec = importlib.util.spec_from_file_location(f'vod_eval_pkg.{name}', VOD_EVAL_DIR / f'{name}.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return sys.modules['vod_eval_pkg.kitti_official_evaluate']


def min_overlaps():
    """[1, metric (image, BEV, 3D), class (car, pedestrian, cyclist)]"""
    return np.array([[[0.7, 0.5, 0.5], [0.5, 0.25, 0.25], [0.5, 0.25, 0.25]]], dtype=np.float64)


def load_gt(infos_path):
    with open(infos_path, 'rb') as f:
        infos = pickle.load(f)
    return [i['annos'] for i in infos], [str(i['point_cloud']['lidar_idx']) for i in infos]


def load_det(path, gt_ids):
    """Predictions in the order of the ground truth."""
    with open(path, 'rb') as f:
        det = {str(d['frame_id']): d for d in pickle.load(f)}
    if set(det) != set(gt_ids):
        raise RuntimeError(f'{path}: the frames differ from the validation infos ({len(det)} vs. {len(gt_ids)})')
    return [det[i] for i in gt_ids]


def evaluate(vod_eval, gt, det):
    out = {}
    for area, method in (('entire', 0), ('corr', 3)):
        precision = vod_eval.eval_class(gt, det, [0, 1, 2], [0], metric=2, min_overlaps=min_overlaps(),
                                        compute_aos=False, num_parts=50, custom_method=method)['precision']
        for ap, fn in (('r11', vod_eval.get_m_ap), ('r40', vod_eval.get_m_ap_r40)):
            values = fn(precision)[:, 0, 0]
            for c, v in zip(('car', 'ped', 'cyc'), values):
                out[f'{ap}_{area}_{c}'] = float(v)
            out[f'{ap}_{area}_mAP'] = float(np.mean(values))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('pkl', nargs='+', help='result.pkl file(s) saved by tools/test.py')
    parser.add_argument('--infos', default=DEFAULT_INFOS)
    parser.add_argument('--out', help='also save the values as a CSV file')
    args = parser.parse_args()
    vod_eval = load_vod_eval()
    gt, gt_ids = load_gt(args.infos)
    rows = []
    for path in args.pkl:
        row = {'file': path, **evaluate(vod_eval, gt, load_det(path, gt_ids))}
        rows.append(row)
        print(path)
        for ap in ('r11', 'r40'):
            for area, name in (('entire', 'entire area'), ('corr', 'corridor')):
                v = [row[f'{ap}_{area}_{c}'] for c in ('car', 'ped', 'cyc', 'mAP')]
                print(f'  {ap.upper()} {name:11s} car {v[0]:.3f}  pedestrian {v[1]:.3f}  cyclist {v[2]:.3f}  mAP {v[3]:.3f}', flush=True)
    if args.out:
        with open(args.out, 'w', newline='') as f:
            writer = csv.DictWriter(f, ['file'] + COLUMNS)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
