#!/usr/bin/env python3
"""Ground segmentation accuracy, sliced by the randomization axes (task 1.3).

The spec requirement this answers verbatim: *"per-slice accuracy is reported,
and a method that passes only on the majority slice is not adopted"*. Aggregate
accuracy is the number a colour threshold passes; the slice table is the number
it fails, so only the slice table is reported as a result.

Scored on held-out episodes with a semantic label image, against two methods
side by side -- the learned UNet and `bev_node.ground_mask_bootstrap`, the
colour heuristic that lost gate 1.4 -- because "the segmenter is better" is
only meaningful next to what it replaced.

Three metrics, in increasing order of relevance to the gate:

  ground_iou    pixel-level, the thing a segmentation paper reports.
  contact_dv    |predicted contact row - true contact row| in FULL-RESOLUTION
                pixels, per ray cast. This is the error the BEV actually
                consumes: `column_contacts` reads exactly one row per column.
  contact_dr    the same error in metres, through dr/dv = r^2/(f*h) at the true
                range. 1.4's deficit was +0.133 m of median radial bias, so
                this is directly comparable to the number that failed.

  python3 rover/eval_results/ground_segmenter_slices.py \
      --data rover/data/labels_raw --weights rover/data/ground_unet.pt
"""

import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '../ros2/src/rover_runtime/scripts'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '../datagen'))
from bev_labels import LABEL_GROUND  # noqa: E402
from bev_node import ground_mask_bootstrap  # noqa: E402
from bev_projection import (CHASSIS_FRAC, COL_STRIDE, MAX_RANGE,  # noqa: E402
                            chassis_row, pixel_to_body,
                            range_error_per_pixel)
from train_ground_segmenter import scan, split_episodes  # noqa: E402


def contact_rows(mask, col_stride=COL_STRIDE, chassis_frac=CHASSIS_FRAC):
    """Per sampled column, the first non-ground row scanning up from the chassis.

    Same scan as `bev_projection.column_contacts`, kept in image space so a
    predicted and a true mask can be differenced row-wise. -1 means the column
    was ground all the way to the top (no contact).
    """
    h, w = mask.shape
    v_start = chassis_row(h, chassis_frac)
    us = np.arange(col_stride // 2, w, col_stride)
    cols = mask[:v_start + 1, us]                    # (v_start+1, n_cols)
    # First row from the bottom that is NOT ground: v_start - (index of first
    # False in the reversed column), or -1 if the column is ground throughout.
    rev = ~cols[::-1]
    any_hit = rev.any(axis=0)
    first = np.argmax(rev, axis=0)
    return us, np.where(any_hit, v_start - first, -1)


def row_to_range(u, v, h, w):
    p = pixel_to_body(u + 0.5, v + 0.5, width=w, height=h, cam_x_offset=0.0)
    return math.hypot(*p) if p else float('inf')


def score_frame(pred, truth, col_stride=COL_STRIDE):
    """-> (ground_iou, list of (|dv| px, |dr| m)) for one frame."""
    inter = float((pred & truth).sum())
    union = float((pred | truth).sum())
    iou = inter / union if union else 1.0

    h, w = truth.shape
    us, v_true = contact_rows(truth, col_stride)
    _, v_pred = contact_rows(pred, col_stride)
    errs = []
    for u, vt, vp in zip(us, v_true, v_pred):
        if vt < 0:
            continue                      # no true contact: nothing to localize
        r = row_to_range(u, vt, h, w)
        if not math.isfinite(r) or r > MAX_RANGE:
            continue                      # beyond where the grid is honest (B2)
        if vp < 0:
            # Predicted "ground forever": a miss, not a small error. Charged the
            # full distance to the top of the scan so it cannot be hidden by a
            # median over the columns that did hit.
            dv = float(chassis_row(h))
        else:
            dv = abs(int(vt) - int(vp))
        errs.append((dv, dv * range_error_per_pixel(r)))
    return iou, errs


def agg(rows, key):
    """Group per-frame results by a metadata key -> slice table."""
    out = {}
    for r in rows:
        out.setdefault(r[key], []).append(r)
    table = {}
    for k, rs in sorted(out.items(), key=lambda kv: str(kv[0])):
        table[str(k)] = {
            'episodes': len({r['seed'] for r in rs}),
            'frames': len(rs),
            'ground_iou': round(float(np.mean([r['iou'] for r in rs])), 4),
            'contact_dv_px_median': round(float(np.median(
                [e[0] for r in rs for e in r['errs']] or [float('nan')])), 2),
            'contact_dr_m_median': round(float(np.median(
                [e[1] for r in rs for e in r['errs']] or [float('nan')])), 4),
            'contact_dr_m_p90': round(float(np.percentile(
                [e[1] for r in rs for e in r['errs']] or [float('nan')], 90)), 4),
        }
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', default='rover/data/labels_raw')
    ap.add_argument('--weights', default='rover/data/ground_unet.pt')
    ap.add_argument('--split', choices=['random', 'hue'], default='random')
    ap.add_argument('--holdout-bins', default='2,3')
    ap.add_argument('--test-frac', type=float, default=0.2)
    ap.add_argument('--stride', type=int, default=9)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--col-stride', type=int, default=COL_STRIDE)
    ap.add_argument('--out', default='rover/eval_results/ground_segmenter_slices.json')
    ap.add_argument('--no-bootstrap', action='store_true',
                    help='skip the colour-heuristic baseline column')
    args = ap.parse_args()

    eps, samples = scan(args.data, args.stride)
    if not eps:
        print(f'no labelled episodes under {args.data}', file=sys.stderr)
        return 2
    holdout = {int(b) for b in args.holdout_bins.split(',') if b != ''}
    is_test = split_episodes(eps, args.split, holdout, args.test_frac, args.seed)
    test = [s for s in samples if is_test[s[0]]]
    print(f'{len(eps)} episodes; scoring {len(test)} held-out frames '
          f'from {sum(is_test)} episodes (split={args.split})')

    methods = {}
    from bev_segmenter import GroundSegmenter
    seg = GroundSegmenter(args.weights)
    methods['unet'] = seg.mask
    print(f'unet checkpoint: {json.dumps(seg.meta, default=str)[:200]}')
    if not args.no_bootstrap:
        methods['bootstrap'] = ground_mask_bootstrap

    rows = {m: [] for m in methods}
    for n, (e, i) in enumerate(test):
        meta = eps[e]
        bgr = cv2.imread(f"{meta['dir']}/frames/{i:06d}.jpg", cv2.IMREAD_COLOR)
        lab = cv2.imread(f"{meta['dir']}/labels/{i:06d}.png", cv2.IMREAD_UNCHANGED)
        if bgr is None or lab is None:
            continue
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        truth = (lab[:, :, 0] if lab.ndim == 3 else lab) == LABEL_GROUND
        for name, fn in methods.items():
            iou, errs = score_frame(fn(rgb), truth, args.col_stride)
            rows[name].append({
                'iou': iou, 'errs': errs, 'seed': meta['seed'],
                'scene': meta['scene'], 'hue_bin': meta['hue_bin'],
                'sun_bin': 'dim' if meta['sun_intensity'] < 0.9 else 'bright',
                'all': 'all',
            })
        if (n + 1) % 50 == 0:
            print(f'  {n + 1}/{len(test)}', flush=True)

    report = {'split': args.split, 'weights': args.weights,
              'holdout_bins': sorted(holdout) if args.split == 'hue' else [],
              'test_episodes': sum(is_test), 'test_frames': len(test),
              'col_stride': args.col_stride, 'methods': {}}
    for name, rs in rows.items():
        report['methods'][name] = {sl: agg(rs, sl)
                                   for sl in ('all', 'hue_bin', 'scene', 'sun_bin')}

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2)

    for sl in ('all', 'hue_bin', 'scene', 'sun_bin'):
        print(f'\n--- slice: {sl} ---')
        print(f'{"key":14s} {"n_ep":>5s} ' + ' '.join(
            f'{m + "_iou":>14s} {m + "_dv_px":>14s} {m + "_dr_m":>13s}'
            for m in rows))
        keys = sorted(set().union(*(report['methods'][m][sl] for m in rows)))
        for k in keys:
            cells = []
            n_ep = 0
            for m in rows:
                d = report['methods'][m][sl].get(k)
                n_ep = d['episodes'] if d else n_ep
                cells.append(f"{d['ground_iou']:14.4f} {d['contact_dv_px_median']:14.1f} "
                             f"{d['contact_dr_m_median']:13.4f}" if d else ' ' * 43)
            print(f'{k:14s} {n_ep:5d} ' + ' '.join(cells))
    print(f'\nwrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
