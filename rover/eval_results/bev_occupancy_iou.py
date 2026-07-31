#!/usr/bin/env python3
"""Offline occupancy validation for the BEV front-end (task 1.4, gate B1/B1b).

Runs the front-end over RECORDED episodes -- no sim, no ROS -- and scores the
grid against the props' true footprints, which `scene_config.json` gives us
exactly (world pose + shape) alongside the rover's pose at each frame.

    frame.jpg --> ground mask --> contact ray-cast --> occupancy
                                                          vs
    scene_config.json props --> body frame at capture --> true footprints

Three numbers, because one of them is structurally unfair and saying so is the
point:

  iou_raw        predicted vs true footprint over the whole grid. A monocular
                 contact-row raster can only ever paint the NEAR FACE of a
                 prop, and the far half is occluded by the prop itself, so this
                 is capped well below 1 by geometry rather than by quality.
  iou_observed   the same, restricted to cells the grid actually claims to have
                 observed. This is the fair version of the gate: it asks "of
                 what you claim to see, how much is right".
  contact_err    distance from the true near face to the nearest predicted
                 obstacle cell -- directly comparable to the 0.13 m median the
                 goal projection scored on the same episodes.

  python3 rover/eval_results/bev_occupancy_iou.py --traces rover/eval_traces_expert
"""

import argparse
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, 'rover/ros2/src/rover_runtime/scripts')
from bev_node import ground_mask_bootstrap, ground_mask_labels  # noqa: E402
from bev_projection import (CH_OBSERVED, CH_OBSTACLE, MAX_RANGE, BevGrid,  # noqa: E402
                            rasterize)
from goal_projection import focal_px  # noqa: E402

# Footprint radii from rover_sim/scene_manager.py SHAPES. A crate is a 0.4 m
# box; its rotated square is used directly, the radius only sets its near face.
RADIUS = {'barrel': 0.15, 'pillar': 0.08, 'ball': 0.15, 'crate': 0.20}
FOV_HALF = math.radians(50.0)
RANGE_BINS = ((0.0, 1.0), (1.0, 3.0), (3.0, 5.0))
HIT_TOL = 0.30          # m; a prop counts as found within this of its near face
FP_TOL = 0.50           # m; predicted cells this far from any prop are spurious

# --- The gate (task 1.4, RESTATED 2026-07-30; see tasks.md D-BEV-2) ----------
# The original gate was `iou_raw >= 0.5 at <= 3 m`. It is unreachable by
# construction: a contact-row raster paints a ONE-CELL-THICK arc and the gate
# scores it against a filled footprint, so with a perfect (simulator-label)
# mask AND exact calibration it still reads 0.18-0.25. Two 1-cell arcs offset
# by the measured 0.041 m (~0.8 cells) cannot score high IoU no matter how good
# the geometry is -- the metric is dominated by +-1 cell quantization.
#
# These thresholds come from what the CONSUMER needs, not from what we
# measured, which is the only way to restate a gate after seeing data honestly:
#
#   recall      an obstacle the grid never paints is the collision mode; 0.90
#               is the safety bar.
#   contact     the rover is ~0.3 m wide and Nav2's inflation radius will be
#               ~0.2 m (task 2.1), so placement errors below ~2 cells cannot
#               change a plan. 0.10 m is 2 cells.
#   fp_rate     `corridor` is 1.2 m = 24 cells wide; phantom cells much above
#               this fraction could close it to the planner.
#
# The IoU family stays REPORTED, not gated -- it is the honest record of what a
# monocular contact-row raster can and cannot paint. And the real confirmation
# is downstream and un-gameable: task 2.4 either navigates on this grid or does
# not.
GATE_RANGE_M = 3.0
GATE_RECALL = 0.90
GATE_CONTACT_M = 0.10
GATE_FP_RATE = 0.20


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def pose_at(poses, t):
    """Nearest recorded ground-truth pose to a frame timestamp."""
    best = min(poses, key=lambda p: abs(p['t'] - t))
    return best['x'], best['y'], best['yaw'], abs(best['t'] - t)


def to_body(px, py, x, y, yaw):
    dx, dy = px - x, py - y
    c, s = math.cos(-yaw), math.sin(-yaw)
    return c * dx - s * dy, s * dx + c * dy


def cell_centres(grid):
    rows = grid.x_max - (np.arange(grid.n) + 0.5) * grid.cell
    cols = grid.y_max - (np.arange(grid.n) + 0.5) * grid.cell
    return np.meshgrid(rows, cols, indexing='ij')


def footprint_mask(grid, xs, ys, prop, bx, by, yaw_rel):
    """True cells for one prop's ground footprint in the body frame."""
    if prop['shape'] == 'crate':
        c, s = math.cos(-yaw_rel), math.sin(-yaw_rel)
        u = c * (xs - bx) - s * (ys - by)
        v = s * (xs - bx) + c * (ys - by)
        return (np.abs(u) <= 0.2) & (np.abs(v) <= 0.2)
    r = RADIUS.get(prop['shape'], 0.15)
    return (xs - bx) ** 2 + (ys - by) ** 2 <= r * r


def visible_surface(truth, xs, ys, ang_step):
    """The most a contact-row rasterizer could ever paint: for each ray, the
    nearest true cell. Everything behind it is inside or shadowed by the prop.

    This is the ceiling the raw footprint IoU is measured against -- a monocular
    grid is not wrong for leaving the far half of a barrel empty, it is right.
    """
    oracle = np.zeros_like(truth)
    tr, tc = np.nonzero(truth)
    if not len(tr):
        return oracle
    bx, by = xs[tr, tc], ys[tr, tc]
    bearing = np.arctan2(by, bx)
    rng = np.hypot(bx, by)
    bins = np.round(bearing / ang_step).astype(np.int64)
    order = np.argsort(rng)
    seen = set()
    for i in order:
        b = int(bins[i])
        if b in seen:
            continue
        seen.add(b)
        oracle[tr[i], tc[i]] = True
    return oracle


def evaluate_frame(rgb, cfg, pose, col_stride, labels=None, mask_fn=None,
                   cam_height=None):
    if mask_fn is not None:
        mask = mask_fn(rgb)
    elif labels is not None:
        mask = ground_mask_labels(labels)
    else:
        mask = ground_mask_bootstrap(rgb)
    kw = {} if cam_height is None else {'cam_height': cam_height}
    grid = rasterize(mask, col_stride=col_stride, **kw)
    xs, ys = cell_centres(grid)
    rng = np.hypot(xs, ys)
    pred = grid.data[:, :, CH_OBSTACLE] > 0.5
    obs = grid.data[:, :, CH_OBSERVED] > 0.5

    truth = np.zeros_like(pred)
    props = []
    for p in cfg['props']:
        bx, by = to_body(p['x'], p['y'], *pose)
        r = math.hypot(bx, by)
        if r > MAX_RANGE or abs(math.atan2(by, bx)) > FOV_HALF:
            continue                      # outside the camera's reach; not scored
        truth |= footprint_mask(grid, xs, ys, p, bx, by, p['yaw'] - pose[2])
        rad = RADIUS.get(p['shape'], 0.15)
        props.append((bx * (1 - rad / r), by * (1 - rad / r), r))   # near face

    oracle = visible_surface(truth, xs, ys, col_stride / focal_px())

    out = {'n_props': len(props), 'bins': {}, 'contact_err': [],
           'signed_err': [], 'missed': 0, 'hits': [], 'fp': []}
    for lo, hi in RANGE_BINS:
        band = (rng >= lo) & (rng < hi)
        p_, t_, o_ = pred & band, truth & band, oracle & band
        vis = p_ | (t_ & obs)
        out['bins'][f'{lo:g}-{hi:g}'] = {
            'iou_raw': float((p_ & t_).sum() / max((p_ | t_).sum(), 1)),
            'iou_observed': float(((p_ & t_).sum()) / max(vis.sum(), 1)),
            'iou_ceiling': float((o_ & t_).sum() / max((o_ | t_).sum(), 1)),
            'iou_vs_ceiling': float((p_ & o_).sum() / max((p_ | o_).sum(), 1)),
            'truth_cells': int(t_.sum()), 'pred_cells': int(p_.sum()),
        }

    pr, pc = np.nonzero(pred)
    pxs, pys = xs[pr, pc], ys[pr, pc]
    for nx, ny, r in props:
        if len(pxs) == 0:
            out['missed'] += 1
            out['hits'].append((r, False))
            continue
        dists = np.hypot(pxs - nx, pys - ny)
        k = int(np.argmin(dists))
        d = float(dists[k])
        out['contact_err'].append((r, d))
        # Signed along the ray: positive = the contact was placed FARTHER than
        # the prop's near face. 1.4 measured +0.133 m median here and traced it
        # to a mask boundary sitting ~2 px high, so the sign is the diagnostic
        # -- an unsigned median cannot tell a bias from scatter.
        out['signed_err'].append(
            (r, float(math.hypot(pxs[k], pys[k]) - math.hypot(nx, ny))))
        out['hits'].append((r, d <= HIT_TOL))
        if d > HIT_TOL:
            out['missed'] += 1

    if len(pxs):
        if props:
            dmin = np.min([np.hypot(pxs - nx, pys - ny) for nx, ny, _ in props],
                          axis=0)
        else:
            dmin = np.full(len(pxs), np.inf)
        out['fp_rate'] = float((dmin > FP_TOL).mean())
        # Per-cell, with the cell's own range, so the gate can be stated at
        # <= 3 m the way the rest of 1.4 is. A phantom cell at 4.5 m is a known
        # consequence of the range law (B2); one at 1 m would close a corridor.
        out['fp'] = list(zip(np.hypot(pxs, pys).tolist(),
                             (dmin > FP_TOL).tolist()))
    else:
        out['fp_rate'] = 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traces', default='rover/eval_traces_expert')
    ap.add_argument('--per-episode', type=int, default=12)
    ap.add_argument('--col-stride', type=int, default=4)
    ap.add_argument('--mask', choices=['bootstrap', 'unet', 'labels'],
                    default='bootstrap',
                    help='ground segmentation under test. bootstrap is the '
                         'colour heuristic that lost this gate on 2026-07-30; '
                         'unet is the learned segmenter from task 1.3; labels '
                         'is the simulator ground truth -- an ORACLE, only '
                         'available on episodes captured with labels:=true, '
                         'and the way to ask whether the gate is reachable '
                         'with perfect segmentation at all.')
    ap.add_argument('--weights', default='rover/data/ground_unet.pt')
    ap.add_argument('--cam-height', type=float, default=None,
                    help='override goal_projection.CAM_HEIGHT for this run. '
                         'The ray-cast is r = h*f/v, so a wrong h scales every '
                         'range by h_true/h_used; this flag exists to measure '
                         'that rather than argue about it. Does NOT write the '
                         'constant back -- the goal path shares it.')
    ap.add_argument('--out', default='rover/eval_results/bev_occupancy_iou.json')
    args = ap.parse_args()

    from PIL import Image

    mask_fn = None
    if args.mask == 'unet':
        from bev_segmenter import GroundSegmenter
        seg = GroundSegmenter(args.weights)
        mask_fn = seg.mask
        print(f'mask=unet  weights={args.weights}  '
              f'trained_on={seg.meta.get("split")} '
              f'jitter={seg.meta.get("color_jitter")}')

    episodes = sorted(glob.glob(os.path.join(args.traces, '*')))
    per_ep, agg, agg_signed = [], [], []
    agg_hits, agg_fp, agg_rd = [], [], []
    for ep in episodes:
        cfg_path = os.path.join(ep, 'scene_config.json')
        if not os.path.isfile(cfg_path):
            continue
        cfg = json.load(open(cfg_path))
        # A scene_config with no streams beside it is an episode whose scene
        # applied but whose run died (a gz service timeout takes the whole
        # episode; 29 of 100 on the task-1.3 capture). Skip rather than crash.
        try:
            poses = load_jsonl(os.path.join(ep, 'gt_pose.jsonl'))
            frames = load_jsonl(os.path.join(ep, 'frames.jsonl'))
        except FileNotFoundError:
            continue
        if not frames or not poses:
            continue
        pick = np.linspace(0, len(frames) - 1, args.per_episode).astype(int)

        rows = []
        for i in sorted(set(pick.tolist())):
            fr = frames[i]
            path = os.path.join(ep, 'frames', f'{fr["i"]:06d}.jpg')
            if not os.path.isfile(path):
                continue
            x, y, yaw, dt = pose_at(poses, fr['t'])
            rgb = np.asarray(Image.open(path).convert('RGB'))
            labels = None
            if args.mask == 'labels':
                lp = os.path.join(ep, 'labels', f'{fr["i"]:06d}.png')
                if not os.path.isfile(lp):
                    continue
                labels = np.asarray(Image.open(lp))
            rows.append(evaluate_frame(rgb, cfg, (x, y, yaw), args.col_stride,
                                       labels=labels, mask_fn=mask_fn,
                                       cam_height=args.cam_height))
        if not rows:
            continue

        def bin_mean(key, field):
            vals = [r['bins'][key][field] for r in rows
                    if r['bins'][key]['truth_cells'] > 0]
            return float(np.mean(vals)) if vals else float('nan')

        errs = [d for r in rows for _, d in r['contact_err']]
        signed = [d for r in rows for _, d in r['signed_err']]
        n_props = sum(r['n_props'] for r in rows)
        rec = {
            'episode': os.path.basename(ep),
            'scene': cfg['scene'],
            'ground_rgb': [round(v, 3) for v in cfg['ground_rgb']],
            'frames': len(rows),
            'props_in_view': n_props,
            'recall': 1.0 - (sum(r['missed'] for r in rows) / max(n_props, 1)),
            'contact_err_median': float(np.median(errs)) if errs else float('nan'),
            'signed_err_median': (float(np.median(signed)) if signed
                                  else float('nan')),
            'fp_rate': float(np.mean([r['fp_rate'] for r in rows])),
            'iou_raw': {k: bin_mean(k, 'iou_raw') for k in rows[0]['bins']},
            'iou_observed': {k: bin_mean(k, 'iou_observed') for k in rows[0]['bins']},
            'iou_ceiling': {k: bin_mean(k, 'iou_ceiling') for k in rows[0]['bins']},
            'iou_vs_ceiling': {k: bin_mean(k, 'iou_vs_ceiling')
                               for k in rows[0]['bins']},
        }
        per_ep.append(rec)
        agg.extend(errs)
        agg_signed.extend(signed)
        agg_hits.extend(h for r in rows for h in r['hits'])
        agg_rd.extend(e for r in rows for e in r['contact_err'])
        agg_fp.extend(f for r in rows for f in r['fp'])

        print(f'{rec["episode"]:28s} props={n_props:3d} recall={rec["recall"]:.2f} '
              f'err_med={rec["contact_err_median"]:.3f} fp={rec["fp_rate"]:.2f} '
              f'iou_obs={ {k: round(v, 2) for k, v in rec["iou_observed"].items()} }')

    if not per_ep:
        print('no episodes scored')
        return 1

    def overall(field, key):
        vals = [e[field][key] for e in per_ep if not math.isnan(e[field][key])]
        return float(np.mean(vals)) if vals else float('nan')

    summary = {
        'mask': args.mask,
        'cam_height': args.cam_height,
        'weights': args.weights if args.mask == 'unet' else None,
        'episodes': len(per_ep),
        'props_in_view': sum(e['props_in_view'] for e in per_ep),
        'recall': float(np.mean([e['recall'] for e in per_ep])),
        'contact_err_median': float(np.median(agg)) if agg else float('nan'),
        'contact_err_p90': float(np.percentile(agg, 90)) if agg else float('nan'),
        'signed_err_median': (float(np.median(agg_signed)) if agg_signed
                              else float('nan')),
        'fp_rate': float(np.mean([e['fp_rate'] for e in per_ep])),
        'iou_raw': {k: overall('iou_raw', k) for k in per_ep[0]['iou_raw']},
        'iou_observed': {k: overall('iou_observed', k)
                         for k in per_ep[0]['iou_observed']},
        'iou_ceiling': {k: overall('iou_ceiling', k)
                        for k in per_ep[0]['iou_ceiling']},
        'iou_vs_ceiling': {k: overall('iou_vs_ceiling', k)
                           for k in per_ep[0]['iou_vs_ceiling']},
    }
    print('\n=== summary ===')
    for k, v in summary.items():
        print(f'  {k}: {v if not isinstance(v, float) else round(v, 3)}')
    near = lambda f: max(summary[f]['0-1'], summary[f]['1-3'])  # noqa: E731

    # --- the gate, at <= GATE_RANGE_M ---------------------------------------
    near_hits = [ok for r, ok in agg_hits if r <= GATE_RANGE_M]
    near_errs = [d for r, d in agg_rd if r <= GATE_RANGE_M]
    near_fp = [bad for r, bad in agg_fp if r <= GATE_RANGE_M]
    gate = {
        'range_m': GATE_RANGE_M,
        'recall': float(np.mean(near_hits)) if near_hits else float('nan'),
        'contact_err_median': (float(np.median(near_errs)) if near_errs
                               else float('nan')),
        'fp_rate': float(np.mean(near_fp)) if near_fp else float('nan'),
        'thresholds': {'recall': GATE_RECALL, 'contact_err_median':
                       GATE_CONTACT_M, 'fp_rate': GATE_FP_RATE},
        'props_scored': len(near_hits),
    }
    rows_ok = [
        ('recall', gate['recall'], GATE_RECALL, gate['recall'] >= GATE_RECALL),
        ('contact err median (m)', gate['contact_err_median'], GATE_CONTACT_M,
         gate['contact_err_median'] <= GATE_CONTACT_M),
        ('false-positive rate', gate['fp_rate'], GATE_FP_RATE,
         gate['fp_rate'] <= GATE_FP_RATE),
    ]
    gate['pass'] = all(ok for *_, ok in rows_ok)
    summary['gate'] = gate

    print(f'\n  === GATE 1.4 (restated; see tasks.md D-BEV-2) at <= '
          f'{GATE_RANGE_M:g} m, {len(near_hits)} prop sightings ===')
    for name, val, thr, ok in rows_ok:
        rel = '>=' if name == 'recall' else '<='
        print(f'    {"PASS" if ok else "FAIL"}  {name:24s} {val:7.3f}  '
              f'({rel} {thr})')
    print(f'    -> {"PASS" if gate["pass"] else "FAIL"}')
    print(f'\n  reported, NOT gated (a 1-cell arc vs a filled footprint):')
    print(f'    original gate iou_raw at <=3 m >= 0.5 -> {near("iou_raw"):.3f}')
    print(f'    ceiling for ANY contact-row raster:      {near("iou_ceiling"):.3f}')
    print(f'    achieved fraction of that ceiling:       {near("iou_vs_ceiling"):.3f}')

    json.dump({'summary': summary, 'episodes': per_ep}, open(args.out, 'w'),
              indent=2)
    print(f'  wrote {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
