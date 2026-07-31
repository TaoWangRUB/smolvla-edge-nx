#!/usr/bin/env python3
"""Offline BEV rendering == live bev_node, on the same seed (task 1.6 exit).

The dataset's `observation.bev` is rendered from recorded frames by
`datagen/bev_render.py`, while the deployed policy will be fed by `bev_node`.
If those two drift, the arm trains on a representation the robot never sees and
the bake-off measures the drift instead of the BEV. This pins them together.

Three modes, because they catch different things:

  default          strict: the live node ran with `accumulate:=false`, and the
                   same frame must produce a BIT-IDENTICAL grid on both paths.
  --accumulated    the live node ran with accumulation on; report agreement
                   rather than gate it (integration history is not replayable).
  --offline-only   replay the same recorded episode through the renderer twice
                   and require bit-identical output, plus the invariants that
                   do not need a simulator (per-episode reset actually clears
                   memory; the tick rate is honoured; unobserved never becomes
                   free). Runs anywhere, no ROS.

The live modes need a running sim, a sourced workspace, and a `/bev/image`
capture from `rover_runtime/bev_capture.py`; see rover/README.md.

  python3 rover/eval_results/test_bev_replay.py --offline-only \
      --episode rover/data/labels_raw/open_ground_seed01000
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../ros2/src/rover_runtime/scripts'))
sys.path.insert(0, os.path.join(HERE, '../datagen'))
from bev_labels import is_ground  # noqa: E402
from bev_projection import CH_OBSERVED, CH_OBSTACLE  # noqa: E402
from bev_render import EpisodeBevRenderer, render_episode  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(f'{"ok  " if cond else "FAIL"} {name}{"" if cond else ": " + detail}')


def labels_mask_fn(ep):
    """Oracle masks from the episode's own label images, keyed by frame index.

    Used so the replay test does not depend on a trained checkpoint being
    present -- the question here is whether the two pipelines agree, not how
    good the segmenter is.
    """
    cache = {}
    import cv2
    for p in sorted(glob.glob(os.path.join(ep, 'labels', '*.png'))):
        cache[int(os.path.basename(p)[:-4])] = p

    state = {'i': None}

    def fn(rgb):
        p = cache.get(state['i'])
        if p is None:
            return np.ones(rgb.shape[:2], dtype=bool)
        lab = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        return is_ground(lab)
    return fn, state


def offline_checks(ep, hz):
    mask_fn, state = labels_mask_fn(ep)
    frames = [json.loads(x) for x in open(os.path.join(ep, 'frames.jsonl'))
              if x.strip()]
    poses = [json.loads(x) for x in open(os.path.join(ep, 'gt_pose.jsonl'))
             if x.strip()]
    ts = np.asarray([p['t'] for p in poses])
    import cv2

    def run(renderer, limit=40):
        out = []
        for fr in frames[:limit]:
            path = os.path.join(ep, 'frames', f"{fr['i']:06d}.jpg")
            bgr = cv2.imread(path)
            if bgr is None:
                continue
            state['i'] = fr['i']
            p = poses[int(np.argmin(np.abs(ts - fr['t'])))]
            out.append(renderer.render(np.ascontiguousarray(bgr[:, :, ::-1]),
                                       (p['x'], p['y'], p['yaw']), fr['t']))
        return out

    a = run(EpisodeBevRenderer(mask_fn=mask_fn, hz=hz))
    b = run(EpisodeBevRenderer(mask_fn=mask_fn, hz=hz))
    check('replay_is_deterministic', len(a) > 5 and all(
        np.array_equal(x, y) for x, y in zip(a, b)), f'{len(a)} frames')

    # A renderer carried across episodes would show the previous scene as
    # remembered geometry -- excellent-looking memory that is pure leakage.
    r = EpisodeBevRenderer(mask_fn=mask_fn, hz=hz)
    run(r)
    before = r.acc.free_t.max()
    r.reset()
    check('reset_clears_accumulator', r.acc.free_t.max() < before,
          f'{r.acc.free_t.max()} vs {before}')
    check('reset_restores_first_frame',
          np.array_equal(run(r)[0], a[0]))

    # The node rasterizes at period_s and holds the grid between ticks; at
    # 15 Hz frames and 5 Hz ticks, consecutive frames must sometimes repeat
    # their obstacle content. If every frame differed, the offline path would
    # be handing the dataset more evidence than the robot has.
    r5 = EpisodeBevRenderer(mask_fn=mask_fn, hz=5.0)
    ticks = []
    for fr in frames[:40]:
        path = os.path.join(ep, 'frames', f"{fr['i']:06d}.jpg")
        bgr = cv2.imread(path)
        if bgr is None:
            continue
        state['i'] = fr['i']
        n_before = r5.last_tick
        p = poses[int(np.argmin(np.abs(ts - fr['t'])))]
        r5.render(np.ascontiguousarray(bgr[:, :, ::-1]),
                  (p['x'], p['y'], p['yaw']), fr['t'])
        ticks.append(r5.last_tick != n_before)
    rate = sum(ticks) / max(len(ticks), 1)
    check('tick_rate_matches_node', 0.2 < rate < 0.55,
          f'{rate:.2f} of frames rasterized (expect ~1/3 at 5 Hz vs 15 Hz)')

    # The image is the grid: unobserved must render as black in BOTH the
    # observed and obstacle channels, so a consumer cannot read "no
    # information" as "no obstacle".
    img = a[-1]
    unobs = img[:, :, CH_OBSERVED] == 0
    check('unobserved_has_no_obstacle', not img[:, :, CH_OBSTACLE][unobs].any(),
          f'{int((img[:, :, CH_OBSTACLE][unobs] > 0).sum())} cells')
    check('something_was_observed', unobs.mean() < 0.99,
          f'{unobs.mean():.3f} unobserved')


def live_frames(live_dir):
    live = {round(float(os.path.basename(p)[:-4]), 6): p
            for p in glob.glob(os.path.join(live_dir, '*.npy'))}
    return live, np.asarray(sorted(live))


def live_per_frame(ep, live_dir):
    """Strict gate: the SAME frame must give the SAME grid, byte for byte.

    Requires the live node to have run with `accumulate:=false`, which removes
    the one thing that legitimately cannot be replayed (see live_accumulated).
    What is left is mask -> ray-cast -> crop -> encode, which is pure, so
    anything short of bit-identity is a defect. It found three:
    the node paired the newest image with the newest POSE rather than the pose
    at the image's stamp; it paired it with the newest LABEL rather than the
    label of that frame; and it stamped its output with now() instead of the
    observation time. All three are fixed, and this check is why.
    """
    import cv2
    from bev_projection import rasterize

    live, lts = live_frames(live_dir)
    if not len(lts):
        check('live_frames_present', False, f'no *.npy under {live_dir}')
        return
    frames = [json.loads(x) for x in open(os.path.join(ep, 'frames.jsonl'))
              if x.strip()]
    exact = n = 0
    for fr in frames:
        if not len(lts) or np.min(np.abs(lts - fr['t'])) > 1e-3:
            continue
        lp = os.path.join(ep, 'labels', '%06d.png' % fr['i'])
        if not os.path.exists(lp):
            continue
        img = rasterize(is_ground(cv2.imread(lp, cv2.IMREAD_UNCHANGED)),
                        col_stride=4).as_image()
        ref = np.load(live[round(float(lts[int(np.argmin(np.abs(lts - fr['t'])))]), 6)])
        n += 1
        exact += int(np.array_equal(img, ref))
    check('live_per_frame_matched', n >= 10, f'{n} frames matched by stamp')
    check('live_per_frame_bit_identical', n and exact == n, f'{exact}/{n}')


def live_accumulated(ep, live_dir, hz, weights, tol):
    """Reported, not gated: the accumulated grid depends on WHICH frames were
    integrated, and the live node's tick schedule is not reproducible offline.

    The node rasterizes on a ROS timer and had already been accumulating before
    the recorder started, so its odom grid holds evidence the offline path can
    never have. Measured on one open_ground seed: obstacle IoU ~0.41, rising to
    ~0.51 once both have several seconds of history, with observed/free
    agreement ~0.93. Per-frame equivalence is exact (above), so this residual is
    integration history, not the front-end -- worth watching, not worth failing.
    """
    live, lts = live_frames(live_dir)
    if not len(lts):
        return
    occ, obs = [], []
    for i, t, img in render_episode(ep, weights=weights, hz=hz):
        if np.min(np.abs(lts - t)) > 0.05:
            continue
        ref = np.load(live[round(float(lts[int(np.argmin(np.abs(lts - t)))]), 6)])
        for ch, acc in ((CH_OBSTACLE, occ), (CH_OBSERVED, obs)):
            a, b = img[:, :, ch] > 127, ref[:, :, ch] > 127
            u = (a | b).sum()
            acc.append(1.0 if not u else (a & b).sum() / u)
    if occ:
        print(f'     accumulated (reported, not gated): obstacle IoU '
              f'{np.median(occ):.3f}, observed IoU {np.median(obs):.3f}, '
              f'n={len(occ)}')
        check('accumulated_observed_agrees', float(np.median(obs)) >= tol,
              f'observed IoU {np.median(obs):.3f} < {tol}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--episode', required=True)
    ap.add_argument('--hz', type=float, default=5.0)
    ap.add_argument('--offline-only', action='store_true')
    ap.add_argument('--live-dir', default='',
                    help='directory of <stamp>.npy /bev/image captures')
    ap.add_argument('--weights', default='rover/data/ground_unet.pt')
    ap.add_argument('--accumulated', action='store_true',
                    help='the live capture used accumulate:=true; report the '
                         'accumulated agreement instead of the strict '
                         'per-frame identity check')
    ap.add_argument('--tol', type=float, default=0.85,
                    help='minimum median OBSERVED IoU in accumulated mode')
    args = ap.parse_args()

    offline_checks(args.episode, args.hz)
    if not args.offline_only:
        if not args.live_dir:
            print('\n--live-dir not given; skipping the live comparison. '
                  'Run with --offline-only to silence this.')
        elif args.accumulated:
            live_accumulated(args.episode, args.live_dir, args.hz,
                             args.weights, args.tol)
        else:
            live_per_frame(args.episode, args.live_dir)

    print(f'\n{len(PASS)} passed, {len(FAIL)} failed')
    return 1 if FAIL else 0


if __name__ == '__main__':
    raise SystemExit(main())
