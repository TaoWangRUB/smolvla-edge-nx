#!/usr/bin/env python3
"""Train the BEV ground segmenter on Gazebo semantic labels (task 1.3).

    rover/datagen/capture_labels.sh   ->  data/labels_raw/<scene>_seed<N>/
                                             frames/%06d.jpg + labels/%06d.png
    this script                       ->  a GroundUNet checkpoint

Splits are EPISODE-level, never frame-level: consecutive frames of one episode
are near-duplicates, so a frame-level split reports memorization as accuracy.

Two splits, because the design's recorded trap (B3) is specifically about the
ground-colour randomization axis and a random split cannot see it:

  random   held-out episodes drawn across all ground colours. Answers "does it
           work", and its per-hue slice table answers "does it work everywhere".
  hue      every episode whose ground slab hue falls in a held-out wedge is
           removed from training. Answers the harder question -- does it work
           on a ground colour it has NEVER seen -- which is what the real rover
           would face and what the eval seeds simulate.

Usage:
  python3 rover/datagen/train_ground_segmenter.py --data rover/data/labels_raw \
      --out rover/data/ground_unet.pt --split random --epochs 12
"""

import argparse
import colorsys
import glob
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                '../ros2/src/rover_runtime/scripts'))
from bev_labels import LABEL_GROUND  # noqa: E402
from bev_projection import MAX_RANGE, body_to_pixel  # noqa: E402
from bev_segmenter import IN_H, IN_W, MEAN, STD, GroundUNet  # noqa: E402

# Scenes that skip the randomized ground slab (rover_sim NO_SLAB_SCENES): their
# floor colour is the world's fixed grey, so they are their own slice rather
# than a point on the hue axis.
FIXED_GROUND_SCENES = {'parking_lot'}
HUE_BINS = 6                    # 60-degree wedges over the sampled slab colours
SETTLE_FRAMES = 3               # first frames of an episode: props still popping


def hue_of(rgb):
    return colorsys.rgb_to_hsv(*rgb)[0] * 360.0


def episode_meta(ep_dir):
    with open(os.path.join(ep_dir, 'scene_config.json')) as f:
        cfg = json.load(f)
    fixed = cfg['scene'] in FIXED_GROUND_SCENES
    return {
        'dir': ep_dir,
        'seed': cfg['seed'],
        'scene': cfg['scene'],
        'ground_rgb': cfg['ground_rgb'],
        'sun_intensity': cfg['sun_intensity'],
        'sun_azimuth_deg': cfg['sun_azimuth_deg'],
        'fixed_ground': fixed,
        'hue': None if fixed else hue_of(cfg['ground_rgb']),
        'hue_bin': 'fixed' if fixed else
                   int(hue_of(cfg['ground_rgb']) // (360 / HUE_BINS)),
    }


def scan(root, stride):
    """-> (episode metas, samples) where a sample is (ep index, frame index)."""
    eps, samples = [], []
    for ep_dir in sorted(glob.glob(os.path.join(root, '*_seed*'))):
        if not os.path.isdir(os.path.join(ep_dir, 'labels')):
            continue
        try:
            meta = episode_meta(ep_dir)
        except (OSError, KeyError):
            continue
        idx = sorted(int(os.path.basename(p)[:-4])
                     for p in glob.glob(os.path.join(ep_dir, 'labels', '*.png')))
        idx = [i for i in idx[SETTLE_FRAMES:][::stride]
               if os.path.exists(os.path.join(ep_dir, 'frames', f'{i:06d}.jpg'))]
        if not idx:
            continue
        meta['n_frames'] = len(idx)
        eps.append(meta)
        samples += [(len(eps) - 1, i) for i in idx]
    return eps, samples


def split_episodes(eps, mode, holdout_bins, frac, seed):
    """-> boolean 'is test episode' per episode index."""
    if mode == 'hue':
        return [e['hue_bin'] in holdout_bins for e in eps]
    rng = random.Random(seed)
    order = list(range(len(eps)))
    rng.shuffle(order)
    test = set(order[:max(1, int(round(frac * len(eps))))])
    return [i in test for i in range(len(eps))]


def boundary_weight(y, width=5, gain=4.0):
    """Per-pixel loss weight concentrated on the ground/not-ground boundary.

    The BEV consumes exactly one pixel per column -- the row where ground stops
    (`bev_projection.column_contacts`) -- so a mask that is 99% right in area
    and soft at the boundary is still wrong where it counts. Plain BCE optimizes
    area: props are ~1.5% of pixels, and the cheapest way to cut the loss is to
    call everything below the horizon ground, which is exactly what the first
    (2-epoch) model did. This puts `gain` times the weight on a band around the
    transition.
    """
    edge = cv2.morphologyEx(y, cv2.MORPH_GRADIENT,
                            np.ones((3, 3), np.uint8)) > 0
    band = cv2.dilate(edge.astype(np.uint8), np.ones((width, width), np.uint8))
    return 1.0 + gain * band.astype(np.float32)


class Pairs(Dataset):
    def __init__(self, eps, samples, train, weight_boundary=False):
        self.eps, self.samples, self.train = eps, samples, train
        self.weight_boundary = weight_boundary

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, k):
        e, i = self.samples[k]
        d = self.eps[e]['dir']
        bgr = cv2.imread(f'{d}/frames/{i:06d}.jpg', cv2.IMREAD_COLOR)
        lab = cv2.imread(f'{d}/labels/{i:06d}.png', cv2.IMREAD_UNCHANGED)
        if lab.ndim == 3:
            lab = lab[:, :, 0]
        rgb = cv2.resize(bgr[:, :, ::-1], (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        # NEAREST for labels: ids are categorical, and an interpolated id is a
        # class that does not exist.
        y = cv2.resize((lab == LABEL_GROUND).astype(np.uint8), (IN_W, IN_H),
                       interpolation=cv2.INTER_NEAREST)
        if self.train and random.random() < 0.5:
            rgb, y = rgb[:, ::-1], y[:, ::-1]
        y = np.ascontiguousarray(y)
        x = (np.ascontiguousarray(rgb).astype(np.float32) / 255.0 - MEAN) / STD
        w = (boundary_weight(y) if self.weight_boundary
             else np.ones_like(y, dtype=np.float32))
        return (torch.from_numpy(x.transpose(2, 0, 1)),
                torch.from_numpy(y).float(), torch.from_numpy(w))


def jitter_batch(x, strength=0.35):
    """Per-image gain/bias in normalized space -- a stand-in for ground colour.

    Applied to the whole image, so it cannot teach "ground is this colour"; it
    can only teach "ground is whatever is consistent and planar". Kept behind a
    flag so the no-jitter number stays on the record.
    """
    b = x.shape[0]
    gain = 1.0 + strength * (torch.rand(b, 3, 1, 1, device=x.device) * 2 - 1)
    bias = strength * (torch.rand(b, 3, 1, 1, device=x.device) * 2 - 1)
    return (x * gain + bias).clamp(-3, 3)


def evaluate(net, loader, device):
    """Pixel metrics plus the one that decides the gate: the contact row.

    `contact_dv` is the median |predicted - true| row of the first non-ground
    pixel scanning up each column, in NETWORK pixels. Reported every epoch
    because ground_iou can improve while the contact row gets worse -- a model
    that swallows a distant prop loses almost no area and all of the geometry.
    """
    net.eval()
    inter = union = correct = total = 0
    dvs = []
    with torch.no_grad():
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            p = (net(x)[:, 0] > 0).float()
            inter += (p * y).sum().item()
            union += ((p + y) > 0).float().sum().item()
            correct += (p == y).float().sum().item()
            total += y.numel()
            dvs.append(contact_dv(p.cpu().numpy() > 0.5, y.cpu().numpy() > 0.5))
    net.train()
    dv = np.concatenate(dvs) if dvs else np.array([np.nan])
    return {'ground_iou': inter / max(union, 1),
            'pixel_acc': correct / max(total, 1),
            'contact_dv_px': float(np.median(dv)) if len(dv) else float('nan')}


def max_range_row():
    """Network row of the MAX_RANGE ground point -- the horizon of usable grid.

    Columns whose true contact sits above this are looking past 5 m, where the
    grid is deliberately blind (B2), and they are the easy majority: including
    them makes the median contact error read 0.0 px for any model that finds
    the horizon. Excluded so the printed number tracks the props.
    """
    p = body_to_pixel(MAX_RANGE, 0.0, width=IN_W, height=IN_H, cam_x_offset=0.0)
    return int(p[1]) if p else 0


def contact_dv(pred, truth, col_stride=4, min_row=None):
    """|contact row error| per sampled column, over a batch of masks."""
    min_row = max_range_row() if min_row is None else min_row
    out = []
    for p, t in zip(pred, truth):
        h = p.shape[0]
        rows = {}
        for name, m in (('t', t), ('p', p)):
            cols = m[:, ::col_stride]
            rev = ~cols[::-1]
            rows[name] = np.where(rev.any(axis=0), h - 1 - np.argmax(rev, axis=0), -1)
        vt, vp = rows['t'], rows['p']
        ok = vt > min_row
        # A column the model calls ground all the way up is not a small error;
        # charge it the full height rather than dropping it from the median.
        d = np.where(vp[ok] >= 0, np.abs(vt[ok] - vp[ok]), h)
        out.append(d)
    return np.concatenate(out) if out else np.array([])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', default='rover/data/labels_raw')
    ap.add_argument('--out', default='rover/data/ground_unet.pt')
    ap.add_argument('--split', choices=['random', 'hue'], default='random')
    ap.add_argument('--holdout-bins', default='2,3',
                    help='hue-wedge indices held out when --split hue')
    ap.add_argument('--test-frac', type=float, default=0.2)
    ap.add_argument('--stride', type=int, default=3, help='frame subsampling')
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--color-jitter', action='store_true')
    ap.add_argument('--weight-boundary', action='store_true',
                    help='concentrate the loss on the ground boundary, which '
                         'is the only row the BEV reads')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    eps, samples = scan(args.data, args.stride)
    if not eps:
        print(f'no labelled episodes under {args.data}', file=sys.stderr)
        return 2
    holdout = {int(b) for b in args.holdout_bins.split(',') if b != ''}
    is_test = split_episodes(eps, args.split, holdout, args.test_frac, args.seed)
    tr = [s for s in samples if not is_test[s[0]]]
    te = [s for s in samples if is_test[s[0]]]
    print(f'{len(eps)} episodes, {len(samples)} frames -> '
          f'train {len(tr)} / test {len(te)}  (split={args.split})')
    for scene in sorted({e['scene'] for e in eps}):
        n = sum(1 for e in eps if e['scene'] == scene)
        print(f'  {scene:14s} {n:3d} episodes')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = GroundUNet().to(device)
    n_par = sum(p.numel() for p in net.parameters())
    print(f'GroundUNet {n_par / 1e6:.2f} M params on {device}')

    dl_tr = DataLoader(Pairs(eps, tr, True, args.weight_boundary),
                       batch_size=args.batch, shuffle=True,
                       num_workers=args.workers, drop_last=True, pin_memory=True)
    dl_te = DataLoader(Pairs(eps, te, False), batch_size=args.batch,
                       num_workers=args.workers, pin_memory=True)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=max(1, args.epochs * len(dl_tr)))
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')

    for ep in range(args.epochs):
        t0, loss_sum, nb = time.time(), 0.0, 0
        for x, y, w in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            w = w.to(device, non_blocking=True)
            if args.color_jitter:
                x = jitter_batch(x)
            with torch.amp.autocast('cuda', enabled=device.type == 'cuda'):
                loss = F.binary_cross_entropy_with_logits(net(x)[:, 0], y,
                                                          weight=w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item()
            nb += 1
        m = evaluate(net, dl_te, device)
        print(f'epoch {ep + 1:2d}/{args.epochs}  loss {loss_sum / max(nb, 1):.4f}  '
              f'test ground_iou {m["ground_iou"]:.4f}  pixel_acc {m["pixel_acc"]:.4f}'
              f'  contact_dv {m["contact_dv_px"]:.1f}px  '
              f'({time.time() - t0:.0f}s)', flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({
        'model': net.state_dict(),
        'base': net.enc1[0].out_channels,
        'in_size': [IN_W, IN_H],
        'split': args.split,
        'holdout_bins': sorted(holdout) if args.split == 'hue' else [],
        'color_jitter': args.color_jitter,
        'weight_boundary': args.weight_boundary,
        'epochs': args.epochs,
        'test_metrics': m,
        'test_episodes': [{'scene': e['scene'], 'seed': e['seed'],
                           'hue_bin': e['hue_bin']}
                          for e, t in zip(eps, is_test) if t],
    }, args.out)
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
