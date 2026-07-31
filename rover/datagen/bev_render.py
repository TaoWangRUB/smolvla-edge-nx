#!/usr/bin/env python3
"""Offline BEV rendering for recorded episodes (change rover-bev-frontend, 1.6).

Produces, from a recorded episode alone, the same 120x120 image `bev_node`
publishes live -- so the policy's second camera key (B5) can be added to the
LeRobot dataset without re-running the simulator.

    frames/%06d.jpg + gt_pose.jsonl --> segmenter --> contact ray-cast
                                                            |
                                    odom accumulation (B4)  v
                                                     observation.bev

**This file must not become a second implementation of the front-end.** It
imports `bev_segmenter`, `bev_projection` and `bev_node` and only sequences
them; the pieces that decide geometry live in one place and are covered by
`test_bev_projection.py`. `test_bev_replay.py` pins the result against a live
`bev_node` run on the same seed, so a divergence is a test failure rather than
a silent dataset defect.

Two fidelity details that are easy to get wrong, and are the reason this is a
class rather than a function:

  Rate. `bev_node` rasterizes at `period_s` (default 0.2 s = 5 Hz) while frames
  arrive at 15 Hz, so live the policy sees the SAME grid across ~3 consecutive
  frames. Rendering every frame would hand the dataset more evidence than the
  robot has. `hz` reproduces the node's cadence: integrate on the node's ticks,
  emit the most recent grid on every frame.

  Accumulation is stateful and per-episode. The odom grid must be reset between
  episodes (`reset()`), or episode N inherits episode N-1's obstacles -- which
  would look like excellent memory and be pure leakage.
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent
                       / '../ros2/src/rover_runtime/scripts'))
from bev_projection import AGE_S, COL_STRIDE, OdomBevGrid, rasterize  # noqa: E402


class EpisodeBevRenderer:
    """Recorded frames + ground-truth poses -> the grid `bev_node` would publish.

    `weights` selects the learned segmenter (task 1.3). `mask_fn` overrides it
    for tests and for the labels oracle; exactly one of the two is used.
    """

    def __init__(self, weights=None, mask_fn=None, hz=5.0, col_stride=COL_STRIDE,
                 age_s=AGE_S, device=None, half=False):
        if (weights is None) == (mask_fn is None):
            raise ValueError('pass exactly one of weights= or mask_fn=')
        if mask_fn is None:
            from bev_segmenter import GroundSegmenter
            self.seg = GroundSegmenter(weights, device=device, half=half)
            mask_fn = self.seg.mask
        self.mask_fn = mask_fn
        self.period = 0.0 if not hz else 1.0 / float(hz)
        self.col_stride = col_stride
        self.age_s = age_s
        self.reset()

    def reset(self):
        """Drop all accumulated evidence. Call between episodes."""
        self.acc = OdomBevGrid(age_s=self.age_s)
        self.last_tick = None
        self.last_grid = None

    def render(self, rgb, pose, t, goal_body=None):
        """-> uint8 (120, 120, 3), the payload of /bev/image at time t.

        `pose` is (x, y, yaw) in odom, `goal_body` the commanded target in the
        body frame (the same noisy goal the state channel carries, so the two
        views of the goal agree exactly as they do live).
        """
        due = self.last_tick is None or (t - self.last_tick) >= self.period
        if due or self.last_grid is None:
            grid = rasterize(self.mask_fn(rgb), col_stride=self.col_stride)
            self.acc.integrate(grid, pose, t)
            self.last_tick = t
            self.last_grid = grid
        # Re-crop every frame even between ticks: live, the ego crop is taken
        # at publish time from the accumulator, so a stale tick still yields a
        # grid registered to the CURRENT pose.
        grid = self.acc.crop_ego(pose, t, grid=self.last_grid)
        if goal_body is not None:
            grid.render_goal(*goal_body)
        return grid.as_image()


def goal_body_from_state(goal_state_row):
    """The BEV goal channel from the state channel's goal, or None if dropped.

    `to_lerobot` builds [gx, gy, cos, sin, 1/range] with the detector-realistic
    bias/jitter/dropout of task 2.11. Reusing it here is deliberate: the grid
    and the state vector must not disagree about where the goal is, and the
    all-zero reserved value must blank the channel rather than mark the origin.
    """
    if goal_state_row is None:
        return None
    gx, gy = float(goal_state_row[0]), float(goal_state_row[1])
    if gx == 0.0 and gy == 0.0:
        return None                      # reserved no-goal value (dropout)
    return gx, gy


def render_episode(ep_dir, weights=None, mask_fn=None, hz=5.0, goal_fn=None,
                   **kw):
    """Convenience path for tests: render a whole recorded episode.

    Yields (frame index, sim time, BEV image). Kept out of `to_lerobot` so the
    replay test can call it without importing lerobot.
    """
    import json

    import cv2

    ep = pathlib.Path(ep_dir)
    frames = [json.loads(x) for x in open(ep / 'frames.jsonl') if x.strip()]
    poses = [json.loads(x) for x in open(ep / 'gt_pose.jsonl') if x.strip()]
    ts = np.asarray([p['t'] for p in poses])

    r = EpisodeBevRenderer(weights=weights, mask_fn=mask_fn, hz=hz, **kw)
    for fr in frames:
        path = ep / 'frames' / f"{fr['i']:06d}.jpg"
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        p = poses[int(np.argmin(np.abs(ts - fr['t'])))]
        goal = goal_fn(fr['t']) if goal_fn else None
        yield fr['i'], fr['t'], r.render(
            np.ascontiguousarray(bgr[:, :, ::-1]),
            (p['x'], p['y'], p['yaw']), fr['t'], goal)
