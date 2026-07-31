#!/usr/bin/env python3
"""Image -> ego-centric metric BEV grid (change rover-bev-frontend, B1-B4).

The geometry is *not* re-derived here: every ray comes from
`goal_projection.pixel_rays`, the ray-cast already validated on 59 recorded
episodes (58/59 correct selections, 0.13 m median error, camera height 0.20 m
fitted from data). The goal path and the BEV path must never fork -- if one is
recalibrated the other moves with it.

What this adds on top of that ray-cast:

  body_to_pixel()      the forward model (inverse of the ray-cast), so a BEV
                       cell can be looked up in the image instead of scanning.
  BevGrid              ego-centric 120x120 @ 0.05 m, ego 1 m from the rear edge
                       (B2: 5 m forward, +-3 m lateral), channels
                       [observed, obstacle, goal].
  rasterize()          ground mask -> free/occupied cells by per-column ray
                       casting to the BOTTOM CONTACT ROW only. Interior pixels
                       are never consumed, which is what keeps IPM's height
                       smear (B1) out of the grid, and everything past a hit is
                       left UNOBSERVED rather than free -- occlusion for free.
  OdomBevGrid          odom-frame accumulation with a fixed age-out (B4), so
                       content that leaves the ~100 deg FOV survives. Latest
                       evidence wins; stale evidence is dropped, not corrected
                       (correcting it against drift would be SLAM).

Range honesty (B2): from the contact row, r = h*f/v, so
dr/dv = r^2/(f*h) = r^2/95.9 at f = 537, h = 0.1785 -- 0.094 m/px at 3 m but
0.51 m/px at 7 m. MAX_RANGE stops the grid at 5 m, where one pixel of
segmentation error is about five cells rather than ten.

Near blind zone (B2): the vertical half-angle is atan(cy/fy) = 36.7 deg, so the
nearest visible ground is 0.24 m ahead of the camera. Nothing enforces this
explicitly -- cells closer than that project below the image bottom and fall
out of the lookup on their own, which is the point of building the grid from
the forward model.

All of the above moved on 2026-07-30 when CAM_HEIGHT was corrected 0.20 ->
0.1785 (see goal_projection.py for the derivation and the four confirmations).
Every number here is a function of h and is recomputed by
test_bev_projection.py rather than quoted, so they cannot drift from it again.
"""

import math

import numpy as np

from goal_projection import (CAM_H, CAM_HEIGHT, CAM_HFOV, CAM_PITCH, CAM_W,
                             CAM_X_OFFSET, focal_px, pixel_rays)

CELL_M = 0.05
GRID_N = 120                 # 120 * 0.05 = 6.0 m square
X_MIN, X_MAX = -1.0, 5.0     # ego origin 1 m from the rear edge
Y_MIN, Y_MAX = -3.0, 3.0
MAX_RANGE = 5.0              # where the range-resolution law stops being honest

# The rover's own body fills the bottom of the frame: measured on recorded
# episodes, the chassis silhouette tops out at row 720/800 dead centre (it
# tapers to ~783 at the outer columns, so a flat crop is the conservative
# read). Scanning from the true image bottom makes every column's first
# non-ground pixel the rover itself, which paints a phantom obstacle ring at
# the near limit. Recalibrate on hardware; do not trust the URDF.
# Independently confirmed by the task-1.3 label camera, which puts the rover's
# own label class at rows 722-799 dead centre against this constant's 718.
CHASSIS_FRAC = 0.8975

CH_OBSERVED, CH_OBSTACLE, CH_GOAL = 0, 1, 2
N_CHANNELS = 3

COL_STRIDE = 4               # image columns per ray cast
AGE_S = 10.0                 # odom-frame evidence lifetime (B4)
GOAL_SIGMA_M = 0.15


def range_error_per_pixel(r, cam_height=CAM_HEIGHT, f=None):
    """dr/dv at range r -- the law that sets MAX_RANGE. Metres per pixel."""
    f = focal_px() if f is None else f
    return r * r / (f * cam_height)


def near_limit(cam_height=CAM_HEIGHT, height=CAM_H, width=CAM_W, hfov=CAM_HFOV,
               pitch=CAM_PITCH, chassis_frac=CHASSIS_FRAC):
    """Nearest usable ground point, measured from the camera.

    With chassis_frac = 1.0 this is the pure optical limit (0.269 m); the
    default backs it off to the first row the rover's body does not occlude.
    """
    p = pixel_to_body(width / 2.0, chassis_row(height, chassis_frac) + 0.5,
                      cam_height=cam_height, height=height, width=width,
                      hfov=hfov, pitch=pitch, cam_x_offset=0.0)
    return math.hypot(*p) if p else float('inf')


def chassis_row(height=CAM_H, chassis_frac=CHASSIS_FRAC):
    """Last image row that shows the world rather than the rover."""
    return min(int(height * chassis_frac), height - 1)


def pixel_to_body(u, v, cam_height=CAM_HEIGHT, pitch=CAM_PITCH, width=CAM_W,
                  height=CAM_H, hfov=CAM_HFOV, cam_x_offset=CAM_X_OFFSET):
    """Ground-plane hit of pixel (u, v), in body frame. None above the horizon."""
    dx, dy, dz = pixel_rays(u, v, width, height, hfov)
    if pitch:
        c, s = math.cos(pitch), math.sin(pitch)
        dx, dz = c * dx + s * dz, -s * dx + c * dz
    if dz >= -1e-9:
        return None
    t = cam_height / (-dz)
    return dx * t + cam_x_offset, dy * t


def body_to_pixel(x, y, cam_height=CAM_HEIGHT, pitch=CAM_PITCH, width=CAM_W,
                  height=CAM_H, hfov=CAM_HFOV, cam_x_offset=CAM_X_OFFSET):
    """Inverse of pixel_to_body. None for points behind the camera."""
    dx, dy, dz = x - cam_x_offset, y, -cam_height
    if pitch:                            # undo the ray rotation
        c, s = math.cos(pitch), math.sin(pitch)
        dx, dz = c * dx - s * dz, s * dx + c * dz
    if dx <= 1e-9:
        return None
    f = focal_px(width, hfov)
    return width / 2.0 - f * dy / dx, height / 2.0 - f * dz / dx


class BevGrid:
    """Ego-centric metric grid. Row 0 is far, column 0 is left (+y)."""

    def __init__(self, n=GRID_N, cell=CELL_M, x_min=X_MIN, y_max=Y_MAX):
        self.n, self.cell, self.x_min, self.y_max = n, cell, x_min, y_max
        self.data = np.zeros((n, n, N_CHANNELS), dtype=np.float32)

    @property
    def x_max(self):
        return self.x_min + self.n * self.cell

    @property
    def y_min(self):
        return self.y_max - self.n * self.cell

    def body_to_cell(self, x, y):
        """(x, y) metres -> (row, col), or None outside the grid."""
        row = int(math.floor((self.x_max - x) / self.cell))
        col = int(math.floor((self.y_max - y) / self.cell))
        if 0 <= row < self.n and 0 <= col < self.n:
            return row, col
        return None

    def cell_to_body(self, row, col):
        """(row, col) -> centre of that cell in metres."""
        return (self.x_max - (row + 0.5) * self.cell,
                self.y_max - (col + 0.5) * self.cell)

    def mark_free(self, x, y):
        c = self.body_to_cell(x, y)
        if c:
            self.data[c[0], c[1], CH_OBSERVED] = 1.0

    def mark_obstacle(self, x, y):
        c = self.body_to_cell(x, y)
        if c:
            self.data[c[0], c[1], CH_OBSERVED] = 1.0
            self.data[c[0], c[1], CH_OBSTACLE] = 1.0

    def render_goal(self, bx, by, sigma=GOAL_SIGMA_M):
        """Gaussian bump at the commanded goal (channel 2)."""
        rows = self.x_max - (np.arange(self.n) + 0.5) * self.cell
        cols = self.y_max - (np.arange(self.n) + 0.5) * self.cell
        d2 = ((rows[:, None] - bx) ** 2 + (cols[None, :] - by) ** 2)
        self.data[:, :, CH_GOAL] = np.exp(-d2 / (2.0 * sigma * sigma))

    def as_image(self):
        """uint8 HxWx3 -- the payload the policy's second camera key consumes."""
        return (np.clip(self.data, 0.0, 1.0) * 255).astype(np.uint8)


def column_contacts(ground_mask, col_stride=COL_STRIDE, cam_height=CAM_HEIGHT,
                    pitch=CAM_PITCH, hfov=CAM_HFOV,
                    cam_x_offset=CAM_X_OFFSET, max_range=MAX_RANGE,
                    chassis_frac=CHASSIS_FRAC):
    """Per-column ray cast: (direction, near range, free range, hit or None).

    Scans each sampled column upward from the first row below the rover's own
    body while the mask says ground. The first non-ground pixel is that ray's
    ground contact -- the only pixel of the object that is allowed to produce
    occupancy (B1/B3). Ranges are measured from the CAMERA, which sits
    `cam_x_offset` ahead of the body origin, so free space starts at the near
    limit and not at the rover.
    """
    h, w = ground_mask.shape
    kw = dict(cam_height=cam_height, pitch=pitch, width=w, height=h, hfov=hfov,
              cam_x_offset=0.0)
    v_start = chassis_row(h, chassis_frac)
    out = []
    for u in range(col_stride // 2, w, col_stride):
        near = pixel_to_body(u + 0.5, v_start + 0.5, **kw)
        if near is None:                       # whole column above the horizon
            continue
        d_near = math.hypot(*near)
        if d_near < 1e-6:
            continue
        direction = (near[0] / d_near, near[1] / d_near)

        col = ground_mask[:, u]
        v = v_start
        while v >= 0 and col[v]:
            v -= 1

        hit = None if v < 0 else pixel_to_body(u + 0.5, v + 0.5, **kw)
        if hit is None or math.hypot(*hit) > max_range:
            hit, free = None, max_range        # nothing trustworthy out there (B2)
        else:
            free = math.hypot(*hit)
            hit = (hit[0] + cam_x_offset, hit[1])
        out.append((direction, d_near, free, hit))
    return out


def rasterize(ground_mask, grid=None, col_stride=COL_STRIDE,
              cam_x_offset=CAM_X_OFFSET, **kw):
    """Ground mask -> BevGrid of free / occupied / unobserved cells."""
    grid = BevGrid() if grid is None else grid
    step = grid.cell * 0.5
    for direction, near, free, hit in column_contacts(
            ground_mask, col_stride, cam_x_offset=cam_x_offset, **kw):
        s = near
        while s < free:
            grid.mark_free(cam_x_offset + direction[0] * s, direction[1] * s)
            s += step
        if hit is not None:
            grid.mark_obstacle(*hit)
    return grid


class OdomBevGrid:
    """Odom-frame accumulator (B4). Latest evidence wins; stale evidence dies.

    Deliberately not a probabilistic occupancy filter: with a 2.5 s chunk life
    and a 10 s memory, fusing log-odds against odometry drift would buy noise
    suppression at the cost of pretending the pose is better than it is.
    """

    def __init__(self, extent_m=20.0, cell=CELL_M, age_s=AGE_S):
        self.cell, self.age_s = cell, age_s
        self.n = int(round(extent_m / cell))
        self.origin = None                    # (x, y) of cell (0, 0) in odom
        self.free_t = np.full((self.n, self.n), -1e9, dtype=np.float64)
        self.obst_t = np.full((self.n, self.n), -1e9, dtype=np.float64)

    def _anchor(self, x, y):
        half = 0.5 * self.n * self.cell
        self.origin = (x - half, y - half)

    def _cells(self, xs, ys):
        cols = np.floor((xs - self.origin[0]) / self.cell).astype(np.int64)
        rows = np.floor((ys - self.origin[1]) / self.cell).astype(np.int64)
        ok = (rows >= 0) & (rows < self.n) & (cols >= 0) & (cols < self.n)
        return rows[ok], cols[ok]

    def integrate(self, ego_grid, pose, stamp):
        """Write an ego-centric observation into odom at pose (x, y, yaw)."""
        x, y, yaw = pose
        if self.origin is None:
            self._anchor(x, y)
        obs = ego_grid.data[:, :, CH_OBSERVED] > 0.5
        if not obs.any():
            return
        rows, cols = np.nonzero(obs)
        bx = ego_grid.x_max - (rows + 0.5) * ego_grid.cell
        by = ego_grid.y_max - (cols + 0.5) * ego_grid.cell
        c, s = math.cos(yaw), math.sin(yaw)
        wx, wy = x + c * bx - s * by, y + s * bx + c * by
        occ = ego_grid.data[rows, cols, CH_OBSTACLE] > 0.5

        fr, fc = self._cells(wx[~occ], wy[~occ])
        self.free_t[fr, fc] = stamp
        orow, ocol = self._cells(wx[occ], wy[occ])
        self.obst_t[orow, ocol] = stamp

    def crop_ego(self, pose, stamp, grid=None):
        """Ego-centric view of the accumulated map, stale cells dropped."""
        grid = BevGrid() if grid is None else grid
        grid.data[:] = 0.0
        if self.origin is None:
            return grid
        x, y, yaw = pose
        rows = np.arange(grid.n)
        bx = grid.x_max - (rows + 0.5) * grid.cell
        by = grid.y_max - (rows + 0.5) * grid.cell
        bxg, byg = np.meshgrid(bx, by, indexing='ij')
        c, s = math.cos(yaw), math.sin(yaw)
        wx, wy = x + c * bxg - s * byg, y + s * bxg + c * byg

        cols = np.floor((wx - self.origin[0]) / self.cell).astype(np.int64)
        rws = np.floor((wy - self.origin[1]) / self.cell).astype(np.int64)
        inside = (rws >= 0) & (rws < self.n) & (cols >= 0) & (cols < self.n)
        rws, cols = np.clip(rws, 0, self.n - 1), np.clip(cols, 0, self.n - 1)

        ft, ot = self.free_t[rws, cols], self.obst_t[rws, cols]
        fresh = np.maximum(ft, ot) > stamp - self.age_s
        observed = inside & fresh
        grid.data[:, :, CH_OBSERVED] = observed.astype(np.float32)
        grid.data[:, :, CH_OBSTACLE] = (observed & (ot >= ft)).astype(np.float32)
        return grid
