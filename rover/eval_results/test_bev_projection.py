#!/usr/bin/env python3
"""Tests for the BEV front-end (change rover-bev-frontend, B1-B4).

Same discipline as test_goal_projection.py: synthesise a scene whose geometry
we know exactly, render the mask the segmenter is *supposed* to produce, and
require the grid to recover the geometry. Pure math + numpy, no ROS/sim.

  python rover/eval_results/test_bev_projection.py
"""

import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, 'rover/ros2/src/rover_runtime/scripts')
from bev_labels import (  # noqa: E402
    LABEL_BACKGROUND, LABEL_GROUND, LABEL_PROP, LABEL_ROVER, LABEL_STRUCTURE,
    is_ground)
from bev_node import (ground_mask_bootstrap, ground_mask_labels,  # noqa: E402
                      occupancy_cells)
from bev_projection import (  # noqa: E402
    AGE_S, CELL_M, CH_GOAL, CH_OBSERVED, CH_OBSTACLE, GRID_N, MAX_RANGE,
    BevGrid, OdomBevGrid, body_to_pixel, chassis_row, column_contacts,
    near_limit, pixel_to_body, range_error_per_pixel, rasterize)
from goal_projection import (  # noqa: E402
    CAM_H, CAM_HEIGHT, CAM_W, CAM_X_OFFSET, bbox_to_body_groundplane, focal_px)

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    if not cond:
        print(f'FAIL {name}: {detail}')


def prop_mask(props, w=CAM_W, h=CAM_H, pixel_height=90):
    """Render the ground/not-ground mask a perfect segmenter would emit.

    Each prop paints a rectangle whose BOTTOM edge is its near face's ground
    contact -- the only row the rasterizer is allowed to consume.
    """
    mask = np.ones((h, w), dtype=bool)
    mask[: h // 2, :] = False                       # sky, above the horizon
    boxes = []
    for x, y, radius in props:
        x_near = x - radius
        contact = body_to_pixel(x_near, y)
        if contact is None:
            continue
        u, v = contact
        half = focal_px() * radius / max(x - CAM_X_OFFSET, 1e-6)
        u0, u1 = int(round(u - half)), int(round(u + half))
        v0, v1 = int(round(v - pixel_height)), int(round(v))
        u0, u1 = max(u0, 0), min(u1, w - 1)
        v0, v1 = max(v0, 0), min(v1, h - 1)
        if u1 > u0 and v1 > v0:
            mask[v0:v1 + 1, u0:u1 + 1] = False
            boxes.append((u0, v0, u1, v1))
    return mask, boxes


def test_grid_geometry():
    g = BevGrid()
    check('grid_extent_x', abs(g.x_min + 1.0) < 1e-9 and abs(g.x_max - 5.0) < 1e-9,
          f'{g.x_min}..{g.x_max}')
    check('grid_extent_y', abs(g.y_min + 3.0) < 1e-9 and abs(g.y_max - 3.0) < 1e-9,
          f'{g.y_min}..{g.y_max}')
    check('grid_shape', g.data.shape == (GRID_N, GRID_N, 3), str(g.data.shape))

    for x, y in [(0.0, 0.0), (2.0, 1.0), (4.9, -2.9), (-0.9, 2.9)]:
        cell = g.body_to_cell(x, y)
        check('cell_inside', cell is not None, f'({x},{y})')
        bx, by = g.cell_to_body(*cell)
        check('cell_roundtrip', abs(bx - x) <= CELL_M and abs(by - y) <= CELL_M,
              f'({x},{y}) -> {cell} -> ({bx:.3f},{by:.3f})')

    for x, y in [(5.5, 0.0), (-1.5, 0.0), (2.0, 3.5), (2.0, -3.5)]:
        check('cell_outside_none', g.body_to_cell(x, y) is None, f'({x},{y})')

    # forward is UP in the rendered image, left is LEFT
    check('row_increases_backward',
          g.body_to_cell(4.0, 0.0)[0] < g.body_to_cell(1.0, 0.0)[0])
    check('col_increases_rightward',
          g.body_to_cell(2.0, 1.0)[1] < g.body_to_cell(2.0, -1.0)[1])


def test_projection_is_the_same_geometry():
    """The BEV must not fork from the validated goal projection (task 1.1)."""
    for x, y in [(1.2, 0.0), (2.5, 0.9), (3.8, -1.4)]:
        u, v = body_to_pixel(x, y)
        back = pixel_to_body(u, v)
        check('pixel_roundtrip', math.hypot(back[0] - x, back[1] - y) < 1e-6,
              f'({x},{y}) -> ({u:.1f},{v:.1f}) -> {back}')
        # a bbox whose bottom-centre is that same pixel must agree exactly
        bb = bbox_to_body_groundplane((u - 20, v - 60, u + 20, v))
        check('agrees_with_goal_projection',
              math.hypot(bb[0] - x, bb[1] - y) < 1e-6, f'{bb} vs ({x},{y})')

    # and with a pitched camera, where a hand-rolled inverse would drift
    for pitch in [0.05, -0.05, 0.12]:
        u, v = body_to_pixel(2.5, 0.6, pitch=pitch)
        back = pixel_to_body(u, v, pitch=pitch)
        check('pitched_roundtrip',
              math.hypot(back[0] - 2.5, back[1] - 0.6) < 1e-6,
              f'pitch={pitch} -> {back}')


def test_near_limit_and_range_law():
    optical = near_limit(chassis_frac=1.0)
    nl = near_limit()
    # B2's numbers, re-derived 2026-07-30 at the corrected CAM_HEIGHT = 0.1785.
    # They all scale with h -- the near limits linearly, the range error as 1/h
    # -- so a height correction MUST move them; a version of this test that
    # still passed at both heights would not be testing the geometry.
    check('optical_near_limit_matches_design', abs(optical - 0.240) < 0.005,
          f'{optical:.4f} m')
    # the rover's own bumper, not optics, sets the usable limit
    check('chassis_backs_off_near_limit', 0.29 < nl < 0.31, f'{nl:.4f} m')
    check('range_err_3m', abs(range_error_per_pixel(3.0) - 0.094) < 0.005,
          f'{range_error_per_pixel(3.0):.4f}')
    check('range_err_5m', abs(range_error_per_pixel(5.0) - 0.261) < 0.005,
          f'{range_error_per_pixel(5.0):.4f}')
    check('range_err_7m_worse_than_cell',
          range_error_per_pixel(7.0) > 9 * CELL_M,
          f'{range_error_per_pixel(7.0):.4f}')

    g = rasterize(np.ones((CAM_H, CAM_W), dtype=bool))
    blind = g.body_to_cell(CAM_X_OFFSET + 0.5 * nl, 0.0)   # inside the blind zone
    check('blind_zone_unobserved',
          g.data[blind[0], blind[1], CH_OBSERVED] < 0.5,
          'ground closer than the camera can see was marked observed')
    edge = g.body_to_cell(CAM_X_OFFSET + nl + 0.1, 0.0)
    check('just_past_blind_zone_free',
          g.data[edge[0], edge[1], CH_OBSERVED] > 0.5)
    seen = g.body_to_cell(1.5, 0.0)
    check('open_ground_free', g.data[seen[0], seen[1], CH_OBSERVED] > 0.5)
    check('open_ground_no_obstacle',
          g.data[:, :, CH_OBSTACLE].sum() == 0.0)


def test_contact_row_only():
    """A prop's occupancy lands at its near face, not smeared along the ray."""
    for x, y, r in [(1.8, 0.0, 0.20), (2.6, 0.7, 0.15), (3.4, -1.0, 0.15)]:
        mask, _ = prop_mask([(x, y, r)])
        g = rasterize(mask, col_stride=2)
        rows, cols = np.nonzero(g.data[:, :, CH_OBSTACLE] > 0.5)
        check('obstacle_found', len(rows) > 0, f'prop at ({x},{y})')
        if not len(rows):
            continue
        pts = [g.cell_to_body(r_, c_) for r_, c_ in zip(rows, cols)]
        err = min(math.hypot(px - (x - r), py - y) for px, py in pts)
        check('contact_at_near_face', err < 2 * CELL_M,
              f'prop ({x},{y}) near face {x-r:.2f}, best cell err {err:.3f} m')
        depth = max(px for px, _ in pts) - min(px for px, _ in pts)
        check('no_height_smear', depth < 0.35,
              f'occupancy spans {depth:.2f} m in range for a {2*r:.2f} m prop')


def test_occlusion_shadow():
    """Cells behind an obstacle stay UNOBSERVED, never free."""
    mask, _ = prop_mask([(2.0, 0.0, 0.20)])
    g = rasterize(mask, col_stride=2)
    near = g.body_to_cell(1.2, 0.0)
    behind = g.body_to_cell(3.2, 0.0)
    check('free_before_obstacle', g.data[near[0], near[1], CH_OBSERVED] > 0.5)
    check('shadow_unobserved', g.data[behind[0], behind[1], CH_OBSERVED] < 0.5,
          'space behind the prop was claimed as free')


def test_max_range_clamp():
    """Beyond MAX_RANGE the grid must claim nothing (B2 honesty bound)."""
    mask, _ = prop_mask([(6.0, 0.0, 0.20)])
    g = rasterize(mask, col_stride=2)
    check('far_prop_ignored', g.data[:, :, CH_OBSTACLE].sum() == 0.0,
          'a prop past MAX_RANGE produced occupancy')
    contacts = column_contacts(mask, col_stride=8)
    check('free_clamped',
          all(free <= MAX_RANGE + 1e-9 for _, _, free, _ in contacts))


def test_goal_channel():
    g = BevGrid()
    g.render_goal(2.0, 0.5)
    row, col = np.unravel_index(np.argmax(g.data[:, :, CH_GOAL]),
                                (GRID_N, GRID_N))
    bx, by = g.cell_to_body(row, col)
    check('goal_peak_at_goal', math.hypot(bx - 2.0, by - 0.5) < CELL_M,
          f'peak at ({bx:.2f},{by:.2f})')
    check('goal_decays', g.data[row, col, CH_GOAL] > 0.95 and
          g.data[:, :, CH_GOAL].mean() < 0.05,
          f'peak {g.data[row, col, CH_GOAL]:.3f} mean {g.data[:, :, CH_GOAL].mean():.4f}')
    check('image_payload', g.as_image().shape == (GRID_N, GRID_N, 3) and
          g.as_image().dtype == np.uint8)


def test_odom_accumulation_survives_fov_loss():
    """B4's whole point: geometry outlives the camera that saw it."""
    ego = BevGrid()
    ego.mark_obstacle(2.0, 0.0)
    acc = OdomBevGrid()
    acc.integrate(ego, (0.0, 0.0, 0.0), stamp=0.0)

    # drive 1 m forward: the obstacle is now 1 m ahead
    out = acc.crop_ego((1.0, 0.0, 0.0), stamp=1.0)
    rows, cols = np.nonzero(out.data[:, :, CH_OBSTACLE] > 0.5)
    pts = [out.cell_to_body(r, c) for r, c in zip(rows, cols)]
    check('translated_correctly',
          any(math.hypot(px - 1.0, py) < 2 * CELL_M for px, py in pts),
          f'{pts[:4]}')

    # turn 90 deg left: the obstacle moves to the right of the rover
    out = acc.crop_ego((0.0, 0.0, math.pi / 2), stamp=1.0)
    rows, cols = np.nonzero(out.data[:, :, CH_OBSTACLE] > 0.5)
    pts = [out.cell_to_body(r, c) for r, c in zip(rows, cols)]
    check('rotated_correctly',
          any(math.hypot(px, py + 2.0) < 2 * CELL_M for px, py in pts),
          f'{pts[:4]}')

    # and the goal's ground contact, remembered from outside the blind zone
    ego2 = BevGrid()
    ego2.mark_obstacle(0.6, 0.0)
    acc2 = OdomBevGrid()
    acc2.integrate(ego2, (0.0, 0.0, 0.0), stamp=0.0)
    out = acc2.crop_ego((0.45, 0.0, 0.0), stamp=0.5)
    rows, cols = np.nonzero(out.data[:, :, CH_OBSTACLE] > 0.5)
    pts = [out.cell_to_body(r, c) for r, c in zip(rows, cols)]
    check('docking_range_remembered',
          any(math.hypot(px - 0.15, py) < 2 * CELL_M for px, py in pts),
          'target inside the near blind zone was forgotten (D11 last meter)')


def test_age_out_and_latest_evidence():
    ego = BevGrid()
    ego.mark_obstacle(2.0, 0.0)
    acc = OdomBevGrid()
    acc.integrate(ego, (0.0, 0.0, 0.0), stamp=0.0)

    fresh = acc.crop_ego((0.0, 0.0, 0.0), stamp=AGE_S - 1.0)
    stale = acc.crop_ego((0.0, 0.0, 0.0), stamp=AGE_S + 1.0)
    check('fresh_kept', fresh.data[:, :, CH_OBSERVED].sum() > 0)
    check('stale_dropped', stale.data[:, :, CH_OBSERVED].sum() == 0.0,
          'evidence older than the drift horizon survived')

    free = BevGrid()
    free.mark_free(2.0, 0.0)
    acc.integrate(free, (0.0, 0.0, 0.0), stamp=1.0)
    out = acc.crop_ego((0.0, 0.0, 0.0), stamp=1.0)
    cell = out.body_to_cell(2.0, 0.0)
    check('latest_evidence_wins',
          out.data[cell[0], cell[1], CH_OBSERVED] > 0.5 and
          out.data[cell[0], cell[1], CH_OBSTACLE] < 0.5,
          'a cell later seen free stayed occupied')

    check('unknown_is_not_free',
          out.data[out.body_to_cell(4.5, 2.5)[0],
                   out.body_to_cell(4.5, 2.5)[1], CH_OBSERVED] < 0.5)


def test_chassis_rows_are_not_the_world():
    """Regression: scanning from the true image bottom reads the ROVER as the
    first non-ground pixel, which paints a phantom obstacle ring at the near
    limit. Measured as 55% false-positive cells and 41% recall before the crop."""
    mask = np.ones((CAM_H, CAM_W), dtype=bool)
    mask[: CAM_H // 2, :] = False
    mask[720:, :] = False                              # measured chassis top row
    g = rasterize(mask, col_stride=8)
    check('no_phantom_ring', g.data[:, :, CH_OBSTACLE].sum() == 0.0,
          f'{int(g.data[:, :, CH_OBSTACLE].sum())} phantom obstacle cells')
    check('open_ground_still_free', g.data[:, :, CH_OBSERVED].sum() > 100)
    check('crop_below_measured_chassis', chassis_row(CAM_H) < 720,
          f'crop row {chassis_row(CAM_H)} is inside the rover')

    img = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
    img[:, :] = (60, 130, 60)
    img[: CAM_H // 2, :] = (200, 220, 255)
    img[720:, :] = (184, 184, 182)                     # chassis, a decoy colour
    m = ground_mask_bootstrap(img)
    check('bootstrap_ignores_chassis', m[chassis_row(CAM_H) - 5, CAM_W // 2],
          'reference was read off the rover instead of the ground')


def test_bootstrap_mask_tracks_ground_randomization():
    """B3's recorded trap: a FIXED colour threshold dies on the ground-colour
    randomization axis, so the bootstrap reads its reference off the patch the
    rover is standing on."""
    for ground_rgb in [(120, 120, 120), (60, 130, 60), (170, 140, 90)]:
        img = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
        img[:, :] = ground_rgb
        img[: CAM_H // 2, :] = (200, 220, 255)         # sky
        img[430:520, 600:700] = (200, 30, 30)          # a prop
        mask = ground_mask_bootstrap(img)
        check('bootstrap_ground_true', mask[chassis_row(CAM_H) - 5, CAM_W // 2],
              f'ground {ground_rgb} read as non-ground')
        check('bootstrap_prop_false', not mask[500, 650],
              f'prop missed on ground {ground_rgb}')
        check('bootstrap_sky_false', not mask[10, CAM_W // 2])


def test_occupancy_layout():
    """OccupancyGrid indexing must place the obstacle where it actually is."""
    g = BevGrid()
    g.mark_obstacle(2.0, 1.0)
    g.mark_free(1.0, 0.0)
    cells = occupancy_cells(g)
    check('occ_shape', cells.shape == (GRID_N, GRID_N), str(cells.shape))

    gy, gx = np.nonzero(cells == 100)
    check('one_obstacle_cell', len(gx) == 1, f'{len(gx)} cells')
    if len(gx):
        x = g.x_min + (gx[0] + 0.5) * g.cell
        y = g.y_min + (gy[0] + 0.5) * g.cell
        check('occ_cell_at_obstacle', math.hypot(x - 2.0, y - 1.0) < CELL_M,
              f'({x:.3f},{y:.3f})')
    check('occ_unknown_is_minus_one', (cells == -1).sum() > 0)
    check('occ_free_present', (cells == 0).sum() == 1)


def test_label_ids_agree_across_packages():
    """The label taxonomy lives in three files that cannot import each other.

    bev_labels.py is the authority; rover_sim's scene_manager.py stamps the ids
    onto spawned models and the xacro stamps them onto the rover and the label
    camera. If any of the three drifts, the segmenter is trained against a
    teacher that means something different from what it is scored on -- and the
    failure is silent, because a wrong id still produces a plausible mask. So
    the other two are parsed and compared rather than trusted.
    """
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '../ros2/src/rover_sim')
    want = {'GROUND': LABEL_GROUND, 'PROP': LABEL_PROP,
            'STRUCTURE': LABEL_STRUCTURE, 'ROVER': LABEL_ROVER}

    sm = open(os.path.join(root, 'scripts/scene_manager.py')).read()
    for name, val in want.items():
        m = re.search(rf'^LABEL_{name} = (\d+)$', sm, re.M)
        check(f'scene_manager_LABEL_{name}', m is not None and int(m.group(1)) == val,
              f'{m.group(1) if m else "missing"} != {val}')

    xac = open(os.path.join(root, 'urdf/rover_vla.urdf.xacro')).read()
    for name, val in want.items():
        m = re.search(rf'name="LABEL_{name}" value="(\d+)"', xac)
        check(f'xacro_LABEL_{name}', m is not None and int(m.group(1)) == val,
              f'{m.group(1) if m else "missing"} != {val}')

    # Every world must annotate its ground plane, or the teacher silently
    # labels the drivable surface as background -- i.e. as an obstacle.
    for w in ('open_ground', 'corridor', 'parking_lot', 'props_ground'):
        sdf = open(os.path.join(root, f'worlds/{w}.sdf')).read()
        seg = sdf.split('<model name="ground_plane">', 1)
        check(f'world_{w}_ground_labelled',
              len(seg) == 2 and f'<label>{LABEL_GROUND}</label>' in seg[1][:400],
              'ground_plane has no Label plugin')

    # 0 must stay gz's unlabelled background: an un-annotated model has to read
    # as not-ground (an obstacle), never as free space.
    check('background_is_not_ground', not is_ground(np.array([[LABEL_BACKGROUND]])).any())
    check('rover_is_not_ground', not is_ground(np.array([[LABEL_ROVER]])).any())
    check('ground_is_ground', is_ground(np.array([[LABEL_GROUND]])).all())

    # gz publishes the id replicated across rgb8 channels; the mono8 form is
    # what recorded episodes hold. Both must give the same mask.
    mono = np.array([[LABEL_GROUND, LABEL_PROP], [LABEL_ROVER, LABEL_GROUND]],
                    dtype=np.uint8)
    rgb = np.repeat(mono[:, :, None], 3, axis=2)
    check('labels_rgb8_equals_mono8',
          np.array_equal(ground_mask_labels(mono), ground_mask_labels(rgb)))
    check('labels_mask_correct',
          np.array_equal(ground_mask_labels(mono),
                         np.array([[True, False], [False, True]])))


if __name__ == '__main__':
    test_grid_geometry()
    test_projection_is_the_same_geometry()
    test_near_limit_and_range_law()
    test_contact_row_only()
    test_occlusion_shadow()
    test_max_range_clamp()
    test_goal_channel()
    test_odom_accumulation_survives_fov_loss()
    test_age_out_and_latest_evidence()
    test_chassis_rows_are_not_the_world()
    test_bootstrap_mask_tracks_ground_randomization()
    test_occupancy_layout()
    test_label_ids_agree_across_packages()
    print(f'\n{len(PASS)} passed, {len(FAIL)} failed')
    if FAIL:
        print('failed:', sorted(set(FAIL)))
    sys.exit(1 if FAIL else 0)
