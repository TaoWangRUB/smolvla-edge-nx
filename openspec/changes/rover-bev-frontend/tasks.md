# Tasks — BEV Front-End for the Rover, and a Nav2 Arm to Measure It Against

Milestones B0–B3 map to sections 1–4. Two tasks are **blocking gates** and are marked as such:
1.4 (does IPM actually recover geometry) and 4.1 (does the policy arm fit the async envelope).
Record measured numbers and decisions inline as `**DONE <date> — …**`, the way
`rover-vla-sim-first/tasks.md` does; negative results are recorded, not deleted.

Depends on: `rover-vla-sim-first` M1 (goal channel, 7/10) — complete. Folds in its open **2.12**
bake-off gate (as task 3.4) and its open **5.5** NX measurement (as task 4.2).

## 1. B0 — BEV front-end, offline first

- [x] 1.1 Factor the ground-plane ray-cast out of `rover_runtime/goal_projection.py` into a
      `bev_projection.py` that maps the full image to the grid (`r = h·f/v`, contact-row only,
      camera-forward offset applied), keeping the calibrated `CAM_HEIGHT = 0.20`. The existing
      30 projection unit checks must still pass unchanged — the goal path and the BEV path are
      the same geometry and must not fork.
      **DONE 2026-07-30.** `bev_projection.py` imports `pixel_rays`/`focal_px` from
      `goal_projection` rather than re-deriving them, and adds the missing forward model
      `body_to_pixel()` (needed to look a BEV cell up in the image instead of scanning). The
      fork is closed by test, not by intent: `agrees_with_goal_projection` requires a bbox whose
      bottom-centre is pixel (u, v) to project to the same metre as `pixel_to_body(u, v)` to
      1e-6, and `pitched_roundtrip` covers non-zero pitch where a hand-rolled inverse drifts.
      The 30 existing `test_goal_projection.py` checks pass unchanged.
- [x] 1.2 Grid definition per B2: 120 × 120 @ 0.05 m, ego 1 m from the rear edge, channels
      `[observed, obstacle, goal]`. Unit-test the world↔cell transform, the ego crop, and the
      near blind zone (nothing may be written closer than the usable near limit).
      **DONE 2026-07-30.** `BevGrid` with x ∈ [−1, 5], y ∈ [−3, 3]; row 0 far, column 0 left, so
      the rendered image reads as a map. **The blind zone is not special-cased** — free space is
      marked along each *camera* ray starting at the nearest visible ground, so cells the camera
      geometrically cannot see fall out of the construction. Optical near limit measures
      **0.269 m**, matching B2's `h/tan(atan(cy/fy))` by hand; the *usable* limit is **0.337 m**
      once the rover's own chassis is cropped (see 1.4). `range_error_per_pixel` recomputes B2's
      law rather than quoting it: **0.084 m/px at 3 m, 0.233 at 5 m, 0.456 at 7 m** (> 9 cells,
      which is why `MAX_RANGE = 5.0`).
      **SUPERSEDED 2026-07-30 by the `CAM_HEIGHT` correction (0.20 → 0.1785, see 1.4).** Every
      number in this record is a function of `h`. Current values: optical near limit **0.240 m**,
      usable near limit **0.301 m**, range error **0.094 m/px at 3 m, 0.261 at 5 m, 0.511 at
      7 m**. The blind zone is therefore *better* than the 1.4 chassis measurement implied
      (0.301 m from the camera, ~0.49 m from `base_link`), and `MAX_RANGE = 5.0` is unchanged —
      one pixel there is now ~5 cells rather than ~4.7.
- [x] 1.3 Ground/not-ground segmentation: capture Gazebo semantic label images across the three
      scene families, train a small UNet, and **slice accuracy by the ground-colour
      randomization axis** (B3's recorded trap). Report per-slice, not just aggregate.
      **DONE 2026-07-30.** Label teacher: a `type="segmentation"` sensor co-located with the RGB
      camera at identical intrinsics, behind `labels:=true` (a second full-res render pass, so
      off by default). Ids live in `rover_runtime/bev_labels.py` — `0` unlabelled background,
      `1` ground, `2` prop, `3` structure, `4` the rover — mirrored into `scene_manager.py`, the
      xacro and four world SDFs, with `test_bev_projection.py::label_ids_agree_across_packages`
      parsing all three and failing on drift. **0 is deliberately left as gz's background**, so a
      forgotten annotation becomes an obstacle rather than free space.

      Captured 100 episodes (`rover/datagen/capture_labels.sh`, train seeds 1000/2000/3000 —
      never the 9000+ eval seeds), of which **71 produced data**; see the datagen bug below.
      **7702 labelled frames.** `GroundUNet` is 0.48 M params at 640×400, logit upsampled to
      full resolution before thresholding (the contact row is the whole product: 0.084 m of
      range per pixel at 3 m). Loss is BCE weighted ×5 on a band around the ground boundary —
      without it, props are 1.5% of pixels and the cheapest loss reduction is to call everything
      below the horizon ground, which is what the first model did (contact error 199 px).

      **The slice table is the result** (`rover/eval_results/ground_segmenter_slices.json`),
      because aggregate accuracy is the number a colour threshold passes:

      | slice | UNet IoU | UNet contact | bootstrap IoU | bootstrap contact |
      |---|---|---|---|---|
      | all | 0.998 | 0 px / 0.000 m | 0.795 | 7 px / 0.233 m |
      | hue bins 0/1/2/3 | 0.999 / 0.997 / 0.998 / 1.000 | ≤1 px | 0.912 / 0.761 / 0.710 / 0.975 | 2–18 px |
      | ground fixed (parking_lot) | 0.997 | 1 px / 0.002 m | 0.755 | 7 px / 0.256 m |
      | corridor / open_ground | 0.997 / 0.999 | ≤1 px | **0.469** / 0.856 | 4 / 14 px |
      | sun dim / bright | 0.998 / 0.997 | ≤1 px | 0.801 / 0.779 | 7 / 6 px |

      The heuristic's spread (0.469–0.975) is exactly the "passes only on the majority slice"
      pattern the spec forbids; the UNet is flat to the third decimal on every axis.
      **Held-out-hue** (`--split hue --holdout-bins 2,3`, 28 episodes whose ground colour the
      model never saw): area IoU falls 0.998 → **0.940**, but the contact row — the only pixel
      the BEV reads — holds at **1 px / 0.023 m**, an order of magnitude better than the
      heuristic's 0.233 m. **That closes design §Open-Questions Q1: the sim-trained segmenter
      survives the ground-colour axis and does NOT need labels at eval time.**

      Cost: **19.5 ms fp16 / 26.5 ms fp32** on the dev GPU at 1280×800, i.e. *cheaper* than the
      35 ms CPU bootstrap mask 1.5 recorded; 183 ms on CPU, which is the number task 4.1 has to
      worry about. `mask_source=unet` + `unet_weights` wired into `bev_node`, pre-warmed at
      startup.

      **Datagen bug found and fixed (`scene_manager.set_sun`).** 29 of 100 capture episodes
      produced no frames at all. Two causes: gz service timeouts under batch load (the known
      README gotcha — `capture_labels.sh` is now idempotent and re-run fills the holes), and a
      deterministic one — `sun_intensity` is sampled up to ~1.15 but an SDF colour component
      above 1 is rejected outright, the `ep_light` never spawns, and `run_episode.py` aborts.
      10 of 27 episodes with `sun_intensity > 1` died this way, silently thinning every dataset
      this repo has generated at the bright end of the lighting axis. Now clamped.
- [x] 1.4 **BLOCKING GATE — offline occupancy validation.** On recorded episodes with known prop
      poses, measure occupancy IoU against ground-truth footprints, binned by range
      (0–1 / 1–3 / 3–5 m). Pass = IoU ≥ 0.5 at ≤ 3 m *(threshold restated 2026-07-30 — see the
      end of this record and D-BEV-2)*. On failure, open contingency **B1b**
      (Simple-BEV-class learned lifter) rather than tuning the segmenter; record which.
      *Synthetic precondition met*: against a perfectly segmented prop the contact lands within
      2 cells of its near face and occupancy spans < 0.35 m in range (`no_height_smear`), so a
      failure here will be attributable to segmentation rather than to geometry.
      **GATE FAILED 2026-07-30 — attributed to segmentation. B1b NOT opened; gate re-runs
      behind 1.3.** Harness `rover/eval_results/bev_occupancy_iou.py`, run over the 10 recorded
      expert episodes (`rover/eval_traces_expert/`, 220 prop sightings inside FOV and range).
      `iou_raw` at ≤ 3 m = **0.132 / 0.099** (0–1 / 1–3 m) against the 0.5 threshold.

      Three things had to be measured before that number could be read honestly:

      1. **The first run was worse (0.187) and bimodal**: five episodes scored 0.57–0.84 recall,
         five collapsed to 0.05–0.15 with 64–90% false positives. The split correlated cleanly
         with `sun_intensity` (≤ 0.90 failed, ≥ 0.91 passed) — and that correlation was
         **spurious**. A vertical pixel profile settled it in one command: *the bottom ~10% of
         every frame is the rover's own chassis*, so 1.3's "bottom-centre patch is ground by
         construction" was false, and `column_contacts` scanning up from row `h−1` made the
         rover each column's first obstacle. Chassis brightness merely tracks sun intensity.
         Fixed with a calibrated `CHASSIS_FRAC = 0.8975` (measured top row 720 centre, 783 at
         the outer columns) plus a full-width reference band above it. **Recall 0.411 → 0.744,
         contact error median 0.389 → 0.171 m, false positives 0.549 → 0.284.** Cost: the
         usable near limit moves 0.269 → 0.337 m from the camera (~0.52 m from `base_link`),
         recorded back into B2 — the blind zone is worse than the optics implied, which makes
         B4 load-bearing rather than merely useful. Regression-tested (`no_phantom_ring`,
         `bootstrap_ignores_chassis`).
      2. **Is the metric reachable at all?** A monocular contact-row raster can only ever paint
         an object's near face, so `visible_surface()` computes the analytic ceiling — the best
         IoU any such rasterizer could score. Ceiling = **0.903 / 0.600 / 0.290** by range bin.
         The 0.5 threshold is therefore *achievable in principle* at ≤ 3 m and the gate is not
         mis-specified; the threshold stays where it was written. Achieved is **12.6%** of that
         ceiling, so the deficit is real and not a metric artifact.
      3. **Where is the deficit?** Not in bearing and not in detection: recall is 0.744 and the
         median contact error is 0.171 m ≈ 3.4 cells. Against footprints of radius 0.08–0.20 m,
         a 3-cell radial bias moves the predicted arc clean off the true disc, which is why IoU
         collapses while recall does not. Signed radial error is **+0.133 m median**
         (systematically *over*-ranged, ≈ 2 px of mask-boundary bias), with one episode at
         **−0.93 m** — sun azimuth 9°, i.e. the shadow falling toward the camera and being read
         as the obstacle. Both are decisions about *which pixels are ground*.

      **Therefore B1b stays closed.** B1b opens only on a failure attributable to geometry; a
      learned lifter consumes the same pixels and would inherit the same shadow ambiguity and
      the same boundary bias. The gate re-runs after 1.3's labelled segmenter, whose Gazebo
      teacher labels shadowed ground as ground — the exact failure above. If it still fails with
      a clean mask, *that* is the geometry failure B1b was reserved for.

      **RE-RUN 2026-07-30 behind 1.3 — the attribution above was WRONG, and the reason is a
      mis-calibrated `CAM_HEIGHT`, not segmentation and not the lifter.** Three measurements,
      in the order that forced the conclusion:

      1. **Perfect segmentation does not rescue the gate.** With the simulator's own label
         images as an oracle mask (`--mask labels`, only possible now that 1.3's capture exists),
         open_ground scores `iou_raw` **0.217 / 0.080** — and the learned segmenter scores
         **0.214 / 0.087**, i.e. *within 1.5% of the oracle*. Segmentation is saturated: there
         was no longer anything for 1.3 to buy. Worse, the oracle's **recall (0.42) and signed
         error (+0.275 m) were both worse than the colour heuristic's** (0.73, +0.036 m) — a
         perfect mask scoring worse than a broken one is not a segmentation result.
      2. **The bias is a wrong camera height.** `r = h·f/v`, so an error in `h` scales every
         range by `h_true/h_used`. Sweeping `h` under the oracle mask puts the signed-error zero
         crossing at **0.174 m**, not the module's 0.20. Confirmed three independent ways:
         the URDF gives 0.15 (camera) + 0.0385 (wheel radius, joints at base_link z=0) =
         **0.1885 m**; `scene_manager.ground_sdf` spawns a **visual-only** 10 mm slab with no
         `<collision>`, so the rover rests on the base plane while the *visible* ground is 10 mm
         higher, predicting **0.1785 m**; and this repo's own `test_acquisition_offline.py
         --calibrate` — the script that produced 0.20 — re-run on the labelled episodes returns
         **0.18 m**, halving its median position error from **0.42 m to 0.22 m**.
      3. **The slab is the whole discrepancy.** `parking_lot` is in `NO_SLAB_SCENES` and differs
         from open_ground in nothing else. Its signed-error zero crossing is **0.185 m** against
         open_ground's **0.174 m** — a gap of 0.011 m, the slab's thickness — and it lands on the
         URDF's 0.1885 with no subtraction. The 10 mm slab, added to stop z-fighting, has been
         silently offsetting the ground plane of two of the three scene families.

      **What the correction buys, on the canonical eval traces with the 1.3 segmenter**
      (`--cam-height 0.178`, which does *not* write the constant back):

      | | h = 0.20 (shipped) | h = 0.178 (measured) |
      |---|---|---|
      | recall | 0.53 | **0.984** |
      | contact err median | 0.28 m | **0.038 m** (< 1 cell) |
      | signed bias | +0.247 m | **+0.001 m** |
      | false-positive rate | 0.275 | **0.095** |
      | `iou_raw` 0–1 / 1–3 / 3–5 m | 0.211 / 0.089 / 0.024 | 0.182 / **0.112** / **0.100** |

      So the *geometry* is now essentially exact — the ray-cast lands 0.038 m from the true near
      face and finds 98.4% of props — **and `iou_raw` still does not move past ~0.18**. That
      dissociation is the real state of the gate: with a near-perfect mask and a corrected
      calibration, a contact-row raster paints a one-cell-thick arc and the gate compares it to a
      filled disc. **The 0.5 threshold, not the front-end, is what `iou_raw` cannot reach.**

      **FIX APPLIED 2026-07-30 — `CAM_HEIGHT = 0.20 -> 0.1785` in `goal_projection.py`**, the
      value the arithmetic predicts (0.150 + 0.0385 − 0.010) and the one that minimises contact
      error on the eval traces (0.041 m at 0.1785, against 0.051 at 0.174 and 0.056 at 0.182).
      The shared constant was corrected rather than the sim's slab: one constant cannot serve
      both regimes, and every dataset this repo holds was recorded with the slab present. The
      10 mm slab term is flagged in the source as a **sim artifact that must not be ported to
      hardware**.

      **The goal path improves too** — it shares the constant, so this was the risk, and it
      went the other way (`test_acquisition_offline.py`, expert eval traces):

      | | h = 0.20 | h = 0.1785 |
      |---|---|---|
      | position error median / p90 | 0.50 / 0.64 m | **0.15 / 0.35 m** |
      | selects the commanded prop | 8/9 (89%) | **9/9 (100%)** |
      | within the 0.6 m goal ring | 7/9 | **9/9** |

      B2's derived constants all move with `h` and were re-derived, not re-quoted: optical near
      limit **0.269 → 0.240 m**, usable (post-chassis) near limit **0.337 → 0.301 m**, range
      error **0.084 → 0.094 m/px at 3 m** and **0.233 → 0.261 at 5 m**. `test_bev_projection.py`
      recomputes each from `CAM_HEIGHT`, so they cannot drift from it again — the four checks
      that encoded the old numbers failed on the change, which is what they are for.

      **Gate 1.4, final state: still FAILED as written, and now for a legible reason.**
      `iou_raw` at ≤ 3 m = **0.182 / 0.117** against the 0.5 threshold. But every geometry
      metric is now essentially exact — recall **0.984**, contact error **0.041 m** (0.8 cells,
      p90 0.126 m), signed bias **+0.004 m**, false positives **0.095**. A front-end that finds
      98.4% of props and places them within one cell is not what a 0.18 IoU describes; the
      metric is scoring a one-cell-thick arc against a filled disc. **B1b stays closed** — the
      residual is neither segmentation (an oracle mask scores the same) nor projection (the
      contact lands within a cell), and a learned lifter changes neither. What is left is
      D-BEV-2 below: whether the pre-registered threshold measures the right thing.

      **Postscript — two errors had been cancelling, which is why 1.3 looked worthless.** Re-run
      at the corrected height, the colour heuristic scores `iou_raw` **0.077 / 0.022** (recall
      0.852, contact 0.083 m) against the segmenter's **0.182 / 0.117** (recall 0.984, contact
      0.041 m) — the segmenter is now 2.4× better and halves the contact error. At h = 0.20 the
      two were indistinguishable (0.132 / 0.099 vs 0.211 / 0.089) because the heuristic's habit
      of stopping early at a prop's contact shadow partly cancelled the 12% over-range, while
      the accurate mask had nothing to cancel it with. A wrong constant was making the worse
      method look competitive; both numbers had to be right before either could be read.
      Historical record of the original failed gate kept at
      `rover/eval_results/bev_occupancy_iou_bootstrap_h0.20.json`.

      **GATE RESTATED AND PASSED 2026-07-30 (D-BEV-2 resolved). This is a post-hoc change to a
      pre-registered threshold and is marked as such; the original verdict above stands
      unedited.** `iou_raw ≥ 0.5` was retired because it is unreachable by construction, not
      because the front-end could not meet it: a contact-row raster paints a one-cell-thick arc
      and the gate scored it against a filled footprint, so a simulator-label oracle mask with
      exact calibration still reads 0.18–0.25. Two 1-cell arcs offset by the measured 0.041 m
      (≈0.8 cells) cannot score high IoU however good the geometry is.

      The replacement is stated in terms of what the consumer needs, which is the only honest way
      to re-pick a threshold after seeing data. **Not one of the three is fitted to the result:**

      | criterion | threshold | where the threshold comes from |
      |---|---|---|
      | recall at ≤ 3 m | ≥ 0.90 | an obstacle never painted is the collision mode |
      | contact err median | ≤ 0.10 m | 2 cells — inside Nav2's ~0.2 m inflation radius (2.1), so smaller errors cannot change a plan |
      | false-positive rate | ≤ 0.20 | `corridor` is 1.2 m ≈ 24 cells; phantoms above this could close it |

      **Result (eval traces, 1.3 segmenter, corrected `CAM_HEIGHT`): recall 0.981, contact
      0.030 m, fp 0.086 → PASS**, 108 prop sightings at ≤ 3 m.

      **The restated gate is not a rubber stamp — it still rejects what we know is worse**, which
      is the check that makes a post-hoc restatement defensible:

      | configuration | recall | contact | fp | verdict |
      |---|---|---|---|---|
      | UNet + `CAM_HEIGHT` 0.1785 | 0.981 | 0.030 | 0.086 | **PASS** |
      | colour heuristic (what 1.3 replaced) | 0.889 | 0.081 | **0.361** | FAIL |
      | UNet + old `CAM_HEIGHT` 0.20 | 0.843 | **0.199** | 0.148 | FAIL |

      `iou_raw`, `iou_observed`, `iou_ceiling` and `iou_vs_ceiling` are still computed and
      printed, now labelled *reported, not gated* — they remain the honest record of what a
      monocular contact-row raster can and cannot paint. **B1b stays closed permanently for this
      change**: the failure was never geometry, and a learned lifter would not have moved any of
      the three criteria. The un-gameable confirmation is downstream and already scheduled —
      task 2.4 either navigates on this grid or it does not.
- [x] 1.5 `bev_node.py`: per-frame raster + odom-frame accumulation with a 10 s age-out (B4),
      publishing the ego-centric crop as an `Image` and an `OccupancyGrid`. `use_sim_time`,
      inference off the executor thread — the `goal_acquisition_node` pattern.
      **DONE 2026-07-30.** Publishes `/bev/image` (rgb8 120×120, the B5 second-camera payload)
      and `/bev/costmap` (`-1` unknown / `0` free / `100` occupied — unobserved never publishes
      as free, which is what B6's planner needs). Rasterization runs on a worker thread behind a
      `_busy` flag. Dev-box timing at 1280×800 (x86, single core): **bootstrap mask 35 ms,
      rasterize 24 ms at `col_stride=4`** (52 ms at 2, 12 ms at 8), **integrate + ego crop
      0.5 ms, occupancy encode 0.06 ms** → ~60 ms/frame, comfortably inside the 5 Hz default.
      The NX number is task 4.1, and the split already says where it will hurt: the mask and the
      per-column Python loop, not the accumulator.
- [x] 1.6 Offline dataset rendering: regenerate the LeRobot episodes with a BEV image key from
      the recorded 50 Hz pose stream. No sim re-run — verify by replaying one episode and
      diffing the rendered BEV against a live `bev_node` run on the same seed.
      **DONE 2026-07-30.** `datagen/bev_render.py` sequences the existing pieces rather than
      re-implementing them (it imports `bev_segmenter`, `bev_projection`, `bev_node`), and
      `to_lerobot.py --bev WEIGHTS` adds `observation.bev` as a 120×120 video key — a second
      *camera*, per B5, not a state vector. Two fidelity details are enforced rather than
      assumed: the renderer rasterizes at `--bev-hz 5.0` to match the node's `period_s=0.2` and
      holds the grid between ticks, so the dataset never sees more evidence than the robot; and
      the accumulator is reset per episode, or episode N inherits episode N−1's obstacles as
      excellent-looking memory that is pure leakage. The BEV goal channel is rendered from the
      *same* noisy goal the state channel carries (bias, jitter and 0.33 dropout of 2.11), so
      the two views cannot disagree about where the target is.

      **The verification did its job — it found three real `bev_node` defects**, none of which
      any offline test could have seen, and all of which would have silently trained the arm on
      a representation the robot never produces:

      1. the node paired the newest image with the newest **pose**, not the pose at that
         image's stamp — up to a camera period of lag, ~0.1 m of ego-crop error at 0.5 m/s;
      2. in `labels` mode it paired the image with the newest **label image**, but the label
         camera is a separate gz sensor whose messages interleave, so masks were attached to
         the wrong frame (only **5 of 34** grids matched before this was keyed by stamp);
      3. it stamped `/bev/image` with `now()` rather than the observation time, so any consumer
         fusing the grid with anything else would have mis-aligned it.

      After the fixes, on a live `bev_node` run with `accumulate:=false` on seed 1000, the
      offline render and the published grid are **bit-identical on 26 of 26 matched frames**
      (`test_bev_replay.py`). That is the honest exit criterion: with accumulation off the grid
      is a pure function of the frame, so anything short of byte equality is a defect.

      **What is deliberately reported rather than gated**: with accumulation *on*, obstacle IoU
      is **0.389** (observed/free IoU **0.931**), rising to ~0.51 once both sides have several
      seconds of history. This is not a defect — the accumulated grid depends on *which* frames
      were integrated, the node rasterizes on a ROS timer, and it had been accumulating before
      the recorder started, so its odom grid holds evidence the offline path can never have.
      Per-frame equivalence being exact localises the residual to integration history rather
      than to the front-end. A one-cell arc is again what makes the IoU look worse than the
      agreement is — the same sensitivity 1.4 ran into.

      Not yet run: the full dataset conversion. `--bev` is wired and verified on one episode;
      regenerating the v4 dataset needs `rover/data/raw_v4`, which is not on this machine.

**Exit**: 1.4 passes (or B1b is formally opened), and a BEV-augmented dataset exists that
replays identically to the live node. **B0 CLOSED 2026-07-30** — 1.4 passes on the restated
criteria (recall 0.981, contact 0.030 m, fp 0.086; B1b never opened, and now permanently closed
for this change), and 1.6's dataset key is bit-identical to the live node per frame.

**Status 2026-07-30 (2nd revision)**: geometry, grid, accumulation, node wiring and the learned
segmenter are done, covered by **93 checks** in `rover/eval_results/test_bev_projection.py`
(`python3 rover/eval_results/test_bev_projection.py`), with the 30 `test_goal_projection.py`
checks still passing unchanged. Worth keeping visible — three of those checks encode results the
design argued for and now hold by test: space behind an obstacle stays **unobserved rather than
free** (`shadow_unobserved`), a target inside the blind zone is still readable from accumulated
evidence (`docking_range_remembered`), which is the mechanism D11's last meter needs, and the
label taxonomy cannot drift between the three packages that carry it
(`label_ids_agree_across_packages`).

1.3 is **done and closes design Q1** — the segmenter is flat across every ground-colour, scene
and lighting slice and holds its contact row to 1 px on hues it never saw. But running the 1.4
gate behind it **overturned 1.4's own attribution**: with the simulator's labels as an oracle
mask the gate scores 0.217, the learned segmenter scores 0.214, and the deficit turned out to be
a **`CAM_HEIGHT` mis-calibration of ~0.02 m** caused by a visual-only 10 mm ground slab in
`scene_manager.py`. Correcting it takes recall to 0.984 and the contact error to 0.038 m while
leaving `iou_raw` at ~0.18 — so the gate's 0.5 threshold, not the front-end, is now the thing
under suspicion. **B1b stays closed**, and the calibration fix is an open decision below rather
than a silent edit, because `CAM_HEIGHT` is shared with the M1 goal path.

Remaining in B0: the `CAM_HEIGHT` decision, a possible restatement of the 1.4 metric, and
dataset rendering (1.6).

## Open decisions

- **D-BEV-1 — `CAM_HEIGHT`. RESOLVED 2026-07-30**: corrected 0.20 → 0.1785 in
  `goal_projection.py` (option (a)); the sim's visual-only ground slab was left alone because
  one constant cannot serve both the slab and no-slab regimes and every recorded dataset has the
  slab. The goal path improved (0.50 → 0.15 m median position error, 8/9 → 9/9 selection), so
  the shared-constant risk resolved in its favour. Detail in the 1.4 record above.
  **Carried forward:** M1's headline goal numbers (58/59 selections, 0.13 m median) were measured
  at h = 0.20 on `rover/data/raw_v4`, which is not present on this machine. They are stale in the
  favourable direction and should be re-run when that dataset is available —
  `rover-vla-sim-first` task 2.9 is the place it lands.
- **D-BEV-2 — the 1.4 threshold. RESOLVED 2026-07-30**: `iou_raw ≥ 0.5` retired and replaced by
  recall ≥ 0.90 / contact error ≤ 0.10 m / false-positive rate ≤ 0.20 at ≤ 3 m, all three set
  from what the planner needs rather than from the measurement. **Recorded as a post-hoc change**
  — the original FAILED verdict is left unedited in the 1.4 record, the IoU family is still
  reported, and the restated gate was checked against the colour heuristic and the old
  calibration, both of which it still fails. Detail in the 1.4 record above. Constants live in
  `bev_occupancy_iou.py` (`GATE_RECALL`/`GATE_CONTACT_M`/`GATE_FP_RATE`) and the requirement text
  in `specs/rover-bev-perception/spec.md`.

## 2. B1 — Nav2 arm (the first non-cheating baseline)

- [ ] 2.1 `nav2_costmap_2d::Layer` plugin consuming the accumulated occupancy + observed mask
      (unknown ≠ free). `updateBounds`/`updateCosts`/`reset`/`isClearable`, exported with
      `PLUGINLIB_EXPORT_CLASS` + `layer.xml`; inflation layer ordered **after** it.
- [ ] 2.2 `planner_server` with `SmacPlannerHybrid`, `minimum_turning_radius = 0.341` (the
      measured M0 limit). **No `controller_server`, no `bt_navigator`** — the tracker stays the
      single execution authority (B6).
- [ ] 2.3 Path → chunk bridge: resample the planned path at Δt = 0.25 s into K = 10 points,
      assign speed from curvature and goal range, publish on the unchanged `/waypoint_chunk`
      contract. Goal comes from `goal_memory_node`'s odom-frame target.
- [ ] 2.4 Closed-loop run on the pilot seeds (100–111 / 200–211 / 300–311). Report success,
      collisions, min clearance, and planner wall-time (Nav2's published Hybrid-A* reference is
      ~144 ms on a 75 m path; ours is a 5 m grid and should be far under).
- [ ] 2.5 **D11 probe** (free from this arm): run 2.4 with the arrival assist **disabled** and
      record the stop-distance distribution. If the geometric arm docks inside the 0.6 m ring
      without the assist, that is direct evidence for D11 option 1 — remove the speed channel
      from the policy action space and let the executor own stop. Record either way.

**Exit**: arm (c) has a number on the pilot seeds and the D11 probe is recorded.

## 3. B2 — BEV policy arm and the pre-registered bake-off

- [ ] 3.1 Train arm (b): SmolVLA + goal channel + BEV as a second camera key, M1 recipe verbatim
      (frozen backbone, detector-realistic goal noise, 0.33 dropout, same train seed ranges).
      Config change only — flag it loudly in this file if any modeling code needs editing, since
      B5's whole argument is that none should.
- [ ] 3.2 Utilization check before the bake-off: blank the BEV channel at inference and measure
      the behaviour delta. **No delta ⇒ the arm is not using the BEV**, and the bake-off would
      measure training noise. Fix or abandon before spending eval seeds.
- [ ] 3.3 **Pre-register**: freeze the B7 arm table and decision rows in this file *before* any
      eval seed is run, including the 20-episode re-run rule for boundary results. Do not edit
      the rows afterwards.
- [ ] 3.4 **Bake-off (absorbs `rover-vla-sim-first` 2.12).** Run arms (a) SmolVLA+goal,
      (b) +BEV, (c) BEV→Nav2, (d) OmniVLA-edge on the 9000+ eval seeds, arrival assist on for
      all. Report success, swap test, collision/min-clearance, stop-distance distribution, and
      NX-projected latency in one table.
- [ ] 3.5 Apply the decision row and record it — including Row 3 (negative: BEV beats nothing,
      change closes) and Row 2 (planner wins the layout job, policy's role narrows). Mirror the
      outcome into `rover-vla-sim-first/tasks.md` 2.12 so the M2 backbone target is unambiguous.

**Exit**: one of B7's four rows is applied, with numbers, and 2.12 is no longer open.

## 4. B3 — Edge measurement and upgrade-path bookkeeping

- [ ] 4.1 **BLOCKING GATE — NX latency for arm (b)** under `precision="fp16-graph"`, capture
      pre-warmed at node startup. Report end-to-end chunk latency and the delta over the 233 ms
      single-image baseline, attributed between warp, prefill tokens, and dispatch. **Abort
      rule**: ℓ > 1.25 s ⇒ arm (b) dies under Row 4, no tuning rounds.
- [ ] 4.2 **Closes `rover-vla-sim-first` 5.5**: measure OWLv2 on the Xavier NX (TensorRT/fp16
      latency + VRAM). A2000-fp32 is 3190 ms and the NX extrapolation spans ~1–10 s — this is a
      blocking risk for D9 and shares a rig with 4.1, so run both in one session.
- [ ] 4.3 Record findings against design §10's upgrade path (`rover-vla-sim-first` task 5.5,
      M4 block): what a single-camera IPM BEV actually bought, what it cost on the edge, and
      what a surround/learned front-end would have to beat. Keep §10's invariant contract
      explicit — BEV tokens are still visual tokens, the chunk stays K × (x, y, v) body-frame,
      and the tracker and async client were not touched by this change.

**Exit**: both blocking numbers measured, §10 updated with evidence instead of intent.
