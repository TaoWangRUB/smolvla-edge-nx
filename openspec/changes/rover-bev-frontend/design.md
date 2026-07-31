# Design — BEV Front-End for the Rover, and a Nav2 Arm to Measure It Against

Decisions carry B-numbers (D1–D11 remain the rover change's decisions and are unchanged here;
this change refines D3's memory story and supplies the geometry D11 asked for). Contingencies
are pre-committed and the bake-off decision rule is written before any arm runs — the v4
horizon-test discipline.

## B1 — BEV by calibrated IPM first; a learned lifter only against a measured failure

The first BEV is an **inverse perspective mapping** of the front RGB onto the ground plane,
reusing the ray-cast in `rover_runtime/goal_projection.py` that is already validated on 59
recorded episodes (58/59 correct target selection, 0.13 m median / 0.35 m p90 position error,
0.1° bearing, camera height 0.20 m fitted from data and agreeing with the URDF derivation).

Why not open with Simple-BEV/LSS/BEVFormer-class lifting:

- The sim ground **is** a plane, the intrinsics are locked (1280×800, HFOV 100°, fx=fy=537),
  and the extrinsics are calibrated. Under those conditions a learned lifter is asked to
  rediscover a homography we can write down.
- It costs **no new model and no new NX latency**. A homography warp is a `remap`; the entire
  M1 latency story (233 ms/chunk, dispatch-bound) survives untouched. Any learned encoder would
  have to be measured against the async envelope before it could even be evaluated for
  accuracy — a gate we would rather spend on the policy arm.
- It fails *legibly*. The failure mode is known in closed form (B2), so a negative result is
  attributable to the representation rather than to an undertrained encoder — the mistake the
  six M1 grounding interventions were expensive enough to teach.

**IPM's central failure, stated up front**: height smears along the ray. Pixels above an
object's base project to ranges far beyond it, so a 0.4 m crate at 2 m paints occupancy out to
several metres. The mitigation is the one `goal_projection.py` already uses — consume only the
**bottom contact row** of a non-ground region, never its interior (B3).

**Contingency B1b (pre-committed)**: adopt a learned lifter only if (i) IPM occupancy IoU
against the sim's ground-truth prop footprints falls below 0.5 at ≤ 3 m in the offline check
(task 1.4), or (ii) the real rover introduces non-planar ground. First choice is Simple-BEV
class (plain projection + 2D convs — exportable, unlike SmolVLM-2); depth-distribution lifting
(LSS) only if the D435i's depth is in the loop, which for the *policy* it is not (B5).

## B2 — Grid geometry, derived rather than chosen

Ego-centric, forward-biased, **6 m × 6 m at 0.05 m/cell → 120 × 120**, ego origin 1 m from the
rear edge (5 m forward, ±3 m lateral). Both numbers come from the camera, not from taste:

- **Range resolution law.** For a pinhole at height *h* looking at the ground, range from the
  contact row obeys `r = h·f / v` (v = pixels below the horizon), so
  `dr/dv = r² / (f·h) = r² / 107.4` at f = 537, h = 0.20. That is **0.08 m/px at 3 m, 0.23 m/px
  at 5 m, 0.47 m/px at 7 m**. Beyond ~5 m one pixel of segmentation error exceeds the cell
  size and the grid is fiction. 5 m forward is where the representation stops lying.
- **Near blind zone.** Vertical half-angle is `atan(cy/fy) = atan(400/537) = 36.7°`, so the
  nearest visible ground point is `h/tan(36.7°) = 0.27 m` from the camera — and the camera sits
  forward of `base_link` by `wheel_base/2 + 0.10`. **The goal's ground contact leaves the frame
  before the rover reaches the 0.6 m success ring.** This is not a new problem; it is the
  measured mechanism behind D11's last meter, and it is the strongest single argument for B4:
  the last 30 cm can only be driven from *remembered* geometry, never from the current frame.
- **[measured 2026-07-30] Optics are not the binding constraint — the rover's own body is.**
  On recorded episodes the chassis silhouette fills the bottom of every frame up to row
  **720/800** dead centre (tapering to ~783 at the outer columns). Scanning up from the true
  image bottom therefore makes the *rover* each column's first non-ground pixel, painting a
  phantom obstacle ring at the near limit — measured as **55% false-positive cells and 41%
  recall** before the crop existed, versus 28% and 74% after. `CHASSIS_FRAC = 0.8975` is a
  calibrated constant of the same kind as `CAM_HEIGHT`, and it pushes the usable near limit
  from 0.269 m to **0.337 m**, i.e. ~0.52 m from `base_link`. The blind zone is worse than the
  optics implied, which makes B4 load-bearing rather than merely useful.
- **[measured 2026-07-30, supersedes the h = 0.20 numbers above] `CAM_HEIGHT` was wrong by 12%.**
  The true height above the ground the camera *sees* is **0.1785 m** = 0.150 (URDF camera above
  `base_link`) + 0.0385 (wheel radius) − 0.010 (`scene_manager.ground_sdf` spawns the randomized
  ground slab as a **visual-only** box with no `<collision>`, so the rover rests 10 mm below the
  ground it can see). Since `r = h·f/v`, 0.20 over-ranged *every* contact by 12% — the
  systematic +0.247 m radial bias that task 1.4 first attributed to segmentation. Confirmed by
  the arithmetic, by a signed-error sweep against ground-truth label masks, by
  `test_acquisition_offline.py --calibrate` (which returns 0.18 and halves its position error),
  and by `parking_lot` — the one scene family with no slab, whose crossing sits 0.011 m higher,
  exactly the slab thickness. **Every number in this section scales with h**: the law is now
  `r²/95.9`, i.e. **0.094 m/px at 3 m, 0.261 at 5 m, 0.511 at 7 m**; the optical near limit is
  **0.240 m** and the usable (post-chassis) limit **0.301 m**, ~0.49 m from `base_link` — so the
  blind zone is *smaller* than the chassis measurement implied, though B4's argument is
  unchanged. The 10 mm term is a **sim artifact** and must be re-calibrated, not ported, on
  hardware.
- Chunk horizon is K·Δt = 2.5 s at ~1 m/s ≈ 2.5 m, comfortably inside 5 m, so the grid always
  covers the whole chunk plus replanning margin.

Channels, in this order: `0` observed mask, `1` obstacle occupancy, `2` goal (Gaussian at the
commanded target, from `goal_memory_node`). Rendered for the policy as an 8-bit 3-channel
image, which is exactly the second-camera payload B5 needs.

## B3 — What fills the grid: ground-contact evidence only

Obstacle evidence comes from the **bottom edge of non-ground image regions**, ray-cast to the
plane. Non-ground segmentation, cheapest-first:

1. **Bootstrap**: Gazebo renders semantic label images for free; a small UNet trained on them
   gives ground/not-ground at full rate. This is a sim-only teacher and is stated as such.
2. **Detector fusion**: the OWLv2 boxes `goal_acquisition_node` already produces contribute
   labelled footprints — but at 0.1–1 Hz (D3's mission-loop rate), so they seed the persisted
   grid rather than the per-frame one.

**Recorded trap**: a colour-threshold "ground" heuristic will pass the smoke test and fail the
eval, because `scene_manager.py` randomizes the ground-colour slab per episode. Any ground
segmentation must be validated across the ground-colour randomization axis specifically, sliced
by the metadata already logged per episode.

## B4 — Persistence in the odom frame; drift-bounded; no SLAM

The grid accumulates in **odom**, and is re-cropped ego-centric each tick — the generalization
of `goal_memory_node` from one remembered point to a remembered scene, and the reason
out-of-FOV content (including the goal at docking range, B2) survives.

D3's bound applies unchanged: a chunk lives 2.5 s and relative odometry drift over that window
is negligible, so no global localization is introduced. Cells are **aged out** at a fixed
horizon (start: 10 s) rather than corrected — dropping stale evidence is honest; fusing it
against drift would be SLAM, which is explicitly out of scope. The observed mask makes
"unknown" distinguishable from "free", so both the planner and the policy can see the
difference between *no obstacle* and *no information*.

## B5 — BEV enters the policy as a second camera key

The BEV raster is passed to SmolVLA as an **additional camera image**, the front RGB retained.

- SmolVLA accepts multiple cameras and SmolVLM2 is video-pretrained, so this needs fine-tuning
  only — **no `n_obs_steps` surgery, no architectural change**. It is the same "data change,
  not surgery" property that made the goal channel adoptable at 2.11, which is the only reason
  it is worth attempting before the heavier options.
- **The front RGB is not replaced.** An IPM raster destroys appearance: CLIP reads the prop
  colours at 9/11 from the perspective image, and that signal is what the whole grounding
  result rests on. BEV adds metric layout; it does not carry colour semantics.
- **Rejected — depth into the policy's BEV.** D3's sensor asymmetry is unchanged: the policy's
  grid is camera-derived. Depth may feed the Nav2/safety grid on the real rover (B6), where the
  safety path is *supposed* to have physics the camera does not.
- **Deferred — token-level injection** (DeepStack/Q-Former-style BEV tokens). Only if the arm
  shows the BEV is attended but under-resolved; it is model surgery and therefore not first.

Training reuses the M1 recipe verbatim: frozen VLM backbone, action expert trained, detector-
realistic goal noise with 0.33 dropout, same seed ranges, same 9000+ eval holdout. The BEV is
rendered offline into the LeRobot dataset from the recorded 50 Hz pose stream, so no re-run of
the sim is needed to build the training set.

## B6 — Nav2 arm: costmap layer + Smac Hybrid-A*, planner only, same chunk contract

The occupancy channel is published through a `nav2_costmap_2d::Layer` plugin and planned by
**`SmacPlannerHybrid`** with `minimum_turning_radius = 0.341 m` — the measured inner-wheel
limit from M0, not a guess. The resulting path is resampled at Δt = 0.25 s into K = 10 points
and published on the **existing `/waypoint_chunk` message**, so `tracker_node` executes it with
no change; `goal_memory_node` already proves that contract works from a non-policy source.

Deliberately **planner_server + costmap only** — no `controller_server`, no `bt_navigator`. The
tracker stays the single execution authority (D3); introducing a second controller would make
the arms incomparable and put two things on the same actuator.

Two properties make this arm worth more than its cost:

- It is the **first non-cheating baseline** in the rover phase. The A* expert plans on the
  privileged map; this one plans on what the camera actually recovered.
- It is a **free test of D11 option 1**. A path is pure geometry; speed is assigned by the
  executor from curvature and goal range. If the Nav2 arm docks cleanly without an arrival
  assist, that is direct evidence for removing the speed channel from the policy's action
  space — the fix D11 already picked but has not tested.

## B7 — Pre-registered bake-off and decision rule

Written before any arm runs. Same 9000+ eval seeds, same referee (`run_eval.py`), arrival
assist enabled for **every** arm so the comparison stays fair, 2.12's OmniVLA-edge arm folded
in so one session settles both gates.

| Arm | Description |
|---|---|
| (a) | SmolVLA + goal channel — the 7/10 control |
| (b) | SmolVLA + goal + BEV second camera |
| (c) | BEV → Nav2 Smac Hybrid-A* → `/waypoint_chunk` (classical) |
| (d) | OmniVLA-edge fine-tuned on our episodes (the open 2.12 arm) |

Reported per arm: closed-loop success, swap test, collision/min-clearance, stop distance
distribution, and **NX-projected chunk latency**.

**Decision rows:**

- **Row 1** — (b) ≥ 9/10, swap ≥ (a), latency inside the envelope ⇒ BEV becomes the M2
  front-end; token-level injection (B5 deferred option) opens as M2 work.
- **Row 2** — (b) within ±1 of (a) but (c) ≥ 8/10 ⇒ the front-end is kept, the *policy* arm is
  dropped. The mission/planning layer becomes Nav2 and the policy's role narrows to where it
  demonstrably beats a planner. This is a legitimate outcome, not a failure.
- **Row 3** — (b) ≤ (a) and (c) ≤ (a) ⇒ **NEGATIVE**; record it as the v4 horizon test was
  recorded and close the change. Salvage only the last-meter servo if that sub-result is
  independently positive.
- **Row 4** — latency gate fails (B8) ⇒ arm (b) is dead regardless of its success rate; (c) and
  (d) are still decided on their own numbers.

**Statistical honesty, pre-committed**: at 10 episodes a ±1 difference is noise (7/10 vs 9/10
is not significant under a binomial). Any arm landing on a decision boundary is re-run to **20
episodes** before the row is applied, and the pre-registered rows are not edited afterwards.

## B8 — Edge budget and the abort condition

The rover's async envelope is `ℓ < K·Δt/2 = 10 × 0.25 / 2 = 1.25 s` — five times looser than
the manipulation phase's 500 ms, because the chunk horizon is longer. Against a measured
233 ms/chunk this looks comfortable, which is exactly why it must be measured rather than
assumed: the added cost is not the warp (a `remap` is microseconds) but the **second image's
prefill tokens** through SmolVLM-2 on the Carmel CPU, and the M1 finding was that this platform
is dispatch-bound, not compute-bound. A second image is a second dispatch storm.

- Measure arm (b)'s end-to-end chunk latency on the NX under `precision="fp16-graph"` with the
  capture pre-warmed at node startup (the all-ROS2 run paid 414 idle ticks for lazy capture).
- **Abort**: if ℓ exceeds 1.25 s, arm (b) is dropped under Row 4 — no tuning rounds, no
  "maybe at 256M". A backbone study is D-numbered work (5.4), not a rescue.
- Bundle the still-open **5.5 measurement of OWLv2 on the NX** (A2000-fp32 is 3190 ms; the NX
  extrapolation spans ~1–10 s) into the same session, since both are blocking numbers for the
  same deployment and both need the same rig.

## Open Questions

- Does the sim-trained ground segmenter (B3) survive the ground-colour randomization axis, or
  does it need the semantic labels at eval time to work at all? Decided by the task-1.4 slice,
  not by argument.
- Is the persisted grid (B4) or just the persisted *goal* what the last meter needs? The Nav2
  arm answers this cheaply: if a goal-only grid docks as well as a full one, B4's scope shrinks.
- Whether the BEV image should be goal-marked (channel 2) or goal-free with the goal left in
  `observation.state`. Marking it duplicates the signal — which may help attention or may just
  let the policy ignore the geometry. Run (b) goal-marked; if it wins, ablate.
