# Proposal — BEV Front-End for the Rover, and a Nav2 Arm to Measure It Against

## Why

M1 closed the grounding gap with a **goal channel**, not with better perception: a detector
selects, `goal_memory_node` persists the target in the odom frame, and SmolVLA steers on a
4-dim body-frame goal (7/10, parity with the OmniVLA-edge reference). That result exposed the
*next* structural gap rather than closing the project:

- **The policy has no geometry.** Its only obstacle knowledge is imitation of an expert that
  planned on a privileged map. There is no representation in which "the crate is 1.2 m ahead
  and 0.4 m wide" exists — so there is nothing for a safety layer, a planner, or a docking
  controller to read.
- **Memory is a point, not a scene.** `goal_memory_node` remembers exactly one target because
  that was the cheapest thing that could work. Everything else the rover has ever seen is
  discarded each frame (`n_obs_steps=1`, and SmolVLA's modeling code never reads that field).
- **D11's last meter is a geometry problem with no geometry available.** The arrival assist is
  a straight-line override in the policy server precisely because there is no metric scene to
  servo against; the design already names the SLING-style geometric servo as the deployable
  fix and cannot build it.
- **There is no classical baseline.** Every number in the rover phase compares learned policies
  to each other. A privileged-map A* expert is not a baseline — it cheats. Nothing measures how
  much the VLA is worth over "perceive the ground plane and run a normal planner."

Design §10 already named the **BEV front-end** as the upgrade path, for the right reason: BEV
preserves the ego-centric metric frame the waypoint chunks already live in (D2), accumulates
temporally, and is where map-shaped memory belongs per D3 ("memory in state, not in weights").
This change builds it — and, because a BEV grid is exactly what a costmap is, gets a **Nav2**
arm essentially for free, giving the first non-cheating baseline in the rover phase.

The honest framing, pre-registered: the goal channel already scores 7/10, so BEV's job is
**not** to fix grounding. Its claims are obstacle geometry, scene-level persistence, a
servo-able last meter, and a classical comparison arm. If it fails to beat 7/10 the finding is
recorded as negative — the same way the v4 horizon test and the six M1 grounding interventions
were — and the front-end survives only if the Nav2 arm or the safety monitor justifies it.

## What Changes

- Add a **BEV front-end** built by calibrated inverse perspective mapping (IPM), reusing the
  ground-plane ray-cast already validated in `goal_projection.py` (58/59 correct selections,
  0.13 m median position error, camera height calibrated to 0.20 m from data). No learned
  lifter in the first pass: the sim's ground is planar and the intrinsics are exact, so the
  BEV costs no new model and no new NX latency. Learned lifting (Simple-BEV/LSS class) is a
  pre-committed contingency, not the opening move.
- Add **odom-frame BEV accumulation**: the grid persists in odom and is re-cropped ego-centric
  each tick — the generalization of `goal_memory_node`'s trick from a single point to a scene,
  which is what makes out-of-FOV content survive.
- Add a **Nav2 bridge**: the BEV occupancy layer published through a `nav2_costmap_2d::Layer`
  plugin, planned by `SmacPlannerHybrid` (Ackermann, `minimum_turning_radius = 0.341 m` — the
  measured inner-wheel limit), with the resulting path emitted on the **existing
  `/waypoint_chunk` contract** so `tracker_node` drives it unchanged. Zero new interfaces.
- Add the **BEV policy arm**: the BEV rendered as an image and passed to SmolVLA as a *second
  camera key*. SmolVLA accepts multiple cameras and SmolVLM2 is video-pretrained, so this is a
  data + config change, not model surgery — the same "no surgery" property that made the goal
  channel adoptable. The front RGB is kept, not replaced: it carries the appearance cues an
  IPM raster destroys.
- Add a **pre-registered bake-off** folding in the open 2.12 gate: same 9000+ eval seeds, same
  referee, arrival assist enabled for every arm. Arms: (a) SmolVLA+goal [7/10 baseline],
  (b) SmolVLA+goal+BEV, (c) BEV→Nav2 classical, (d) OmniVLA-edge. Report success, swap test,
  and NX-projected latency; the decision rule is written down before any arm runs.
- Add an **NX latency gate**: the BEV path is adopted only if measured chunk latency stays
  inside the async envelope (ℓ < K·Δt/2 = 1.25 s at K=10, Δt=0.25 s). Bundled with the still
  open 5.5 measurement of OWLv2 on the NX so both blocking numbers come from one session.

## Capabilities

### New Capabilities

- `rover-bev-perception`: calibrated IPM ground-plane rasterization to an ego-centric metric
  grid, odom-frame accumulation with an observed/unobserved mask, goal channel rendered into
  the grid, offline validation against recorded episodes with known prop geometry.
- `rover-nav2-bridge`: BEV occupancy exposed as a Nav2 costmap layer, Ackermann-feasible
  planning via Smac Hybrid-A*, path published on the unchanged `/waypoint_chunk` contract —
  the classical arm and the substrate for a geometric last-meter servo.
- `rover-bev-policy`: BEV as a second camera key into SmolVLA, trained with the existing
  frozen-backbone recipe, evaluated in a pre-registered bake-off with a written decision rule
  and an NX latency gate.

## Non-Goals (recorded)

- No surround/multi-camera BEV. The rover has one forward camera; §10's surround fusion stays
  the documented upgrade path.
- No depth or lidar into the **policy's** BEV — D3's sensor asymmetry holds unchanged. Depth
  may feed the Nav2/safety BEV on the real rover; the policy's grid stays camera-derived.
- No replacement of the front RGB input, and no removal of the goal channel. BEV is additive;
  the 7/10 configuration remains the control arm.
- No learned BEV encoder in the first pass, and none at all without an IPM failure that is
  measured rather than anticipated.
- No SLAM. Accumulation uses the same short-lived relative odometry the chunks already trust
  (D3); grids older than the drift horizon are dropped, not corrected.
- No change to the tracker, the chunk contract, or the async runtime. Every arm in this change
  publishes `/waypoint_chunk` and is executed by the existing 50 Hz tracker.
