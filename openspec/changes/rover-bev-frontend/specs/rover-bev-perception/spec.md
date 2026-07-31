## ADDED Requirements

### Requirement: Ego-centric metric BEV from calibrated monocular projection

The system SHALL construct an ego-centric bird's-eye-view grid by inverse perspective mapping of
the front RGB frame onto the ground plane, using the same calibrated ray-cast as
`rover_runtime/goal_projection.py` (camera height 0.20 m, fx = fy = 537.0, contact-row only).
The grid SHALL be 120 × 120 cells at 0.05 m resolution with the ego origin 1 m from the rear
edge, and SHALL carry the channels `[observed, obstacle, goal]`. A learned lifting front-end
SHALL NOT be introduced without a measured failure of the projective front-end.

#### Scenario: Geometry recovered within the honest range

- **WHEN** occupancy is compared against ground-truth prop footprints on recorded episodes
- **THEN** for props within 3 m the grid SHALL find at least 90% of them, place the nearest
  predicted obstacle cell within 0.10 m of the true near face (median), and keep spurious cells
  below 20% of those predicted, with results reported binned by range so the documented
  `dr/dv = r²/(f·h)` degradation is visible rather than averaged away

  The criteria are stated as recall, contact error and false-positive rate rather than as
  footprint IoU because a contact-row raster paints a **one-cell-thick arc** while the footprint
  is a filled disc: with a perfect (simulator-label) mask and exact calibration, footprint IoU
  measures 0.18–0.25, so an IoU threshold would test the scoring rather than the front-end.
  The thresholds are set by the consumer — 0.10 m is two cells, inside the planner's ~0.2 m
  inflation radius, so smaller errors cannot change a plan. Footprint IoU and its analytic
  ceiling SHALL still be reported.

#### Scenario: The criteria still reject a worse front-end

- **WHEN** the same measurement is run against the colour-threshold segmentation heuristic, or
  against a mis-calibrated camera height
- **THEN** it fails, so the criteria discriminate rather than merely ratify the shipped
  configuration

#### Scenario: Height smear is excluded by construction

- **WHEN** a tall object appears in the frame
- **THEN** only its ground-contact row contributes occupancy, and no cell beyond the object's
  footprint is marked from its interior pixels

#### Scenario: Near blind zone respected

- **WHEN** ground closer than the usable near limit is rasterized
- **THEN** those cells remain `unobserved` rather than being written as free space, where the
  usable limit is set by whichever is larger: the camera's optical near limit (0.27 m) or the
  topmost row occluded by the rover's own body

#### Scenario: The rover's own body is not the world

- **WHEN** a column is scanned for its ground contact
- **THEN** the scan begins below the calibrated chassis silhouette, so the vehicle itself
  cannot be reported as an obstacle at the near limit

### Requirement: Odom-frame accumulation with a drift-bounded lifetime

The BEV SHALL be accumulated in the odom frame and re-cropped ego-centric each tick, so content
that leaves the camera's field of view — including the goal's ground contact at docking range —
remains available. Evidence SHALL be aged out at a fixed horizon rather than corrected, and the
system SHALL NOT introduce global localization or SLAM.

#### Scenario: Goal survives leaving the field of view

- **WHEN** the rover approaches within the range at which the target's ground contact exits the
  frame
- **THEN** the goal channel remains populated from accumulated evidence

#### Scenario: Unknown is distinguishable from free

- **WHEN** any consumer reads the grid
- **THEN** the `observed` mask lets it separate "no obstacle" from "no information", and
  unobserved cells are never reported as free

### Requirement: Ground segmentation validated across the randomization axis

Ground/not-ground segmentation SHALL be validated with accuracy sliced by the per-episode
ground-colour randomization applied by `scene_manager.py`, not by aggregate accuracy alone.

#### Scenario: Colour-threshold shortcut rejected

- **WHEN** segmentation is evaluated on episodes whose ground slab colour differs from the
  majority of training episodes
- **THEN** per-slice accuracy is reported, and a method that passes only on the majority slice
  is not adopted
