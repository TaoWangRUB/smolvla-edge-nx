## ADDED Requirements

### Requirement: BEV occupancy exposed as a Nav2 costmap layer

The accumulated BEV SHALL be published through a `nav2_costmap_2d::Layer` plugin implementing
`updateBounds`, `updateCosts`, `reset`, and `isClearable`, exported with
`PLUGINLIB_EXPORT_CLASS` and a plugin description file. Unobserved cells SHALL be published as
unknown, not free, and the inflation layer SHALL be ordered after this layer.

#### Scenario: Planner sees camera-derived geometry only

- **WHEN** the costmap is populated for a planning query
- **THEN** its obstacle content originates from the BEV front-end and not from the simulator's
  privileged map

### Requirement: Ackermann-feasible planning at the measured turning limit

Path planning SHALL use `SmacPlannerHybrid` with `minimum_turning_radius` set to the measured
0.341 m inner-wheel limit. `controller_server` and `bt_navigator` SHALL NOT be introduced; the
existing tracker remains the single execution authority.

#### Scenario: No second controller on the actuator

- **WHEN** the Nav2 arm is running
- **THEN** exactly one node publishes to the vehicle command path, and it is the existing
  tracker

### Requirement: Planned paths delivered on the unchanged chunk contract

Planned paths SHALL be resampled at Δt = 0.25 s into K = 10 points and published on the
existing `/waypoint_chunk` message in the body frame at capture time, with speed assigned by
the executor from curvature and goal range. The tracker, the async chunk client, and the message
contract SHALL NOT be modified.

#### Scenario: Classical arm executes through the existing runtime

- **WHEN** the Nav2 arm drives an evaluation episode
- **THEN** `tracker_node` consumes its chunks with no code change, exactly as it consumes policy
  chunks and `goal_memory_node` chunks

#### Scenario: Geometry-only action space probed for the last meter

- **WHEN** the Nav2 arm runs with the arrival assist disabled
- **THEN** the stop-distance distribution is recorded and reported as evidence for or against
  removing the speed channel from the policy's action space
