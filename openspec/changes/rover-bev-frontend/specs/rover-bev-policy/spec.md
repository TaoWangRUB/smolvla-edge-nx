## ADDED Requirements

### Requirement: BEV enters the policy as an additional camera key

The BEV raster SHALL be supplied to SmolVLA as a second camera image alongside the retained
front RGB frame, using fine-tuning only. Modeling code, `n_obs_steps`, and the action space
SHALL NOT be modified; depth SHALL NOT feed the policy's grid; the goal channel in
`observation.state` SHALL be retained.

#### Scenario: No architectural surgery required

- **WHEN** the BEV-augmented checkpoint is trained and served
- **THEN** it loads through the existing `make_chunk_predictor` path and emits the same
  K × (x, y, v) body-frame chunk as the control arm

#### Scenario: Appearance signal preserved

- **WHEN** an episode requires distinguishing targets by colour
- **THEN** the perspective RGB frame is still present as an input, since the projective raster
  does not carry appearance semantics

### Requirement: Utilization verified before evaluation seeds are spent

Before the bake-off runs, the BEV arm SHALL be shown to depend on its BEV input by blanking that
channel at inference and measuring the behavioural delta.

#### Scenario: Unused input caught early

- **WHEN** blanking the BEV produces no behavioural change
- **THEN** the arm is fixed or abandoned before evaluation seeds are consumed, because the
  bake-off would otherwise measure training noise

### Requirement: Pre-registered bake-off with a written decision rule

The arm table and decision rows SHALL be frozen in writing before any evaluation seed is run,
and SHALL NOT be edited after results are known. All arms SHALL run on the held-out 9000+ seeds
with the same referee and with the arrival assist enabled, and SHALL report success, swap test,
collision/min-clearance, stop-distance distribution, and edge-projected latency. Any arm whose
result lands on a decision boundary SHALL be re-run to 20 episodes before the row is applied.

#### Scenario: Negative result is recorded, not retried

- **WHEN** neither the BEV policy arm nor the classical arm exceeds the goal-channel control
- **THEN** the outcome is recorded as a negative finding and the change closes, rather than
  additional interventions being improvised

#### Scenario: Held-out seeds stay held out

- **WHEN** any arm is trained or tuned
- **THEN** the 9000+ evaluation seeds are not used, and held-out instruction paraphrases remain
  reserved for evaluation

### Requirement: Edge latency gate with a pre-committed abort

The BEV policy arm SHALL be measured end-to-end on the Xavier NX under `precision="fp16-graph"`
with the CUDA-graph capture pre-warmed at node startup, and its latency attributed between
rasterization, prefill tokens, and dispatch. If measured chunk latency exceeds the async
envelope of 1.25 s (K·Δt/2 at K = 10, Δt = 0.25 s), the arm SHALL be dropped without tuning
rounds.

#### Scenario: Envelope violation ends the arm

- **WHEN** measured chunk latency exceeds 1.25 s
- **THEN** the BEV policy arm is retired regardless of its success rate, and the remaining arms
  are decided on their own numbers
