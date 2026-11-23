# Probe-before-step goal following

## Run

Activate the repo's existing Python environment, install the edited package, and run from this directory:

```bash
pip install -e .
python follow_goal.py
```

Drag the red goal. Settings are at the top of `follow_goal.py`:

| Setting | Default | Meaning |
| --- | ---: | --- |
| `PROBE_FORCE_N` | 35 N | Constant vertical probing force; upward GRF means downward pressure on terrain |
| `PROBE_FORCE_WORLD` | `(0, 0, PROBE_FORCE_N)` | Optional 3D world-frame force target |
| `PROBE_FORCE_TOLERANCE_N` | 5 N | Maximum Euclidean force error for acceptance |
| `PROBE_HOLD_SECONDS` | 0.10 s | Continuous force/stability dwell required |
| `PROBE_AROUND` | `True` | Test center, four points at 2.5 cm radius, then recheck center |
| `STEP_CLEARANCE_M` | 0.04 m | Lift for a new candidate or safe return |
| `AROUND_CLEARANCE_M` | 0.02 m | Shorter lift between neighboring probe points |
| `DESCENT_SPEED_MPS` | 0.05 m/s | Slow contact-search descent speed |
| `SWING_DURATION_S` | 0.30 s | Minimum swing duration |
| `MAX_SWING_SPEED_MPS` | 0.45 m/s | Peak speed limit; long retracts still take longer |
| `SUPPORT_MARGIN_M` | 0.015 m | Inset of the three-leg support triangle |
| `STANCE_SLIP_LIMIT_M` | 0.03 m | Maximum displacement of a verified planted foot |
| `STANCE_SLIP_HOLD_S` | 0.10 s | Sustained slip duration before freezing |
| `STEP_LENGTH_M` | 0.06 m | Translation per four-leg cycle |
| `YAW_STEP_RAD` | 5 degrees | Maximum rotation per four-leg cycle |
| `START_XY` | `(-2, 0)` | Initial robot position |
| `SCENE` | `scene_planks.xml` | Source scene; `scene.xml` is flat ground |

For a repeatable run without the viewer:

```bash
python follow_goal.py --headless --goal -1.65 0 --duration 120 --log outputs/probe.csv
```

The original profile took about 87 seconds per cycle. The goal example now passes a faster profile to `ProbeConfig`; the package defaults remain conservative.

With probe-around enabled, a 6 cm cycle takes roughly 31 simulation seconds on flat ground with these conservative settings. To test just one force application per foothold, set `PROBE_AROUND = False`.

## Abstraction

`src/convex_mpc/probing.py` contains reusable `ProbeConfig`, `ProbeWalk`, `ProbeCommand`, support geometry, and proprioceptive force estimation. `ProbeWalk.update` receives a translation in world XY and a yaw increment, latches them at the start of a cycle, and returns explicit contact/foot/CoM/force references. Another application can supply its own navigation commands. Goal placement and all user settings belong to `follow_goal.py`.

`ComTraj.generate_probe_traj` creates a fixed-contact prediction horizon from those references. `CentroidalMPC.solve_QP(..., probing=command)` adds the probing constraints. `LegController.compute_probe_torque` uses the explicit references. The existing periodic gait and trot examples retain their original interfaces.

## Sequence

1. Keep four contacts and shift the CoM into the inset triangle formed by the other three feet. Require a settled measured CoM before lifting.
2. Move FL to its planned probing point; keep FR, RL, RR in stance.
3. Descend slowly and confirm contact with three successive estimated normal-force readings above 5 N.
4. Apply the configured constant force. Accept only after measured force error, foot velocity, foot displacement, and measured CoM position satisfy the criteria for the dwell time.
5. Test the surrounding points if enabled, then return to and recheck the center.
6. Plant the accepted FL foothold, then repeat with FR, RL and RR.
7. After all four feet are accepted, settle the body at the new footprint center and finish the cycle. Goal commands are recomputed for the next cycle. Turning uses the same one-leg sequence.

A displacement above 3 cm during force probing triggers retraction before any new candidate is attempted. Swing and retraction duration increase with travel distance to limit foot speed. The remaining three feet form the MPC support triangle even while the probing foot is touching the ground.

## Force estimation and optimization

The contact-force estimate implements Eq. (7) from [Medeiros et al., arXiv:2510.21369](https://arxiv.org/pdf/2510.21369):

`f_i = -solve(J_i.T, tau_i - h_i)`

`tau_i` comes from the existing MuJoCo joint-actuator torque sensors, after actuator clipping. `h_i` is Pinocchio's nonlinear-effects vector, refreshed by `computeAllTerms`; it includes gravity, Coriolis and centrifugal terms. Jacobians and GRFs use world axes. Singular Jacobians produce an invalid estimate and cannot confirm contact. The estimator is quasi-static; contact detection is used during slow descent, not the swing trajectory. Simulator contact-force data and terrain mapping are not inputs to the controller.

For every predicted step, the QP imposes `A_support @ CoM_xy <= b_support`. These are hard linear constraints with a safety inset, computed from the measured non-probing foot positions. The triangle is enabled after the initial four-contact CoM shift and stays active through movement, descent, probing and recovery.

During probing, the cost adds `force_weight * ||f_probe - force_world||²`. The force target is soft, while the support triangle is hard. A force target that cannot be achieved does not validate the foothold: the controller times out and returns to the previous safe contact. The probing foot's ordinary 10 N stance minimum is relaxed to zero so smaller requested forces can be tracked. Non-probing feet retain the ordinary stance/friction constraints; an airborne probing foot has exactly zero optimized contact force.

The package also supports optional quasi-static contact torque bounds through `CentroidalMPC(..., torque_limits=...)`. The goal example uses motor torque clipping and measured-force acceptance. The simplified centroidal model does not model the swing leg's full disturbance wrench, so enabling tighter QP torque bounds needs additional recovery tuning.

## Foothold search and stopping

With no terrain map, alternatives are tested on a bounded local grid, nearest candidates first: default spacing 4 cm and radius 8 cm. Configuring these limits belongs to `ProbeConfig`. Search is finite. If alternatives are exhausted, or the requested force cannot be held, the moving leg returns to its previous safe foothold and the controller enters `BLOCKED`. The example freezes physics on `BLOCKED` or `FAULT_AIR`, preserving the frame for inspection. Close the viewer and restart to try another command. Other callers of the reusable controller can explicitly use `reset_blocked` after resolving the cause.

This is a constant-force adaptation of the paper. It preserves its torque-based estimator, contact debounce, displacement test, probe-around, retraction and previous-safe-contact behavior. It uses a quadratic force penalty and hard triangle inequalities in the repo's convex QP instead of the paper's relaxed log barriers and SQP solver. The paper's GRF-envelope trajectory optimization, VFA/perception, and whole-body momentum-observer controller are not reproduced. A fixed force assesses load bearing at that requested force; it does not establish that the terrain supports every future load.

## Verification

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Sixteen regression tests cover force-estimator sign and compensation, singular Jacobians, triangle margins, the four-leg/six-point sequence, collapse retraction, force timeout, return after exhausted search, and actual QP solves across changing legs and contacts. A clearance regression checks that nearby probes use a shorter lift while new steps and safe returns keep the full step clearance. The QP test checks support, force, contact and optional torque constraints and reuse of the solver's fixed sparsity pattern.

Headless MuJoCo verification also covered a full probe-around cycle on the start platform, a rotation cycle on flat ground, and probing/retraction/retry on the hinged planks. These are simulation checks; they do not establish successful traversal of the entire plank course.

## MPC iteration-limit recovery

The normal OSQP budget is 4,000 iterations, with polishing enabled. Contact/support/force changes reset the warm-start dual multipliers and clip the primal guess to the new contact bounds. On an iteration limit, the same constrained QP receives one cold-start retry with a 20,000-iteration budget and tighter tolerances. Returned solutions are checked for finite values and constraint residuals. An infeasible or still-unsolved problem freezes physics at the failure frame; a maximum-iteration iterate is never used as a valid control solution.

The goal marker has collision disabled. Goal distance is measured from the CoM, and normal arrival uses `GOAL_TOLERANCE_M = 0.15`. Phase logs now include `goal_dist`, and successful bounded retries are reported. Keep your chosen force and `PROBE_AROUND` setting when replacing the example file.

The regression suite includes an intentionally exhausted solver budget, a changed-contact case with large stale dual guesses, and an infeasible triangle. A 240-second headless flat-ground run with goal `(-1, 0.4)` and probe-around disabled completed 20 cycles without entering `BLOCKED`. The exact user stop was not reproduced in the separate straight-walk baseline; this check verifies the bounded solver recovery and sustained locomotion.

## Freeze on controller errors

`follow_goal.py` catches Python controller, geometry, and physics-step exceptions inside the simulation loop. It prints `SIMULATION FROZEN` with time, previous phase, leg, cycle and error. No further controller or physics updates run. The passive viewer continues synchronizing at 60 Hz wall time, so the camera remains interactive until the window is closed. Frozen simulation time does not expire a duration limit. Headless runs stop cleanly; CSV logging writes and flushes a final `FROZEN` row. This preserves the failure frame rather than repositioning the leg through a fallback QP after an unresolved solve. Normal collapse detection still retracts and searches through the probing state machine.

`tests/test_fault_pause.py` injects the reported geometry error and confirms unchanged MuJoCo time/positions across subsequent mocked viewer updates. A separate headless fault test verifies clean termination and the recorded error. Python exception handling cannot catch a genuine native segmentation fault.

## Preventing accumulated stance drift

Verified stance feet receive bounded world-position feedback (600 N/m stiffness, 35 N s/m damping, correction limited to 20 N per axis), in addition to MPC force feedforward and joint bias compensation. The active probing foot stays under pure force control so collapse displacement remains observable. This correction is applied after the QP; it does not add an optimized whole-body contact model or guarantee that actual friction constraints hold. The motor limits and measured force acceptance remain active.

After startup, cycle boundaries preserve verified anchors instead of silently accepting slipped contacts. Next-cycle XY footholds restore the startup footprint shape, rotated to the requested heading, rather than propagating touchdown errors into increasing leg spread. Accepted alternate footholds remain the actual stance anchors for the current cycle.

A verified stance foot displaced by more than 3 cm for 0.10 seconds raises an error with the leg and displacement. The goal example freezes immediately, preserving the pose before further distortion. This guard uses joint-derived foot positions only; it is distinct from collapse detection of the probing foot, which still retracts and searches. `BLOCKED` also freezes instead of continuing torque-driven simulation indefinitely. Regression tests check restoring torque, force-only probing, anchor preservation, footprint restoration, sustained slip, and freezing on `BLOCKED`.

The final stance-drift version passed 16 tests, a 360-second flat run (29 full cycles), a 300-second plank-scene start-platform run (24 full cycles), and a full six-point probe-around cycle. No freeze occurred in those runs; the minimum measured distance inside the inset support triangle was about 5 cm. The plank run ended before reaching the planks; complete course traversal remains unverified.
