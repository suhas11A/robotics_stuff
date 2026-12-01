# Probe-before-step locomotion for the Unitree Go2

The idea behind this project is to make the Go2 test the ground before stepping on it. The robot balances on three legs, presses the fourth foot against a new foothold and checks whether the ground moves. If the test fails, it lifts the foot and tries a nearby point. The project runs in MuJoCo, on a course made of hinged planks.

I started with [go2-convex-mpc](https://github.com/elijah-waichong-chan/go2-convex-mpc) by Elijah Waichong Chan and collaborators, and used the probing ideas from [Medeiros et al., Load-bearing Assessment for Safe Locomotion of Quadruped Robots on Collapsing Terrain](https://arxiv.org/abs/2510.21369). My implementation uses a fixed probing force and does not use a terrain map or the full trajectory optimizer from the paper.

## Installation

You need Linux, Git and Python **3.10** (the package requires a version below 3.11). You also need OpenGL for the MuJoCo viewer. If you are running on a server without a display, use headless mode. You do not need ROS or a physical Go2.

```bash
git clone https://github.com/suhas11A/robotics_stuff.git
cd robotics_stuff
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ./go2-convex-mpc
python -m pip install mujoco pin scipy casadi
```

The `-e` flag installs `convex_mpc` in editable mode, so you can modify the files under `go2-convex-mpc/src/` directly.

Check that the imports work and that CasADi can create an OSQP QP solver:

```bash
python - <<'PY'
import sys
import mujoco, pinocchio, scipy, numpy, casadi, convex_mpc
print(sys.version)
for module in (mujoco, pinocchio, scipy, numpy, casadi):
    print(module.__name__, module.__version__)
print('convex_mpc:', convex_mpc.__file__)
print('OSQP available:', casadi.has_conic('osqp'))
PY
```

## Running the simulation

All remaining commands assume you are in the inner repository and the virtual environment is active:

```bash
cd go2-convex-mpc
python follow_goal.py --help
```

### Interactive goal following

```bash
python follow_goal.py
```

The default goal starts at the initial body position. Move the red goal marker (first double click on the red marker, then hold ctrl+shift and hold the right mouse button to drag it) in the MuJoCo viewer to request motion; the marker is non-colliding. To start with an explicit goal on the far side of the plank course instead:

```bash
python follow_goal.py --goal 3.0 0
```

The robot starts near `(-0.3, 0)` on the approach platform. It settles for one simulation second, turns toward the target in small increments, and attempts forward four-leg cycles. It stops requesting new cycles when within 0.15 m of the goal. A cycle may already be in progress when the goal changes.

### Headless and logged runs

```bash
# Short smoke test: stand near the starting position
python follow_goal.py --headless --duration 5 --log outputs/stand.csv

# Move away from the plank field, along the starting platform
python follow_goal.py --headless --goal -1.7 0 --duration 60 --log outputs/flat.csv

# Attempt the hinged-plank course
python follow_goal.py --headless --goal 3.0 0 --duration 120 --log outputs/planks.csv
```

`--duration` is in simulation seconds, not real time, and must be positive in headless mode. The script creates the output folder if it does not exist and overwrites any existing CSV with the same name. At the end it prints the final state, number of completed cycles and MPC retry count. Check the log even if the script exits normally: it can stop early when the controller fails.

| Argument | Meaning |
| --- | --- |
| `--goal X Y` | Goal coordinates in world metres |
| `--headless` | Run without opening the viewer |
| `--duration SEC` | Simulation seconds; 0 means unlimited in viewer mode |
| `--log PATH` | Optional per-control-step CSV |

## Repository structure

The main files are:

```text
robotics_stuff/
├── README.md
├── demo.mp4
├── 2510.21369v1.pdf
└── go2-convex-mpc/
    ├── follow_goal.py                  # Simulation and goal interface
    ├── pyproject.toml                  # Editable Python package
    ├── README.md                      # Upstream controller documentation
    ├── src/convex_mpc/
    │   ├── probing.py                  # ProbeConfig, ProbeWalk, support geometry
    │   ├── centroidal_mpc.py           # Contact-force QP
    │   ├── com_trajectory.py           # Body reference and prediction model
    │   ├── leg_controller.py            # Swing/stance torque control
    │   ├── gait.py                     # Original gait implementation
    │   ├── go2_robot_data.py            # Pinocchio model and robot state
    │   └── mujoco_model.py             # Simulator interface and torque readings
    └── models/
        ├── URDF/                      # Kinematic/dynamic model
        └── MJCF/go2/
            ├── go2.xml                 # Robot model and torque sensors
            ├── scene.xml               # Original scene
            ├── scene_planks_split_tighter.xml # Hinged test course
            └── scene_goal.xml          # Generated/overwritten by follow_goal.py
```

If you want to run the original gait instead of the probing gait, see the README inside `go2-convex-mpc/`.

## How it works

1. `follow_goal.py` synchronizes MuJoCo state with Pinocchio, estimates contact forces from actuator torque sensors and computes a small body translation or yaw increment toward the goal.
2. `ProbeWalk` constructs a set of foothold targets from the nominal footprint and processes FL, FR, RL and RR in order. Before each lift, it shifts the CoM into an inset triangle formed by the remaining three feet.
3. The active foot moves above a candidate, then descends slowly until three consecutive estimated vertical GRF readings exceed the contact threshold.
4. The MPC tracks a desired probing force while constraining predicted CoM position to the support triangle. The active foot uses force-based torque control; the other feet maintain support with bounded anchor feedback.
5. The controller accepts a point only if displacement remains below the collapse limit and force, velocity and support conditions hold continuously. With probe-around enabled, it tests the centre, four cardinal neighbours, then returns to the centre and tests it again.
6. On rejection, the foot retracts and tries the next candidate, up to eight alternatives after the nominal location. If they are exhausted, it attempts to recover the previous contact and blocks further walking. After all four feet settle, the body moves toward the new footprint and completes the cycle.

Unlike the original periodic gait, each phase waits for the previous one to finish. For example, the leg cannot start moving until the body has shifted, and it cannot settle on a foothold until the probing tests pass. If you see `BLOCKED` or `FAULT_AIR`, the simulation has stopped because the controller could not continue. Restart it to try again; moving the goal marker will not unfreeze it.

## Changing the parameters

Most of the parameters you will want to change are at the top of `follow_goal.py`. Some are passed directly to `ProbeConfig` further down in the script. The defaults in `src/convex_mpc/probing.py` are not necessarily the ones the demo uses.

| Setting | Active demo value | Purpose |
| --- | ---: | --- |
| `PROBE_FORCE_N` | 15 N | Upward ground reaction target (foot presses downward) |
| `PROBE_FORCE_TOLERANCE_N` | 5 N | Allowed Euclidean force error |
| `PROBE_HOLD_SECONDS` | 0.10 s | Continuous successful tracking time |
| `PROBE_AROUND` | `True` | Test four neighbours and re-test centre |
| `collapse_distance` | 0.003 m | Reject excessive 3D foot displacement |
| `around_radius` | 0.017 m | Neighbour offset |
| `SUPPORT_MARGIN_M` | 0.015 m | Inset of support triangle |
| `STEP_CLEARANCE_M` / `AROUND_CLEARANCE_M` | 0.04 / 0.02 m | Hover offsets |
| `DESCENT_SPEED_MPS` | 0.05 m/s | Contact-seeking descent speed |
| `SWING_DURATION_S` / `MAX_SWING_SPEED_MPS` | 0.30 s / 0.45 m/s | Nominal travel time and peak-speed cap |
| `STEP_LENGTH_M` | 0.08 m | Maximum forward body increment per cycle |
| `YAW_STEP_RAD` | 5 degrees | Maximum yaw increment per cycle |
| `BODY_HEIGHT_M` | 0.27 m | Nominal CoM height parameter |
| `SIM_DT` / `CONTROL_DT` / `MPC_DT` | 0.001 / 0.005 / 0.02 s | Physics, leg control and nominal MPC intervals |
| `HORIZON_STEPS` | 16 | 0.32 s prediction horizon |

Other defaults are 5 N contact threshold, three contact samples, 2 s probe timeout, 0.04 m/s maximum probe foot speed, 0.14 m maximum descent, 0.39 m maximum leg reach, 0.04 m search spacing, 0.08 m search radius, and 0.2 s settling duration. Stance slip protection uses 0.03 m sustained for 0.10 s.

`SCENE` selects the MJCF source scene. `make_goal_scene()` writes `scene_goal.xml` into the same directory, adding the goal body when absent. Do not edit that generated file to change terrain; edit/select the source scene instead. The default course consists of independently hinged left/right tiles and rigid approach/exit platforms.

## Logs and debugging

CSV columns include simulation `time`, controller `state`, active `leg`, completed `iteration`, CoM coordinates, minimum support `margin`, estimated `probe_fx/fy/fz`, `foot_displacement`, `max_torque_ratio`, `goal_distance`, and `reason`. Support margin is NaN when the triangle is not imposed; foot displacement is logged as zero outside probing. Torque ratio is computed before clipping: values over 1 indicate saturation demand, not actual torque exceeding the clamp. A `FROZEN` row is a failure diagnostic, not a successful termination.

Check a run in the following order:

- Standing: verify the robot remains upright and that no unexpected `FROZEN` row appears.
- Walking on the start platform: look for the ordered leg sequence, complete `BODY -> IDLE` cycles, and progress toward the target.
- Planks: look for `PROBE -> RETRACT` with a reason, then another candidate or a safe-return attempt. Confirm whether the plank visibly moved; not every rejection indicates collapse.
- Force tracking: compare probe estimates against `(0,0,15)` N only during `PROBE`; compare displacement with 0.003 m. Check continuous hold time, not just one good sample.
- Stability: inspect active support margins and pre-clipping torque demand. A positive geometric margin alone does not prove dynamic stability.

During development I observed repeated stepping, probing and retraction. I have not documented a complete set of course traversal trials yet. When testing, save the CSV and ideally a recording of the run so that you can check what actually happened. A run that reaches its time limit is not necessarily a successful traversal.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| `ModuleNotFoundError: convex_mpc` | Activate the correct venv and rerun `python -m pip install -e .` inside `go2-convex-mpc/`. |
| `pinocchio` import missing | Install `pin` in the active Python 3.10 environment. |
| MuJoCo viewer cannot open | Check display/OpenGL availability; run with `--headless --duration 5` to isolate viewer problems. |
| Missing XML or mesh | Keep the `models/` directory intact; check that the clone contains the MJCF and URDF assets and that the folder is writable for scene generation. |
| Robot remains still | Supply a goal outside the 0.15 m tolerance and allow initial settling. |
| MPC solve fails | Read the frozen phase and reason; inspect support geometry, forces and saturation. The solver already retries selected numerical failures; do not simply disable safety checks. |
| Robot repeatedly rejects points | Check displacement, force tracking, leg reach and support margin. The 3 mm demo threshold is intentionally small; tune only with logged comparisons. |

## What I changed

The original repository already has the robot models, dynamics, kinematics, MPC, gait generation and simulation interfaces. I kept those and made the following changes:

- Added the probing state machine and a separate crawl gait.
- Changed the MPC to include the support triangle and the desired probing force.
- Added a leg controller mode for probing and estimated contact forces from the joint torque sensors.
- Added the foothold search and recovery logic.
- Added the hinged plank course, goal-following script and CSV logs.

I have not implemented the full-stride optimization, adaptive probing force envelope, elevation mapping/VFA or whole-body controller from the paper. The current approach is slow, mainly because every leg probes several points before taking a step. One next step is to keep a map of tested points so the rear legs can reuse information from the front legs.

### References

- [Original Go2 convex MPC repository](https://github.com/elijah-waichong-chan/go2-convex-mpc) (MIT license; preserve original notice).
- [Di Carlo et al., Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive Control](https://dspace.mit.edu/handle/1721.1/138000), IROS 2018 (underlying MPC method).
- [Medeiros et al., Load-bearing Assessment for Safe Locomotion of Quadruped Robots on Collapsing Terrain](https://arxiv.org/abs/2510.21369), 2025 (probing inspiration).
- [MuJoCo](https://mujoco.readthedocs.io/), [Pinocchio](https://github.com/stack-of-tasks/pinocchio), [CasADi](https://web.casadi.org/) and [OSQP](https://osqp.org/).
