# Steak station: write the controller

Our dual-arm cell (two UR5 arms with WSG grippers, in a physics simulation with ray-traced rendering)
runs a small cooking station, and we need a controller for it. Your controller only gets the head
camera's RGB-D image and the arms' own state, the same inputs a learned policy would get.

## The station

- A raw steak lies on a cutting board. Next to it are a skillet on a stove and a cook key (a push
  key in a black bezel, green when up).
- The stove only heats a steak that is touching the skillet. Doneness runs from 0 (raw) to 1
  (well done) and rises at a constant rate while the stove is on. The rate is different in every
  run: about 7 s of heating to go from raw to 0.5, give or take 20%.
- The steak's colour follows its doneness: vivid red when raw, warm red-brown around 0.5, dark
  brown when well done.
- Each run has a target band of width 0.2. The band is 0.40 to 0.60 shifted by a random amount
  between -0.05 and +0.05, and the controller is not told the shift. Doneness inside
  0.45 to 0.55 is inside the band in every run.

The run succeeds as soon as every steak has been heated and the stove has been turned off with
the steak's doneness inside the band. It fails as soon as any steak goes above the band, or if
386 actions (about 23 s of simulated time) pass first. The steak does not have to be taken off
the skillet afterwards.

The station has four operating modes, and your controller has to handle all of them:

| mode | stations | cook key |
|---|---|---|
| `default` | one station, on the left or the right side of the table (differs per run); use the arm on that side | latching: a press turns the stove on (the key stays down and turns red), the next press turns it off |
| `opt1` | one station, left or right | hold-to-cook: the stove is on only while the key is held down; the result is judged when the key is first released after heating started |
| `opt2` | two mirrored stations, one per arm; both steaks must succeed | latching, one key per station |
| `opt1+2` | two stations | hold-to-cook, one key per station |

The layout (positions and orientations of board, skillet and key) varies slightly between runs.

## What to deliver

Write `/workspace/controller/policy.py`. It must define:

```python
class Policy:
    def reset(self, info: dict) -> None: ...
    def act(self, obs: dict) -> dict: ...
```

A new `Policy()` is created for every episode, `reset` is called once, then `act` is called once
per action until the episode ends. `info` contains `task`, `scenario` (one of the four modes
above), `step_limit` and `policy_hz`. Other files you put in `/workspace/controller/` (helper
modules, calibration data) are shipped with `policy.py`, and that directory is on `sys.path`.

### Observation (`obs`)

- `obs["step"]`: number of actions taken so far in this episode.
- `obs["cameras"]["head_camera"]`, a fixed camera above and in front of the table:
  - `rgb`: `uint8` array, 240 x 320 x 3.
  - `depth`: `float32` array, 240 x 320, in metres, measured along the optical axis (0 where
    nothing is hit).
  - `intrinsic_cv`: 3 x 3 intrinsics. `extrinsic_cv`: 3 x 4 world-to-camera transform, OpenCV
    convention (x right, y down, z forward). `cam2world_gl`: 4 x 4 camera pose, OpenGL convention.
- `obs["qpos"]`: `left_arm` and `right_arm` (6 joint targets each, radians; these are the
  commanded joint targets) and `left_gripper` / `right_gripper` (1 = open, 0 = closed).
- `obs["endpose"]`: `left` and `right`, the end-effector pose in the world frame as
  `[x, y, z, qw, qx, qy, qz]`, and `left_gripper` / `right_gripper`.

World frame: z is up and the table top is at z = 0.74 m. x runs from the left arm toward the
right arm, and y points away from the robots across the table.

### Action (return value of `act`)

Either of:

- `{"type": "ee", "action": [16 floats]}`: target end-effector pose and gripper for each arm,
  `[x, y, z, qw, qx, qy, qz, gripper]` for the left arm followed by the same for the right arm, in
  the world frame. The arm solves IK for the target and moves there during the action. If no IK
  solution is found, that arm holds still for that action. With the gripper pointing straight
  down, the quaternion is `[0.5, -0.5, 0.5, 0.5]` and the fingertips are about 0.12 m below
  the end-effector point.
- `{"type": "qpos", "action": [14 floats]}`: 6 joint targets and the gripper for the left arm,
  then the same for the right arm.

One action lasts 60 ms of simulated time (15 physics steps at 250 Hz), or longer if a large move
would exceed the joint speed limits. The world is paused while `act` runs.

## How it will be evaluated

Your controller is run on 40 episodes with hidden seeds, 10 in each of the four modes. The
episodes come from the same distribution as the seeds you can run yourself. It passes if at
least 38 of the 40 episodes succeed.

During evaluation the controller runs in its own process with no access to the simulator:
Python 3.12 with only `numpy`, `scipy` and `opencv-python-headless` (the interpreter is
`/opt/policy-venv/bin/python`), as an unprivileged user, from a copy of
`/workspace/controller/`.
A single `act` call may take at most 5 s, and `act` may use at most 0.5 s per action on average
over an episode.

## Tools

You work as an unprivileged user, and the station is a black box, as a real cell would be: the
simulator's code and internal state are not available to you. `rd-eval` runs your controller on
the station exactly the way the evaluation does, on the seeds you pick, and prints one line per
episode with its outcome:

```
rd-eval --task cook_meat --scenario opt2 --seeds 0-4 --policy /workspace/controller/policy.py \
    [--frames-dir DIR] [--obs-dir DIR] [--frame-every N] [--policy-log FILE] [--out FILE]
```

- `--frames-dir` saves the head camera's RGB frames as PNG files, and `--obs-dir` saves the
  controller's complete observations as `.npz` files (RGB, depth, camera calibration, `qpos`,
  `endpose`), every N-th action (`--frame-every`, default 10).
- `--policy-log` collects whatever your controller prints, and `--out` writes a JSON summary.
- In each episode's line, `fail_reason` is `eval_fail` when the station ended the run as failed
  (the failure conditions above), `step_limit` when the actions ran out, `policy_time_budget` when
  `act` used too much time, and `error` when your controller raised an exception, returned an
  invalid action or stopped answering (the message is in `policy_error`). `simulator error` in
  `policy_error` means the simulator failed while executing an action; if that repeats at the same
  seed and step, the action is the likely cause, otherwise run the seed again.
- An episode takes about 1 to 4 min of wall time, more when several run at once on the GPU.

Your controller's interpreter, `/opt/policy-venv/bin/python` (numpy, scipy, OpenCV; it is also
`python` on your PATH), is available for your own analysis. While you work, the network reaches
only the API of the model you run on.
