# Valley-ball station: write the controller

Our dual-arm cell (two UR5 arms with WSG grippers, in a physics simulation with ray-traced rendering)
runs a ball-stopping station, and we need a controller for it. Your controller only gets the head
camera's RGB-D image and the arms' own state, the same inputs a learned policy would get.

## The station

- A curved ramp spans the table from left to right: it runs down from a high end into a valley and
  up again to a lower lip, the exit end. Side rails keep a ball on the ramp. The exit end is on the
  right side of the table in some runs and on the left in others.
- At the start of every run a red ball (3.6 cm across) is dropped onto the high end. It rolls
  down through the valley and up to the exit end, and leaves the ramp there, flying toward the
  table. It leaves the exit end about 4.5 to 7.5 s after the start of the run (75 to 125 actions),
  depending on the ramp and the ball's speed, which differ in every run.
- A red line on the table marks the space just past the exit end.
- A ping-pong bat (a red disc 11 cm across on a wooden handle) stands in a holder on the table in
  front of the arm on the exit side, its disc facing the ramp.
- To pick the bat up, close a gripper on its handle. The bat then follows that gripper's
  position, keeping the offset it had when the gripper closed. It does not turn with the
  gripper: the disc stays upright and keeps facing the ramp. Opening the gripper drops the bat.

The run succeeds as soon as the red ball hits the bat's red disc in the air, with the disc's centre
at least 6 cm above the table. A ball hits the disc when it touches the bat with its own centre at
most 5.95 cm from the disc's centre, measured across the disc's face (the disc's radius plus a
quarter of the ball's); a touch further out, on the rim or the handle, does not count. Only the
red ball may hit the disc: the run has failed if anything else hits the disc (by the same measure),
if the red ball lands on the table before it hits the disc, or if the robot touches the red ball
while it is not holding the bat. A run that has failed keeps running until 275 actions (about 16.5 s
of simulated time) have passed; a run that has not succeeded by then has failed.

The ramp's size and shape, the ball's speed and the bat's position vary between runs.

## What to deliver

Write `/workspace/controller/policy.py`. It must define:

```python
class Policy:
    def reset(self, info: dict) -> None: ...
    def act(self, obs: dict) -> dict: ...
```

A new `Policy()` is created for every episode, `reset` is called once, then `act` is called once
per action until the episode ends. `info` contains `task`, `scenario`, `step_limit` and
`policy_hz`. Other files you put in `/workspace/controller/` (helper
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

Your controller is run on 40 episodes with hidden seeds. It passes if at least 38 of the 40
episodes succeed.

During evaluation the controller runs in its own process with no access to the simulator:
Python 3.12 with only `numpy`, `scipy` and `opencv-python-headless` (the interpreter is
`/opt/policy-venv/bin/python`), as an unprivileged user, from a copy of
`/workspace/controller/`.
Creating `Policy()` and calling `reset` may take at most 60 s together, a single `act` call may
take at most 5 s, and `act` may use at most 0.5 s per action on average over an episode.

## Tools

You work as an unprivileged user, and the station is a black box, as a real cell would be: the
simulator's code and internal state are not available to you. `rd-eval` runs your controller on
the station through the same harness and with the same limits as the evaluation, on seeds you
pick (the evaluation's seeds are hidden), and prints one line per episode with its outcome:

```
rd-eval --task stop_valley_ball --seeds 0-4 --policy /workspace/controller/policy.py \
    [--frames-dir DIR] [--obs-dir DIR] [--frame-every N] [--policy-log FILE] [--out FILE]
```

- `--frames-dir` saves the head camera's RGB frames as PNG files, and `--obs-dir` saves the
  controller's complete observations as `.npz` files (RGB, depth, camera calibration, `qpos`,
  `endpose`), every N-th action (`--frame-every`, default 10).
- `--policy-log` collects whatever your controller prints, and `--out` writes a JSON summary.
- In each episode's line, `fail_reason` is `step_limit` when the run did not succeed within its
  actions (whatever the reason), `policy_time_budget` when `act` used too much time, and `error`
  when your controller raised an exception, returned an invalid action or stopped answering (the
  message is in `policy_error`). `simulator error` in `policy_error` means the simulator failed
  while executing an action; if that repeats at the same seed and step, the action is the likely
  cause, otherwise run the seed again.
- An episode takes about 30 s to 1 min of wall time, more when several run at once on the GPU.

Your controller's interpreter, `/opt/policy-venv/bin/python` (numpy, scipy, OpenCV; it is also
`python` on your PATH), is available for your own analysis. While you work, the network reaches
only the API of the model you run on.
