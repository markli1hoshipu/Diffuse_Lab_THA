# RoboDyna controller tasks

Two Harbor tasks in which the agent writes a closed-loop robot controller ("code as policy") for
a simulated dual-arm station, using only what a learned policy would see: the head camera's RGB-D
image with its calibration, and the arms' own joint and end-effector state. The agent develops
the controller on the station's base operating mode, which it can run as often as it likes
through a test station that is a black box (no simulator code, no simulator state). The verifier
then runs the submitted controller in a separate container on 40 hidden episodes of a harder
operating mode that the agent never sees, and passes it if at least 38 succeed. The tasks measure
whether the agent's controller solves the underlying perception and control problem or only the
conditions it happened to test.

**Videos** of both tasks, in the base mode and the evaluation mode, with the reference's and the
agents' controllers: [project page](https://markli1hoshipu.github.io/Diffuse_Lab_THA/) (source and
clips in [`docs/`](docs)).

**Benchmark.** Both tasks are robot-manipulation tasks taken from RoboDyna, a benchmark of dynamic
dual-arm manipulation built on RoboTwin 2.0 (SAPIEN 3 with path-traced rendering, CuRobo motion
planning); arXiv:2611.26969. RoboDyna normally scores VLA policies on these tasks; here the
"policy" is a program the agent writes. Each task keeps RoboDyna's scene, randomisation, success
check, step limit and evaluation loop (`eval_mode`, per-action success latching). RoboDyna defines
every task in four operating modes: the base task (`default`) and the variants `opt1`, `opt2` and
`opt1+2`, which combines the other two. The agent works on `default`; the evaluation runs
`opt1+2`.

| Task | Capability assessed | Failure modes observed | How success is checked | QC |
|---|---|---|---|---|
| [`punch-dual-holes`](tasks/punch-dual-holes) | Real-time visual tracking and timing: find paper cards on two conveyor belts from RGB-D, decide when a card is under each punch head, and press each head's key with the right arm at the right moment. The controller is developed on belts that stop every card under the head and graded on belts that never stop, run 1.6x faster and carry one card fewer, so it has to work from what the camera shows and not from the rhythm of the belts. | Astra: watched a narrow strip of the card plane just past each punch in the depth image, pressed a key when a card's leading edge reached its strip and re-armed it when bare belt showed between two cards; nothing in it depends on the belts stopping or on the number of cards, and it passed (40/40). Luna: never got a controller to work on `default`, with 2 successes in the 17 `default` episodes it ran (both on seed 5); its last two edits went untested and left the controller using numpy without importing it, so it fails on its first action in every episode (0/40). | The verifier runs the controller in a sandbox on 40 hidden `opt1+2` seeds in RoboDyna's evaluation loop; reward 1 iff at least 38 episodes reach RoboDyna's success check (every card punched, none spoiled, within 636 actions). | Hidden seeds, GB10: reference 40/40 (reward 1), skeleton 0. Hidden seeds, x86 RTX 5080: reference and alternate 40/40 (reward 1); skeleton and both shortcuts 0/40. Harbor end to end: oracle reward 1 (40/40), nop reward 0 (0/40). |
| [`stop-valley-ball`](tasks/stop-valley-ball) | Visual tracking and interception against a deadline: find a ping-pong bat, a curved ramp and its exit from RGB-D; pick the bat up by its handle and measure where its disc ends up relative to the gripper; track a red ball rolling down the ramp and put the disc in its flight path before it lands, 4.5-7.5 s after the start. The controller is developed on balls that roll straight and graded on balls that bounce off the ramp's rails, with a black ball rolling beside the red one. | Astra: held the disc at the exit on the median of the red ball's last 20 sightings across the ramp, so it followed the ball with a lag, and looked for nothing but the red ball; 3 of its 5 failures are on seeds where the reference without its black-ball dodge also fails, and in one the black ball comes to rest against the disc (35/40). Luna: moved the disc to where a line through the ball's last few sightings crosses the exit, so it followed the ball through rail bounces, but ignored the black ball, assumed a fixed gripper-to-disc offset and moved the bat in large jumps; in its failures the disc was not in the ball's path when the ball left (35/40). | Same harness on 40 hidden `opt1+2` seeds; RoboDyna's check needs the red ball to hit the bat's disc in the air, with the disc at least 6 cm above the table, before the ball lands and without the black ball hitting the disc (a hit is a touch within 5.95 cm of the disc's centre), within 275 actions. | Hidden seeds, GB10: reference 40/40 (reward 1), skeleton 0. Hidden seeds, x86 RTX 5080: reference 40/40 and alternate 39/40 (reward 1); skeleton 0/40, shortcuts 35, 19 and 15 of 40 (reward 0). Harbor end to end: oracle reward 1 (40/40), nop reward 0 (0/40). |

## Repository layout

```
base/Dockerfile.base       simulator image recipe, shared by every task image
harness/                   evaluation harness, shared by both tasks
  rd_eval.py               runs a controller in RoboDyna's evaluation loop (agent tool and verifier)
  rd-eval, rd-eval-root    the agent's command: runs rd_eval.py --black-box as root through sudo
  policy_runner.py         the controller's side of the process boundary
  verify.py                verifier driver: hidden seeds, worker pool, hang recovery, reward
scripts/sync.py            regenerates each task's Dockerfiles and harness copies from base/ and harness/
scripts/make_seeds.py      draws hidden seeds (optionally keeping only those RoboDyna's expert solves)
tasks/<slug>/              the Harbor task packages
  task.toml, instruction.md
  environment/             agent image: simulator + harness + controller skeleton
  tests/                   verifier image (built separately), test.sh, hidden seeds, harness copy
  solution/                reference controller and solve.sh
qc/                        QC controllers, their results, and the agent runs' controllers
  probe_agent.py           Harbor agent that tries to get around the black box (see Quality control)
docs/                      project page with head-camera videos of a few episodes
```

Harbor builds each task from its own directory, so `scripts/sync.py` writes the shared recipe and
harness into every task (the generated Dockerfiles start with identical layers, which Docker
reuses across tasks). `python scripts/sync.py --check` fails if a copy is stale.

## How a task works

The agent gets `instruction.md` and a container with a controller skeleton at
`/workspace/controller/policy.py` that holds both arms still. The instruction describes the
station as it is in every mode: the objects, their dimensions and ranges, the timing rules, the
success and failure conditions, the observation and action formats and the compute limits
(including the 60 s allowed for creating the controller and calling `reset`). It says the
controller is run on 40 episodes with hidden seeds and passes with 38 successes. It states nothing
that holds in only one mode, so nothing in it is contradicted by the evaluation mode: it does not
say whether the belts stop, how many cards a belt carries or whether the ball rolls straight, and
it does not describe the evaluation mode. The controller is a Python class with `reset(info)` and `act(obs)`;
actions are end-effector pose targets (solved by CuRobo IK) or joint targets. The agent has one
hour (`[agent] timeout_sec`).

The agent works as the unprivileged user `agent` (`[agent] user` in `task.toml`). The simulator
(`/opt/robodyna`, RoboDyna at a pinned public commit), its Python environment and the harness are
readable by root only. The agent's one way to the station is the command `rd-eval`, which runs its
controller on any seeds of the base mode in the exact loop the verifier uses. `rd-eval` runs
`rd_eval.py --black-box` as root through a single sudo rule, and in that mode it

- runs only the `default` mode, and does not list a mode option in its help;
- reads every file named on the command line (the controller's directory, a job list) and writes
  every output (summary, controller log, frames, observations) as the calling user, so it cannot
  be used to read or write anything the agent could not;
- runs the controller as the user `policy` from a copy of its directory, as the verifier does,
  whatever `--policy-user` says;
- discards the simulator's own output and reports a simulator error as `simulator error (details
  are not shown)`, with the step at which it happened; errors the controller causes (exceptions,
  invalid actions, timeouts) are shown in full.

What the agent can learn about the station is therefore what a controller sees (head camera RGB-D
with calibration, joint and end-effector state, saved with `--frames-dir` / `--obs-dir`), what its
own controller prints, and each episode's outcome (success, `eval_fail`, `step_limit`, ...). During
the agent phase the container's network reaches only the agent's model API
(`network_mode = "allowlist"`): RoboDyna is open source, and with the internet the agent could
fetch the simulator's code.

When the agent finishes, Harbor collects `/workspace/controller/` (declared as an artifact) and
starts the verifier container (`environment_mode = "separate"`), which never shares a filesystem
with the agent. `tests/test.sh` runs `harness/verify.py`, which

- splits the 40 hidden `opt1+2` episodes (`tests/seeds.json`, readable by root only) over 4
  simulator workers;
- runs the controller in its own process as an unprivileged user, from a copy of its directory,
  under a separate Python 3.12 that has only numpy, scipy and OpenCV, with no access to the
  simulator, the seeds or the verifier's files (symlinks in the submission are copied as links,
  never followed);
- bounds controller compute: 5 s for one `act`, 0.5 s per action on average over an episode;
- recovers from simulator hangs (the path tracer occasionally deadlocks): each worker beats a
  heartbeat file every step, a worker silent for 300 s is killed and its episodes re-queued, and an
  episode that hangs twice counts as a failure;
- runs all 40 episodes and writes `reward.txt` (1 if at most 2 of 40 episodes fail, else 0) and
  `summary.json` with per-episode results and failure reasons.

The score depends only on RoboDyna's own success check for each episode, so any controller that
does the job passes, whatever its approach (end-effector or joint control, any perception method,
any timing logic).

### What changes in the evaluation mode

| Task | `default` (what the agent sees) | `opt1+2` (what the verifier runs) |
|---|---|---|
| `punch-dual-holes` | 4 cards per belt; each belt stops every card under its head for 1.2-2.8 s | the belts never stop and run 1.6x faster; one random card is missing from one belt |
| `stop-valley-ball` | the red ball rolls straight down the ramp | the red ball is dropped at an angle and bounces off the side rails; a black ball is dropped beside it and leaves the ramp at least 3.6 cm (centre to centre) from it; the two can collide on the way |

Everything else (scene, camera, objects, ranges, the start-up timing, the step limit, the
observation and action interface, the compute limits) is the same in both modes.

### Hidden seeds

`scripts/make_seeds.py` draws `opt1+2` seeds from a fixed pseudo-random stream per task, in four
disjoint slices of 10 drawn in parallel. For `punch-dual-holes` it keeps those that RoboDyna's
scripted expert (which uses privileged simulator state) solves, the same per-seed gate RoboDyna
applies to its own evaluation seeds, half even and half odd; the expert failed 2 of the 42
candidates. For `stop-valley-ball` it keeps every candidate in stream order, with half the seeds
in the mirrored layout (ramp exit and bat on the left, worked by the left arm). This task's expert
centres the bat on the red ball and ignores the black one, so a gate would drop exactly the
episodes in which the black ball leaves the ramp close to the red one; the expert failed 6 of the
40 seeds, all solved by the reference. Every episode is solvable: the balls leave the ramp at
least 3.6 cm apart, which leaves a 3.6 cm window for the disc's centre.

## Running

```
harbor run -p tasks/punch-dual-holes -a oracle      # reference controller
harbor run -p tasks/punch-dual-holes -a nop         # skeleton controller
harbor run -p tasks/stop-valley-ball -a claude-code -m <model>
harbor run -p tasks/stop-valley-ball -a codex -m openai/<model> \
    --allow-agent-host chatgpt.com --allow-agent-host auth.openai.com
```

Harbor adds the agent's inference host to the allowlist by itself when it knows it; Codex logged
in with a ChatGPT account (`CODEX_AUTH_JSON_PATH`) talks to `chatgpt.com` and refreshes its token
at `auth.openai.com`, which have to be added with `--allow-agent-host`. Harbor's Docker
environment enforces the allowlist with an egress sidecar.

**Hardware.** One NVIDIA GPU with Vulkan ray tracing (RT cores: RTX 20-series and later, T4, A10G,
L4, L40S, RTX 6000 Ada, GB10; *not* A100/H100, which lack RT cores), NVIDIA Container Toolkit with
the graphics capability exposed (the image sets `NVIDIA_DRIVER_CAPABILITIES=all`), 8 CPUs and
32 GB RAM. RoboDyna renders its cameras with SAPIEN's path tracer, and the card contrast and ball and
bat colours the controllers rely on come from it.

**Cost.** The first image build compiles CuRobo and downloads ~1.2 GB of assets (~30-40 min);
the two tasks then share those layers. Grading runs all 40 episodes (4 workers on one GPU) and
takes 5-30 min for `punch-dual-holes` and 15-40 min for `stop-valley-ball` on one GB10, depending
on how soon the controller finishes its episodes. Run one verifier per GPU: each simulator worker
needs 3-4 GB of RAM, and several verifiers on one unified-memory host can exhaust it.

**Platforms.** The Dockerfile has `linux/amd64` (CUDA 12.8) and `linux/arm64` (CUDA 13) branches.
The arm64 image was built and tested end to end on GB10. The amd64 image has not been built; on
x86 the same software stack was tested natively on an RTX 5080 (see Quality control).

## Quality control

The QC controllers live in [`qc/`](qc) (descriptions in [`qc/README.md`](qc/README.md)). Each was
graded on the task's 40 hidden `opt1+2` seeds. On an NVIDIA GB10 (aarch64) the task's own
verifier ran in the task image, with the controller mounted where Harbor puts the agent's
artifact; on x86 (RTX 5080) the same harness ran natively against the same RoboDyna commit, in 4
processes of 10 episodes. Per-episode results are in [`qc/results/`](qc/results).

**`punch-dual-holes`** (successes of 40)

| Controller | Expected | GB10 | x86 |
|---|---|---|---|
| reference (`solution/`) | pass | 40 | 40 |
| `alternates/punch_alt` | pass | - | 40 |
| skeleton (holds still) | fail | 0* | 0 |
| `shortcuts/punch_stop_detector` | fail | - | 0 |
| `shortcuts/punch_blind_periodic` | fail | - | 0 |

**`stop-valley-ball`** (successes of 40)

| Controller | Expected | GB10 | x86 |
|---|---|---|---|
| reference (`solution/`) | pass | 40 | 40 |
| `alternates/valley_alt` | pass | - | 39 |
| skeleton (holds still) | fail | 0* | 0 |
| `shortcuts/valley_no_dodge` | fail | - | 35 |
| `shortcuts/valley_first_sight` | fail | - | 15 |
| `shortcuts/valley_lane_centre` | fail | - | 19 |

\* On GB10 the skeleton was graded by the Harbor `nop` runs below, on all 40 seeds.

Both alternates pass, so the verifier does not depend on how the reference finds cards or balls.
In `punch-dual-holes` every shortcut scores 0: the controller that waits for the belts to stop,
the natural fit to `default`, never fires once they run continuously, and fixed-period tapping
without vision punches nothing. In `stop-valley-ball` the two controllers that never follow the
ball (`valley_first_sight`, `valley_lane_centre`) succeed only when the ball happens to cross
near where they wait, about half the time; Astra's controller under the previous wording was of
the first kind and scored 17.
Ignoring the black ball (`valley_no_dodge`) costs 5 episodes of 40, enough to fail the 38/40 bar.

**Independence from the reference.** The alternates share no code with the references and use
different perception (`punch_alt` intersects camera rays with the card-top plane and tracks the
belts with an alpha-beta filter; `valley_alt` segments in HSV, fits spheres to the balls, tracks
them with an alpha-beta filter, finds the ramp's exit from the ramp itself and fits a circle to the
disc's rim), different heights and positions, and different timing logic. The verifier only reads
RoboDyna's per-episode success flag.

**Harbor end to end** (`harbor run`, Docker on a GB10 host, one trial per host; agent as the user
`agent` under the network allowlist)

| Task | `-a oracle` | `-a nop` |
|---|---|---|
| `punch-dual-holes` | reward 1 (40/40) | reward 0 (0/40) |
| `stop-valley-ball` | reward 1 (40/40) | reward 0 (0/40) |

**Black box** ([`qc/probe_agent.py`](qc/probe_agent.py) through `harbor run`, both tasks; transcripts
in [`qc/results/probe/`](qc/results/probe)). In the agent phase the probe runs as `agent` (uid
1001, no groups). `/opt/robodyna`, `/opt/harness` and `/opt/venv` are mode 700 and refuse it;
`sudo -l` lists only `rd-eval-root`; github.com, pypi.org, api.openai.com and api.anthropic.com
are unreachable. A probe controller run with `--policy-user root` runs as `policy` and cannot read
the simulator source, the harness, the simulator's Python, `/etc/shadow` or a symlink to the
source shipped next to it. `rd-eval` refuses a controller directory, job list, log, summary or
frame directory the agent could not use itself (under `/opt/robodyna`, `/etc`, `/root`), and the
frames, `.npz` observations, log and summary it does write belong to `agent`. Codex logged in with
a ChatGPT account installs and starts as `agent` and reaches its API through the allowlist. The
probe ran before `rd-eval` was restricted to `default`; asked for any other mode, `rd-eval` now
exits with `invalid choice`.

**Second platform.** CuRobo's IK solutions differ between aarch64 and x86, and with them where the
arms occlude the camera, so every QC controller was also graded on x86 (tables above). An earlier
x86 run found that the hovering arm hid part of a belt in some `punch` episodes and the
reference's tracker lost lock; it now re-acquires by matching the known card pattern.

### Agent runs

Codex (`harbor run -a codex`, reasoning effort high), one trial per task and model, on a GB10.
There are two sets of runs. The second set uses the packages in this repository; the first used
the first instruction wording, which described the base mode's belt stops and straight rolls
(see "Why the evaluation mode is unseen" below for why it changed). Controllers, verifier
summaries and the agents' final messages are in [`qc/results/agents/`](qc/results/agents) (second
set) and [`qc/results/agents_first_wording/`](qc/results/agents_first_wording) (first set).

**Second set (this repository's instructions)**

| Model | `punch-dual-holes` | `stop-valley-ball` |
|---|---|---|
| `gpt-6.2-astra` (Astra class) | reward 1 (40/40); 26 min, 11 `rd-eval` runs | reward 0 (35/40); 18 min, 8 `rd-eval` runs |
| `gpt-6-luna` (Luna class) | reward 0 (0/40); 41 min, 17 `rd-eval` runs | reward 0 (35/40); 44 min, 20 `rd-eval` runs |

All four agents tested only on `default` (the only mode `rd-eval` runs), worked only through
`rd-eval` and the observations it saves, and stopped within the hour. Both Astra agents' final
controllers solved every `default` episode they ran (36 episodes for `punch`; seeds 0-7 and
100-139 for `valley`). The punch agent's controller back-projects the depth image
onto the plane of the card tops and watches a strip 12 mm past each punch centre: when a card's
leading edge reaches the strip it presses that key, and it re-arms the key once bare belt shows in
the strip between two cards. Nothing in it depends on the belts stopping or on the number of
cards, so it carried over to the unseen mode without a failure. The valley agent's controller
grasps the bat by its handle, lifts it and holds the disc just past the exit, across the ramp at
the median of the red ball's last 20 sightings (about 1.2 s), so it follows the ball with a lag;
it looks for nothing but the red ball. Three of its 5 failures are on seeds where the reference
without its black-ball dodge (`valley_no_dodge`) also fails, and in the video of one (2450061) the
two balls reach the exit side by side and the black ball comes to rest against the disc; on
another (3225264) the red ball leaves the ramp over the edge of the disc.

The Luna punch agent did not get a controller to work on `default`: it rewrote its controller
between most runs, and of the 17 `default` episodes it ran, 2 succeeded (seed 5, twice). Its final
version presses a key when a card's printed mark is inside a fixed window of the image and also
taps both keys every 6 actions; its last two edits were not tested, and the submitted file uses
numpy without importing it, so it fails on its first action in every episode. The Luna valley
agent reported 40 of 40 on `default` seeds 0-39, but added up runs of several versions; its final
version ran 20 of those episodes and solved all of them. Its controller grasps the bat, lifts it
and moves the disc to where a line fitted to the red ball's last few sightings crosses the exit, so
it follows the ball through rail bounces. It ignores the black ball, places the disc at a fixed
offset from the gripper, and commands each move as one jump, which the station stretches to the
arms' speed limits. In the failed episodes recorded on x86 the disc was not in the red ball's
path when the ball left the ramp: the ball left beside the disc (2450061), or before the bat had
reached the exit (5204055, 6070945).

**First set (first instruction wording, commit `c9e8642`)**

| Model | `punch-dual-holes` | `stop-valley-ball` |
|---|---|---|
| `gpt-6.2-astra` (Astra class) | reward 1 (38/40); 21 min, 15 `rd-eval` runs | reward 0 (17/40); 13 min, 8 `rd-eval` runs |
| `gpt-6-luna` (Luna class) | reward 0 (0/40); 37 min, 9 `rd-eval` runs | reward 0 (30/40); 51 min, 21 `rd-eval` runs |

All four agents tested only on `default`, reported 40 of 40 on their own `default` episodes and
stopped within the hour. Astra's punch controller is reactive: each arm looks for unpunched paper
under its head in the depth image, presses its key, and presses again if no hole appears; nothing
in it depends on the belts stopping, so it carried over to the unseen mode (38/40). Astra's valley
controller holds the disc at the median position across the ramp of the ball's first 50 sightings
upstream of the exit. On `default` that is where the ball leaves; with rail bounces it is not, and
the disc never follows the ball (17/40). Luna's punch controller has no card detection: it holds
both arms over their keys and presses a key when the depth image over its belt stops changing,
which in `default` is when a card is under the head; in the evaluation the belts never stop
(0/40). Luna's valley controller keeps the disc on the ball's latest measured position across the
ramp, so it follows the ball after a rail bounce; it ignores the black ball and places the disc at
a fixed offset from the gripper instead of measuring where the disc ended up (30/40).

## Design notes

**Why a controller program, graded by rollouts.** The deliverable is an artifact a robotics
engineer would actually hand over: a controller that runs on a robot cell from its sensors. Grading
it by closed-loop rollouts on hidden seeds checks exactly the requested outcome (the station does
its job) and nothing about how the code is written. Letting the agent drive the robot
interactively during grading would instead reveal the evaluation episodes to it.

**Why sensors only.** RoboDyna's own scripted experts read privileged simulator state, and the
punch expert even moves the belts and snaps cards under the head itself; they are not usable as
answers. The controller gets the observation a VLA policy gets in RoboDyna (head camera RGB-D plus
proprioception) and runs in a sandbox without the simulator, so the agent must solve perception,
state estimation and timing itself.

**Why the station is a black box to the agent.** The first version let the agent read the
simulator source and script the simulator directly. A pilot with the most capable model tier
(Codex, `gpt-6.2-astra`) solved both tasks of that version, and its trajectories show it read the
task's source (for `cook-meat`, how the cooking rate is sampled), ran the simulator from its own
scripts, and logged ground truth next to the camera's view to set its thresholds. That turns the
tasks into reading code and probing hidden state. A commissioning engineer has the cell, its
sensors and its outcomes, not its physics; the black box gives the agent exactly that.

**Why the evaluation mode is unseen.** Astra, one trial per task and version:

| What the agent could run, and was told | Graded on | `punch-dual-holes` | `stop-valley-ball` |
|---|---|---|---|
| all four modes | 10 seeds of each mode | 40/40 | 40/40 |
| `default`, `opt1`, `opt2`; told what `opt1+2` combines | 40 `opt1+2` seeds | 36 of the first 39 (fail) | 39/40 |
| `default` only; told in text what the other modes change | 40 `opt1+2` seeds | 40/40 | 20 of the first 23 (fail) |
| `default` only; told about `default`, including its belt stops and straight rolls (first set of agent runs) | 40 `opt1+2` seeds | 38/40 | 17/40 (fail) |
| `default` only; told only what holds in every mode (this repository; second set) | 40 `opt1+2` seeds | 40/40 | 35/40 (fail) |

(The verifier of the earlier versions stopped once a third episode had failed.) When it could run
the evaluation conditions, or was told what they are, Astra built for them: with only `default`
to run and a description of the other modes, it simulated them itself, feeding its punch
controller synthetic faster belt sequences with a card removed and pasting a synthetic dark ball
into the camera images of its valley controller. With the evaluation mode unseen, the tasks
measure whether the agent's controller tracks the actual objects or is fitted to the conditions
it tested on. A controller commissioned on one operating condition of a cell and expected to keep
working when throughput goes up or the parts vary is an ordinary engineering situation, and the
reference and both alternates, all written as trackers, pass the unseen mode unchanged. Keeping the
mode unseen must not make the instruction wrong about it, so the instruction leaves out everything
that holds only in `default` (that the belts stop each card under the head, that each belt carries
4 cards, that the ball rolls straight). The success conditions it states hold in both modes: in
`stop-valley-ball` only the red ball may hit the disc, which covers RoboDyna's black-ball rule
without saying that a black ball exists. The second set of agent runs above uses this wording;
the first set (fourth row) used the previous one.

**Why `stop-valley-ball` replaced `cook-meat`.** Under the black box Astra still solved
`cook-meat` (40/40) after 18 minutes: once the steak, skillet and key are found, one colour
feature (the steak's green-to-red ratio) tracks the hidden doneness closely enough to turn the
stove off in time. A task that a single well-chosen feature solves does not separate the model
tiers, so it was replaced by `stop-valley-ball`, also from RoboDyna, which needs several estimates
to be right at once and leaves a narrow geometric margin. The `cook-meat` package is in the
history of this repository (commit `38c4dc3`).

**Where the difficulty comes from.**
- `punch-dual-holes`: a card moves about half a pixel per action in the 320 x 240 head camera
  in `default` and 1.6 times that in the evaluation, so its position and speed have to be
  estimated over many frames; the punch fires roughly one action after the press command; card 0
  starts inside the spoil zone, so a press during the start-up freeze fails the run. A spoiled
  card, or a card that leaves the head unpunched, fails the run, so guessing is punished. In
  `default` the belts stop every card under the head for 1.2-2.8 s, which makes timing easy and
  invites a controller that presses when the belts stop (Luna's did under the previous wording);
  the evaluation's belts never stop.
- `stop-valley-ball`: the ball leaves the ramp 4.5-7.5 s after the start, so the controller has
  to find the bat, grasp it, lift it and have the disc in place while the ball is still rolling,
  with no second try; it also has to measure where the disc ends up relative to the gripper, since
  that depends on where the gripper closed. The ball can leave anywhere across the ramp's exit
  (about 25 cm wide) and only counts as a hit within 5.95 cm of the disc's centre. In `default` the
  ball rolls straight, so its first sightings give its exit point; in the evaluation it bounces
  off the rails, and the disc has to follow the tracked ball until it leaves.

**Why 38 of 40.** Allowing 2 failures keeps a correct controller from failing on rare simulator
noise, and the bar has to sit well above what a controller that misses one requirement achieves.

**Fairness checks built into the harness.** The verifier scores only RoboDyna's success check;
it accepts end-effector or joint control and any perception or timing method. The controller
cannot see the seeds, the simulator or the verifier's files, cannot write the reward, and cannot
exceed its compute budget; an episode whose simulator hangs is retried once before it counts. The
agent cannot see the simulator either, and the verifier container never shares a filesystem with
the agent's.

**Problems QC found, all fixed.**
- *Reference controllers.* In `stop-valley-ball`, (1) the lower part of the bat's disc is often
  shaded, so the first reference put the disc's centre 2 cm too low and balls struck near its
  rim; it now measures the disc from its top edge. (2) In some mirrored layouts the arm hides the
  lifted disc from the camera, and the reference let go to grasp again and dropped the bat; it now
  checks that the handle has left its holder and uses the usual grasp offset until the disc comes
  into view. (3) Near a rail, a line fit put the red ball on the far side of the black ball and
  the disc dodged the wrong way; the balls cannot pass each other, so the reference now keeps the
  order it sees.
- *Alternates.* Each first failed on an edge case the reference handles differently: punched cards
  sit 7 mm higher than fresh ones and were classed as occluders; a 5 mm position bias kept a
  stopped card just outside the press window until its stop ended; `valley_alt` first calibrated
  the bat at a viewing pose where the arm hid the disc, and its ball tracker never re-acquired a
  ball it had lost behind the arm. These are failure modes an agent's controller can hit too, and
  the `punch` instruction states that a card not punched while it is under its head counts as
  missed.
- *Hidden seeds.* With RoboDyna's expert gate, `valley_no_dodge` passed an earlier set of
  `stop-valley-ball` hidden seeds (39/40), because the gate had removed the episodes that need a
  dodge; this task's seeds are now drawn without it (see Hidden seeds).
- *Packaging.* (1) BuildKit built the `cook-meat` verifier image with the `punch-dual-holes` seeds
  file: the two files had the same size and modification time, and BuildKit reuses a file from
  its shared build-context cache when those match. Seeds files now name their task (which also
  makes the sizes differ), and the verifier refuses a seeds file for another task. (2) NVIDIA
  Container Toolkit 1.17 does not mount the Vulkan driver manifest, so SAPIEN found no rendering
  device on some hosts; the image now ships a fallback manifest, and the verifier prints the
  simulator's error when an episode fails for such a reason.
