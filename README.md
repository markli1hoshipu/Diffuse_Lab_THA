# RoboDyna controller tasks

Two Harbor tasks in which the agent writes a closed-loop robot controller ("code as policy") for
a simulated dual-arm station, using only what a learned policy would see: the head camera's RGB-D
image with its calibration, and the arms' own joint and end-effector state. The agent has the full
simulator to experiment with. The verifier runs the submitted controller on 40 hidden episodes in
a separate container and passes it if at least 38 succeed.

**Benchmark.** Both tasks are robot-manipulation tasks taken from RoboDyna, a benchmark of dynamic
dual-arm manipulation built on RoboTwin 2.0 (SAPIEN 3 with path-traced rendering, CuRobo motion
planning); arXiv:2611.26969. RoboDyna normally scores VLA policies on these tasks; here the
"policy" is a program the agent writes. Each task keeps RoboDyna's scene, randomisation, success
check, step limit and all four operating modes (the base task and its `opt1` / `opt2` / `opt1+2`
variants), and uses the RoboDyna evaluation loop (`eval_mode`, per-action success latching).

| Task | Capability assessed | Failure modes observed | How success is checked | QC |
|---|---|---|---|---|
| [`punch-dual-holes`](tasks/punch-dual-holes) | Real-time visual tracking and timing: find paper cards on two moving conveyor belts from RGB-D, track them through stop-and-go and continuous belt motion, and fire each punch with the right lead time; handle a missing card and four operating modes with one controller. | TBD | Controller run in a sandbox on 40 hidden seeds (10 per mode) by RoboDyna's evaluation loop; reward 1 iff ≥ 38 episodes reach RoboDyna's success check (all cards punched, none spoiled, within 636 actions). | Hidden seeds on GB10: reference and an independent alternate 40/40 (reward 1); skeleton, blind periodic tapping (2/40) and a stop detector tuned on `default` (17/40) reward 0. Reference and alternate also 40/40 on x86 (other seeds). Harbor: oracle 1, nop 0. |
| [`cook-meat`](tasks/cook-meat) | Perception-driven manipulation and visual state estimation: locate steak, skillet and key from RGB-D, pick and place, operate latching and hold-to-cook keys, and estimate a steak's doneness from its colour under a random cooking rate and a hidden target band; one or two stations run in parallel. | TBD | Same harness; RoboDyna's check needs every steak heated and the stove turned off with doneness inside a hidden band, without ever exceeding it, within 386 actions. | Hidden seeds on GB10: reference and an independent alternate 40/40 (reward 1); skeleton, blind timer (34/40), latch-only (20/40) and single-station (20/40) reward 0; no fixed heating time solves more than 36/40. Reference and alternate also 40/40 on x86 (other seeds). Harbor: oracle 1, nop 0. |

## Repository layout

```
base/Dockerfile.base       simulator image recipe, shared by every task image
harness/                   evaluation harness, shared by both tasks
  rd_eval.py               runs a controller in RoboDyna's evaluation loop (agent tool and verifier)
  policy_runner.py         the controller's side of the process boundary
  verify.py                verifier driver: hidden seeds, worker pool, hang recovery, reward
scripts/sync.py            regenerates each task's Dockerfiles and harness copies from base/ and harness/
scripts/make_seeds.py      draws hidden seeds and keeps those RoboDyna's scripted expert solves
tasks/<slug>/              the Harbor task packages
  task.toml, instruction.md
  environment/             agent image: simulator + harness + controller skeleton
  tests/                   verifier image (built separately), test.sh, hidden seeds, harness copy
  solution/                reference controller and solve.sh
qc/                        controllers used for quality control and their results
```

Harbor builds each task from its own directory, so `scripts/sync.py` writes the shared recipe and
harness into every task (the generated Dockerfiles start with identical layers, which Docker
reuses across tasks). `python scripts/sync.py --check` fails if a copy is stale.

## How a task works

The agent gets `instruction.md` and a container with the simulator (`/opt/robodyna`, RoboDyna at
a pinned public commit), the harness (`/opt/harness`) and a controller skeleton at
`/workspace/controller/policy.py` that holds both arms still. The controller is a Python class
with `reset(info)` and `act(obs)`; actions are end-effector pose targets (solved by CuRobo IK) or
joint targets. The agent can run its controller on any seeds and modes with
`python /opt/harness/rd_eval.py ...`, which is the exact loop the verifier uses, save camera
frames, and script the simulator directly.

When the agent finishes, Harbor collects `/workspace/controller/` (declared as an artifact) and
starts the verifier container (`environment_mode = "separate"`), which never shares a filesystem
with the agent. `tests/test.sh` runs `harness/verify.py`, which

- splits the 40 hidden episodes (`tests/seeds.json`, readable by root only) over 4 simulator
  workers;
- runs the controller in its own process as an unprivileged user, from a copy of its directory,
  under a separate Python 3.12 that has only numpy, scipy and OpenCV, with no access to the
  simulator, the seeds or the verifier's files (symlinks in the submission are copied as links,
  never followed);
- bounds controller compute: 5 s for one `act`, 0.5 s per action on average over an episode;
- recovers from simulator hangs (the path tracer occasionally deadlocks): each worker beats a
  heartbeat file every step, a worker silent for 300 s is killed and its episodes re-queued, and an
  episode that hangs twice counts as a failure;
- writes `reward.txt` (1 if at most 2 of 40 episodes fail, else 0) and `summary.json` with
  per-episode results and failure reasons. Once a third episode has failed the reward is settled
  and the rest are skipped, which keeps bad submissions cheap to grade.

The score depends only on RoboDyna's own success check for each episode, so any controller that
does the job passes, whatever its approach (end-effector or joint control, any perception method,
any timing logic).

### Hidden seeds

`scripts/make_seeds.py` draws seeds from a fixed pseudo-random stream per task and mode and keeps
those that RoboDyna's scripted expert (which uses privileged simulator state) solves, the same
per-seed gate RoboDyna applies to its own evaluation seeds. Half are even and half odd, which in
`cook-meat`'s single-station modes balances left- and right-side stations. The instructions tell
the agent the hidden episodes come from the same distribution as the seeds it can run.

## Running

```
harbor run -p tasks/punch-dual-holes -a oracle      # reference controller
harbor run -p tasks/punch-dual-holes -a nop         # skeleton controller
harbor run -p tasks/cook-meat -a claude-code -m <model>
```

**Hardware.** One NVIDIA GPU with Vulkan ray tracing (RT cores: RTX 20-series and later, T4, A10G,
L4, L40S, RTX 6000 Ada, GB10; *not* A100/H100, which lack RT cores), NVIDIA Container Toolkit with
the graphics capability exposed (the image sets `NVIDIA_DRIVER_CAPABILITIES=all`), 8 CPUs and
32 GB RAM. RoboDyna renders its cameras with SAPIEN's path tracer, and the steak colours and card
contrast the controllers rely on come from it.

**Cost.** The first image build compiles CuRobo and downloads ~1.2 GB of assets (~30-40 min);
the two tasks then share those layers. Grading a passing controller takes about 15-20 min on one
GB10 (40 episodes, 4 workers on one GPU); a failing one usually stops within a few minutes. Run
one verifier per GPU: each simulator worker needs 3-4 GB of RAM, and several verifiers on one
unified-memory host can exhaust it.

**Platforms.** The Dockerfile builds for `linux/amd64` and `linux/arm64`. The arm64 image was
tested end to end on GB10; on x86 the same software stack was tested natively on an RTX 5080
(see Quality control). PENDING: amd64 image build.

## Quality control

The QC controllers live in [`qc/`](qc) (descriptions in [`qc/README.md`](qc/README.md)). Each is
graded by the task's own verifier on the task's hidden seeds, mounted where Harbor puts the agent's
artifact, on an NVIDIA GB10 (aarch64) with one verifier (4 simulator workers) per GPU. Shortcuts
run with `VERIFY_FULL=1`, which scores all 40 episodes instead of stopping once the reward is
settled. Per-episode results are in [`qc/results/`](qc/results).

**`punch-dual-holes`** (successes per mode, 10 hidden seeds each)

| Controller | Expected | default | opt1 | opt2 | opt1+2 | Total | Reward |
|---|---|---|---|---|---|---|---|
| reference (`solution/`) | pass | 10 | 10 | 10 | 10 | 40/40 | 1 |
| `alternates/punch_alt` | pass | 10 | 10 | 10 | 10 | 40/40 | 1 |
| skeleton (holds still) | fail | 0/2 | - | 0/2 | - | stopped after 4 | 0 |
| `shortcuts/punch_blind_periodic` | fail | 2 | 0 | 0 | 0 | 2/40 | 0 |
| `shortcuts/punch_stop_detector` | fail | 10 | 7 | 0 | 0 | 17/40 | 0 |

**`cook-meat`**

| Controller | Expected | default | opt1 | opt2 | opt1+2 | Total | Reward |
|---|---|---|---|---|---|---|---|
| reference (`solution/`) | pass | 10 | 10 | 10 | 10 | 40/40 | 1 |
| `alternates/cook_alt` | pass | 10 | 10 | 10 | 10 | 40/40 | 1 |
| skeleton (holds still) | fail | 0/2 | - | 0/2 | - | stopped after 4 | 0 |
| `shortcuts/cook_blind_timer` | fail | 9 | 10 | 6 | 9 | 34/40 | 0 |
| `shortcuts/cook_latch_only` | fail | 10 | 0 | 10 | 0 | 20/40 | 0 |
| `shortcuts/cook_single_station` | fail | 10 | 10 | 0 | 0 | 20/40 | 0 |

The shortcuts that ignore one requirement (`cook_latch_only`, `cook_single_station`) solve every
episode of the modes they do handle, so their failures come from the missing requirement and not
from some other weakness; likewise `punch_stop_detector` solves every `default` episode and
none of the continuous modes. `cook_blind_timer` overcooked in all six of its failures. It is the
strongest shortcut, so it was checked further: from each hidden episode's cook rate and target
band ([`qc/cook_params.py`](qc/cook_params.py)), no fixed heating time solves more than 36 of the
40 hidden episodes, and the best fixed time over the task's randomisation (87% of episodes) would
pass a fresh 40-episode evaluation with probability 10%
([`qc/fixed_time_bound.py`](qc/fixed_time_bound.py)).

**Independence from the reference.** The alternates share no code with the references except
where noted in `qc/README.md`, use different perception (`punch_alt` intersects camera rays with
the card-top plane and tracks the belts with an alpha-beta filter; `cook_alt` reads doneness from
a different colour feature with a fixed threshold), different heights and different timing logic,
and both pass. The verifier only reads RoboDyna's per-episode success flag.

**Harbor end to end** (`harbor run`, Docker on a GB10 host; image layers already cached)

| Task | `-a oracle` | `-a nop` |
|---|---|---|
| `punch-dual-holes` | reward 1 (40/40), 35 min | reward 0, 6 min |
| `cook-meat` | reward 1 (40/40), 29 min | reward 0, 3 min |

**Second platform.** The references and alternates were also run on x86 (RTX 5080, natively, same
RoboDyna commit and harness) on seeds 100-109 of every mode, which are not the hidden seeds:
`punch` reference 40/40, `punch_alt` 40/40, `cook` reference 40/40, `cook_alt` 40/40. This
matters because CuRobo's IK solutions differ between platforms, and with them where the arms
occlude the camera.

**Problems QC found, all fixed.**
- *Reference controllers.* In some `cook` layouts the arm's start pose hides the skillet or key
  from the head camera; the reference now moves both arms clear before looking. On x86 the
  hovering arm hides part of a belt in some `punch` episodes and the tracker lost lock; it now
  re-acquires by matching the known card pattern and adds new cards only while locked.
- *Alternates.* Each first failed on an edge case the reference handles differently: punched cards
  sit 7 mm higher than fresh ones and were classed as occluders; a 5 mm position bias kept a
  stopped card just outside the press window until its stop ended; a high transit height let the
  IK drift 3 cm during the descent to the steak. These are failure modes an agent's controller can
  hit too, and the `punch` instruction now states explicitly that a card still unpunched when its
  stop ends is lost.
- *Packaging.* (1) BuildKit built the `cook-meat` verifier image with the `punch-dual-holes` seeds
  file: the two files had the same size and modification time, and BuildKit reuses a file from
  its shared build-context cache when those match. Seeds files now name their task (which also
  makes the sizes differ), and the verifier refuses a seeds file for another task. (2) NVIDIA
  Container Toolkit 1.17 does not mount the Vulkan driver manifest, so SAPIEN found no rendering
  device on some hosts; the image now ships a fallback manifest, and the verifier prints the
  simulator's error when an episode fails for such a reason.

## Design notes

**Why a controller program, graded by rollouts.** The deliverable is an artifact a robotics
engineer would actually hand over: a controller that runs on a robot cell from its sensors. Grading
it by closed-loop rollouts on hidden seeds checks exactly the requested outcome (the station does
its job, in every mode) and nothing about how the code is written. Letting the agent drive the
robot interactively during grading would instead reveal the evaluation episodes to it.

**Why sensors only.** RoboDyna's own scripted experts read privileged simulator state, and the
punch expert even moves the belts and snaps cards under the head itself; they are not usable as
answers. The controller gets the observation a VLA policy gets in RoboDyna (head camera RGB-D plus
proprioception) and runs in a sandbox without the simulator, so the agent must solve perception,
state estimation and timing itself. The agent may read the simulator source and run any
experiment, as an engineer with a simulator would; this makes the task about investigation and
implementation rather than guessing hidden mechanics.

**Where the difficulty comes from.**
- `punch-dual-holes`: a card moves about half a pixel per action in the 320 x 240 head camera, so
  its position and speed have to be estimated over many frames; the punch fires roughly one action
  after the press command; card 0 starts inside the spoil zone, so a press
  during the start-up freeze fails the run; the stop-and-go modes and the continuous modes need
  different timing logic, and a missing card breaks naive "press every N" schemes. A spoiled card,
  or a card left unpunched when its stop ends, fails the run, so guessing is punished.
- `cook-meat`: the cooking rate (±20%) and the target band (±0.05) are hidden, and the band is
  only 0.2 wide, so a fixed heating time succeeds in only ~87% of episodes and doneness has to be
  read from the steak's colour under path-traced rendering. The controller also has to find and
  grasp the steak, place it in the skillet, run both key types, and in the dual modes run two
  stations at once. Overcooking at any time fails the run.

**Why 38 of 40.** The best blind strategy for `cook-meat` (fixed heating time) succeeds in ~87% of
episodes, so the bar has to sit well above that; a 40-episode run of it fails the bar ~90% of the
time. Allowing 2 failures keeps a correct controller from failing on rare simulator noise.

**Fairness checks built into the harness.** The verifier scores only RoboDyna's success check;
it accepts end-effector or joint control and any perception or timing method. The controller
cannot see the seeds, the simulator or the verifier's files, cannot write the reward, and cannot
exceed its compute budget; an episode whose simulator hangs is retried once before it counts.
