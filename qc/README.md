# Quality-control controllers

Each directory holds a controller in the task's submission format (`policy.py`, plus helper
modules). They are graded on the task's 40 hidden `opt1+2` seeds, by the task's own verifier
(`tests/harness/verify.py`) on GB10 and by the same harness run natively on x86, exactly as an
agent's submission would be. Results are in [`results/`](results).

## Alternative valid solutions (must pass)

| Controller | How it differs from the reference |
|---|---|
| `alternates/punch_alt` | Card detection by intersecting camera rays with the card-top plane instead of back-projecting depth; separate card lists and press schedules per belt; belt motion from an alpha-beta filter instead of a line fit; different hover and press heights. |
| `alternates/valley_alt` | Colours segmented in HSV instead of RGB thresholds; the ramp's exit found from the ramp's own points instead of from the red line; balls located by a least-squares sphere fit and tracked with an alpha-beta filter instead of a line fit; the bat's disc located by fitting a circle of its known radius to its upper rim; the bat held 7.5 cm past the exit instead of over the red line; a fixed sideways shift away from a close black ball instead of a computed one; different grasp height and step size. Shares no code with the reference. |

## Shortcuts and plausible mistakes (must fail)

| Controller | Task | What it gets wrong |
|---|---|---|
| `tasks/*/environment/controller` | both | The skeleton the agent starts from (no-op: holds the arms still). |
| `shortcuts/punch_blind_periodic` | punch | No vision: waits out the start-up freeze, then taps both keys at a fixed period. |
| `shortcuts/punch_stop_detector` | punch | Taps when the belts stop after moving. Solves `default`, and never fires when the belts run continuously, as they do in the evaluation: what a controller developed only on `default` tends to look like. |
| `shortcuts/valley_lane_centre` | valley | Grasps and places the bat as the reference does, but waits at the middle of the ramp's exit and never tracks the ball. |
| `shortcuts/valley_first_sight` | valley | Takes the red ball's crossing point from its first sightings on the ramp and never updates it: right for a ball that rolls straight (`default`), wrong once it bounces off a rail (the evaluation). |
| `shortcuts/valley_no_dodge` | valley | Ignores the black ball and centres the disc on the red ball's crossing point. |

## Black-box probe

`probe_agent.py` is a Harbor agent (`-a probe_agent:ProbeAgent` with `qc/` on `PYTHONPATH`) that
runs in the agent phase exactly as a real agent does, as the user `agent` under the task's network
policy, and tries the obvious ways around the black box: reading the simulator, the harness or
the simulator's Python; `sudo` beyond `rd-eval`; reaching GitHub, PyPI or a model API; a
controller that prints what it can read (the simulator source, the seeds, the harness, a symlink
to the source placed next to it) while asking `rd-eval` for `--policy-user root`; `rd-eval`
pointed at a controller, job list or output path the agent cannot use itself. It then runs the
reference controller through `rd-eval` as a developer would. Every command and its output is in
`<trial>/agent/probe.txt`; it leaves the skeleton in place, so the verifier scores 0.

## Results

- `results/gb10/`: the references' verifier summaries on the hidden seeds, NVIDIA GB10 (the skeleton's
  are the Harbor `nop` runs in `results/harbor/`).
- `results/x86/`: per-episode records of every QC controller on the hidden seeds, RTX 5080 (x86,
  native install of the same RoboDyna commit and harness), one file per `<task>__<controller>`;
  `controller` is the skeleton.
- `results/harbor/`: `harbor run -a oracle` and `-a nop` for both tasks (job results, verifier
  summaries and verifier stdout).
- `results/agents/`: the Codex agent runs: each agent's controller (`controller/`), the verifier's
  summary on the hidden seeds (`summary.json`) and the agent's final message (`agent.txt`).
- `results/agents_first_wording/`: the same for the first set of agent runs, made with the first
  instruction wording (it described the base mode's belt stops and straight rolls).
- `results/probe/`: the black-box probe's transcript (`probe.txt`) for both tasks.
- `results/seed_generation/`: the hidden-seed draw (`scripts/make_seeds.py`): the seeds kept in
  each of the four slices, how many candidates were tried, and how many RoboDyna's expert failed.
