# Quality-control controllers

Each directory holds a controller in the task's submission format (`policy.py`, plus helper
modules). They are graded by the task's own verifier (`tests/harness/verify.py`) on the task's
hidden seeds, exactly as an agent's submission would be. Results are in [`results/`](results).

## Alternative valid solutions (must pass)

| Controller | How it differs from the reference |
|---|---|
| `alternates/punch_alt` | Card detection by intersecting camera rays with the card-top plane instead of back-projecting depth; separate card lists and press schedules per belt; belt motion from an alpha-beta filter instead of a line fit; different hover and press heights. |
| `alternates/cook_alt` | Doneness read from the G/R colour ratio with a fixed calibration and a fixed stop threshold, instead of G-R with a fitted doneness-vs-time line and one-step look-ahead; different transit, grasp, place and key heights. Reuses the reference module for scene perception and the pick-and-place sequence. |

## Shortcuts and plausible mistakes (must fail)

| Controller | Task | What it gets wrong |
|---|---|---|
| `tasks/*/environment/controller` | both | The skeleton the agent starts from (no-op: holds the arms still). |
| `shortcuts/punch_blind_periodic` | punch | No vision: waits out the start-up freeze, then taps both keys at a fixed period. |
| `shortcuts/punch_stop_detector` | punch | Taps when the belts stop after moving. Solves `default`, most of `opt1`, and never fires in the continuous modes: what a controller developed only on `default` tends to look like. |
| `shortcuts/cook_blind_timer` | cook | Full manipulation, but turns the stove off after a fixed heating time (the best fixed time over the rate and band randomisation) instead of reading doneness. |
| `shortcuts/cook_latch_only` | cook | Treats every key as latching; wrong for the hold-to-cook modes. |
| `shortcuts/cook_single_station` | cook | Cooks only the first steak it finds; wrong for the two-station modes. |

Shortcuts are graded with `VERIFY_FULL=1`, which runs all 40 episodes instead of stopping once the
reward is settled, so their full success rate is visible.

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

## Analysis scripts

- `cook_params.py` prints each seed's cook rate (`cook_steps`, physics steps from raw to doneness 1)
  and target band, from the simulator's episode setup. Its output for the hidden seeds is
  `results/cook_hidden_params.jsonl`.
- `fixed_time_bound.py` uses that file to compute the most hidden `cook-meat` episodes any fixed
  heating time can solve (36 of 40), and how often the best fixed time would pass a fresh
  evaluation.

## Results

- `results/gb10/`: verifier summaries (`summary.json`) on the hidden seeds, NVIDIA GB10.
- `results/harbor/`: `harbor run -a oracle` and `-a nop` for both tasks (job results, verifier
  summaries and verifier stdout).
- `results/probe/`: the black-box probe's transcript (`probe.txt`) for both tasks.
- `results/x86/`: per-episode records for the references and alternates on an RTX 5080 (x86,
  native install of the same RoboDyna commit and harness), seeds 100-109 in every mode.
- `results/seed_generation/`: the hidden-seed draw (`scripts/make_seeds.py`): the seeds kept for
  each mode, how many candidates were tried, and how many RoboDyna's expert failed.
