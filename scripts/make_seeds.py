"""Draw hidden evaluation seeds for one task and scenario.

By default only seeds RoboDyna's scripted expert solves are kept (the same per-seed gate RoboDyna
applies to its own evaluation seeds). With --no-gate every candidate is kept in stream order and
the expert's outcome is only recorded: stop_valley_ball's expert centres the bat on the red ball
and ignores the black one, so the gate would drop exactly the episodes in which the black ball
leaves the ramp close to the red one.

Run inside the task image, from /opt/robodyna:
    python make_seeds.py --task stop_valley_ball --scenario opt1 --n 10 --out /out/stop_valley_ball_opt1.json

Candidates come from a fixed pseudo-random stream per (task, scenario), so the result is
reproducible. --part i/k takes every k-th candidate starting at the i-th, so k processes can each
draw n seeds from disjoint slices of the stream (the hidden opt1+2 seeds: 4 parts of 10). The kept
seeds are split evenly between two groups: in stop_valley_ball the layout is mirrored in about half
the episodes (ramp exit and bat on the left, worked by the left arm), and half the kept seeds of
each mode are mirrored; for other tasks the groups are even and odd seeds.
"""
import argparse
import importlib.util
import json
import os
import random
import sys
import time
import traceback

sys.path.insert(0, os.getcwd())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--max-candidates", type=int, default=40)
    ap.add_argument("--stream", default="v1")
    ap.add_argument("--no-gate", action="store_true", help="keep seeds the expert fails")
    ap.add_argument("--part", default="0/1", help="i/k: use only candidates i, i+k, i+2k, ...")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rng = random.Random(f"{a.task}/{a.scenario}/{a.stream}")
    candidates = []
    while len(candidates) < a.max_candidates:
        s = rng.randrange(1_000_000, 10_000_000)
        if s not in candidates:
            candidates.append(s)
    i, k = map(int, a.part.split("/"))
    candidates = candidates[i::k]

    spec = importlib.util.spec_from_file_location("collect_data", "script/collect_data.py")
    cd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cd)

    kept = {0: [], 1: []}
    quota = {0: a.n - a.n // 2, 1: a.n // 2}
    tried = []

    def run(TASK_ENV, args):
        args = dict(args, save_data=False, collect_data=False, eval_video_log=False)
        for s in candidates:
            if sum(len(v) for v in kept.values()) >= a.n:
                break
            t0 = time.time()
            ok, err, g = False, None, s % 2
            try:
                TASK_ENV.setup_demo(now_ep_num=0, seed=s, is_test=True, **args)
                if a.task == "stop_valley_ball":
                    g = int(bool(TASK_ENV.mirrored))
                if len(kept[g]) >= quota[g]:
                    TASK_ENV.close_env(clear_cache=True)
                    continue
                TASK_ENV.play_once()
                ok = bool(TASK_ENV.plan_success and TASK_ENV.check_success())
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            try:
                TASK_ENV.close_env(clear_cache=True)
            except Exception:  # noqa: BLE001
                pass
            tried.append(dict(seed=s, group=g, expert_success=ok, sec=round(time.time() - t0, 1), error=err))
            print("CANDIDATE " + json.dumps(tried[-1]), flush=True)
            if ok or (a.no_gate and err is None):
                kept[g].append(s)

    cd.run = run
    cd.main(task_name=a.task, task_config="demo_dynamic", scenario=a.scenario, production=True)

    seeds = sorted(kept[0] + kept[1])
    out = dict(task=a.task, scenario=a.scenario, gate=not a.no_gate, part=a.part, seeds=seeds, tried=tried)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("SEEDS " + json.dumps(dict(task=a.task, scenario=a.scenario, gate=not a.no_gate, part=a.part, seeds=seeds,
                                     tried=len(tried), expert_failures=sum(not t["expert_success"] for t in tried))))
    if len(seeds) < a.n:
        sys.exit(f"only {len(seeds)} of {a.n} seeds kept")


if __name__ == "__main__":
    main()
