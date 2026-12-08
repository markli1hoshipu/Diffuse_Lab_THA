"""Draw hidden evaluation seeds for one task and scenario and keep those RoboDyna's scripted expert
solves (the same per-seed gate RoboDyna applies to its own evaluation seeds).

Run inside the task image, from /opt/robodyna:
    python make_seeds.py --task cook_meat --scenario opt1 --n 10 --out /out/cook_meat_opt1.json

Candidates come from a fixed pseudo-random stream per (task, scenario), so the result is
reproducible. Half the kept seeds are even and half odd: in the single-station cook modes the
parity of the seed decides which side of the table the station is on.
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
    ap.add_argument("--max-candidates", type=int, default=30)
    ap.add_argument("--stream", default="v1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rng = random.Random(f"{a.task}/{a.scenario}/{a.stream}")
    candidates = []
    while len(candidates) < a.max_candidates:
        s = rng.randrange(1_000_000, 10_000_000)
        if s not in candidates:
            candidates.append(s)

    spec = importlib.util.spec_from_file_location("collect_data", "script/collect_data.py")
    cd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cd)

    kept = {0: [], 1: []}
    tried = []

    def run(TASK_ENV, args):
        args = dict(args, save_data=False, collect_data=False, eval_video_log=False)
        for s in candidates:
            if len(kept[s % 2]) >= a.n // 2 + (a.n % 2 if s % 2 == 0 else 0):
                continue
            if sum(len(v) for v in kept.values()) >= a.n:
                break
            t0 = time.time()
            ok, err = False, None
            try:
                TASK_ENV.setup_demo(now_ep_num=0, seed=s, is_test=True, **args)
                TASK_ENV.play_once()
                ok = bool(TASK_ENV.plan_success and TASK_ENV.check_success())
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            try:
                TASK_ENV.close_env(clear_cache=True)
            except Exception:  # noqa: BLE001
                pass
            tried.append(dict(seed=s, expert_success=ok, sec=round(time.time() - t0, 1), error=err))
            print("CANDIDATE " + json.dumps(tried[-1]), flush=True)
            if ok:
                kept[s % 2].append(s)

    cd.run = run
    cd.main(task_name=a.task, task_config="demo_dynamic", scenario=a.scenario, production=True)

    seeds = sorted(kept[0] + kept[1])
    out = dict(task=a.task, scenario=a.scenario, seeds=seeds, tried=tried)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("SEEDS " + json.dumps(dict(task=a.task, scenario=a.scenario, seeds=seeds,
                                     tried=len(tried), expert_failures=sum(not t["expert_success"] for t in tried))))
    if len(seeds) < a.n:
        sys.exit(f"only {len(seeds)} of {a.n} seeds passed the expert")


if __name__ == "__main__":
    main()
