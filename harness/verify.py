#!/usr/bin/env python
"""Verifier driver: run the submitted controller on hidden episodes and write the reward.

Episodes are split across worker processes (rd_eval.py --jobs), each owning one simulator. Each
worker touches a heartbeat file at every simulation step; one that stops beating (the path-tracing
renderer can deadlock) is killed and its unfinished episodes are re-queued, and an episode that
hangs twice is scored as a failure. Seeds are passed in
root-only files, never on a command line the controller process could read.

Reward is 1 when the number of failed episodes is at most `max_failures` from the seeds file. Once
more episodes than that have failed the reward is settled, and the remaining episodes are skipped
unless VERIFY_FULL=1 (used for QC, to measure a controller's full success rate).
"""
import argparse
import collections
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_PYTHON = os.environ.get("SIM_PYTHON", "/opt/venv/bin/python")
# No heartbeat for this long means a hang: one step is at most a 5 s act() call plus simulation,
# and setting up an episode (scene load, planner warm-up) takes well under a minute.
STALL_S = float(os.environ.get("VERIFY_STALL_S", "300"))
MAX_ATTEMPTS = 2
FULL = os.environ.get("VERIFY_FULL", "0") == "1"


def write_reward(out_dir, reward, summary):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "reward.txt"), "w") as f:
        f.write(f"{reward}\n")
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", default="/logs/verifier")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("VERIFY_WORKERS", "4")))
    ap.add_argument("--policy-user", default="policy")
    a = ap.parse_args()

    with open(a.seeds) as f:
        spec = json.load(f)
    if spec.get("task") != a.task:   # guards against a seeds file from the other task's image
        sys.exit(f"seeds file {a.seeds} is for task {spec.get('task')!r}, not {a.task!r}")
    scenarios = spec["scenarios"]
    max_failures = int(spec["max_failures"])
    jobs = [(sc, int(sd)) for sc, seeds in scenarios.items() for sd in seeds]
    # interleave scenarios, so each worker sees every mode early
    order = sorted(range(len(jobs)), key=lambda i: (
        list(scenarios[jobs[i][0]]).index(jobs[i][1]), list(scenarios).index(jobs[i][0])))
    queue = [jobs[i] for i in order]
    summary = {"task": a.task, "episodes": len(jobs), "max_failures": max_failures}

    if not os.path.isfile(a.policy):
        summary["error"] = f"no controller at {a.policy}"
        print(summary["error"], flush=True)
        write_reward(a.out, 0, summary)
        return

    work = tempfile.mkdtemp(prefix="verify_")
    os.chmod(work, 0o700)
    logs_dir = os.path.join(a.out, "worker_logs")
    os.makedirs(logs_dir, exist_ok=True)
    pending = collections.deque(queue)
    attempts = collections.Counter()
    results = {}
    active = []
    n_spawned = 0
    t_start = time.time()

    def spawn(chunk):
        nonlocal n_spawned
        n_spawned += 1
        wid = n_spawned
        jobs_file = os.path.join(work, f"jobs_{wid}.json")
        jsonl = os.path.join(work, f"out_{wid}.jsonl")
        with open(jobs_file, "w") as f:
            json.dump(chunk, f)
        log = open(os.path.join(logs_dir, f"worker_{wid}.log"), "wb")
        beat = os.path.join(work, f"beat_{wid}")
        open(beat, "w").close()
        cmd = [SIM_PYTHON, os.path.join(HERE, "rd_eval.py"), "--task", a.task, "--policy", a.policy,
               "--jobs", jobs_file, "--jsonl", jsonl,
               "--policy-log", os.path.join(logs_dir, f"policy_{wid}.log")]
        if a.policy_user:
            cmd += ["--policy-user", a.policy_user]
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                env=dict(os.environ, RD_HEARTBEAT=beat))
        active.append({"id": wid, "proc": proc, "chunk": list(chunk), "jsonl": jsonl, "seen": 0,
                       "beat": beat, "log": log})
        print(f"[verify] worker {wid}: {len(chunk)} episodes", flush=True)

    def harvest(w):
        if not os.path.exists(w["jsonl"]):
            return
        with open(w["jsonl"]) as f:
            text = f.read()
        lines = text.splitlines()
        if text and not text.endswith("\n"):
            lines = lines[:-1]          # a record still being written
        for line in lines[w["seen"]:]:
            if not line.strip():
                continue
            rec = json.loads(line)
            key = (rec["scenario"], int(rec["seed"]))
            results[key] = rec
            print(f"[verify] {rec['scenario']:>7} seed {rec['seed']}: "
                  f"{'ok' if rec['success'] else 'FAIL (' + str(rec.get('fail_reason')) + ')'} "
                  f"steps={rec.get('steps')} wall={rec.get('wall_s')}s", flush=True)
            if rec.get("fail_reason") == "harness_error":   # simulator or GPU problem, not the controller
                print(f"[verify]         simulator error: {str(rec.get('policy_error'))[:300]}", flush=True)
        w["seen"] = len(lines)

    def retire(w, hung, requeue=True):
        try:
            os.killpg(w["proc"].pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        w["proc"].wait()
        w["log"].close()
        harvest(w)
        left = [j for j in w["chunk"] if tuple(j) not in results]
        if left and requeue:
            stuck = tuple(left[0])
            attempts[stuck] += 1
            if attempts[stuck] >= MAX_ATTEMPTS:
                results[stuck] = {"scenario": stuck[0], "seed": stuck[1], "success": False,
                                  "fail_reason": "harness_hang" if hung else "harness_crash"}
                print(f"[verify] {stuck} failed twice in the harness; scored as a failure", flush=True)
                left = left[1:]
            pending.extendleft(reversed(left))
        active.remove(w)

    def n_failed():
        return sum(not r["success"] for r in results.values())

    # Even split of the interleaved queue, so every worker covers every mode; re-queued work goes to
    # the front and is spread over new workers as slots free up.
    per = max(1, -(-len(pending) // max(1, a.workers)))
    stopped_early = False
    while pending or active:
        if not FULL and n_failed() > max_failures:
            stopped_early = True
            for w in list(active):
                retire(w, hung=False, requeue=False)
            break
        while pending and len(active) < a.workers:
            chunk = [pending.popleft() for _ in range(min(per, len(pending)))]
            spawn(chunk)
        time.sleep(2.0)
        for w in list(active):
            harvest(w)
            if w["proc"].poll() is not None:
                retire(w, hung=False)
            elif time.time() - os.path.getmtime(w["beat"]) > STALL_S:
                print(f"[verify] worker {w['id']} made no progress for {STALL_S:.0f}s; restarting", flush=True)
                retire(w, hung=True)
        per = max(1, -(-len(pending) // max(1, a.workers))) if pending else per

    shutil.rmtree(work, ignore_errors=True)
    by_sc = collections.OrderedDict()
    for sc, seeds in scenarios.items():
        recs = [results[(sc, int(sd))] for sd in seeds if (sc, int(sd)) in results]
        by_sc[sc] = {"episodes": len(recs), "successes": sum(bool(r["success"]) for r in recs)}
    n_ok = sum(v["successes"] for v in by_sc.values())
    failures = n_failed()
    reward = 1 if (failures <= max_failures and len(results) == len(jobs)) else 0
    reasons = collections.Counter(str(r.get("fail_reason")) for r in results.values() if not r["success"])
    summary.update({"episodes_run": len(results), "successes": n_ok, "failures": failures,
                    "reward": reward, "stopped_early": stopped_early, "by_scenario": by_sc,
                    "fail_reasons": dict(reasons), "wall_s": round(time.time() - t_start, 1),
                    "results": [results[(sc, int(sd))] for sc, sd in jobs if (sc, int(sd)) in results]})
    for sc, v in by_sc.items():
        print(f"[verify] {sc:>7}: {v['successes']}/{v['episodes']}", flush=True)
    print(f"[verify] {n_ok}/{len(results)} episodes run succeeded ({len(jobs)} scheduled), failures {failures} "
          f"(allowed {max_failures}){' - stopped early' if stopped_early else ''} -> reward {reward}", flush=True)
    write_reward(a.out, reward, summary)


if __name__ == "__main__":
    sys.exit(main())
