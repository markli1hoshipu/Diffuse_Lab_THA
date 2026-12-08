#!/usr/bin/env python
"""Evaluate a code-as-policy controller on a RoboDyna task under the benchmark's policy protocol.

This is the same expert-free rollout that RoboDyna uses for VLA policies (script/eval_policy.py):
the scene evolves on its own and the controller acts only through `take_action`, one action per
policy step (15 physics steps), up to the task's step limit in task_config/eval_step_limits.yml.
The synchronous ("frozen") protocol is used: the world is held still while the controller computes.

The simulator runs in this process. The controller runs in a separate process (policy_runner.py)
that only receives observations and returns actions as JSON.

Usage:
  python rd_eval.py --task punch_dual_holes --scenario default --seeds 0-4 --policy my_policy.py
  options: --out results.json  --frames-dir DIR (save head-camera frames)  --frame-every N
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import pickle
import pwd
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import traceback

ROBODYNA = os.environ.get("ROBODYNA_ROOT", "/opt/robodyna")
HERE = os.path.dirname(os.path.abspath(__file__))
ORIG_CWD = os.getcwd()
os.chdir(ROBODYNA)
for p in (os.path.join(ROBODYNA, "script", "bench_script"), os.path.join(ROBODYNA, "script"), ROBODYNA):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import yaml  # noqa: E402

TASKS = ("punch_dual_holes", "cook_meat")
SCENARIOS = ("default", "opt1", "opt2", "opt1+2")
CAMERAS = ("head_camera",)
ACTION_DIMS = {"ee": 16, "qpos": 14}
POLICY_PYTHON = os.environ.get("POLICY_PYTHON", "/opt/policy-venv/bin/python")
RESET_TIMEOUT_S = 60.0        # Policy() construction + reset()
STEP_TIMEOUT_S = 5.0          # one act() call
POLICY_MEAN_S = 0.5           # act() time budget per episode = POLICY_MEAN_S * step limit
EPISODE_WALL_S = 1800.0
HEARTBEAT = os.environ.get("RD_HEARTBEAT")   # file touched at every step; the verifier's hang check


def beat():
    if HEARTBEAT:
        with open(HEARTBEAT, "a"):
            os.utime(HEARTBEAT, None)


# ----------------------------------------------------------------------------- policy process
class PolicyProcess:
    def __init__(self, policy_path: str, user: str | None, log_path: str | None):
        self.workdir = tempfile.mkdtemp(prefix="policy_")
        shutil.copy(os.path.join(HERE, "policy_runner.py"), self.workdir)
        policy_dir = os.path.dirname(os.path.abspath(policy_path))
        # The policy may ship helper modules next to it; copy its directory. Symlinks are copied as
        # links, never followed: the copy runs as root, and following a link would hand the
        # unprivileged policy a readable copy of whatever it points at.
        dst = os.path.join(self.workdir, "policy")
        shutil.copytree(policy_dir, dst, symlinks=True, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
        entry = os.path.join(dst, os.path.basename(policy_path))
        kwargs = {}
        if user and os.geteuid() == 0:
            pw = pwd.getpwnam(user)
            for root, dirs, files in os.walk(self.workdir):
                os.chown(root, pw.pw_uid, pw.pw_gid)
                for f in dirs + files:
                    os.chown(os.path.join(root, f), pw.pw_uid, pw.pw_gid, follow_symlinks=False)
            kwargs = dict(user=pw.pw_uid, group=pw.pw_gid, extra_groups=[])
        self.log = open(log_path, "ab") if log_path else subprocess.DEVNULL
        env = {"PATH": "/usr/bin:/bin", "HOME": self.workdir, "OMP_NUM_THREADS": "4",
               "OPENBLAS_NUM_THREADS": "4", "MPLCONFIGDIR": self.workdir}
        self.proc = subprocess.Popen(
            [POLICY_PYTHON, "-I", os.path.join(self.workdir, "policy_runner.py"), entry],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            cwd=self.workdir, env=env, start_new_session=True, **kwargs)

    def _recv(self, timeout):
        fd = self.proc.stdout.fileno()
        deadline = time.time() + timeout
        buf = b""
        need = 4
        header = None
        while True:
            left = deadline - time.time()
            if left <= 0:
                raise TimeoutError(f"policy did not answer within {timeout:.0f} s")
            r, _, _ = select.select([fd], [], [], left)
            if not r:
                continue
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                raise RuntimeError("policy process exited")
            buf += chunk
            if header is None and len(buf) >= 4:
                (need,) = struct.unpack(">I", buf[:4])
                header = need
                buf = buf[4:]
            if header is not None and len(buf) >= header:
                return json.loads(buf[:header].decode("utf-8"))

    def request(self, msg, timeout):
        data = pickle.dumps(msg, protocol=4)
        self.proc.stdin.write(struct.pack(">I", len(data)) + data)
        self.proc.stdin.flush()
        return self._recv(timeout)

    def close(self):
        try:
            data = pickle.dumps({"type": "close"})
            self.proc.stdin.write(struct.pack(">I", len(data)) + data)
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            pass
        try:  # the controller's process group, including anything it started
            os.killpg(self.proc.pid, 9)
        except (ProcessLookupError, PermissionError):
            pass
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        shutil.rmtree(self.workdir, ignore_errors=True)


# ----------------------------------------------------------------------------- env setup
def _step_limit(task: str) -> int:
    with open("task_config/eval_step_limits.yml", encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    for v in doc.values():
        if isinstance(v, dict) and isinstance(v.get(task), int):
            return int(v[task])
    raise KeyError(f"no step limit for {task}")


def _patch_static_camera_depth():
    """Camera.get_depth reads every static camera, including ones skipped by collect_static_cameras
    (never rendered, so reading them raises). Restrict it to the cameras that are rendered."""
    from envs.camera import camera as cam_mod

    if getattr(cam_mod.Camera.get_depth, "_rd_eval_patched", False):
        return
    orig = cam_mod.Camera.get_depth

    def get_depth(self):
        if not getattr(self, "collect_static_cameras", None):
            return orig(self)
        cams, names = self.static_camera_list, self.static_camera_name
        keep = [i for i, n in enumerate(names) if self._want_static_camera(n)]
        self.static_camera_list = [cams[i] for i in keep]
        self.static_camera_name = [names[i] for i in keep]
        try:
            return orig(self)
        finally:
            self.static_camera_list, self.static_camera_name = cams, names

    get_depth._rd_eval_patched = True
    cam_mod.Camera.get_depth = get_depth


def build_args(task: str, scenario: str) -> dict:
    from envs import CONFIGS_PATH
    from evaluation_protocol import configure_evaluation

    with open("task_config/demo_dynamic.yml", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)
    args["task_name"] = task
    args["task_config"] = "demo_dynamic"
    args["ckpt_setting"] = "code_policy"
    args["policy_name"] = "code_policy"
    args["eval_step_limit"] = _step_limit(task)
    args["async_inference"] = False
    args["async_cap_s"] = 1.0
    args["async_fixed_s"] = None
    args["eval_video_log"] = False
    args["render_freq"] = 0
    args.setdefault("data_type", {}).update(rgb=True, depth=True, endpose=True, qpos=True,
                                            pointcloud=False, third_view=False)
    # The controller sees the head camera only; not rendering the other cameras saves time.
    args.setdefault("camera", {})["collect_wrist_camera"] = False
    args["camera"]["collect_static_cameras"] = ["head_camera"]
    _patch_static_camera_depth()
    configure_evaluation(task, args, scenario)

    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), encoding="utf-8") as f:
        types = yaml.load(f.read(), Loader=yaml.FullLoader)
    emb = args["embodiment"]

    def robot_file(name):
        return types[name]["file_path"]

    if len(emb) == 1:
        args["left_robot_file"] = args["right_robot_file"] = robot_file(emb[0])
        args["dual_arm_embodied"] = True
        args["embodiment_name"] = str(emb[0])
    else:
        args["left_robot_file"] = robot_file(emb[0])
        args["right_robot_file"] = robot_file(emb[1])
        args["embodiment_dis"] = emb[2]
        args["dual_arm_embodied"] = False
        args["embodiment_name"] = f"{emb[0]}+{emb[1]}"
    for side in ("left", "right"):
        with open(os.path.join(args[f"{side}_robot_file"], "config.yml"), encoding="utf-8") as f:
            args[f"{side}_embodiment_config"] = yaml.load(f.read(), Loader=yaml.FullLoader)
    args["eval_mode"] = True
    return args


def policy_obs(raw: dict, step: int) -> dict:
    """Observation handed to the controller: cameras (RGB-D + calibration) and proprioception."""
    cams = {}
    for name in CAMERAS:
        c = raw["observation"].get(name)
        if c is None:
            continue
        cams[name] = {
            "rgb": np.ascontiguousarray(c["rgb"], dtype=np.uint8),
            "depth": np.ascontiguousarray(c["depth"], dtype=np.float32) / 1000.0,  # metres
            "intrinsic_cv": np.asarray(c["intrinsic_cv"], dtype=np.float64),
            "extrinsic_cv": np.asarray(c["extrinsic_cv"], dtype=np.float64),
            "cam2world_gl": np.asarray(c["cam2world_gl"], dtype=np.float64),
        }
    ja, ep = raw["joint_action"], raw["endpose"]
    return {
        "step": int(step),
        "cameras": cams,
        "qpos": {
            "left_arm": np.asarray(ja["left_arm"], dtype=np.float64),
            "left_gripper": float(ja["left_gripper"]),
            "right_arm": np.asarray(ja["right_arm"], dtype=np.float64),
            "right_gripper": float(ja["right_gripper"]),
        },
        "endpose": {
            "left": np.asarray(ep["left_endpose"], dtype=np.float64),
            "left_gripper": float(ep["left_gripper"]),
            "right": np.asarray(ep["right_endpose"], dtype=np.float64),
            "right_gripper": float(ep["right_gripper"]),
        },
    }


def parse_action(reply: dict):
    if "error" in reply:
        raise RuntimeError("policy error: " + str(reply["error"])[-1500:])
    a = reply.get("action")
    if not isinstance(a, dict):
        raise ValueError("act() must return a dict {'type': 'ee'|'qpos', 'action': [...]}")
    kind = a.get("type")
    if kind not in ACTION_DIMS:
        raise ValueError(f"action type must be 'ee' or 'qpos', got {kind!r}")
    vec = a.get("action")
    if not isinstance(vec, list) or len(vec) != ACTION_DIMS[kind]:
        raise ValueError(f"'{kind}' action must be a list of {ACTION_DIMS[kind]} numbers")
    vec = [float(x) for x in vec]
    if not all(math.isfinite(x) for x in vec):
        raise ValueError("action contains NaN or inf")
    return kind, np.asarray(vec, dtype=np.float64)


# ----------------------------------------------------------------------------- episode
def run_episode(TASK_ENV, args, task, scenario, seed, idx, policy, frames_dir=None, frame_every=10):
    from eval_metrics import EvalMetricsTracker, env_uses_dynamic
    from task_config.task_instructions import instruction_for

    rec = {"task": task, "scenario": scenario, "seed": seed, "success": False,
           "steps": 0, "step_limit": None, "fail_reason": None, "policy_error": None}
    t0 = time.time()
    beat()
    TASK_ENV.setup_demo(now_ep_num=idx, seed=seed, is_test=True, **args)
    try:
        instruction = instruction_for(task)
        TASK_ENV.set_instruction(instruction=instruction)
        if env_uses_dynamic(TASK_ENV, args):
            raise RuntimeError("dynamic-motion replay tasks are not supported by this harness")
        tracker = EvalMetricsTracker(TASK_ENV, args)
        tracker.on_episode_start()
        TASK_ENV._metrics_tracker = tracker
        TASK_ENV.configure_async_inference(enabled=False, cap_s=1.0, fixed_s=None)
        rec["step_limit"] = int(TASK_ENV.step_lim)

        info = {"task": task, "scenario": scenario, "instruction": instruction,
                "step_limit": int(TASK_ENV.step_lim), "action_dims": dict(ACTION_DIMS),
                "cameras": list(CAMERAS), "policy_hz": 1.0 / (15 * TASK_ENV.scene.get_timestep())}
        reply = policy.request({"type": "reset", "info": info}, RESET_TIMEOUT_S)
        if "error" in reply:
            raise RuntimeError("policy reset error: " + str(reply["error"])[-1500:])

        stalled = 0
        policy_s, budget_s = 0.0, POLICY_MEAN_S * float(TASK_ENV.step_lim)
        while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
            beat()
            if time.time() - t0 > EPISODE_WALL_S:
                rec["fail_reason"] = "wall_clock_limit"
                break
            raw = TASK_ENV.get_obs()
            step = int(TASK_ENV.take_action_cnt)
            if frames_dir and step % frame_every == 0:
                import imageio.v2 as imageio
                os.makedirs(frames_dir, exist_ok=True)
                imageio.imwrite(os.path.join(frames_dir, f"{task}_{scenario}_s{seed}_{step:04d}.png"),
                                raw["observation"]["head_camera"]["rgb"])
            tp = time.time()
            reply = policy.request({"type": "step", "obs": policy_obs(raw, step)}, STEP_TIMEOUT_S)
            policy_s += time.time() - tp
            if policy_s > budget_s:
                rec["fail_reason"] = "policy_time_budget"
                break
            kind, action = parse_action(reply)
            before = TASK_ENV.take_action_cnt
            TASK_ENV.take_action(action, action_type=kind)
            if TASK_ENV.eval_success:
                rec["success"] = True
                break
            if getattr(TASK_ENV, "eval_fail", False):
                rec["fail_reason"] = "eval_fail"
                break
            stalled = stalled + 1 if TASK_ENV.take_action_cnt == before else 0
            if stalled >= 3:  # take_action refuses further actions (episode deadline reached)
                rec["fail_reason"] = "episode_deadline"
                break
        else:
            rec["fail_reason"] = "step_limit"
        rec["steps"] = int(TASK_ENV.take_action_cnt)
        rec["policy_s"] = round(policy_s, 1)
    except Exception as e:  # noqa: BLE001
        rec["policy_error"] = f"{type(e).__name__}: {e}"[-1500:]
        rec["fail_reason"] = rec["fail_reason"] or "error"
        rec["steps"] = int(getattr(TASK_ENV, "take_action_cnt", 0) or 0)
    finally:
        try:
            TASK_ENV.close_env(clear_cache=True)
        except Exception:  # noqa: BLE001
            pass
        try:
            TASK_ENV.release_episode_resources()
        except Exception:  # noqa: BLE001
            pass
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def parse_seeds(text: str):
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def run_jobs(task, jobs, policy_path, policy_user=None, policy_log=None, jsonl=None,
             frames_dir=None, frame_every=10):
    """Run (scenario, seed) jobs in this process, one fresh policy process per episode."""
    TASK_ENV = getattr(importlib.import_module(f"envs.{task}"), task)()
    args_by_scenario = {}
    results = []
    for i, (scenario, seed) in enumerate(jobs):
        if scenario not in args_by_scenario:
            args_by_scenario[scenario] = build_args(task, scenario)
        policy = None
        try:
            policy = PolicyProcess(policy_path, policy_user, policy_log)
            rec = run_episode(TASK_ENV, args_by_scenario[scenario], task, scenario, seed, i, policy,
                              frames_dir, frame_every)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            rec = {"task": task, "scenario": scenario, "seed": seed, "success": False,
                   "fail_reason": "harness_error", "policy_error": f"{type(e).__name__}: {e}"}
        finally:
            if policy is not None:
                policy.close()
        results.append(rec)
        print("EPISODE " + json.dumps(rec), flush=True)
        if jsonl:
            with open(jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=TASKS)
    ap.add_argument("--scenario", default="default", choices=SCENARIOS)
    ap.add_argument("--seeds", default="0-2", help="e.g. 0-4 or 3,7,11")
    ap.add_argument("--policy", required=True, help="path to your policy.py (its directory is copied)")
    ap.add_argument("--out", default=None, help="write a JSON summary here")
    ap.add_argument("--frames-dir", default=None, help="save head-camera PNGs here")
    ap.add_argument("--frame-every", type=int, default=10)
    ap.add_argument("--policy-user", default=os.environ.get("POLICY_USER") or None)
    ap.add_argument("--policy-log", default=None, help="append the policy's stderr here")
    ap.add_argument("--jobs", default=None, help=argparse.SUPPRESS)   # JSON [[scenario, seed], ...]
    ap.add_argument("--jsonl", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()

    def _abs(p):
        return None if p is None else os.path.abspath(os.path.join(ORIG_CWD, p))

    policy_path, a.out, a.frames_dir, a.policy_log, a.jobs, a.jsonl = (
        _abs(a.policy), _abs(a.out), _abs(a.frames_dir), _abs(a.policy_log), _abs(a.jobs), _abs(a.jsonl))
    if a.jobs:
        with open(a.jobs, encoding="utf-8") as f:
            jobs = [(str(sc), int(sd)) for sc, sd in json.load(f)]
    else:
        jobs = [(a.scenario, sd) for sd in parse_seeds(a.seeds)]
    results = run_jobs(a.task, jobs, policy_path, a.policy_user, a.policy_log, a.jsonl,
                       a.frames_dir, a.frame_every)
    n = len(results)
    k = sum(r["success"] for r in results)
    summary = {"task": a.task, "scenario": a.scenario if not a.jobs else "mixed", "episodes": n,
               "successes": k, "success_rate": round(k / n, 3) if n else None, "results": results}
    print("SUMMARY " + json.dumps({x: summary[x] for x in summary if x != "results"}), flush=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
