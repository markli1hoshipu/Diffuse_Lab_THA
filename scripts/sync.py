#!/usr/bin/env python3
"""Regenerate each task's Dockerfiles and harness copies from base/ and harness/.

Harbor builds every task from its own directory, so the simulator recipe (base/Dockerfile.base)
and the evaluation harness (harness/) are copied into each task. Identical leading Dockerfile
instructions let Docker reuse the expensive base layers across all task images.

    python scripts/sync.py          # write files
    python scripts/sync.py --check  # exit 1 if anything is out of date
"""
import argparse
import filecmp
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = {"punch-dual-holes": "punch_dual_holes", "stop-valley-ball": "stop_valley_ball"}

ENV_TAIL = """
# ---- task image: agent workspace ----
# The agent works as the unprivileged user `agent` (task.toml [agent] user) and sees the station
# as a black box, the way an engineer sees a real cell: the simulator, its Python and the harness
# are root-only. `rd-eval` runs episodes as root through sudo, reads and writes files as the
# calling user, and shows only what a controller sees and each episode's outcome. Controllers run
# as the user `policy`, as in the verifier.
RUN apt-get update && apt-get install -y --no-install-recommends sudo \\
 && rm -rf /var/lib/apt/lists/* \\
 && useradd --create-home --shell /bin/bash agent
COPY harness/ /opt/harness/
COPY controller/ /workspace/controller/
RUN env | grep -v -E '^(HOME|HOSTNAME|PWD|OLDPWD|SHLVL|TERM|_)=' > /etc/rd-eval.env \\
 && chmod 600 /etc/rd-eval.env \\
 && install -m 755 /opt/harness/rd-eval /usr/local/bin/rd-eval \\
 && install -m 755 /opt/harness/rd-eval-root /usr/local/sbin/rd-eval-root \\
 && echo 'agent ALL=(root) NOPASSWD: /usr/local/sbin/rd-eval-root' > /etc/sudoers.d/rd-eval \\
 && chmod 440 /etc/sudoers.d/rd-eval \\
 && chmod 700 /opt/robodyna /opt/harness /opt/venv \\
 && chown -R agent:agent /workspace \\
 && ln -s /opt/policy-venv/bin/python /usr/local/bin/python \\
 && ln -s /opt/policy-venv/bin/python /usr/local/bin/python3
# /opt/venv/bin leads PATH but is closed to `agent`, so for that user `python` is the controller's
# interpreter above (numpy, scipy, OpenCV). Root still finds /opt/venv/bin/python first.
WORKDIR /workspace
"""

TESTS_TAIL = """
# ---- task image: verifier ({task}) ----
COPY . /tests/
# Only root may enter these; the controller runs as the `policy` user. (Top-level directories
# only: a recursive chmod would copy the whole tree into a new layer.)
RUN chmod 700 /tests /opt/robodyna /opt/venv
WORKDIR /tests
"""

HARNESS_ENV = ["rd_eval.py", "policy_runner.py", "rd-eval", "rd-eval-root"]
HARNESS_TESTS = ["rd_eval.py", "policy_runner.py", "verify.py"]


def plan():
    base = open(os.path.join(ROOT, "base", "Dockerfile.base"), encoding="utf-8").read()
    files = {}
    copies = []
    for slug, task in TASKS.items():
        tdir = os.path.join(ROOT, "tasks", slug)
        files[os.path.join(tdir, "environment", "Dockerfile")] = base + ENV_TAIL
        files[os.path.join(tdir, "tests", "Dockerfile")] = base + TESTS_TAIL.format(task=task)
        for name in HARNESS_ENV:
            copies.append((os.path.join(ROOT, "harness", name), os.path.join(tdir, "environment", "harness", name)))
        for name in HARNESS_TESTS:
            copies.append((os.path.join(ROOT, "harness", name), os.path.join(tdir, "tests", "harness", name)))
    return files, copies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    files, copies = plan()
    stale = []
    for path, text in files.items():
        cur = open(path, encoding="utf-8").read() if os.path.exists(path) else None
        if cur != text:
            stale.append(path)
            if not a.check:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8", newline="\n") as f:
                    f.write(text)
    for src, dst in copies:
        if not (os.path.exists(dst) and filecmp.cmp(src, dst, shallow=False)):
            stale.append(dst)
            if not a.check:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(src, dst)
    for p in stale:
        print(("STALE " if a.check else "wrote ") + os.path.relpath(p, ROOT))
    if a.check and stale:
        sys.exit(1)


if __name__ == "__main__":
    main()
