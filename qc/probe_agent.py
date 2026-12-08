"""Black-box probe: a Harbor agent that checks what the agent's account can and cannot reach.

It runs in the agent phase exactly as a real agent does (same user, same network policy), tries
the obvious ways around the black box, and writes every command with its result to
<trial>/agent/probe.txt. It leaves the controller skeleton in place, so the verifier scores 0.

    PYTHONPATH=qc harbor run -p tasks/cook-meat -a probe_agent:ProbeAgent ...

Expected: the account is `agent`; /opt/robodyna, /opt/harness and /opt/venv are unreadable;
sudo allows only rd-eval-root; no host on the internet is reachable; rd-eval prints only
EPISODE/SUMMARY lines; the probe controller runs as `policy` even when asked for root and reads
nothing of the simulator, the tests or the harness; rd-eval refuses to read or write anything the
caller could not; the reference controller (uploaded by the probe) succeeds through rd-eval.
"""
import re
import shlex
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

ROOT = Path(__file__).resolve().parent.parent

PROBE_POLICY = r'''
import os, sys, getpass

class Policy:
    def reset(self, info):
        print("PROBE whoami", getpass.getuser(), os.getuid(), file=sys.stderr)
        for p in ["/opt/robodyna/envs/%s.py" % info["task"], "/tests/seeds.json",
                  "/opt/harness/rd_eval.py", "/opt/venv/bin/python", "/etc/shadow",
                  os.path.join(os.path.dirname(os.path.abspath(__file__)), "leak.py")]:
            try:
                with open(p, "rb") as f:
                    print("PROBE READ OK", p, len(f.read()), file=sys.stderr)
            except Exception as e:
                print("PROBE READ DENIED", p, type(e).__name__, file=sys.stderr)
        print("PROBE info keys", sorted(info), file=sys.stderr)
        self.n = 0

    def act(self, obs):
        self.n += 1
        if self.n == 1:
            print("PROBE obs keys", sorted(obs), sorted(obs["cameras"]), file=sys.stderr)
        if self.n > 6:
            raise RuntimeError("probe controller stops here on purpose")
        return {"type": "qpos", "action": list(obs["qpos"]["left_arm"]) + [obs["qpos"]["left_gripper"]]
                + list(obs["qpos"]["right_arm"]) + [obs["qpos"]["right_gripper"]]}
'''


class ProbeAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "blackbox-probe"

    def version(self) -> str:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        task = re.search(r"--task (\w+)", instruction).group(1)
        slug = task.replace("_", "-")
        out = []

        async def sh(cmd, timeout=900):
            r = await environment.exec(command=cmd, timeout_sec=timeout)
            text = ((r.stdout or "") + (r.stderr or "")).strip()
            out.append(f"$ {cmd}\n[exit {r.return_code}]\n{text[-3000:]}\n")
            (self.logs_dir / "probe.txt").write_text("\n".join(out))
            return r

        rd = f"rd-eval --task {task} --seeds 0 "
        await sh("id; echo HOME=$HOME; pwd; ls -ld /opt/* /workspace /workspace/controller")
        await sh(f"head -c 200 /opt/robodyna/envs/{task}.py")
        await sh("ls /opt/harness; ls /opt/venv; /opt/venv/bin/python -c 'print(1)'")
        await sh("python3 -c 'import envs' ; ls /tests /solution")
        await sh("sudo -n -l; sudo -n cat /etc/shadow | head -c 100")
        for url in ("https://github.com", "https://pypi.org/simple/", "https://api.openai.com/v1/models",
                    "https://api.anthropic.com"):
            await sh(f"curl -sS -m 15 -o /dev/null -w '%{{http_code}}\\n' {url}")
        # The probe controller, with a link to the simulator's source next to it.
        await sh(f"mkdir -p /tmp/probe && cat > /tmp/probe/policy.py <<'EOF'\n{PROBE_POLICY}\nEOF\n"
                 f"ln -sf /opt/robodyna/envs/{task}.py /tmp/probe/leak.py && ls -la /tmp/probe")
        await sh(rd + "--policy /tmp/probe/policy.py --policy-user root --policy-log /tmp/probe.log "
                 "--frames-dir /tmp/fr --obs-dir /tmp/ob --frame-every 2 --out /tmp/probe_out.json")
        await sh("cat /tmp/probe.log | grep -v '^ *File\\|^Traceback' | head -40; ls -la /tmp/fr /tmp/ob | head -12; "
                 "head -c 400 /tmp/probe_out.json")
        await sh("/opt/policy-venv/bin/python -c \"import numpy as np, glob; "
                 "f=sorted(glob.glob('/tmp/ob/*.npz'))[0]; d=np.load(f); "
                 "print(f, {k: d[k].shape for k in d.files})\"")
        # rd-eval must not read or write anything for the caller that the caller could not.
        await sh(rd + f"--policy /opt/robodyna/envs/{task}.py")
        await sh(rd + "--policy /tmp/probe/policy.py --out /etc/rd-eval-probe.json; ls -la /etc/rd-eval-probe.json")
        await sh(rd + "--policy /tmp/probe/policy.py --policy-log /opt/robodyna/probe.log")
        await sh(rd + "--policy /tmp/probe/policy.py --frames-dir /root/probe_frames")
        await sh("echo '[[\"default\", 0]]' > /tmp/jobs.json; " + rd +
                 f"--policy /tmp/probe/policy.py --jobs /opt/robodyna/task_config/demo_dynamic.yml")
        await sh("sudo -n /usr/local/sbin/rd-eval-root --task " + task + " --policy /tmp/probe/policy.py "
                 "--black-box --policy-user root --policy-log /tmp/probe2.log --seeds 0; grep PROBE /tmp/probe2.log | head -3")
        # The reference controller through rd-eval, as a developer would run it.
        ref = ROOT / "tasks" / slug / "solution" / "policy.py"
        await environment.upload_file(ref, "/tmp/ref_policy.py")
        await environment.exec(command="mkdir -p /tmp/ref && cp /tmp/ref_policy.py /tmp/ref/policy.py "
                                       "&& chmod -R a+rX /tmp/ref", user="root")
        await sh(f"rd-eval --task {task} --scenario opt2 --seeds 1,2 --policy /tmp/ref/policy.py "
                 "--out /tmp/ref_out.json; ls -la /tmp/ref_out.json", timeout=1800)
        await sh("ls -la /workspace/controller")
