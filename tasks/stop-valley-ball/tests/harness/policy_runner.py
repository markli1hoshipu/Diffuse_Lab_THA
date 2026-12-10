"""Host process for a code-as-policy controller.

Started by rd_eval.py as `python -I policy_runner.py <policy.py>`. It loads the file, instantiates
its `Policy` class and answers requests:

  rd_eval -> runner : 4-byte big-endian length + pickle of {"type": "reset", "info": {...}}
                                                         or {"type": "step", "obs": {...}}
  runner -> rd_eval : 4-byte big-endian length + UTF-8 JSON
                      reset: {"ok": true} | {"error": "..."}
                      step:  {"action": {...}} | {"error": "..."}

Only JSON travels back to the simulator process. Anything the policy prints goes to stderr.
"""
import importlib.util
import json
import os
import pickle
import struct
import sys
import traceback

PROTO_IN = os.fdopen(os.dup(0), "rb", buffering=0)
PROTO_OUT = os.fdopen(os.dup(1), "wb", buffering=0)
# The policy's own prints must not corrupt the protocol stream.
os.dup2(2, 1)
sys.stdout = sys.stderr
devnull = os.open(os.devnull, os.O_RDONLY)
os.dup2(devnull, 0)


def _read_exact(n):
    buf = b""
    while len(buf) < n:
        chunk = PROTO_IN.read(n - len(buf))
        if not chunk:
            raise EOFError
        buf += chunk
    return buf


def recv():
    (n,) = struct.unpack(">I", _read_exact(4))
    return pickle.loads(_read_exact(n))


def send(obj):
    data = json.dumps(obj, allow_nan=False).encode("utf-8")
    PROTO_OUT.write(struct.pack(">I", len(data)) + data)


def _jsonable(x):
    """Convert numpy scalars/arrays in the returned action into plain Python."""
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def main():
    path = sys.argv[1]
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec = importlib.util.spec_from_file_location("agent_policy", path)
    module = importlib.util.module_from_spec(spec)
    policy = None
    load_error = None
    try:
        spec.loader.exec_module(module)
        policy = module.Policy()
    except Exception:  # noqa: BLE001
        load_error = traceback.format_exc()
        print(load_error, file=sys.stderr, flush=True)

    while True:
        try:
            msg = recv()
        except EOFError:
            return
        kind = msg.get("type")
        if kind == "close":
            return
        if policy is None:
            send({"error": "policy failed to load:\n" + (load_error or "")[-2000:]})
            continue
        try:
            if kind == "reset":
                policy.reset(msg["info"])
                send({"ok": True})
            elif kind == "step":
                send({"action": _jsonable(policy.act(msg["obs"]))})
            else:
                send({"error": f"unknown message type {kind!r}"})
        except Exception:  # noqa: BLE001
            tb = traceback.format_exc()
            print(tb, file=sys.stderr, flush=True)
            try:
                send({"error": tb[-2000:]})
            except ValueError:  # e.g. NaN in the action
                send({"error": "action is not valid JSON (NaN/inf?)"})


if __name__ == "__main__":
    main()
