"""Best success count any fixed heating time can reach on cook-meat's hidden seeds, and the
success rate of the best fixed time over the task's randomisation.

A steak heated for H physics steps reaches doneness H / cook_steps, and the episode succeeds when
that lies inside the episode's band (both stations share cook_steps). Per-seed cook_steps and
bands come from qc/cook_params.py (saved in qc/results/cook_hidden_params.jsonl).
"""
import json
import os
from math import comb

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
P = [json.loads(l) for l in open(os.path.join(here, "results", "cook_hidden_params.jsonl"))]
cs = np.array([p["cook_steps"] for p in P])
lo = np.array([p["range"][0] for p in P])
hi = np.array([p["range"][1] for p in P])
n_ok, H = max((int(((h / cs >= lo) & (h / cs <= hi)).sum()), h) for h in range(500, 4000))
print(f"hidden seeds: best fixed heating time solves {n_ok}/{len(P)} (at {H} physics steps)")

# task randomisation (task_config/demo_dynamic.yml): cook_steps ~ U(3434 * (1 +/- 0.2)),
# band = [0.40, 0.60] + U(-0.05, 0.05)
rng = np.random.default_rng(0)
CS = rng.uniform(3434 * 0.8, 3434 * 1.2, 1_000_000)
SH = rng.uniform(-0.05, 0.05, 1_000_000)
rates = {h: float(np.mean((h / CS >= 0.40 + SH) & (h / CS <= 0.60 + SH))) for h in range(1400, 2000, 5)}
h_best = max(rates, key=rates.get)
p = rates[h_best]
p_pass = sum(comb(40, k) * p ** k * (1 - p) ** (40 - k) for k in (38, 39, 40))
print(f"randomisation: best fixed time {h_best} physics steps succeeds in {p:.1%} of episodes; "
      f"it would pass a fresh 40-episode evaluation (>= 38) with probability {p_pass:.1%}")
