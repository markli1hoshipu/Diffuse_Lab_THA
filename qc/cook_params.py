"""Print each seed's cook_steps (physics steps from raw to doneness 1) and target band, from
setup_demo only. Run with the simulator: python qc/cook_params.py tasks/cook-meat/tests/seeds.json"""
import importlib, json, os, sys
sys.path.insert(0, os.environ.get("HARNESS_DIR", "/opt/harness"))
import rd_eval  # noqa: E402
seeds = json.load(open(sys.argv[1]))["scenarios"]
env = getattr(importlib.import_module("envs.cook_meat"), "cook_meat")()
i = 0
for sc, ss in seeds.items():
    args = rd_eval.build_args("cook_meat", sc)
    for sd in ss:
        env.setup_demo(now_ep_num=i, seed=int(sd), is_test=True, **args); i += 1
        print("PARAM " + json.dumps({"scenario": sc, "seed": int(sd), "cook_steps": int(env.cook_steps),
                                     "range": [round(float(x), 4) for x in env.target_doneness_range],
                                     "n_stations": len(env.stations)}), flush=True)
        env.close_env(clear_cache=True)
