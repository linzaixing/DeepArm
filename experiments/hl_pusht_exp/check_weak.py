import json
from multiprocessing import Pool
from pathlib import Path

import param_spec as ps
import sim_core as sc

ROOT = Path(__file__).resolve().parent
SEEDS = json.loads((ROOT / "seeds.json").read_text(encoding="utf-8"))


def evaluate(pool, code_file, label):
    code = (ROOT / code_file).read_text(encoding="utf-8")
    params = dict(ps.DEFAULT_PARAMS)
    for split in ("train", "val"):
        tasks = [(code, s["initial_pose"], s["initial_pusher"], s["goal"], s["seed"],
                  15, params, False, False) for s in SEEDS[split]]
        m = sc.summarize(pool.map(sc._eval_one, tasks))
        print(f"{label:16s} {split:5s} cov={m['mean_cov']:.4f} s95={m['success_95']:.3f} "
              f"s99={m['success_99']:.3f} pushes={m['mean_pushes']:.1f} "
              f"status={m['status_totals']}", flush=True)


if __name__ == "__main__":
    with Pool(5) as pool:
        evaluate(pool, "skeleton_clean.py", "strong(default)")
        evaluate(pool, "skeleton_weak.py", "weak(default)")
