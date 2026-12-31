"""Batch 3D transfer evaluation on DeepArm pusht_mujoco (zero LLM calls, frozen policies).

Run inside conda arm311 (has mujoco + numpy + pinocchio for DeepArm URDF):
  D:/ProgramData/Anaconda3/envs/arm311/python.exe transfer_3d_batch.py
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from transfer_3d import evaluate_policy_file  # noqa: E402


def main():
    out_root = ROOT / "runs" / "transfer3d"
    out_root.mkdir(parents=True, exist_ok=True)
    full = ROOT / "runs" / "full"
    jobs = []

    # Baseline skeleton with default params
    import param_spec as ps
    (ROOT / "runs" / "default_params.json").write_text(json.dumps(ps.DEFAULT_PARAMS, indent=2), encoding="utf-8")
    jobs.append(("baseline_skeleton", ROOT / "skeleton_clean.py", ROOT / "runs" / "default_params.json"))

    # C0 best genome on frozen skeleton
    if (full / "C0" / "best_params.json").exists():
        jobs.append(("C0", full / "C0" / "best_policy.py", full / "C0" / "best_params.json"))

    # LLM conditions: best-Val champion per session
    for d in sorted(full.glob("*_s*")):
        sp = d / "session_summary.json"
        if sp.exists():
            s = json.loads(sp.read_text(encoding="utf-8"))
            jobs.append((f"{s['condition']}_s{s['session_seed']}", Path(s["code_file"]), Path(s["params_file"])))

    results_path = out_root / "summary.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else []
    done = {r["label"] for r in results}

    with Pool(5) as pool:
        for label, code_path, params_path in jobs:
            if label in done:
                continue
            t0 = time.time()
            print(f"[3D] start {label} ({code_path})", flush=True)
            r = evaluate_policy_file(pool, str(code_path), str(params_path), label, out_root, n_poses=40)
            results.append(r)
            results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
            nom = r["nominal"]
            f08 = r["friction_0.8"]
            f12 = r["friction_1.2"]
            print(f"[3D] done {label} in {time.time()-t0:.0f}s | nominal s95={nom['success_95']:.3f} cov={nom['mean_coverage']:.3f} | "
                  f"f0.8 cov={f08['mean_coverage']:.3f} | f1.2 cov={f12['mean_coverage']:.3f}", flush=True)

    print("[3D] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
