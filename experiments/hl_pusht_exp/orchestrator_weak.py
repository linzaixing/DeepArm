"""Weak-skeleton control: C0w (pure evolution) vs C3w (LLM restructure + inner evolution).

Both start from skeleton_weak.py (strong skeleton minus the off-center->rotation insight).
Session seeds 33..36 match the strong-skeleton C3 sessions, so the comparison is paired.
"""
from __future__ import annotations

import json
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool
from pathlib import Path

import param_spec as ps
import sim_core as sc
from hl_runner import run_llm_session
from orchestrator import evaluate_frozen_on_splits, run_c0_pure_evolution

ROOT = Path(__file__).resolve().parent
SEEDS = json.loads((ROOT / "seeds.json").read_text(encoding="utf-8"))
OUT = ROOT / "runs" / "weak"
WEAK = "skeleton_weak.py"
SESSION_SEEDS = (33, 34, 35, 36)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    holder = {}

    def c0_job():
        try:
            holder["result"] = run_c0_pure_evolution(
                holder["pool"], SEEDS, target_train_episodes=24000,
                run_dir=OUT / "C0", code_file=WEAK)
        except Exception:
            print("[C0w ERROR]", traceback.format_exc(), flush=True)

    with Pool(5) as pool:
        holder["pool"] = pool
        c0_thread = threading.Thread(target=c0_job, daemon=True)
        c0_thread.start()

        def worker(seed):
            sdir = OUT / f"C3w_s{seed}"
            summ = sdir / "session_summary.json"
            if summ.exists():
                return json.loads(summ.read_text(encoding="utf-8"))
            return run_llm_session("C3", seed, pool, SEEDS, max_iterations=60,
                                   run_dir=sdir, thinking_effort="low", thinking_budget=0,
                                   base_code_file=WEAK,
                                   token_cap=4_000_000, wall_cap_s=75 * 60)

        rows = []
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(worker, s): s for s in SESSION_SEEDS}
            for f in as_completed(futs):
                s = futs[f]
                try:
                    r = f.result()
                except Exception:
                    print(f"[C3w s{s} ERROR]", traceback.format_exc(), flush=True)
                    continue
                rows.append(r)
                print(f"[C3w s{s}] val_s95={r['best_val_metrics']['success_95']:.3f} "
                      f"val_cov={r['best_val_metrics']['mean_cov']:.4f} iters={r['iterations_run']} "
                      f"eps={r['ledger']['train_episodes']} tokens={r['ledger']['total_tokens']}", flush=True)
        (OUT / "sessions.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

        c0_thread.join()
        c0 = json.loads((OUT / "C0" / "curve.json").read_text(encoding="utf-8"))

        results = []
        c0_params = c0.get("best_params", ps.DEFAULT_PARAMS)
        c0_code = ((OUT / "C0" / "best_policy.py").read_text(encoding="utf-8")
                   if (OUT / "C0" / "best_policy.py").exists()
                   else (ROOT / WEAK).read_text(encoding="utf-8"))
        c0_eval = evaluate_frozen_on_splits(pool, c0_code, c0_params, SEEDS, "C0w")
        results.append({"condition": "C0w", "session_seed": 0, **c0_eval,
                        "best_val_metrics": c0.get("best_val_metrics"),
                        "train_episodes": (c0.get("curve") or [{}])[-1].get("cum_train_episodes")})

        for r in rows:
            code = Path(r["code_file"]).read_text(encoding="utf-8")
            ev = evaluate_frozen_on_splits(pool, code, r["best_params"], SEEDS, f"C3w_s{r['session_seed']}")
            results.append({"condition": "C3w", "session_seed": r["session_seed"], **ev,
                            "best_val_metrics": r["best_val_metrics"],
                            "train_episodes": r["ledger"]["train_episodes"],
                            "iterations": r["iterations_run"],
                            "tokens": r["ledger"]["total_tokens"]})
            (OUT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

        (OUT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        for r in results:
            print(f"[WEAK {r['condition']} s{r['session_seed']}] test_s95={r['test']['success_95']:.3f} "
                  f"test_s99={r['test']['success_99']:.3f} cov={r['test']['mean_cov']:.4f} "
                  f"shift_s95={r['shift_goal']['success_95']:.3f} eps={r['train_episodes']}", flush=True)
        print("=== WEAK RUN COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
