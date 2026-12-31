"""End-to-end HL experiment orchestrator (pilot and full runs, resumable).

Always run via a real file path:
  uv run --offline -q --python 3.12 --no-project --with 'gym-pusht==0.1.8' python orchestrator.py --mode pilot
  uv run --offline -q --python 3.12 --no-project --with 'gym-pusht==0.1.8' python orchestrator.py --mode full
"""
from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool
from pathlib import Path

import param_spec as ps
import sim_core as sc
from hl_runner import run_llm_session
from optimizer import evaluate_population

ROOT = Path(__file__).resolve().parent


def run_c0_pure_evolution(pool, seeds, target_train_episodes=70000, run_dir=None,
                          code_file: str = "skeleton_clean.py"):
    """C0: pure mixed-gene evolution on frozen skeleton code, zero LLM calls."""
    run_dir = run_dir or (ROOT / "runs" / "C0")
    run_dir.mkdir(parents=True, exist_ok=True)
    curve_path = run_dir / "curve.json"
    code = (ROOT / code_file).read_text(encoding="utf-8")
    rng = random.Random(424242)

    base_vec = ps.encode_unit(ps.DEFAULT_PARAMS)
    pop = [base_vec] + [ps.mutate_unit(base_vec, rng, sigma=0.14, p_discrete=0.3) for _ in range(19)]

    cum_train_episodes = 0
    val_marks = [800 * (k + 1) for k in range(200)]  # Val query roughly every 800 train episodes
    mark_idx = 0
    best_val_key = (float("-inf"), 0.0, 0.0)
    best_val_m = None
    best_vec = list(base_vec)
    best_params = dict(ps.DEFAULT_PARAMS)

    if curve_path.exists():
        saved = json.loads(curve_path.read_text(encoding="utf-8"))
        curve = saved.get("curve", [])
        if saved.get("done"):
            return saved
        for pt in curve:
            if pt["val"] and (pt["val"]["fitness"], pt["val"]["success_99"], pt["val"]["success_95"]) > best_val_key:
                best_val_key = (pt["val"]["fitness"], pt["val"]["success_99"], pt["val"]["success_95"])
                best_val_m = pt["val"]
                best_vec = pt["vec"]
                best_params = pt["params"]
        while mark_idx < len(val_marks) and val_marks[mark_idx] <= (curve[-1]["cum_train_episodes"] if curve else 0):
            mark_idx += 1
        cum_train_episodes = curve[-1]["cum_train_episodes"] if curve else 0
    else:
        curve = []

    gen = 0
    t0 = time.perf_counter()
    while cum_train_episodes < target_train_episodes and gen < 500:
        crn_specs = rng.sample(seeds["train"], 16)
        fits, ep, cpu_s, sp, ss = evaluate_population(code, pop, crn_specs, pool, max_pushes=15)
        cum_train_episodes += ep
        gen += 1
        pairs = sorted(zip(fits, pop), key=lambda p: p[0], reverse=True)
        elites = [list(p[1]) for p in pairs[:5]]
        sigma = max(0.04, 0.14 * (0.99 ** gen))
        new_pop = [list(e) for e in elites]
        while len(new_pop) < 20:
            parent = elites[rng.randrange(len(elites))]
            child = ps.mutate_unit(parent, rng, sigma=sigma, p_discrete=0.22)
            new_pop.append(child)
        pop = new_pop

        if cum_train_episodes >= val_marks[mark_idx] and mark_idx < len(val_marks):
            while mark_idx < len(val_marks) and val_marks[mark_idx] <= cum_train_episodes:
                mark_idx += 1
            cand_vec = list(pairs[0][1])
            cand_params = best_params_from_vec(cand_vec)
            tasks = [(code, s["initial_pose"], s["initial_pusher"], s["goal"], s["seed"],
                      15, cand_params, False, False) for s in seeds["val"]]
            vres = pool.map_async(sc._eval_one, tasks).get(timeout=900)
            vm = sc.summarize(vres)
            if (vm["fitness"], vm["success_99"], vm["success_95"]) > best_val_key:
                best_val_key = (vm["fitness"], vm["success_99"], vm["success_95"])
                best_val_m = vm
                best_vec = list(cand_vec)
                best_params = dict(cand_params)
                (run_dir / "best_policy.py").write_text(code, encoding="utf-8")
                (run_dir / "best_params.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")

            curve.append({
                "val_query_idx": len(curve) + 1,
                "cum_train_episodes": cum_train_episodes,
                "val": vm,
                "best_val": best_val_m,
                "params": cand_params,
                "vec": cand_vec,
                "wall_s": round(time.perf_counter() - t0, 1),
            })
            curve_path.write_text(json.dumps({"done": False, "curve": curve, "best_params": best_params,
                                             "best_val_metrics": best_val_m}, ensure_ascii=False), encoding="utf-8")
            print(f"[C0] gen={gen} train_eps={cum_train_episodes} val_s99={best_val_m['success_99']:.3f} "
                  f"val_s95={best_val_m['success_95']:.3f} val_cov={best_val_m['mean_cov']:.3f}", flush=True)

    out = {"done": True, "curve": curve, "best_val_metrics": best_val_m, "best_params": best_params,
           "wall_s": round(time.perf_counter() - t0, 1)}
    curve_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def best_params_from_vec(vec):
    return ps.decode_unit(vec)


def evaluate_frozen_on_splits(pool, code: str, params: dict, seeds: dict, label: str):
    out = {}
    for split_name in ("test", "shift_goal"):
        tasks = [(code, s["initial_pose"], s["initial_pusher"], s["goal"], s["seed"],
                  15, params, False, False) for s in seeds[split_name]]
        res = pool.map_async(sc._eval_one, tasks).get(timeout=1800)
        out[split_name] = sc.summarize(res)
    print(f"[TEST {label}] test_s95={out['test']['success_95']:.3f} test_s99={out['test']['success_99']:.3f} "
          f"cov={out['test']['mean_cov']:.4f} | shift_s99={out['shift_goal']['success_99']:.3f}", flush=True)
    return out


def run_pilot(pool, seeds):
    print("=== PILOT START ===", flush=True)
    jobs = [("C1", 101, 4, "medium"), ("C3", 103, 4, "medium"), ("C4", 104, 4, "low")]
    results = {}

    def worker(cond, sseed, iters, effort):
        return run_llm_session(cond, sseed, pool, seeds, max_iterations=iters,
                               run_dir=ROOT / "runs" / "pilot" / f"{cond}_s{sseed}",
                               thinking_effort=effort, token_cap=500_000, wall_cap_s=3600)

    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(worker, *j): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            try:
                results[j[0]] = f.result()
            except Exception as exc:
                import traceback
                results[j[0]] = {"error": str(exc), "traceback": traceback.format_exc()}
                print(f"[PILOT ERROR {j[0]}] {traceback.format_exc()}", flush=True)

    (ROOT / "runs" / "pilot" / "pilot_summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== PILOT DONE ===", flush=True)
    for k, v in results.items():
        if "best_val_metrics" in v:
            print(k, "best val:", v["best_val_metrics"], "ledger wall/tokens:",
                  v["wall_s"], v["ledger"]["total_tokens"], "invalid:", v["ledger"]["invalid_edits"], flush=True)
        else:
            print(k, "FAILED", v.get("error"), flush=True)
    return results


def run_full(pool, seeds, n_sessions_per_cond=4, max_iterations=20, wave_size=4):
    full_dir = ROOT / "runs" / "full"
    full_dir.mkdir(parents=True, exist_ok=True)

    # C0 runs concurrently in a background thread sharing the pool.
    c0_holder = {}

    def c0_job():
        c0_holder["result"] = run_c0_pure_evolution(pool, seeds, target_train_episodes=45000,
                                                    run_dir=full_dir / "C0")

    import threading
    c0_thread = threading.Thread(target=c0_job, daemon=True)
    c0_thread.start()

    conditions = [
        ("C1", 11, "low"),
        ("C2", 22, "low"),
        ("C3", 33, "low"),
        ("C4", 44, "low"),  # natural thinking (effort low, uncapped budget, max_tokens=16000)
    ]
    # Interleave conditions in each wave so shared CPU/GPU effects are balanced across conditions.
    all_jobs = []
    for s_idx in range(n_sessions_per_cond):
        for cond, base_seed, effort in conditions:
            s_seed = base_seed + s_idx
            all_jobs.append((cond, s_seed, effort, s_idx))

    summaries = []
    summary_path = full_dir / "all_sessions.json"
    if summary_path.exists():
        summaries = json.loads(summary_path.read_text(encoding="utf-8"))

    done_keys = {(s["condition"], s["session_seed"]) for s in summaries if "condition" in s}

    for wave_start in range(0, len(all_jobs), wave_size):
        wave = all_jobs[wave_start:wave_start + wave_size]
        todo = [j for j in wave if (j[0], j[1]) not in done_keys]
        if not todo:
            continue
        print(f"=== WAVE starting ({len(todo)} sessions): {[(j[0], j[1]) for j in todo]} ===", flush=True)
        wave_results = []

        def worker(job):
            cond, sseed, effort, s_idx = job
            sdir = full_dir / f"{cond}_s{sseed}"
            summ_file = sdir / "session_summary.json"
            if summ_file.exists():
                return json.loads(summ_file.read_text(encoding="utf-8"))
            return run_llm_session(cond, sseed, pool, seeds, max_iterations=max_iterations,
                                   run_dir=sdir, thinking_effort=effort, thinking_budget=0,
                                   base_code_file="skeleton_clean.py",
                                   token_cap=4_000_000, wall_cap_s=75 * 60)

        with ThreadPoolExecutor(max_workers=wave_size) as ex:
            futs = {ex.submit(worker, j): j for j in todo}
            for f in as_completed(futs):
                j = futs[f]
                try:
                    res = f.result()
                except Exception as exc:
                    import traceback
                    res = {"condition": j[0], "session_seed": j[1], "error": str(exc),
                           "traceback": traceback.format_exc()}
                    print(f"[SESSION ERROR {j}] {res['traceback']}", flush=True)
                wave_results.append(res)
                summaries = [s for s in summaries if not (s.get("condition") == j[0] and s.get("session_seed") == j[1])]
                summaries.append(res)
                summary_path.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
                done_keys.add((j[0], j[1]))

    c0_thread.join()
    c0_curve = json.loads((full_dir / "C0" / "curve.json").read_text(encoding="utf-8"))

    # Held-out final evaluation on 200 test seeds and 100 random-goal shift seeds.
    print("=== FINAL HELD-OUT TEST EVALUATION ===", flush=True)
    test_rows = []
    c0_params = c0_curve.get("best_params", ps.DEFAULT_PARAMS)
    c0_code = (full_dir / "C0" / "best_policy.py").read_text(encoding="utf-8") if (full_dir / "C0" / "best_policy.py").exists() else (ROOT / "skeleton_clean.py").read_text(encoding="utf-8")
    c0_test = evaluate_frozen_on_splits(pool, c0_code, c0_params, seeds, "C0")
    test_rows.append({"condition": "C0", "session_seed": 0, **c0_test,
                      "best_val_metrics": c0_curve.get("best_val_metrics")})

    # Also matched-budget C0 references for every LLM session (C0 inner train episodes vs session inner train episodes).
    c0_curve_pts = c0_curve.get("curve", [])
    sessions = [s for s in json.loads(summary_path.read_text(encoding="utf-8")) if "best_params" in s]

    # Matched-budget C0 lookup table on Test: evaluate C0 at checkpoint indices nearest to LLM sessions' train budgets.
    for s in sessions:
        cond, sseed = s["condition"], s["session_seed"]
        sdir = full_dir / f"{cond}_s{sseed}"
        code = Path(s["code_file"]).read_text(encoding="utf-8")
        params = s["best_params"]
        row = {"condition": cond, "session_seed": sseed,
               "best_val_metrics": s["best_val_metrics"],
               "ledger": s["ledger"], "wall_s": s["wall_s"]}
        row.update(evaluate_frozen_on_splits(pool, code, params, seeds, f"{cond}_s{sseed}_bestVal"))

        # Ablation: last candidate without elite rollback (if file exists and differs).
        last_code_file = sdir / "last_candidate_policy.py"
        last_param_file = sdir / "last_candidate_params.json"
        if last_code_file.exists() and last_param_file.exists():
            last_code = last_code_file.read_text(encoding="utf-8")
            last_params = json.loads(last_param_file.read_text(encoding="utf-8"))
            if last_code.strip() != code.strip() or last_params != params:
                row["no_rollback_last_test"] = evaluate_frozen_on_splits(pool, last_code, last_params, seeds, f"{cond}_s{sseed}_last")["test"]
        test_rows.append(row)
        # Strict matched-budget C0 comparison: pick the C0 curve entry with the most Val queries
        # whose cumulative training episodes do NOT exceed this LLM session's training episodes.
        e_budget = s["ledger"]["train_episodes"]
        eligible = [pt for pt in c0_curve_pts if pt["cum_train_episodes"] <= e_budget]
        if eligible:
            chosen = max(eligible, key=lambda pt: pt["val_query_idx"])
            c0_mb = evaluate_frozen_on_splits(pool, c0_code, chosen["params"], seeds, f"C0_matched_for_{cond}_s{sseed}")
            row["c0_matched_budget"] = {
                "llm_train_episodes": e_budget,
                "c0_train_episodes": chosen["cum_train_episodes"],
                "c0_val_queries": chosen["val_query_idx"],
                "test": c0_mb["test"],
            }
        (full_dir / "test_results.json").write_text(json.dumps(test_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    (full_dir / "test_results.json").write_text(json.dumps(test_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== FULL RUN COMPLETE ===", flush=True)
    return test_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    seeds = json.loads((ROOT / "seeds.json").read_text(encoding="utf-8"))
    print(f"Starting orchestrator mode={args.mode} with Pool({args.workers})", flush=True)
    with Pool(args.workers) as pool:
        if args.mode == "pilot":
            run_pilot(pool, seeds)
        else:
            run_full(pool, seeds, n_sessions_per_cond=args.sessions, max_iterations=args.iters)


if __name__ == "__main__":
    main()
