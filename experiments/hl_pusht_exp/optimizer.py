"""Mixed continuous/discrete evolutionary optimizer using a shared Pool."""
from __future__ import annotations

import random
import time

import param_spec as ps
import sim_core as sc

DIM = len(ps.CONTINUOUS) + len(ps.DISCRETE)


def evaluate_population(code: str, vecs: list[list[float]], seed_specs: list[dict],
                        pool, max_pushes: int = 15) -> tuple[list[float], int, float]:
    """Evaluate each genome vector on the given (common-random-number) seed specs.

    Returns (fitness_list, episodes_used, cpu_seconds_sum). Each genome is one
    small chunk of map_async work so concurrent sessions interleave on pool.
    """
    fitnesses = []
    episodes_used = 0
    cpu_s = 0.0
    sim_pushes = 0
    sim_steps = 0
    for vec in vecs:
        params = ps.decode_unit(vec)
        tasks = [(code, s["initial_pose"], s["initial_pusher"], s["goal"], s["seed"],
                  max_pushes, params, False, False) for s in seed_specs]
        res = pool.map_async(sc._eval_one, tasks).get(timeout=900)
        summary = sc.summarize(res)
        fitnesses.append(summary["fitness"])
        episodes_used += len(res)
        cpu_s += sum(r.get("wall_s", 0.0) for r in res)
        sim_pushes += sum(r["pushes"] for r in res)
        sim_steps += sum(r["steps"] for r in res)
    return fitnesses, episodes_used, cpu_s, sim_pushes, sim_steps


def inner_optimize(code: str, seed_specs: list[dict], pool, seed: int,
                   init_vec: list[float] | None = None,
                   generations: int = 2, pop_size: int = 20,
                   crn_batch: int = 16, max_pushes: int = 15) -> dict:
    """Run a fixed-budget mixed-gene evolutionary search on `train` seeds.

    CRN subset is drawn once per inner run from `seed_specs` (train only) and
    shared by both generations to reduce comparison variance.
    """
    rng = random.Random(seed)
    base_vec = list(init_vec) if init_vec is not None else ps.encode_unit(ps.DEFAULT_PARAMS)
    crn_specs = rng.sample(list(seed_specs), min(crn_batch, len(seed_specs)))

    population = [base_vec]
    while len(population) < pop_size:
        population.append(ps.mutate_unit(base_vec, rng, sigma=0.12, p_discrete=0.25))

    best_vec, best_fit = base_vec, float("-inf")
    total_episodes = 0
    total_cpu_s = 0.0
    total_pushes = 0
    total_steps = 0
    t0 = time.perf_counter()
    history = []

    for gen in range(generations):
        sigma = 0.12 if gen == 0 else 0.07
        scored_vecs = population[:1]  # elitism: re-score leader? keep evaluated cache
        # Evaluate unique vectors once to avoid spending rollouts on duplicates.
        uniq = []
        seen = set()
        for v in population:
            key = tuple(round(x, 4) for x in v)
            if key not in seen:
                seen.add(key)
                uniq.append(v)
        fits, ep, cpu_s, sp, ss = evaluate_population(code, uniq, crn_specs, pool, max_pushes)
        total_episodes += ep
        total_cpu_s += cpu_s
        total_pushes += sp
        total_steps += ss
        pairs = sorted(zip(fits, uniq), key=lambda p: p[0], reverse=True)
        if pairs[0][0] > best_fit:
            best_fit, best_vec = pairs[0][0], list(pairs[0][1])
        history.append({"gen": gen, "best_fitness_crn": round(best_fit, 5),
                        "gen_top_crn": round(pairs[0][0], 5)})
        elites = [list(p[1]) for p in pairs[:max(4, pop_size // 4)]]
        population = [list(best_vec)] + elites
        while len(population) < pop_size:
            parent = elites[rng.randrange(len(elites))]
            child = ps.mutate_unit(parent, rng, sigma=sigma, p_discrete=0.22)
            # Guarantee non-duplicate offspring where possible.
            if sum(abs(a - b) for a, b in zip(child, best_vec)) < 1e-6:
                child = ps.mutate_unit(parent, rng, sigma=0.18, p_discrete=0.4)
            population.append(child)

    # Final winner scored on the full train seed set (all 32 seeds).
    full_tasks = [(code, s["initial_pose"], s["initial_pusher"], s["goal"], s["seed"],
                   max_pushes, ps.decode_unit(best_vec), False, False) for s in seed_specs]
    full_res = pool.map_async(sc._eval_one, full_tasks).get(timeout=900)
    total_episodes += len(full_res)
    total_cpu_s += sum(r.get("wall_s", 0.0) for r in full_res)
    total_pushes += sum(r["pushes"] for r in full_res)
    total_steps += sum(r["steps"] for r in full_res)

    return {
        "params": ps.decode_unit(best_vec),
        "vec": best_vec,
        "crn_fitness": round(best_fit, 5),
        "train_results": full_res,
        "episodes_used": total_episodes,
        "sim_pushes": total_pushes,
        "sim_steps": total_steps,
        "cpu_seconds": round(total_cpu_s, 3),
        "wall_s": round(time.perf_counter() - t0, 3),
        "inner_history": history,
    }
