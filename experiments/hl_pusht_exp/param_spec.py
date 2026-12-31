"""Harness-owned parameter schema shared by C0-C4.

Continuous entries: (key, low, high, init, step_scale)
Discrete entries: (key, [allowed values], init)
"""
from __future__ import annotations

import random

CONTINUOUS = [
    ("k_pos", 0.2, 4.0, 1.0, 0.18),
    ("k_ang", 0.2, 6.0, 1.6, 0.18),
    ("rot_boost", 0.5, 6.0, 2.0, 0.20),
    ("rot_switch", 0.05, 0.8, 0.25, 0.15),
    ("ang_deadband", 0.01, 0.25, 0.06, 0.15),
    ("pos_deadband", 1.0, 25.0, 5.0, 0.15),
    ("k_travel", 0.3, 2.5, 1.0, 0.15),
    ("travel_exp", 0.4, 1.3, 0.75, 0.12),
    ("min_travel", 1.0, 12.0, 3.5, 0.15),
    ("max_travel", 14.0, 52.0, 38.0, 0.12),
    ("alpha_xy", 0.2, 1.2, 0.62, 0.15),
    ("alpha_rot", 0.002, 0.030, 0.011, 0.15),
    ("angle_spread_deg", 4.0, 38.0, 16.0, 0.15),
    ("w_move", 0.0, 0.8, 0.12, 0.2),
    ("w_concave", 0.0, 1.5, 0.25, 0.2),
    ("w_repeat", 0.0, 2.5, 0.6, 0.2),
    ("slip_angle_pen", 0.0, 2.0, 0.3, 0.2),
    ("push_ticks_base", 4.0, 20.0, 9.0, 0.15),
]

DISCRETE = [
    ("fractions_mode", [0, 1, 2, 3], 2),
    ("angle_set_mode", [0, 1, 2], 0),
    ("phase_mode", [0, 1, 2], 0),
    ("recover_mode", [0, 1, 2, 3], 1),
    ("use_side_push", [0, 1], 1),
]

DEFAULT_PARAMS = {}
for _k, _lo, _hi, _init, _s in CONTINUOUS:
    DEFAULT_PARAMS[_k] = _init
for _k, _vals, _init in DISCRETE:
    DEFAULT_PARAMS[_k] = _init

CONT_KEYS = [c[0] for c in CONTINUOUS]
DISC_KEYS = [d[0] for d in DISCRETE]


def clip_continuous(key, value):
    for k, lo, hi, init, s in CONTINUOUS:
        if k == key:
            return min(hi, max(lo, float(value)))
    raise KeyError(key)


def clean_params(raw: dict) -> dict:
    out = dict(DEFAULT_PARAMS)
    for k in CONT_KEYS:
        if k in raw:
            try:
                out[k] = clip_continuous(k, raw[k])
            except (TypeError, ValueError):
                pass
    for k, vals, init in DISCRETE:
        if k in raw:
            try:
                v = int(raw[k])
                if v in vals:
                    out[k] = v
            except (TypeError, ValueError):
                pass
    return out


def decode_unit(vec) -> dict:
    """Decode normalized vector (continuous in [0,1], discrete as raw indices) to params."""
    params = {}
    for i, (k, lo, hi, init, s) in enumerate(CONTINUOUS):
        u = min(1.0, max(0.0, float(vec[i])))
        params[k] = round(lo + u * (hi - lo), 5)
    offset = len(CONTINUOUS)
    for j, (k, vals, init) in enumerate(DISCRETE):
        idx = int(round(float(vec[offset + j])))
        idx = min(len(vals) - 1, max(0, idx))
        params[k] = vals[idx]
    return params


def encode_unit(params: dict) -> list[float]:
    p = clean_params(params)
    vec = []
    for k, lo, hi, init, s in CONTINUOUS:
        vec.append((p[k] - lo) / (hi - lo))
    for k, vals, init in DISCRETE:
        vec.append(float(vals.index(p[k])))
    return vec


def mutate_unit(vec, rng: random.Random, sigma=0.12, p_discrete=0.25):
    child = list(vec)
    for i, (k, lo, hi, init, s) in enumerate(CONTINUOUS):
        if rng.random() < 0.8:
            u = child[i] + rng.gauss(0.0, sigma * s / 0.15)
            child[i] = min(1.0, max(0.0, u))
    offset = len(CONTINUOUS)
    for j, (k, vals, init) in enumerate(DISCRETE):
        if rng.random() < p_discrete:
            child[offset + j] = float(rng.randrange(len(vals)))
    return child
