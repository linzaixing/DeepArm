import math

DEFAULT_PARAMS = {
    "k_pos": 1.0, "k_ang": 1.6, "rot_boost": 2.0, "rot_switch": 0.25,
    "ang_deadband": 0.06, "pos_deadband": 5.0, "k_travel": 1.0, "travel_exp": 0.75,
    "min_travel": 3.5, "max_travel": 38.0, "alpha_xy": 0.62, "alpha_rot": 0.011,
    "angle_spread_deg": 16.0, "w_move": 0.12, "w_concave": 0.25, "w_repeat": 0.6,
    "slip_angle_pen": 0.3, "push_ticks_base": 9.0, "fractions_mode": 2,
    "angle_set_mode": 0, "phase_mode": 0, "recover_mode": 1, "use_side_push": 1,
}


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _concave(edges):
    out = []
    for i in range(len(edges)):
        ax, ay = edges[i - 1][0]
        bx, by = edges[i - 1][1]
        cx, cy = edges[i][1]
        if (bx - ax) * (cy - by) - (by - ay) * (cx - bx) < 0:
            out.append(edges[i][0])
    return out


def gen_candidates(obs, history, params):
    edges = obs["edges"]
    fm = int(params.get("fractions_mode", 2))
    if fm == 0:
        fr = [0.5]
    elif fm == 1:
        fr = [0.25, 0.5, 0.75]
    elif fm == 3:
        fr = [0.18, 0.82]
    else:
        fr = [0.15, 0.38, 0.62, 0.85]
    am = int(params.get("angle_set_mode", 0))
    if am == 1:
        ams = [1.0, -1.0, 0.5, -0.5]
    elif am == 2:
        ams = [0.0, 0.5, -0.5, 1.0, -1.0]
    else:
        ams = [0.0, 1.0, -1.0]
    gx, gy, gth = obs["goal"]
    x, y, th = obs["pose"]
    dist_xy = math.hypot(gx - x, gy - y)
    dth = _wrap(gth - th)
    effort = max(max(0.0, dist_xy - params["pos_deadband"]) / 40.0,
                 max(0.0, abs(dth) - params["ang_deadband"]) / 0.12)
    bt = 18.0 * params["k_travel"] * (effort ** params["travel_exp"])
    bt = min(params["max_travel"], max(params["min_travel"], bt))
    sp = params["angle_spread_deg"]
    cands = []
    for side, ((ax, ay), (bx, by)) in enumerate(edges):
        ex, ey = bx - ax, by - ay
        L = math.hypot(ex, ey)
        if L < 1e-6:
            continue
        nx, ny = -ey / L, ex / L
        for f in fr:
            cx, cy = ax + f * (bx - ax), ay + f * (by - ay)
            for m in ams:
                ang = m * sp
                if abs(ang) > 50.0:
                    continue
                ar = math.radians(ang)
                ux = nx * math.cos(ar) - ny * math.sin(ar)
                uy = nx * math.sin(ar) + ny * math.cos(ar)
                ts = [bt]
                if effort < 2.5 or bt > 12.0:
                    ts.append(max(params["min_travel"], 0.5 * bt))
                for tv in ts:
                    cands.append((side, f, ang, tv, cx, cy, ux, uy))
    return cands


def score_candidate(cand, obs, history, params):
    side, f, ang, tv, cx, cy, ux, uy = cand
    gx, gy, gth = obs["goal"]
    x, y, th = obs["pose"]
    com_x, com_y = obs["com"]
    px, py = obs["pusher"]
    rad = obs["radius"]
    adt = abs(_wrap(gth - th))
    xp = x + params["alpha_xy"] * tv * ux
    yp = y + params["alpha_xy"] * tv * uy
    lc = (cx - com_x) * uy - (cy - com_y) * ux
    dtp = params["alpha_rot"] * (lc / 45.0) * tv
    ep = math.hypot(xp - gx, yp - gy)
    ea = abs(_wrap(th + dtp - gth))
    ka = params["k_ang"]
    if adt > params["rot_switch"]:
        ka = ka * params["rot_boost"]
    pm = int(params.get("phase_mode", 0))
    if pm == 1:
        if adt > params["rot_switch"]:
            cost = ka * ea / 0.15 + 0.4 * params["k_pos"] * ep / 40.0
        else:
            cost = params["k_pos"] * ep / 40.0 + 0.6 * ka * ea / 0.15
    elif pm == 2:
        cost = params["k_pos"] * ep / 40.0 + ka * ea / 0.15
        if adt > params["rot_switch"]:
            sgn = 1.0 if _wrap(gth - th) > 0 else -1.0
            cost = cost - 0.8 * params["rot_boost"] * (lc / 45.0) * sgn
    else:
        cost = params["k_pos"] * ep / 40.0 + ka * ea / 0.15
    axp = cx - ux * (rad + 11.0)
    ayp = cy - uy * (rad + 11.0)
    cost = cost + params["w_move"] * math.hypot(axp - px, ayp - py) / 150.0
    cost = cost + params["slip_angle_pen"] * abs(ang) / 45.0
    mdc = 1e9
    for vx, vy in _concave(obs["edges"]):
        mdc = min(mdc, math.hypot(cx - vx, cy - vy))
    cost = cost + params["w_concave"] * max(0.0, (22.0 - mdc) / 22.0)
    rm = int(params.get("recover_mode", 1))
    if rm > 0 and history:
        last = history[-1]
        lp = last.get("push") if isinstance(last, dict) else None
        if lp:
            failed = last.get("status") != "ok" or last.get("d_coverage", 0.0) < -0.005
            if rm >= 2 and last.get("d_coverage", 0.0) < -0.002:
                failed = True
            if failed:
                if lp.get("side") == side:
                    cost = cost + params["w_repeat"]
                if rm == 3 and abs(lp.get("angle_deg", 0)) > 2.0 and ang * lp["angle_deg"] > 0:
                    cost = cost + 0.5 * params["w_repeat"]
    ex = cx + ux * (tv - rad)
    ey = cy + uy * (tv - rad)
    for v in (axp, ayp, ex, ey):
        if v < 24.0 or v > 488.0:
            cost = cost + 10.0
    return cost


def policy(obs, history, params):
    cands = gen_candidates(obs, history, params)
    if not cands:
        return None
    scores = [score_candidate(c, obs, history, params) for c in cands]
    best = min(range(len(cands)), key=lambda i: scores[i])
    side, f, ang, tv, cx, cy, ux, uy = cands[best]
    return {"side": side, "fraction": f, "angle_deg": round(ang, 2),
            "travel": round(tv, 2), "push_ticks": int(round(params["push_ticks_base"]))}
