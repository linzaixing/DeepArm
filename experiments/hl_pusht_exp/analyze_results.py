"""Aggregate full 2D ablation + C0 + 3D transfer results into tables and a self-contained HTML report."""
from __future__ import annotations

import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def quantiles(xs):
    if not xs:
        return {"n": 0}
    xs = sorted(xs)
    q = st.quantiles(xs, n=4) if len(xs) >= 4 else [xs[0], xs[len(xs)//2], xs[-1]]
    return {
        "n": len(xs), "mean": st.mean(xs), "median": st.median(xs), "std": st.pstdev(xs) if len(xs) > 1 else 0.0,
        "q1": q[0], "q3": q[2], "min": xs[0], "max": xs[-1],
    }


def load_jsonl(p: Path):
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def series_points(rows):
    pts = [{"wall_h": 0.0, "tokens_m": 0.0, "train_eps": 0,
            "val_cov": rows["init_val"]["mean_cov"] if "init_val" in rows else None}]
    return pts


def session_curves(run_dirs):
    """Return mean best_val curve across sessions interpolated on shared wall/token grids."""
    series = {c: [] for c in ("C1", "C2", "C3", "C4")}
    for sdir, cond in run_dirs:
        hist = load_jsonl(sdir / "history.jsonl")
        summ = json.loads((sdir / "session_summary.json").read_text(encoding="utf-8")) if (sdir / "session_summary.json").exists() else {}
        init_cov = (summ.get("init_val") or {}).get("mean_cov", 0.4334)
        init_s95 = (summ.get("init_val") or {}).get("success_95", 0.0)
        pts = [(0.0, 0.0, 0, init_cov, init_s95)]
        for h in hist:
            snap = h.get("ledger_snapshot", {})
            bv = h.get("best_val") or {}
            pts.append((
                h.get("wall_s", 0) / 3600.0,
                snap.get("total_tokens", 0) / 1e6,
                snap.get("train_episodes", 0),
                bv.get("mean_cov", init_cov),
                bv.get("success_95", init_s95),
            ))
        series[cond].append(pts)

    def interp(pts, idx, x):
        if x <= pts[0][idx]:
            return pts[0][3], pts[0][4]
        for a, b in zip(pts, pts[1:]):
            if a[idx] <= x <= b[idx]:
                if b[idx] == a[idx]:
                    return b[3], b[4]
                t = (x - a[idx]) / (b[idx] - a[idx])
                return a[3] + t * (b[3] - a[3]), a[4] + t * (b[4] - a[4])
        return pts[-1][3], pts[-1][4]

    curves = {}
    for cond, s_list in series.items():
        if not s_list:
            continue
        max_wall = min(s[-1][0] for s in s_list)
        grid_w = [max_wall * k / 25 for k in range(26)]
        cw = []
        for x in grid_w:
            vals = [interp(s, 0, x) for s in s_list]
            cw.append((x, st.mean(v[0] for v in vals), st.mean(v[1] for v in vals)))
        max_tok = min(s[-1][1] for s in s_list)
        grid_t = [max_tok * k / 25 for k in range(26)]
        ct = []
        for x in grid_t:
            vals = [interp(s, 1, x) for s in s_list]
            ct.append((x, st.mean(v[0] for v in vals), st.mean(v[1] for v in vals)))
        curves[cond] = {"wall": cw, "tokens": ct}
    return curves


def svg_multi_line(series_dict, xlabel, ylabel, width=760, height=380, ymax=1.05, c0_pts=None):
    colors = {"C1": "#4e79a7", "C2": "#f28e2b", "C3": "#59a14f", "C4": "#e15759", "C0": "#9c755f"}
    L, R, T, B = 62, 30, 24, 48
    pw, ph = width - L - R, height - T - B
    xmax = max([s[-1][0] for s in series_dict.values()] + ([max(p[0] for p in c0_pts)] if c0_pts else [1.0]) or [1.0]) or 1.0

    def sx(x):
        return L + x / xmax * pw

    def sy(y):
        return T + ph - min(max(y, 0.0), ymax) / ymax * ph

    out = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" style="background:#fff;font-family:system-ui,sans-serif">']
    for k in range(6):
        yv = ymax * k / 5
        y = sy(yv)
        out.append(f'<line x1="{L}" y1="{y:.1f}" x2="{width-R}" y2="{y:.1f}" stroke="#eee"/>')
        out.append(f'<text x="{L-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#555">{yv*100:.0f}%</text>')
    for k in range(6):
        xv = xmax * k / 5
        x = sx(xv)
        out.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{T+ph}" stroke="#f4f4f4"/>')
        out.append(f'<text x="{x:.1f}" y="{T+ph+18}" text-anchor="middle" font-size="11" fill="#555">{xv:.2f}</text>')
    out.append(f'<text x="{width/2:.0f}" y="{height-8}" text-anchor="middle" font-size="12" fill="#333">{xlabel}</text>')
    out.append(f'<text x="14" y="{T+ph/2:.0f}" font-size="12" fill="#333" transform="rotate(-90 14,{T+ph/2:.0f})" text-anchor="middle">{ylabel}</text>')

    # Solid line = mean success@95, dashed = mean coverage.
    for cond, pts in series_dict.items():
        if len(pts) < 2:
            continue
        d_cov = " ".join(f"{sx(p[0]):.1f},{sy(p[1]):.1f}" for p in pts)
        d_s95 = " ".join(f"{sx(p[0]):.1f},{sy(p[2]):.1f}" for p in pts)
        col = colors.get(cond, "#333")
        out.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{d_s95}"/>')
        out.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.4" stroke-dasharray="5,4" opacity="0.75" points="{d_cov}"/>')
    if c0_pts:
        d_c0 = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in c0_pts)
        out.append(f'<polyline fill="none" stroke="{colors["C0"]}" stroke-width="2" stroke-dasharray="2,3" points="{d_c0}"/>')

    lx = width - 170
    out.append(f'<rect x="{lx-8}" y="{T}" width="168" height="104" fill="#fff" opacity="0.9" stroke="#ddd"/>')
    for i, (cond, col) in enumerate(colors.items()):
        if cond != "C0" and cond not in series_dict:
            continue
        out.append(f'<line x1="{lx}" y1="{T+14+i*16}" x2="{lx+22}" y2="{T+14+i*16}" stroke="{col}" stroke-width="2"/>')
        out.append(f'<text x="{lx+28}" y="{T+18+i*16}" font-size="11" fill="#333">{cond}</text>')
    out.append(f'<text x="{lx}" y="{T+94}" font-size="10" fill="#666">实线=s95 虚线=cov</text>')
    out.append("</svg>")
    return "".join(out)


def main():
    full = ROOT / "runs" / "full"
    summaries = json.loads((full / "all_sessions.json").read_text(encoding="utf-8")) if (full / "all_sessions.json").exists() else []
    test_rows = json.loads((full / "test_results.json").read_text(encoding="utf-8")) if (full / "test_results.json").exists() else []
    c0_path = full / "C0" / "curve.json"
    c0 = json.loads(c0_path.read_text(encoding="utf-8")) if c0_path.exists() else {}
    tr3d_path = ROOT / "runs" / "transfer3d" / "summary.json"
    tr3d = json.loads(tr3d_path.read_text(encoding="utf-8")) if tr3d_path.exists() else []

    by_cond = {}
    for cond in ("C1", "C2", "C3", "C4"):
        ss = [s for s in summaries if s.get("condition") == cond]
        ts = [t for t in test_rows if t.get("condition") == cond and "test" in t]
        entry = {
            "n_sessions": len(ss),
            "val_cov": quantiles([s["best_val_metrics"]["mean_cov"] for s in ss if "best_val_metrics" in s]),
            "val_s95": quantiles([s["best_val_metrics"]["success_95"] for s in ss if "best_val_metrics" in s]),
            "val_s99": quantiles([s["best_val_metrics"]["success_99"] for s in ss if "best_val_metrics" in s]),
            "test_cov": quantiles([t["test"]["mean_cov"] for t in ts]),
            "test_s95": quantiles([t["test"]["success_95"] for t in ts]),
            "test_s99": quantiles([t["test"]["success_99"] for t in ts]),
            "shift_cov": quantiles([t["shift_goal"]["mean_cov"] for t in ts if "shift_goal" in t]),
            "shift_s95": quantiles([t["shift_goal"]["success_95"] for t in ts if "shift_goal" in t]),
            "tokens_m": quantiles([s["ledger"]["total_tokens"] / 1e6 for s in ss]),
            "reasoning_m": quantiles([s["ledger"]["reasoning_tokens"] / 1e6 for s in ss]),
            "train_eps": quantiles([s["ledger"]["train_episodes"] for s in ss]),
            "wall_min": quantiles([s["wall_s"] / 60 for s in ss]),
            "iters": quantiles([s["iterations_run"] for s in ss]),
            "invalid_rate": [sum(s["ledger"]["invalid_edits"] for s in ss) / max(1, sum(s["iterations_run"] for s in ss))],
            "sessions_detail": [
                {
                    "seed": s["session_seed"], "iters": s["iterations_run"],
                    "val_s95": s["best_val_metrics"]["success_95"], "val_cov": s["best_val_metrics"]["mean_cov"],
                    "test_s95": next((t["test"]["success_95"] for t in ts if t["session_seed"] == s["session_seed"]), None),
                    "test_cov": next((t["test"]["mean_cov"] for t in ts if t["session_seed"] == s["session_seed"]), None),
                    "test_s99": next((t["test"]["success_99"] for t in ts if t["session_seed"] == s["session_seed"]), None),
                    "shift_s95": next((t["shift_goal"]["success_95"] for t in ts if t["session_seed"] == s["session_seed"] and "shift_goal" in t), None),
                    "tokens_m": round(s["ledger"]["total_tokens"] / 1e6, 3),
                    "reason_m": round(s["ledger"]["reasoning_tokens"] / 1e6, 3),
                    "train_eps": s["ledger"]["train_episodes"],
                    "invalid": s["ledger"]["invalid_edits"],
                    "c0_matched_test_s95": next((t.get("c0_matched_budget", {}).get("test", {}).get("success_95") for t in ts if t["session_seed"] == s["session_seed"]), None),
                    "last_no_rb_test_s95": next(((t.get("no_rollback_last_test") or {}).get("success_95") for t in ts if t["session_seed"] == s["session_seed"]), None),
                    "last_no_rb_test_cov": next(((t.get("no_rollback_last_test") or {}).get("mean_cov") for t in ts if t["session_seed"] == s["session_seed"]), None),
                }
                for s in ss
            ],
        }
        by_cond[cond] = entry

    out = {"by_condition": by_cond, "c0": {k: v for k, v in c0.items() if k != "curve"} if c0 else {},
           "c0_curve_len": len(c0.get("curve", [])), "transfer_3d": tr3d}
    (ROOT / "analysis_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({c: {k: (round(v["mean"], 4) if isinstance(v, dict) and "mean" in v else v)
                          for k, v in e.items() if k != "sessions_detail"}
                      for c, e in by_cond.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
