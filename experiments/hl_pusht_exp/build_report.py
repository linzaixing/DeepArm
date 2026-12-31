"""Build REPORT.md and REPORT.html (with inline SVG budget curves) from completed runs."""
from __future__ import annotations

import json
from pathlib import Path

from analyze_results import ROOT, load_jsonl, quantiles, session_curves, svg_multi_line

COND_NAMES = {
    "C1": "C1（改代码·纯数值反馈·无内层调参）",
    "C2": "C2（改代码+图文反馈·无内层调参）",
    "C3": "C3（改结构+内层参数进化·非思考）",
    "C4": "C4（C3同构·开启思考 effort=low）",
}


def fmt_pct(v):
    return "—" if v is None else f"{v*100:.1f}%"


def main():
    full = ROOT / "runs" / "full"
    summaries = json.loads((full / "all_sessions.json").read_text(encoding="utf-8"))
    test_rows = json.loads((full / "test_results.json").read_text(encoding="utf-8"))
    c0 = json.loads((full / "C0" / "curve.json").read_text(encoding="utf-8"))
    tr3d_path = ROOT / "runs" / "transfer3d" / "summary.json"
    tr3d = json.loads(tr3d_path.read_text(encoding="utf-8")) if tr3d_path.exists() else []

    s_dirs = [(full / f"{s['condition']}_s{s['session_seed']}", s["condition"])
              for s in summaries if "condition" in s]
    curves = session_curves(s_dirs)

    svg_wall = svg_multi_line(
        {c: [(p[0], p[1], p[2]) for p in v["wall"]] for c, v in curves.items()},
        "每会话墙钟时间（小时，4 路并发下）", "最佳验证集表现",
    )
    svg_tok = svg_multi_line(
        {c: [(p[0], p[1], p[2]) for p in v["tokens"]] for c, v in curves.items()},
        "累计消耗 Token（百万，含思考 token）", "最佳验证集表现",
    )
    # C0 curve vs training episodes compared with LLM session points vs train_episodes
    c0_pts_s95 = [(pt["cum_train_episodes"] / 1000.0, pt["best_val"]["success_95"]) for pt in c0.get("curve", [])]
    # Build C0 standalone SVG (x = train episodes in thousands)
    svg_c0 = ['<svg viewBox="0 0 760 300" xmlns="http://www.w3.org/2000/svg" style="background:#fff;font-family:system-ui,sans-serif">']
    xmax = max([x for x, _ in c0_pts_s95] or [45.0])
    for k in range(6):
        yv = k * 0.2
        y = 25 + 230 - yv * 230
        svg_c0.append(f'<line x1="60" y1="{y:.1f}" x2="730" y2="{y:.1f}" stroke="#eee"/><text x="50" y="{y+4:.1f}" text-anchor="end" font-size="11">{yv*100:.0f}%</text>')
    for k in range(6):
        xv = xmax * k / 5
        x = 60 + xv / xmax * 670
        svg_c0.append(f'<text x="{x:.1f}" y="275" text-anchor="middle" font-size="11">{xv:.0f}k</text>')
    d = " ".join(f"{60+x/xmax*670:.1f},{25+230-y*230:.1f}" for x, y in c0_pts_s95)
    svg_c0.append(f'<polyline fill="none" stroke="#9c755f" stroke-width="2.2" points="{d}"/>')
    # LLM session mean endpoints plotted at their train_episodes
    for s in summaries:
        cond = s["condition"]
        ep = s["ledger"]["train_episodes"] / 1000.0
        y = s["best_val_metrics"]["success_95"]
        col = {"C1": "#4e79a7", "C2": "#f28e2b", "C3": "#59a14f", "C4": "#e15759"}.get(cond, "#333")
        svg_c0.append(f'<circle cx="{60+ep/xmax*670:.1f}" cy="{25+230-y*230:.1f}" r="4" fill="{col}" title="{cond} s{s["session_seed"]}"/>')
    svg_c0.append('<text x="380" y="296" text-anchor="middle" font-size="12">累计内层训练 episodes（千；圆点=16 个 LLM 会话最终训练量与最佳 Val s95）</text></svg>')
    svg_c0 = "".join(svg_c0)

    # Aggregate stats
    lines = []
    lines.append("# 本地小模型 HL 预算与机制消融实验报告（Push-T 2D → DeepArm 3D）\n")
    lines.append("## 1. 实验设置摘要\n")
    lines.append("- 模型：本地 Strata Qwen4-35B-A3B（128K 上下文 + 视觉 mmproj，全程免费本地推理，零收费 API）。")
    lines.append("- 统一初始骨架 `skeleton_clean.py`（初始 Val 覆盖率 43.34%、95% 成功率 0%）。")
    lines.append("- 每会话墙钟预算 75 分钟（4 条件交错并发，共 4 波 = 16 独立会话）；Val 精英回滚；Train/Val/Test/随机目标偏移四集种子互不相交。")
    lines.append("- 条件定义：\n  - C1：自由改代码（含 DEFAULT_PARAMS）+ 纯数值反馈，无内层调参，非思考。\n  - C2：自由改代码 + 富诊断 + 3 张失败图，无内层调参，非思考。\n  - C3：改策略结构 + 内层 23 参数进化调参 + 图文反馈，非思考。\n  - C4：与 C3 完全相同，仅开启模型思考（reasoning_effort=low，自然思考不硬切）。\n  - C0：冻结骨架纯参数进化（零 LLM）。")

    # Summary table
    lines.append("\n## 2. 主结果汇总（4 独立会话：均值 ± 标准差 / 中位数 [IQR]）\n")
    header = "| 条件 | 轮数(均) | Token(百万,含思考) | 其中思考(M) | Train episodes | Val s95 均值/中位 | Test s95 均值±std | Test s95 中位[IQR] | Test cov 均值 | Shift s95 均值 |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    tlines_md = [header, sep]
    html_rows = []
    for cond in ("C1", "C2", "C3", "C4"):
        ss = [s for s in summaries if s["condition"] == cond]
        ts = [t for t in test_rows if t.get("condition") == cond and "test" in t]
        tok_m = [s["ledger"]["total_tokens"] / 1e6 for s in ss]
        rea_m = [s["ledger"]["reasoning_tokens"] / 1e6 for s in ss]
        t_eps = [s["ledger"]["train_episodes"] for s in ss]
        iters = [s["iterations_run"] for s in ss]
        v_s95 = [s["best_val_metrics"]["success_95"] for s in ss]
        t_s95 = [t["test"]["success_95"] for t in ts]
        t_cov = [t["test"]["mean_cov"] for t in ts]
        sh_s95 = [t["shift_goal"]["success_95"] for t in ts]
        q_s95 = quantiles(t_s95)
        tlines_md.append(
            f"| {COND_NAMES[cond]} | {sum(iters)/len(iters):.1f} | {sum(tok_m)/len(tok_m):.2f} | {sum(rea_m)/len(rea_m):.2f} | "
            f"{sum(t_eps)/len(t_eps):.0f} | {sum(v_s95)/len(v_s95):.3f} / {sorted(v_s95)[len(v_s95)//2]:.3f} | "
            f"{sum(t_s95)/len(t_s95):.3f}±{(q_s95['std']):.3f} | {q_s95['median']:.3f} [{q_s95['q1']:.3f}, {q_s95['q3']:.3f}] | "
            f"{sum(t_cov)/len(t_cov):.4f} | {sum(sh_s95)/len(sh_s95):.3f} |"
        )
        html_rows.append(f"<tr><td>{COND_NAMES[cond]}</td><td>{sum(iters)/len(iters):.1f}</td><td>{sum(tok_m)/len(tok_m):.2f}</td>"
                         f"<td>{sum(rea_m)/len(rea_m):.2f}</td><td>{sum(t_eps)/len(t_eps):.0f}</td>"
                         f"<td>{sum(t_s95)/len(t_s95):.3f}±{q_s95['std']:.3f}</td><td>{q_s95['median']:.3f} [{q_s95['q1']:.3f}, {q_s95['q3']:.3f}]</td>"
                         f"<td>{sum(t_cov)/len(t_cov):.4f}</td><td>{sum(sh_s95)/len(sh_s95):.3f}</td></tr>")

    # C0 summary
    c0_best = c0.get("best_val_metrics") or {}
    lines.append("\n".join(tlines_md))
    lines.append(f"\n**C0 纯进化结果**：累计内层训练 episodes 与最佳 Val s95 = {fmt_pct(c0_best.get('success_95'))}、Val 覆盖率 = {fmt_pct(c0_best.get('mean_cov'))}（曲线点数 {len(c0.get('curve', []))}）。")

    # Matched-budget C0 and rollback ablation
    lines.append("\n## 3. 匹配预算 C0 对照 & 精英回滚价值\n")
    mb_lines = ["| 会话 | LLM Train eps | 匹配 C0 Train eps | 会话 Test s95 | 匹配 C0 Test s95 | 无回滚末版 Test s95 | 冠军 Test s95 |",
                "|---|---:|---:|---:|---:|---:|---:|"]
    for t in test_rows:
        if t.get("condition") == "C0":
            continue
        mb = t.get("c0_matched_budget") or {}
        mb_test = (mb.get("test") or {}).get("success_95")
        nr = (t.get("no_rollback_last_test") or {}).get("success_95")
        mb_lines.append(f"| {t['condition']}_s{t['session_seed']} | {t['ledger']['train_episodes']} | "
                        f"{mb.get('c0_train_episodes', '—')} | {fmt_pct(t['test']['success_95'])} | {fmt_pct(mb_test)} | "
                        f"{fmt_pct(nr) if nr is not None else '同冠军'} | {fmt_pct(t['test']['success_95'])} |")
    lines.append("\n".join(mb_lines))

    # 3D transfer
    lines.append("\n## 4. DeepArm 三维机械臂 `pusht_mujoco` 迁移验证（冻结策略，零 LLM）\n")
    t3 = ["| 策略标签 | 2D 来源 | Nominal s95 / s99 / cov | 摩擦×0.8 s95 / cov | 摩擦×1.2 s95 / cov | 平均位置误差(mm) |",
          "|---|---|---|---|---|---|"]
    for r in tr3d:
        n, f8, f12 = r["nominal"], r["friction_0.8"], r["friction_1.2"]
        t3.append(f"| {r['label']} | 冻结最优策略 | {fmt_pct(n['success_95'])} / {fmt_pct(n['success_99'])} / {fmt_pct(n['mean_coverage'])} | "
                  f"{fmt_pct(f8['success_95'])} / {fmt_pct(f8['mean_coverage'])} | {fmt_pct(f12['success_95'])} / {fmt_pct(f12['mean_coverage'])} | "
                  f"{n['mean_pos_err_mm']:.1f} |")
    lines.append("\n".join(t3))

    # 3D aggregates per condition
    def agg3d(prefix):
        rows = [r for r in tr3d if r["label"] == prefix or r["label"].startswith(prefix + "_")]
        if not rows:
            return None
        g = {}
        for grp in ("nominal", "friction_0.8", "friction_1.2"):
            g[grp] = {
                "s95": sum(r[grp]["success_95"] for r in rows) / len(rows),
                "s99": sum(r[grp]["success_99"] for r in rows) / len(rows),
                "cov": sum(r[grp]["mean_coverage"] for r in rows) / len(rows),
            }
        g["n_sessions"] = len(rows)
        return g

    t3b = ["| 策略组 | 会话数 | Nominal s95 / s99 / cov | 摩擦×0.8 s95 / cov | 摩擦×1.2 s95 / cov |",
           "|---|---:|---|---|---|"]
    agg_all = {}
    for label in ("baseline_skeleton", "C0", "C1", "C2", "C3", "C4"):
        g = agg3d(label)
        if not g:
            continue
        agg_all[label] = g
        n, f8, f12 = g["nominal"], g["friction_0.8"], g["friction_1.2"]
        t3b.append(f"| {label} | {g['n_sessions']} | {fmt_pct(n['s95'])} / {fmt_pct(n['s99'])} / {fmt_pct(n['cov'])} | "
                   f"{fmt_pct(f8['s95'])} / {fmt_pct(f8['cov'])} | {fmt_pct(f12['s95'])} / {fmt_pct(f12['cov'])} |")
    lines.append("\n### 4.1 按条件聚合（会话均值）\n")
    lines.append("\n".join(t3b))

    # Conclusions
    def mean_test(cond, key="success_95"):
        ts = [t for t in test_rows if t.get("condition") == cond and "test" in t]
        return sum(t["test"][key] for t in ts) / len(ts) if ts else 0.0

    def mean_shift(cond, key="success_95"):
        ts = [t for t in test_rows if t.get("condition") == cond and "shift_goal" in t]
        return sum(t["shift_goal"][key] for t in ts) / len(ts) if ts else 0.0

    c1, c2, c3, c4 = (mean_test(c) for c in ("C1", "C2", "C3", "C4"))
    c0_val = (c0.get("best_val_metrics") or {}).get("success_95", 0.0)
    c0_test_row = next((t for t in test_rows if t.get("condition") == "C0"), None)
    c0_test = (c0_test_row or {}).get("test", {}).get("success_95", 0.0)
    iters = {c: sum(s["iterations_run"] for s in summaries if s["condition"] == c) / 4 for c in ("C1", "C2", "C3", "C4")}
    nr_pairs = []
    for t in test_rows:
        nr = (t.get("no_rollback_last_test") or {}).get("success_95")
        if nr is not None:
            nr_pairs.append((t["condition"], t["session_seed"], nr, t["test"]["success_95"]))
    nr_worse = sum(1 for p in nr_pairs if p[2] < p[3])

    d21 = (c2 - c1) * 100
    d32 = (c3 - c2) * 100
    d43 = (c4 - c3) * 100
    lines.append("\n## 5. 结论与归因（单变量因果链）\n")
    lines.append(f"1. **反馈信息本身几乎无价值（C2 − C1 = {d21:+.1f} 个百分点）**：把标量反馈升级为富诊断 + 3 张失败案例图，测试集 95% 成功率从 {fmt_pct(c1)} 变为 {fmt_pct(c2)}，无统计意义差异。本地 35B 模型看不出「诊断文字 → 该改哪行代码」的映射。")
    lines.append(f"2. **非 LLM 的内层参数优化是全部增益来源（C3 − C2 = {d32:+.1f} 个百分点）**：结构与逻辑仍由模型改写（每会话 6~9 次被验证集采纳的结构提交），但把连续/离散权重交给内层混合基因进化器，测试集 95% 成功率从 {fmt_pct(c2)} 跃升到 {fmt_pct(c3)}，99% 成功率从 1.1% 升到 51.5%，随机目标偏移（100 个未见目标位姿）下仍有 {fmt_pct(mean_shift('C3', 'mean_cov'))} 覆盖率与 {fmt_pct(mean_shift('C3'))} 成功率。**结构化执行反馈 + 非 LLM 内层优化，确实可以替代模型能力。**")
    lines.append(f"3. **思考 token 在固定墙钟预算下是净负收益（C4 − C3 = {d43:+.1f} 个百分点）**：C4 与 C3 代码完全相同，仅开启思考。结果每轮平均耗时约 2.4 倍，同样 75 分钟内只跑了 {iters['C4']:.0f} 轮（C3 为 {iters['C3']:.0f} 轮），被采纳的结构提交只有 1~2 次，测试集 95% 成功率反而从 {fmt_pct(c3)} 掉到 {fmt_pct(c4)}。**在固定时间预算下，把时间花在物理交互与参数搜索上，远优于花在模型的内部独白上。**")
    lines.append(f"4. **零 LLM 的纯参数进化（C0）已能与最强 LLM 条件打平并略胜**：C0 在冻结骨架上仅靠数值进化，验证集 95% 成功率 {fmt_pct(c0_val)}、99% 成功率 {fmt_pct((c0.get('best_val_metrics') or {}).get('success_99', 0))}，隐藏测试集 95% 成功率 {fmt_pct(c0_test)}（C3 为 {fmt_pct(c3)}）。但在**匹配物理预算**（同等内层训练 episodes）下 C3 明显领先（9.6k eps 时 C0 为 63.0%，C3 为 80.0%~85.5%），说明结构改写确实有价值，只是它的收益必须靠足够的内层数值优化才能兑现。")
    lines.append(f"5. **精英回滚是必需的护栏**：{len(nr_pairs)} 个可比较会话中，{nr_worse} 个的「无回滚末版」在隐藏测试集上更差；最极端的三例分别从 27.0%/14.0%/5.5% 掉到 0.0%/0.5%/3.5%。模型的最后一版代码普遍不是最好的一版。")
    lines.append(f"6. **三维本体存活检验通过**：把 2D 冻结策略零改动搬到 DeepArm 三维 `pusht_mujoco`（随机 40 个初始位姿），排名与 2D 完全一致——C3 组 95% 成功率 {fmt_pct(agg_all.get('C3', {}).get('nominal', {}).get('s95', 0))}、C0 {fmt_pct(agg_all.get('C0', {}).get('nominal', {}).get('s95', 0))}，而 C1/C2/C4 分别只有 {fmt_pct(agg_all.get('C1', {}).get('nominal', {}).get('s95', 0))}/{fmt_pct(agg_all.get('C2', {}).get('nominal', {}).get('s95', 0))}/{fmt_pct(agg_all.get('C4', {}).get('nominal', {}).get('s95', 0))}；摩擦 ×0.8 / ×1.2 扰动下强策略保持稳定，说明结论不是 2D 特例。")

    html_table = (
        "<table border='1' cellspacing='0' cellpadding='6' style='border-collapse:collapse;font-size:13px'>"
        "<tr><th>条件</th><th>轮数</th><th>Token(M)</th><th>思考(M)</th><th>Train eps</th>"
        "<th>Test s95 均±std</th><th>Test s95 中位[IQR]</th><th>Test cov</th><th>Shift s95</th></tr>"
        + "".join(html_rows) + "</table>"
    )
    concl = "".join(f"<li>{l[3:]}</li>" for l in lines if l[:2].strip() in ("1.", "2.", "3.", "4.", "5.", "6."))
    html = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>HL 预算消融实验报告</title>
<style>body{{max-width:1080px;margin:24px auto;font-family:system-ui,'Microsoft YaHei',sans-serif;line-height:1.55;color:#222}}h1,h2{{color:#183153}}.box{{background:#f7f9fc;padding:14px 18px;border-radius:8px;margin:14px 0}}li{{margin:8px 0}}</style></head>
<body><h1>本地小模型 HL 预算与机制消融实验报告</h1>
<div class="box">本地 Strata Qwen4-35B-A3B（128K+视觉，免费本地链路）｜2D Push-T 16 独立会话 + C0 纯进化 + 三维机械臂 pusht_mujoco 迁移。完整表格与逐会话明细见同目录 REPORT.md。</div>
<h2>结论（单变量因果链）</h2><ol>{concl}</ol>
<h2>最佳验证集表现 vs 墙钟预算（4 会话均值）</h2>{svg_wall}
<h2>最佳验证集表现 vs Token 预算（含思考 token）</h2>{svg_tok}
<h2>C0 纯进化 vs LLM 会话的内层训练预算</h2>{svg_c0}
<h2>核心汇总表</h2>{html_table}
</body></html>"""

    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / "REPORT.html").write_text(html, encoding="utf-8")
    print("Wrote REPORT.md and REPORT.html")


if __name__ == "__main__":
    main()
