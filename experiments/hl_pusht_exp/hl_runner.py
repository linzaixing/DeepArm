"""Unified outer Heuristic Learning runner for conditions C1-C4 (and pure-opt C0 helpers)."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import time
from pathlib import Path

import llm_client as lc
import param_spec as ps
import sim_core as sc
from optimizer import inner_optimize
from render_utils import render_push_pair

ROOT = Path(__file__).resolve().parent

PARAM_DESC = {
    "k_pos": "位置误差在综合损失中的权重 (0.2~4.0)",
    "k_ang": "角度误差基础权重 (0.2~6.0)",
    "rot_boost": "角度误差超 rot_switch 时的额外权重倍率 (0.5~6.0)",
    "rot_switch": "判定需要旋转优先的角度阈值 rad (0.05~0.8)",
    "ang_deadband": "角度死区 rad (0.01~0.25)",
    "pos_deadband": "位置死区 px (1~25)",
    "k_travel": "推程整体增益系数 (0.3~2.5)",
    "travel_exp": "推程随误差增长的指数 (0.4~1.3)",
    "min_travel": "最小推程 px (1~12)",
    "max_travel": "最大推程 px (14~52)",
    "alpha_xy": "前向预测模型中的平移响应系数 (0.2~1.2)",
    "alpha_rot": "前向预测模型中的旋转响应系数 (0.002~0.03)",
    "angle_spread_deg": "候选斜推角相对内法线的偏移幅度 (4~38 度)",
    "w_move": "推杆接近距离的惩罚权重 (0~0.8)",
    "w_concave": "接触点靠近 T 形凹角的惩罚权重 (0~1.5)",
    "w_repeat": "重复上一失败推法的惩罚权重 (0~2.5)",
    "slip_angle_pen": "斜推角滑移惩罚权重 (0~2.0)",
    "push_ticks_base": "推动阶段指令步数 (4~20，越大推得越充分/越慢)",
    "fractions_mode": "接触位置集合档位 0=[0.5], 1=[0.25,0.5,0.75], 2=[0.15,0.38,0.62,0.85], 3=[0.18,0.82]",
    "angle_set_mode": "候选偏角集合档位 0=(0,±spread), 1=(±spread,±0.5spread), 2=(0,±0.5spread,±spread)",
    "phase_mode": "选择模式档位 0=连续综合损失, 1=旋转/平移硬切换阶段, 2=额外纯力矩项加权",
    "recover_mode": "上一推失败后的恢复惩罚档位 0=关闭, 1=罚同边, 2=加强失败判定, 3=额外反向惩罚",
    "use_side_push": "是否允许侧边候选参与的开关 0/1",
}

SYSTEM_PROMPT = """你是离线改进机械臂推块策略代码的工程师（Heuristic Learning）。运行时策略是纯 Python 代码，不允许调用神经网络、不允许访问仿真器内部状态。

【任务目标】用圆推杆在最多 15 次推送内把 T 形块推到目标位姿。覆盖率 success_95 = coverage>=0.95（文献标准），success_99 = coverage>=0.99（严格标准）。希望两个成功率尽量高、平均覆盖率接近 1、推数尽量少。

【接口契约（严格遵守，键名不可猜错）】
- 函数签名：必须定义顶层函数 policy(obs, history, params) 并返回动作 dict。
- obs 字典键：
  - "pose": (x, y, theta) 块刚体原点坐标与角度（角度 rad，可正可负，环绕 pi）
  - "com": (cx, cy) T 形块精确面积形心的世界坐标（算力臂请用 com，不要用 pose[:2]）
  - "goal": (gx, gy, gtheta) 目标位姿
  - "coverage": 当前块与目标轮廓面积交并比（0~1）
  - "pusher": (px, py) 圆推杆中心当前位置
  - "edges": 长度为 8 的列表，每项 ((ax, ay), (bx, by))，为当前块 8 条边世界坐标（逆时针轮廓）。A->B 边的内法线为 (-ey/L, ex/L)。side 就是 edges 的下标 0..7，且 side 固定在块局部形状上随块旋转。
  - "radius": 推杆半径（15.0）
  - "workspace": (23.0, 23.0, 489.0, 489.0) 推杆中心安全边界
- 返回动作 dict：
  {"side": 整数0..7, "fraction": 0.0~1.0 接触点在 A->B 上的比例位置, "angle_deg": -60~60 推方向相对内法线的偏角(度), "travel": 0.5~58 推入深度(像素，推头越过接触面的深度), "push_ticks": 3~28 推动阶段保持目标指令的步数(越大推得越充分但也更慢)}
- 仿真执行方式：推杆先从当前位置沿避障路径走到接触点外侧 (radius+11) 像素的接近点，再直线推到终点 (contact + u*(travel - radius))，最后撤回并静置到块稳定。所以 angle_deg 同时决定了接近方向；接近路径擦到块会被记为 approach_contact 失败！
- history 列表：本局之前各推的记录 dict，含 push（动作字典）、status（"ok" / "out_of_bounds" / "unreachable" / "approach_contact" / "no_contact" / "invalid_action"）、d_x, d_y（块质心/刚体原点实测位移 px）、d_angle_deg（实测角度变化，单位度）、coverage_before, coverage_after, d_coverage。所有数值访问请用 .get 防止缺键。

【已验证的物理规律（供参考，可用 history 实测修正）】
- 力矩 r x u = (contact_x - com_x)*u_y - (contact_y - com_y)*u_x：r×u > 0 时实测块的 theta 增大；r×u < 0 时 theta 减小。
- 从块形心到接触点距离越远力臂越大旋转越明显；在形心附近的内法线正推主要平移。
- 斜推角绝对值越大越容易沿边滑移，接近路径离块越近越容易在到达接近点前误碰块。
- 接近点和终点坐标必须在 [23, 489] 内，否则会判 out_of_bounds 不执行。终点公式 end = contact + u*(travel - 15)，因此 travel 小于 15 时终点中心在接触面外侧，是合理的小推程。

【沙箱硬限制（违反即整版代码作废）】
- 只能 `import math`，禁止任何其他 import；禁止读写文件；禁止 while 循环（只能用 for 循环，range 常量上限 500）；禁止双下划线名字或属性；代码总长不超过 330 行。
- 不要依赖 shapely/numpy，用 math.hypot/cos/sin/atan2 即可。

【代码风格与输出格式】
- 代码简洁、括号配对仔细：不写注释、不写 docstring、少空行，总长控制在 200 行以内（硬上限 230 行）。
- 只输出一个 ```python 代码块，代码块结束后不要写任何解释文字，不要省略号占位。宁可少改几行也要保证语法完全正确。"""


def _parses_policy(code: str) -> bool:
    import ast
    if "def policy" not in code:
        return False
    try:
        tree = ast.parse(code)
        return any(isinstance(n, ast.FunctionDef) and n.name == "policy" for n in tree.body)
    except SyntaxError:
        return False


def _salvage_lines(code: str) -> str | None:
    lines = code.splitlines()
    # Try dropping trailing non-code/prose or incomplete tail lines (up to 80 lines).
    min_keep = max(1, len(lines) - 80)
    for end in range(len(lines), min_keep - 1, -1):
        cand = "\n".join(lines[:end]).strip()
        if _parses_policy(cand):
            return cand
    return None


def extract_code(text: str) -> tuple[str, bool, bool]:
    """Return (code, salvaged_flag, repaired_flag); prefer complete fenced code blocks."""
    import ast
    blocks = []
    pos = 0
    while True:
        start = text.find("```", pos)
        if start < 0:
            break
        end = text.find("```", start + 3)
        if end < 0:
            break
        block = text[start + 3:end]
        stripped_b = block.lstrip()
        if stripped_b.startswith("python"):
            block = stripped_b[6:]
        elif stripped_b.startswith("py"):
            block = stripped_b[2:]
        blocks.append(block.strip())
        pos = end + 3
    for b in blocks:
        if _parses_policy(b):
            return b, False, False
    for b in blocks:
        fixed = sc.repair_syntax(b)
        if fixed is not None and _parses_policy(fixed):
            return fixed, False, True
    candidates = list(blocks)
    idx_imp = text.find("import math")
    if idx_imp >= 0:
        candidates.append(text[idx_imp:].strip())
    for c in candidates:
        s = _salvage_lines(c)
        if s:
            return s, True, False
    # Report exact compiler error on the best candidate so retry feedback is actionable.
    target = blocks[0] if blocks else (candidates[-1] if candidates else text)
    try:
        ast.parse(target)
        raise ValueError("module parsed but has no top-level def policy(obs, history, params)")
    except SyntaxError as ex:
        lines = target.splitlines()
        bad = lines[ex.lineno - 1].strip() if ex.lineno and 0 < ex.lineno <= len(lines) else ""
        raise ValueError(f"SyntaxError at module line {ex.lineno}: {ex.msg}; offending line: `{bad}`") from ex


def classify_failures(results):
    cats = {"near_goal_pos": 0, "near_goal_ang": 0, "pos_and_ang_off": 0,
            "low_coverage_stuck": 0, "angle_oscillation": 0, "never_contacted_well": 0}
    for r in results:
        if r["success_95"]:
            continue
        pe, ae = r["pos_err"], r["angle_err_deg"]
        trace = r.get("trace") or []
        flips = 0
        prev_sign = 0
        for t in trace:
            da = t.get("d_angle_deg", 0.0)
            s = 1 if da > 1.0 else (-1 if da < -1.0 else 0)
            if s and prev_sign and s != prev_sign:
                flips += 1
            if s:
                prev_sign = s
        if r["status_counts"].get("no_contact", 0) >= 5 or r["status_counts"].get("policy_error", 0) > 0:
            cats["never_contacted_well"] += 1
        elif pe < 22.0 and ae >= 12.0:
            cats["near_goal_pos"] += 1  # position close, angle is main culprit
        elif ae < 10.0 and pe >= 20.0:
            cats["near_goal_ang"] += 1  # angle close, position is main culprit
        elif pe >= 20.0 and ae >= 10.0:
            cats["pos_and_ang_off"] += 1
        else:
            cats["low_coverage_stuck"] += 1
        if flips >= 3 and ae >= 10.0:
            cats["angle_oscillation"] += 1
    # Rename keys into self-explanatory Chinese labels for prompt clarity.
    return {
        "位置已基本到位但角度差(>=12度)的局数": cats["near_goal_pos"],
        "角度已基本到位但位置偏差大(>=20px)的局数": cats["near_goal_ang"],
        "位置和角度同时偏差大的局数": cats["pos_and_ang_off"],
        "推数耗尽仍卡死的局数": cats["low_coverage_stuck"],
        "角度来回震荡(>=3次变向)的局数": cats["angle_oscillation"],
        "多推无有效接触或代码报错的局数": cats["never_contacted_well"],
    }


def build_diagnostics(train_results, seed_specs):
    total_pushes = sum(sum(r["status_counts"].values()) for r in train_results)
    st = {}
    for r in train_results:
        for k, v in r["status_counts"].items():
            st[k] = st.get(k, 0) + v
    st_pct = {k: round(100.0 * v / max(1, total_pushes), 1) for k, v in st.items()}

    failed = [r for r in train_results if not r["success_95"]]
    # Pick worst cases with diverse failure signatures.
    failed_sorted = sorted(failed, key=lambda r: (r["coverage"], r["pos_err"]))
    picked, seen_sig = [], set()
    for r in failed_sorted:
        sig = (r["status_counts"].get("out_of_bounds", 0) > 0,
               r["status_counts"].get("approach_contact", 0) > 2,
               "ang" if r["angle_err_deg"] > 20 else "pos")
        if len(picked) < 4 and (sig not in seen_sig or len(picked) < 2):
            seen_sig.add(sig)
            picked.append(r)
    for r in failed_sorted:
        if len(picked) >= 4:
            break
        if r not in picked:
            picked.append(r)

    cases = []
    for r in picked:
        brief_trace = []
        for t in (r.get("trace") or [])[-5:]:
            if isinstance(t.get("push"), dict):
                p = t["push"]
                brief_trace.append({
                    "side": p["side"], "f": p["fraction"], "ang": p["angle_deg"],
                    "travel": p["travel"], "ticks": p.get("push_ticks"),
                    "st": t.get("status"), "dx": t.get("d_x"), "dy": t.get("d_y"),
                    "dth_deg": t.get("d_angle_deg"), "cov": f"{t.get('coverage_before')}->{t.get('coverage_after')}",
                })
            else:
                brief_trace.append({"st": t.get("status"), "p": t.get("push")})
        cases.append({
            "seed": r["seed"],
            "initial_pose_deg": [round(r["initial_pose"][0], 1), round(r["initial_pose"][1], 1), round(math.degrees(r["initial_pose"][2]), 1)],
            "final_coverage": r["coverage"],
            "final_pos_err_px": r["pos_err"],
            "final_ang_err_deg": r["angle_err_deg"],
            "pushes_used": r["pushes"],
            "status_counts": r["status_counts"],
            "last_5_pushes": brief_trace,
        })

    # Render up to 3 failure images.
    images = []
    for r in picked[:3]:
        try:
            png = render_push_pair(r, r["local_vertices"])
            images.append("data:image/png;base64," + base64.b64encode(png).decode("ascii"))
        except Exception:
            pass

    diag = {
        "push_status_percentages": st_pct,
        "failure_cause_counts_out_of_32": classify_failures(train_results),
        "representative_failures": cases,
    }
    return diag, images


def params_for_eval(condition: str, code: str, defaults: dict | None, opt_params: dict | None):
    if condition in ("C1", "C2"):
        merged = dict(ps.DEFAULT_PARAMS)
        if defaults:
            merged.update(defaults)
        return merged
    return opt_params or dict(ps.DEFAULT_PARAMS)


def run_llm_session(condition: str, session_seed: int, pool, seeds: dict,
                    max_iterations: int = 24, run_dir: Path | None = None,
                    token_cap: int = 3_000_000, wall_cap_s: int = 4 * 3600,
                    thinking_effort: str = "medium", thinking_budget: int = 1200,
                    base_code_file: str = "skeleton_clean.py", verbose: bool = True) -> dict:
    """Run one complete outer HL session.

    condition: C1 (free code, scalar feedback), C2 (free code, rich+image feedback),
               C3 (structure only + inner optimizer, non-thinking),
               C4 (same as C3, thinking enabled with `thinking_effort`).
    """
    assert condition in ("C1", "C2", "C3", "C4", "C4b")
    base_cond = "C4" if condition.startswith("C4") else condition
    thinking = base_cond == "C4"
    use_inner_opt = base_cond in ("C3", "C4")
    rich_feedback = base_cond in ("C2", "C3", "C4")

    run_dir = run_dir or (ROOT / "runs" / f"{condition}_s{session_seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    hist_path = run_dir / "history.jsonl"

    base_code = (ROOT / base_code_file).read_text(encoding="utf-8")
    current_code = base_code
    champion_code = base_code
    champion_vec = ps.encode_unit(ps.DEFAULT_PARAMS)
    champion_params = dict(ps.DEFAULT_PARAMS)

    t0 = time.perf_counter()
    ledger = {
        "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
        "cached_tokens": 0, "total_tokens": 0, "llm_calls": 0,
        "train_episodes": 0, "val_episodes": 0, "sim_pushes": 0, "sim_steps": 0,
        "inner_wall_s": 0.0, "llm_wall_s": 0.0, "invalid_edits": 0, "retries": 0,
        "syntax_repairs": 0,
    }

    def eval_code(code, params, seed_specs, use_defaults=False, keep_trace=True):
        tasks = [(code, s["initial_pose"], s["initial_pusher"], s["goal"], s["seed"],
                  15, params, keep_trace, use_defaults) for s in seed_specs]
        res = pool.map_async(sc._eval_one, tasks).get(timeout=1200)
        ledger["train_episodes" if seed_specs is seeds["train"] else "val_episodes"] += len(res)
        ledger["sim_pushes"] += sum(r["pushes"] for r in res)
        ledger["sim_steps"] += sum(r["steps"] for r in res)
        return res

    # Initial baseline evaluation on Train and Val (shared by all conditions as iter-0 reference).
    init_train_res = eval_code(base_code, champion_params, seeds["train"])
    init_val_res = eval_code(base_code, champion_params, seeds["val"])
    init_train_m = sc.summarize(init_train_res)
    best_val_m = sc.summarize(init_val_res)
    best_val_key = (best_val_m["fitness"], best_val_m["success_99"], best_val_m["success_95"])
    ledger["init_train_metrics"] = init_train_m
    ledger["init_val_metrics"] = best_val_m
    (run_dir / "best_policy.py").write_text(base_code, encoding="utf-8")
    (run_dir / "best_params.json").write_text(json.dumps(champion_params, indent=2), encoding="utf-8")

    champion_train_m = init_train_m
    champion_diag = None
    champion_images = []
    if rich_feedback:
        champion_diag, champion_images = build_diagnostics(init_train_res, seeds["train"])
    feedback_m = champion_train_m
    feedback_diag = champion_diag
    feedback_images = champion_images
    last_attempt_note = "初始基线。"
    recent_attempts = []
    last_it = 0

    for it in range(1, max_iterations + 1):
        if ledger["total_tokens"] >= token_cap or (time.perf_counter() - t0) > wall_cap_s:
            break
        last_it = it
        feedback_m = champion_train_m
        feedback_diag = champion_diag
        feedback_images = champion_images

        param_lines = "\n".join(f"- {k}: {desc}" for k, desc in PARAM_DESC.items())
        if use_inner_opt:
            mode_block = f"""【你的权限：只改策略结构与打分逻辑（C3/C4 模式）】
- 下方 `policy(obs, history, params)` 代码的参数 params 由外部数值优化器自动调优，Harness 会忽略代码里 DEFAULT_PARAMS 的数值。
- 你负责改进候选接触点的生成方式、平移/旋转权重怎么权衡、如何预测下一步效果、失败后如何换策略等离散逻辑。
- 所有可调权重请从 params 里读取（用 params["..."]），可用键如下（键名固定，不要发明优化器不认识的新键；结构内部少量阈值常数可写死）：
{param_lines}
- 输出模块只需 import math 和策略相关函数（不必包含 DEFAULT_PARAMS）。Harness 每次拿到你的新结构后会用固定预算跑数值优化器调 params，再把调优后的训练集成绩反馈给你。"""
        else:
            mode_block = f"""【你的权限：自由修改完整策略代码与 DEFAULT_PARAMS（{condition} 模式）】
- 你可以自由修改完整模块代码（包括函数逻辑和你自己写在 DEFAULT_PARAMS 里的数值常数，也可以增删自定义参数键，只要 policy 能从 params 里读到）。
- Harness 运行时会直接采用你代码里 `DEFAULT_PARAMS` 的值作为 params 传给 `policy(obs, history, params)`，所以必须保证 `DEFAULT_PARAMS` 包含你代码用到的所有键。
- 默认 params 键及含义如下，可改数值、可增删，也可在逻辑中直接用常数：
{param_lines}"""

        feedback_obj = {
            "train_metrics": {
                "success_95_rate": feedback_m["success_95"],
                "success_99_rate": feedback_m["success_99"],
                "mean_coverage": feedback_m["mean_cov"],
                "mean_pushes_per_episode": feedback_m["mean_pushes"],
                "mean_pos_err_px": feedback_m["mean_pos_err"],
                "mean_angle_err_deg": feedback_m["mean_angle_err_deg"],
                "push_status_totals": feedback_m["status_totals"],
                "policy_error_rate": feedback_m["policy_error_rate"],
                "first_error_message": feedback_m["error_sample"],
            },
            "harness_note": last_attempt_note,
            "recent_attempts_train_only": recent_attempts[-6:],
        }
        if rich_feedback and feedback_diag is not None:
            feedback_obj["diagnostics"] = feedback_diag

        user_text = f"""{mode_block}

【当前冠军策略代码（由 Harness 按独立验证集成绩选出的最优版本，请基于它继续改进）】
```python
{current_code}
```

【训练集（32 个种子）实测反馈】
{json.dumps(feedback_obj, ensure_ascii=False)}
"""
        if rich_feedback and feedback_images:
            user_text += "\n【代表性失败案例配图】附带的图片左图为上一推执行前（绿线=目标轮廓，橙块=当前块，蓝点=推杆，红点红线=上一推接触点与推终点方向），右图为该推结束并静置后的状态。请结合图像和上面的数值诊断找问题。\n"

        sys_prompt = SYSTEM_PROMPT
        if thinking:
            sys_prompt += "\n【思考预算软约束】思考阶段请直接抓重点，控制在 1200 token 以内：只快速选定 2~3 个最关键的结构改进点并想好参数读取方式，就立即结束思考开始写代码，不要反复推敲穷举。写完代码前逐段确认括号闭合。"
        sys_prompt += "\n【改动方式提醒】优先在现有函数内部修改与组合逻辑，保持结构清晰（完整模块建议在 200 行以内，正确性优先）。"
        messages = [{"role": "system", "content": sys_prompt}]
        if rich_feedback and feedback_images:
            content = [{"type": "text", "text": user_text}]
            for u in feedback_images[:3]:
                content.append({"type": "image_url", "image_url": {"url": u}})
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": user_text})

        max_tokens = 16000 if thinking else 5000
        call = lc.chat(messages, max_tokens=max_tokens, temperature=0.35,
                       thinking=thinking, effort=thinking_effort if thinking else None,
                       budget_tokens=thinking_budget if thinking else None)
        (run_dir / f"llm_raw_it{it}_try1.txt").write_text(
            (call["content"] or "") + "\n\n=== REASONING ===\n" + (call["reasoning"] or "")[-4000:], encoding="utf-8")
        ledger["llm_calls"] += 1
        ledger["llm_wall_s"] += call["elapsed_s"]
        for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_tokens", "total_tokens"):
            ledger[k] += call["usage"].get(k, 0)

        candidate_code = None
        code_err = None
        salvaged_flag = False
        repaired_flag = False
        if call["ok"] and call["content"]:
            try:
                cand, salvaged_flag, repaired_flag = extract_code(call["content"])
                import ast as _ast
                tree = _ast.parse(cand)
                if repaired_flag:
                    ledger["syntax_repairs"] += 1
                sc.validate_ast(tree, max_lines=230, source=cand)
                sc.load_policy(cand)
                candidate_code = cand
            except Exception as exc:
                code_err = f"{type(exc).__name__}: {str(exc)[:200]}"
        else:
            code_err = call.get("error") or f"empty content (finish_reason={call.get('finish_reason')})"

        # One immediate repair retry if code is invalid (skip when truncated by max_tokens to avoid re-burning long thinking).
        if candidate_code is None and call.get("finish_reason") != "length":
            ledger["retries"] += 1
            retry_msgs = list(messages)
            retry_msgs[-1] = dict(messages[-1])
            if isinstance(retry_msgs[-1]["content"], list):
                c_list = list(retry_msgs[-1]["content"])
                c_list[0] = dict(c_list[0])
                c_list[0]["text"] += f"\n\n【紧急修正】你上次输出未通过校验：{code_err}。请重新输出完整的、语法正确的策略模块代码块，确保定义 policy(obs, history, params)，且不要遗漏 DEFAULT_PARAMS（C1/C2 模式）或函数。"
            else:
                retry_msgs[-1]["content"] += f"\n\n【紧急修正】你上次输出未通过校验：{code_err}。请重新输出完整的、语法正确的策略模块代码块。"
            retry_msgs.append({
                "role": "user",
                "content": (
                    f"上面是你上一次不完整的回复片段（供你定位出错行）：\n```\n{(call['content'] or '')[:1500]}\n```\n"
                    f"校验器报错为：{code_err}\n"
                    "请把括号/语法修正后，重新完整输出整个策略模块（放在一个 ```python ... ``` 代码块里）。"
                ),
            })
            rcall = lc.chat(retry_msgs, max_tokens=max_tokens, temperature=0.2,
                            thinking=thinking, effort=thinking_effort if thinking else None,
                            budget_tokens=thinking_budget if thinking else None)
            (run_dir / f"llm_raw_it{it}_try2.txt").write_text(
                (rcall["content"] or "") + "\n\n=== REASONING ===\n" + (rcall["reasoning"] or "")[-4000:], encoding="utf-8")
            ledger["llm_calls"] += 1
            ledger["llm_wall_s"] += rcall["elapsed_s"]
            for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_tokens", "total_tokens"):
                ledger[k] += rcall["usage"].get(k, 0)
            call = rcall
            if call["ok"] and call["content"]:
                try:
                    cand, salvaged_flag, repaired_flag = extract_code(call["content"])
                    import ast as _ast
                    tree = _ast.parse(cand)
                    if repaired_flag:
                        ledger["syntax_repairs"] += 1
                    sc.validate_ast(tree, max_lines=230, source=cand)
                    sc.load_policy(cand)
                    candidate_code = cand
                    code_err = None
                except Exception as exc:
                    code_err = f"retry {type(exc).__name__}: {str(exc)[:200]}"
            else:
                code_err = call.get("error") or "retry empty content"

        opt_info = None
        if candidate_code is not None:
            if use_inner_opt:
                opt_info = inner_optimize(
                    candidate_code, seeds["train"], pool, seed=session_seed * 1000 + it,
                    init_vec=champion_vec, generations=2, pop_size=20, crn_batch=16,
                )
                opt_params = opt_info["params"]
                train_res = opt_info["train_results"]
                ledger["train_episodes"] += opt_info["episodes_used"]
                ledger["sim_pushes"] += opt_info["sim_pushes"]
                ledger["sim_steps"] += opt_info["sim_steps"]
                ledger["inner_wall_s"] += opt_info["wall_s"]
            else:
                fn, defaults = sc.load_policy(candidate_code)
                eval_params = params_for_eval(condition, candidate_code, defaults, None)
                opt_params = eval_params
                train_res = eval_code(candidate_code, opt_params, seeds["train"], use_defaults=False)
                # eval_code already added 32 train_episodes; push count added by eval_code.

            (run_dir / "last_candidate_policy.py").write_text(candidate_code, encoding="utf-8")
            (run_dir / "last_candidate_params.json").write_text(json.dumps(opt_params, indent=2), encoding="utf-8")
            train_m = sc.summarize(train_res)
            val_res = eval_code(candidate_code, opt_params, seeds["val"], use_defaults=False)
            val_m = sc.summarize(val_res)
            val_key = (val_m["fitness"], val_m["success_99"], val_m["success_95"])

            accepted_champion = False
            if val_key > best_val_key:
                best_val_key = val_key
                best_val_m = val_m
                champion_code = candidate_code
                champion_params = opt_params
                if use_inner_opt and opt_info is not None:
                    champion_vec = opt_info["vec"]
                champion_train_m = train_m
                if rich_feedback:
                    champion_diag, champion_images = build_diagnostics(train_res, seeds["train"])
                (run_dir / "best_policy.py").write_text(candidate_code, encoding="utf-8")
                (run_dir / "best_params.json").write_text(json.dumps(opt_params, indent=2), encoding="utf-8")
                accepted_champion = True

            current_code = champion_code  # elite parent: always mutate the champion

            recent_attempts.append({
                "it": it, "train_cov": round(train_m["mean_cov"], 4),
                "train_s95": round(train_m["success_95"], 4),
                "train_fit": round(train_m["fitness"], 4),
                "accepted": accepted_champion,
            })
            last_attempt_note = (
                f"下方指标与配图均属于【当前冠军代码】本身（冠军 train 平均覆盖率 {champion_train_m['mean_cov']:.4f}）。"
                + ("你第 %d 轮的新版本刷新了验证集最佳纪录，已成为当前冠军，请继续在其基础上改进。" if accepted_champion
                   else "你第 %d 轮的新版本未刷新验证集最佳纪录，Harness 已回滚，请换一个改进方向、基于冠军代码再试。") % it
            )
            row = {
                "iteration": it, "wall_s": round(time.perf_counter() - t0, 2),
                "salvaged": salvaged_flag,
                "llm_elapsed_s": call["elapsed_s"], "llm_usage": call["usage"],
                "code_hash": hashlib.md5(candidate_code.encode()).hexdigest()[:10],
                "accepted_champion": accepted_champion,
                "train": train_m, "val": val_m, "best_val": best_val_m,
                "inner_episodes": opt_info["episodes_used"] if opt_info else 0,
                "ledger_snapshot": {k: ledger[k] for k in ("total_tokens", "reasoning_tokens", "train_episodes", "val_episodes", "sim_pushes", "inner_wall_s", "llm_wall_s")},
            }
        else:
            ledger["invalid_edits"] += 1
            recent_attempts.append({"it": it, "invalid": True, "err": (code_err or "")[:120]})
            last_attempt_note = f"下方指标与配图属于【当前冠军代码】本身。你第 {it} 轮代码未通过沙箱校验（{code_err}），Harness 保留上一版冠军代码，请基于冠军代码检查语法与沙箱限制后重新输出。"
            row = {
                "iteration": it, "wall_s": round(time.perf_counter() - t0, 2),
                "invalid_edit": True, "error": code_err, "best_val": best_val_m,
                "ledger_snapshot": {k: ledger[k] for k in ("total_tokens", "reasoning_tokens", "train_episodes", "val_episodes", "sim_pushes")},
            }

        with hist_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if verbose:
            print(f"[{condition} s{session_seed} it{it}] best_val_cov={best_val_m['mean_cov']:.4f} "
                  f"s99={best_val_m['success_99']:.3f} s95={best_val_m['success_95']:.3f} "
                  f"tokens={ledger['total_tokens']} train_eps={ledger['train_episodes']} "
                  f"wall={time.perf_counter()-t0:.0f}s", flush=True)

        # Early stop if validation is already essentially perfect on 99% metric.
        if best_val_m["success_99"] >= 0.999 and best_val_m["success_95"] >= 0.999:
            break

    elapsed = time.perf_counter() - t0
    saved_params = json.loads((run_dir / "best_params.json").read_text(encoding="utf-8"))
    summary = {
        "condition": condition, "session_seed": session_seed,
        "iterations_run": last_it,
        "wall_s": round(elapsed, 2), "ledger": ledger,
        "init_train": init_train_m, "init_val": ledger["init_val_metrics"],
        "best_val_metrics": best_val_m,
        "best_params": saved_params,
        "code_file": str(run_dir / "best_policy.py"),
        "params_file": str(run_dir / "best_params.json"),
    }
    ledger["best_val"] = best_val_m
    ledger["init_train"] = init_train_m
    ledger["init_val"] = ledger["init_val_metrics"]
    (run_dir / "session_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
