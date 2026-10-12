#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
力矩辨识 —— 解出各臂关节的「URDF 轴向符号 sign」与「零位偏移 m0」

为什么需要这两个量
------------------
URDF 关节角 q 与电机读数 m 之间差一个仿射映射::

    q = sign × (m − m0)              (sign = ±1)

  * ``sign`` 错 → 重力前馈方向反 → **重力补偿变成「重力放大」**（极其危险）
  * ``m0`` 错 → 前馈力矩数值整体错位（ID3 在 q≈0 处 τ≈6 N·m，
    错位 0.7 rad 就足以让补偿力矩把臂往下压）

两者都必须在使能运动之前确定。注意 ``gravity.py`` 目前只吃 ``joint_signs``、
**没有吃零位偏移**，所以辨识出的 ``m0`` 必须一并接进去（见本文末尾说明）。

判据：为什么用力矩
------------------
静止时电机输出的力矩就是用来抵消重力的那个力矩::

    τ_meas(j)  =  sign_j × τ_urdf_j(q)     其中 q = sign ⊙ (m − m0)

``τ_urdf`` 由 Pinocchio RNEA 在该姿态算出来。采几个**不同姿态**后，
把 (sign, m0) 当自由参数做拟合，残差最小的那一组就是解。

⚠️ 可辨识性（务必理解，否则会误信结果）
--------------------------------------
1. **单姿态存在镜像简并**：把 sign 翻转、同时把 m0 平移 ``2·atan(−A/B)``
   （A、B 是该姿态下 τ_urdf 的正弦系数）能得到**完全相同**的力矩预测。
   该平移量随姿态变化，因此**必须采多个差异够大的姿态**才能打破简并。
2. **ID1（底座偏航）的重力矩恒等于 0**（转轴与重力平行，实测证实转动它对
   其它关节的重力矩影响恰为 0）→ 力矩里根本不含它的任何信息，
   **原理上不可判**。
   **ID4（腕部回转）** 的转轴沿小臂，其自身重力矩很小（≈0.1 N·m，噪声量级），
   但转动它会带动腕部质量，**其它关节**的重力矩会变（≈0.6 N·m），
   所以 ID4 的 ``m0`` 可解、``sign`` 仍按约定保留 +1。
   对这两个关节：
     * ``sign`` 保留占位值 +1，结果里标注「不可判 / 约定」
     * ``m0``：ID4 由拟合解出；ID1 取测绘零位
       （``pose_survey_result.json`` 的「零位」）作为 **q=0 的约定**
   该约定对重力补偿无影响（τ≈0），但对回零 / 软限位有影响，
   因此必须与文档、代码保持一致。
   工具还会对这两个关节做**符号检验**（两种符号各拟一次、比代价），
   若数据明显支持 −1 会直接提示。
3. 若某关节在采样姿态下**实测力矩几乎不变** → 说明姿态差异不够，
   该关节同样不可判（工具会把它排除并标出来）。

安全设计（务必逐条阅读）
------------------------
  * 使能**全部 6 个关节**并保持在实测位置（只使能一个会让其余关节下坠）。
  * 只做「静态保持」：目标位置 = 使能瞬间的实测位置，全关节不主动运动。
  * 活动窗口 = 起始位置 ± ``--window``（默认 0.30 rad），增量钳制阶跃变斜坡。
  * 独立看门狗线程：心跳超时 / 反馈异常 / 任一关节偏离目标超 ``--sag``
    立即 ``emergency_stop()``。
  * 任何退出路径（正常 / Ctrl-C / 异常）都执行 ``disable()``。
    ⚠️ 失能后电机不再出力，机械臂会因重力下坠，请提前托住或让它处于低姿态。
  * **读数前提**：采样时机械臂必须**完全由电机托住**，
    不能靠在支架 / 桌面 / 人手上（那部分重力不经过电机，力矩反馈会偏小）。

用法::

    # 推荐：清空全部历史样本，从头一次性录完所有姿态（按 q 退出才落盘）
    python -m arm_control.sign_identify --record --fresh

    # 拟合并输出结果（注意：--out 会整体覆盖映射文件，跑完需甄别合并、只取 scale）
    python -m arm_control.sign_identify --solve --out arm_control\sign_mapping.solve_new.json

    # 采集 1 个姿态（使能 → 静态保持 → 读 6 关节位置+力矩 → 失能）
    python -m arm_control.sign_identify --record

    # 一次采集 3 个姿态（每个姿态之间会提示你把臂摆到别的位置）
    python -m arm_control.sign_identify --record --poses 3

    # 查看已采集的样本
    python -m arm_control.sign_identify --list

    # 拟合（纯离线，不动电机；会自动读测绘结果出软限位建议）
    python -m arm_control.sign_identify --solve

    # 离线自检（用合成数据端到端验证拟合器）
    python -m arm_control.sign_identify --selftest
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import threading
import time

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

if __package__ in (None, ""):  # 支持直接 python sign_identify.py 运行
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control.arm import Arm, ArmError
    from arm_control.gravity import GravityCompensator, PINOCCHIO_AVAILABLE
    from arm_control.protocol import (
        ARM_SOFT_LIMITS,
        arm_params_map,
        max_torque_of,
    )
    from arm_control.safety import JointLimit, SafetyLimiter
    from arm_control.transport import (
        ATTransport,
        find_at_port,
        pyserial_available,
    )
else:
    from .arm import Arm, ArmError
    from .gravity import GravityCompensator, PINOCCHIO_AVAILABLE
    from .protocol import (
        ARM_SOFT_LIMITS,
        arm_params_map,
        max_torque_of,
    )
    from .safety import JointLimit, SafetyLimiter
    from .transport import ATTransport, find_at_port, pyserial_available

try:
    import pinocchio as pin
except ImportError:  # pragma: no cover
    pin = None


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
#: 臂关节（参与 URDF 重力模型）
ARM_JOINT_IDS = [1, 2, 3, 4, 5]

#: 夹爪：只参与「保持」，不参与重力映射
GRIPPER_ID = 6

#: 可由力矩辨识出 **sign**（以及 m0）的关节。
#: ID1（转轴与重力平行，实测证实转动它对其它关节重力矩的影响恰为 0）
#: 的重力矩恒等于 0 → 力矩里没有它的任何信息，**原理上不可判**。
SIGN_SOLVABLE = [2, 3, 5]

#: 符号保留占位值的关节（见 `SIGN_FIXED` 的说明）。
#: ID4 的转轴沿小臂，其**自身**重力矩很小（≈0.1 N·m，噪声量级），但转动 ID4
#: 会带动腕部质量 → 其它关节的重力矩会变（实测 ~0.6 N·m），
#: 因此 ID4 的 **m0 是可解的**（列在 `M0_ONLY`），符号仍按约定保留 +1。
SIGN_FIXED = {1: 1.0, 4: 1.0}

#: 只解 m0（sign 固定）的关节
M0_ONLY = [4]

TWO_PI = 2.0 * math.pi

_HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES_PATH = os.path.join(_HERE, "sign_identify_samples.json")
SURVEY_PATH = os.path.join(_HERE, "pose_survey_result.json")

#: 「不可判」判定阈值：实测力矩在样本间的动态范围小于该值即认为不可辨识
SPREAD_MIN_NM = 0.10

#: 「形状吻合」判定阈值：实测量与预测量在该关节上的相关系数绝对值低于该值，
#: 即认为拟合没有真正对上形状 → 该关节的 (sign, m0) 判定为**不可信**
CORR_MIN = 0.80


# ---------------------------------------------------------------------------
# 纯函数：映射 / 力矩预测 / 拟合
# ---------------------------------------------------------------------------
def motor_to_urdf(m, sign, m0):
    """电机读数 → URDF 关节角：q = sign × (m − m0)"""
    return float(sign) * (float(m) - float(m0))


def urdf_to_motor(q, sign, m0):
    """URDF 关节角 → 电机读数：m = m0 + sign × q（sign=±1，逆映射同式）"""
    return float(m0) + float(sign) * float(q)


def tau_urdf_at(comp, q_by_id):
    """用 Pinocchio RNEA 算给定 URDF 配置下的重力力矩 {关节ID: N·m}（原始 URDF 符号）"""
    q = comp._to_pin_q(q_by_id)
    v = np.zeros(comp.model.nv)
    a = np.zeros(comp.model.nv)
    tau = pin.rnea(comp.model, comp.data, q, v, a)
    return {mid: float(tau[idx]) for mid, idx in comp.joint_map.items()}


def predict_motor_torque(comp, m_by_id, sign, m0):
    """给定电机读数，预测**电机侧**力矩：τ_motor = sign × τ_urdf(q)"""
    q = {mid: motor_to_urdf(m_by_id[mid], sign[mid], m0[mid])
         for mid in comp.joint_map if mid in m_by_id}
    tau = tau_urdf_at(comp, q)
    return {mid: sign[mid] * tau[mid] for mid in tau}


def spread(values):
    """动态范围 max − min；空/单值返回 0"""
    vals = [v for v in values if v is not None]
    if len(vals) < 2:
        return 0.0
    return float(max(vals) - min(vals))


def pearson(a, b):
    """皮尔逊相关系数；任一序列无变化时返回 None（无法定义）"""
    n = len(a)
    if n < 2:
        return None
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((x - mb) ** 2 for x in b)
    if va <= 1e-12 or vb <= 1e-12:
        return None
    return float(sum((a[i] - ma) * (b[i] - mb) for i in range(n))
                 / math.sqrt(va * vb))


def joint_linear_fit(preds, meas):
    """
    对单个关节做「幅度 + 偏置」一元线性最小二乘：min Σ (meas − α·pred − b)²，
    **并约束 α ≥ 0**。

    Returns:
        (alpha, bias, sse)

    ⚠️ 为什么必须消去 α、b
    ----------------------
    真机实测（见模块文档「URDF 幅度不可信」）表明 URDF 的静态重力矩**幅度**
    与实测差 2~20 倍、且各关节比例不一致（质量/质心参数不准）。若直接比绝对值，
    拟合会被幅度误差主导 → 解出毫无意义的 (sign, m0)。
    α（幅度）、b（摩擦/零偏）恰好吸收这两类误差，剩下的残差只反映**形状**
    （相位）是否对得上 —— 而 sign/m0 的信息全在相位里。

    ⚠️ 为什么还要约束 α ≥ 0
    ----------------------
    α 是「实测力矩 / URDF 预测力矩」的比例，物理上**必为正**
    （τ_urdf 自己随姿态过零变号，但比例不会为负）。
    若允许 α<0，拟合就多出一个**符号自由度**：把 sign 选反、同时让 α 变负，
    代价完全一样 → 「sign」这个最想要的量反而变得任意。
    实测（4 个真机样本）就出现过 `sign=−1, α=−1.94`，等价于 `sign=+1, α=+1.94`。
    约束后边界解为 α=0（此时 sse=实测方差 → 代价取满，符号错误会被惩罚）。
    """
    n = len(preds)
    if n < 2:
        return (0.0, meas[0] if meas else 0.0, 0.0)
    mp = sum(preds) / n
    mm = sum(meas) / n
    vp = sum((p - mp) ** 2 for p in preds)
    vm = sum((m - mm) ** 2 for m in meas)
    if vp <= 1e-12:                 # 预测在本关节上无变化 → α 不可定，只留偏置
        return (0.0, mm, vm)
    alpha = sum((preds[i] - mp) * (meas[i] - mm) for i in range(n)) / vp
    if alpha <= 0.0:                # 约束 α≥0 下的最优解落在边界
        return (0.0, mm, vm)
    bias = mm - alpha * mp
    sse = sum((meas[i] - alpha * preds[i] - bias) ** 2 for i in range(n))
    return (float(alpha), float(bias), float(sse))


def predict_all(samples, comp, sign, m0):
    """每个样本**只跑一次** RNEA 的预测力矩列表（供不变的代价函数复用）"""
    return [predict_motor_torque(comp, s["positions_motor"], sign, m0)
            for s in samples]


def normalized_cost(samples, comp, sign, m0, targets, weights, preds=None):
    """
    加权「形状」残差 —— 对每个关节先消去幅度 α 与偏置 b，再按实测方差归一::

        per_joint = sse / Σ(m − m̄)²  =  1 − r²      （0~1 的无量纲量）

    因为已经按各关节自己的方差归一过了，``weights`` **不需要**再按动态范围
    缩放（那会变成双重归一：小关节被放大十几倍，反而主导拟合）。
    默认全 1 → 各关节等权。
    """
    if preds is None:
        preds = predict_all(samples, comp, sign, m0)
    total = 0.0
    for mid in targets:
        p = [pr[mid] for pr in preds]
        m = [s["torque_nm"][mid] for s in samples]
        _alpha, _bias, sse = joint_linear_fit(p, m)
        n = len(m)
        mean = sum(m) / n
        var = sum((v - mean) ** 2 for v in m)
        if var <= 1e-12:
            continue
        total += (weights[mid] ** 2) * (sse / var)
    return float(total)


def _grid(lo, hi, step):
    n = int(round((hi - lo) / step))
    return [lo + i * step for i in range(n + 1)]


def m0_feasible(m0, m_values, sgn, lim, tol):
    """
    该 m0 是否让**所有**采样姿态都落在该关节的限位区间内（含 ``tol`` 容差）。

    ⚠️ 为什么必须加这个约束
    ----------------------
    拟合只看形状（幅度 α 自由），而形状在**混叠**的 m0 上也常常能对上：
    实测发现 m0 偏 ~π 时相关系数仍可接近 1。那种解在数学上"好"，
    物理上却要求关节转到限位外几十度 —— 必须用限位直接排除。
    限位取 ``ARM_SOFT_LIMITS``（URDF ∩ config 的交集，已按真机行程复核过）。
    """
    if lim is None or not m_values:
        return True
    lo, hi = float(lim[0]), float(lim[1])
    return all(lo - tol <= sgn * (m - m0) <= hi + tol for m in m_values)


def _scan_joint(samples, comp, sign, m0, mid, targets, weights,
                fit_sign, coarse, fine, limits=None, tol=0.30):
    """
    固定其它关节，只扫本关节：m0 ±2π 粗扫 + 最优点附近细扫。

    只接受让所有样本姿态都落在限位内的 m0（`m0_feasible`）——
    形状混叠解（m0 偏 ~π）几乎都能被限位挡掉。

    ⚠️ 网格**必须覆盖 [−2π, +2π)**，不能只扫 [0, 2π)：
    m0 是 q=0 时的**电机连续读数**，实测可为负（本机 ID2 真值 ≈ −1.2，
    因为该关节的 URDF 零点并不在测绘认定的那个折叠姿态上）。
    只扫 [0,2π) 会把所有可行解误判为「不可行」→ 退回无约束拟合 →
    给出物理上不可能的混叠解（实测曾报 m0=+5.3567，对应限位区间 [−9.0, −5.4]）。
    同理，返回值**不能**再 `% 2π` 归一化：归一化后的值可能不可行。

    Returns:
        [(cost, sign, m0), ...] —— 按代价升序；`fit_sign=False` 时只有一条
    """
    m_vals = [s["positions_motor"][mid] for s in samples]
    lim = (limits or {}).get(mid)
    signs = (1.0, -1.0) if fit_sign else (float(sign[mid]),)
    out = []
    for s_try in signs:
        best = None
        for cand in _grid(-TWO_PI, TWO_PI, coarse):
            if not m0_feasible(cand, m_vals, s_try, lim, tol):
                continue
            c = normalized_cost(samples, comp, {**sign, mid: s_try},
                                {**m0, mid: cand}, targets, weights)
            if best is None or c < best[0]:
                best = (c, s_try, cand)
        if best is None:
            continue        # 该符号下没有任何可行 m0 → 符号本身不可行
        base = best[2]
        for cand in _grid(base - coarse, base + coarse, fine):
            if not m0_feasible(cand, m_vals, s_try, lim, tol):
                continue
            c = normalized_cost(samples, comp, {**sign, mid: s_try},
                                {**m0, mid: cand}, targets, weights)
            if c < best[0]:
                best = (c, s_try, cand)
        out.append((best[0], best[1], best[2]))
    return sorted(out)


def _descend(samples, comp, sign, m0, joints, fit_sign_set, targets, weights,
             coarse, fine, passes, limits=None, tol=0.30):
    """坐标下降：按 joints 顺序逐关节重扫（原地修改 sign / m0）"""
    for _ in range(max(1, passes)):
        for mid in joints:
            res = _scan_joint(samples, comp, sign, m0, mid, targets, weights,
                              mid in fit_sign_set, coarse, fine, limits, tol)
            if res:
                sign[mid], m0[mid] = res[0][1], res[0][2]
    return normalized_cost(samples, comp, sign, m0, targets, weights)


def _pattern_search(samples, comp, sign, m0, joints, targets, weights,
                    h0=0.06, hmin=0.002, limits=None, tol=0.30, max_iter=400):
    """
    Hooke-Jeeves 模式搜索（只动 m0，sign 固定；原地修改 m0）。

    为什么坐标下降不够：代价面在「多个关节的 m0 按特定比例**同时**移动」的方向
    上才下降（α 自由带来的耦合简并就是这样），单关节扫描走不出这种斜谷 ——
    实测会卡在离真值 ~0.08 rad 的坐标局部极小，加轮数也出不来。
    模式搜索会沿「上一步的成功方向」外推，从而沿斜谷前进。

    Returns:
        最终代价
    """
    mv = {mid: [s["positions_motor"][mid] for s in samples] for mid in joints}
    lm = {mid: (limits or {}).get(mid) for mid in joints}

    def feasible(mid, cand):
        return m0_feasible(cand, mv[mid], sign[mid], lm[mid], tol)

    full = dict(m0)          # 未参与搜索的关节（ID1 等）保持原值

    def cost(mm):
        return normalized_cost(samples, comp, sign, {**full, **mm},
                               targets, weights)

    h = float(h0)
    cur = {mid: m0[mid] for mid in joints}
    best = cost(cur)
    prev = None
    for _ in range(max_iter):
        if h < hmin:
            break
        trial = dict(cur)
        moved = False
        for mid in joints:
            for cand in (trial[mid] + h, trial[mid] - h):
                if not feasible(mid, cand):
                    continue
                t2 = dict(trial)
                t2[mid] = cand
                c = cost(t2)
                if c < best:
                    trial, best, moved = t2, c, True
        if moved and prev is not None:
            # 模式移动：沿上一步→本步的位移再外推一次（突破斜谷的关键）
            ext = {mid: trial[mid] + (trial[mid] - cur[mid]) for mid in joints}
            if all(feasible(mid, ext[mid]) for mid in joints):
                c = cost(ext)
                if c < best:
                    trial, best = ext, c
        if moved:
            prev, cur = cur, trial
        else:
            h *= 0.5
    for mid in joints:
        m0[mid] = cur[mid]
    return best


def _default_inits(joints, m0_init):
    """多起点初值：给定值 / 全零 / 若干固定偏置（含负值）/ 固定种子的伪随机"""
    joints = list(joints)
    inits = [dict(m0_init)]
    inits.append({mid: 0.0 for mid in joints})
    for k in (1.7, 2.9, 4.1, -1.7, -2.9, -4.1):
        inits.append({mid: (k * (i + 1)) % TWO_PI - math.pi for i, mid in enumerate(joints)})
    rng = random.Random(20260922)
    for _ in range(4):
        inits.append({mid: rng.uniform(-TWO_PI, TWO_PI) for mid in joints})
    return inits


def solve_mapping(samples, comp, solvable=None, m0_fit=None, fixed_sign=None,
                  m0_init=None, coarse=0.02, fine=0.002, passes=40,
                  limits=None, limit_tol=0.30, verbose=True):
    """
    拟合各关节的 (sign, m0)。

    算法：坐标下降 + 多起点。每步只重扫一个关节的 (sign, m0) ——
    m0 在 [0, 2π) 上全周粗扫再从最优点细扫，因此对**该关节**是全局搜索；
    多起点用来跳出关节之间的耦合局部极小（单姿态下的镜像简并就是这类极小）。
    由于关节之间耦合，固定轮数收敛不完，主循环会**扫到 m0 不再变化**为止
    （``passes`` 是最大轮数上限）。

    ⚠️ 拟合只看**形状**：URDF 的静态重力矩幅度与真机差很多（实测 2~20 倍且各关节
    比例不一致），所以每个关节先解析消去幅度 α 与偏置 b（见 `joint_linear_fit`），
    只比相位。结算时再用实测与预测的**相关系数 r** 判断该关节是否真的对上了形状；
    ``r < CORR_MIN`` 的关节判为不可信，``sign``/``m0`` 回退到约定值。

    Args:
        samples:  [{"positions_motor": {mid: rad}, "torque_nm": {mid: N·m}}, ...]
        comp:     `GravityCompensator`（需 pinocchio 可用）
        solvable: 由力矩解出 **sign 与 m0** 的关节，默认 `SIGN_SOLVABLE`
        m0_fit:   只解 **m0**（sign 固定）的关节，默认 `M0_ONLY`
        fixed_sign: {mid: ±1}（默认 `SIGN_FIXED`）
        m0_init:  m0 初值 {mid: rad}（例如测绘零位约定值）。
                  **同时是不可判关节回退时的 m0**，建议覆盖全部关节。
        limits:   {mid: (lo, hi)} 关节限位，用于排除形状混叠解；默认 `ARM_SOFT_LIMITS`
        limit_tol: 限位容差 rad（实测限位与表可能略有出入）

    Returns:
        dict：sign / m0 / solvable / m0_fitted / scale / bias / corr /
              sign_fixed / spread_meas / spread_pred / rmse /
              amplitude_ratio / sign_check / n_samples
    """
    if comp is None or not comp.available:
        raise RuntimeError("Pinocchio / URDF 不可用，无法拟合")
    if np is None:
        raise RuntimeError("缺少 numpy")
    if not samples:
        raise RuntimeError("没有样本，无法拟合（先用 --record 采集）")

    solvable = list(solvable if solvable is not None else SIGN_SOLVABLE)
    m0_fit = list(m0_fit if m0_fit is not None else M0_ONLY)
    fixed_sign = dict(fixed_sign if fixed_sign is not None else SIGN_FIXED)
    m0_init = dict(m0_init or {})
    limits = dict(limits if limits is not None else ARM_SOFT_LIMITS)

    ids = list(comp.joint_map)
    sign = {mid: float(fixed_sign.get(mid, 1.0)) for mid in ids}
    m0 = {mid: float(m0_init.get(mid, 0.0)) for mid in ids}

    # ---- 可辨识性：实测力矩在样本间的动态范围 ----
    spread_meas = {
        mid: spread([s["torque_nm"].get(mid) for s in samples]) for mid in ids
    }
    targets = [mid for mid in solvable if spread_meas[mid] >= SPREAD_MIN_NM]
    skipped = [mid for mid in solvable if mid not in targets]
    fit_joints = targets + [mid for mid in m0_fit if mid not in targets]
    # 代价已按各关节方差归一（见 normalized_cost），故这里等权即可
    weights = {mid: 1.0 for mid in ids}

    if verbose:
        print("  样本 {} 个".format(len(samples)))
        if len(samples) < 2:
            print("  ⚠ 只有 1 个姿态 → 所有关节的力矩动态范围都是 0，"
                  "单姿态存在镜像简并，**必然全部不可判**")
        for mid in ids:
            print("   ID{} 实测力矩动态范围 {:.4f} N·m{}".format(
                mid, spread_meas[mid],
                "" if (mid not in solvable or mid in targets) else "   ← 姿态差异不足，不可判"))
        print("  残差关节（参与代价函数）：{}".format(targets or "无"))
        if skipped:
            print("  ⚠ ID{} 实测力矩几乎不变 → 判为不可判".format(skipped))

    # ---- 各关节 m0 的可行区间（限位约束）----
    feas = {}
    for mid in ids:
        m_vals = [s["positions_motor"].get(mid) for s in samples]
        m_vals = [v for v in m_vals if v is not None]
        lim = limits.get(mid)
        feas[mid] = {int(sg): any(
            m0_feasible(c, m_vals, sg, lim, limit_tol)
            for c in _grid(-TWO_PI, TWO_PI, 0.02)) for sg in (1, -1)}
    if verbose:
        bad = [mid for mid in ids if not (feas[mid][1] or feas[mid][-1])]
        if bad:
            print("  ⚠ ID{} 在任何符号+零位下都无法落进限位 {} → "
                  "请核对限位表与符号约定".format(bad, limits))
        else:
            print("  限位可行符号：{}".format(
                {mid: [sg for sg in (1, -1) if feas[mid][sg]] for mid in ids}))

    # ---- 坐标下降 + 多起点 ----
    if targets:
        best_state = None
        best_cost = float("inf")
        for init in _default_inits(fit_joints, m0_init):
            sign_t = {mid: sign[mid] for mid in ids}
            m0_t = {mid: float(init.get(mid, m0[mid])) for mid in ids}
            try:
                c = _descend(samples, comp, sign_t, m0_t, fit_joints,
                             set(solvable), targets, weights,
                             max(coarse, 0.06), fine, 2, limits, limit_tol)
            except Exception:  # noqa: BLE001
                continue
            if c < best_cost:
                best_cost, best_state = c, (sign_t, m0_t)
        if best_state is not None:
            sign, m0 = best_state
            # 收敛式坐标下降：关节之间存在**耦合**（改 ID2 的 m0 会影响 ID3/ID5
            # 的最优值），固定轮数收敛不完 —— 每轮只把各 m0 往最优推一部分，
            # 误差按几何级数衰减。因此改为「扫到 m0 不再变化」为止。
            best_cost = float("inf")
            prev = None
            for _ in range(max(2, passes)):
                best_cost = _descend(samples, comp, sign, m0, fit_joints,
                                     set(solvable), targets, weights,
                                     coarse, fine, 1, limits, limit_tol)
                if prev is not None and max(
                        abs(m0[mid] - prev[mid]) for mid in fit_joints) < fine * 1.5:
                    break
                prev = dict(m0)
            # 坐标下降会被「斜谷」卡住 → 再用模式搜索收一遍。
            # 步长要收到 `fine/4`：实测收到 fine 时 m0 还差 ~0.035 rad，
            # 收到 fine/4 才降到 ~0.01 rad（都对得上"代价可在别处更低"）。
            best_cost = _pattern_search(
                samples, comp, sign, m0, fit_joints, targets, weights,
                h0=max(coarse, 0.04), hmin=max(fine * 0.25, 1e-4),
                limits=limits, tol=limit_tol)
        if verbose:
            for mid in fit_joints:
                print("  ID{} → sign {:+d}  m0 {:.4f} rad".format(
                    mid, int(sign[mid]), m0[mid]))
            print("  最终代价（归一化残差平方和）：{:.6f}".format(best_cost))
    elif verbose:
        print("  ⚠ 没有任何关节可辨识 → 请采集差异更大的姿态")

    # ---- 固定符号关节的符号检验（告诉用户'保留 +1'是否有代价）----
    sign_check = {}
    if targets:
        for mid in fixed_sign:
            if mid not in ids:
                continue
            res = _scan_joint(samples, comp, sign, m0, mid, targets, weights,
                              True, max(coarse, 0.06), fine, limits, limit_tol)
            if not res:
                sign_check[mid] = {"costs": {}, "used": int(sign[mid]),
                                   "best_sign": None, "best_m0": None,
                                   "note": "限位下无可行 m0"}
                continue
            sign_check[mid] = {
                "costs": {int(s): round(c, 6) for c, s, _ in res},
                "used": int(sign[mid]),
                "best_sign": int(res[0][1]),
                "best_m0": round(res[0][2], 4),
            }

    # ---- 结算：预测 / 标度 / 零偏 / 相关系数 / 残差 ----
    def _settle(sg, mm):
        """用给定 (sign, m0) 算一遍全部报表量（报表必须与最终映射一致）"""
        preds = predict_all(samples, comp, sg, mm)
        sc, bi, cr, sp = {}, {}, {}, {}
        rs = {mid: [] for mid in ids}
        ra = {mid: [] for mid in ids}
        for mid in ids:
            p = [pr[mid] for pr in preds]
            m = [s["torque_nm"][mid] for s in samples]
            a, b, _sse = joint_linear_fit(p, m)
            _r = pearson(p, m)
            # 口径必须与 `joint_linear_fit` 的 α≥0 约束一致：反相（r<0）时
            # 约束把 α 压到 0、代价取满，此时"相关系数"再报负值会误导 ——
            # 报 0 表示"该符号下形状根本对不上，不可信"。
            sc[mid], bi[mid] = a, b
            cr[mid] = None if _r is None else max(_r, 0.0)
            sp[mid] = spread(p)
            for i in range(len(samples)):
                # 残差取**形状**残差（消去幅度 α 与偏置 b 后）——
                # 与代价函数口径一致；直接拿原始预测比会因 URDF 幅度不准而虚高。
                rs[mid].append(m[i] - (a * p[i] + b))
                if mid in targets and abs(p[i]) > 0.2:
                    ra[mid].append(m[i] / p[i])
        return {"scale": sc, "bias": bi, "corr": cr,
                "resid": rs, "spread_pred": sp, "ratio": ra}

    settle = _settle(sign, m0)

    # ---- 「结果可信」判定：力矩动态范围够 **且** 形状对得上 ----
    # 形状对不上（r < CORR_MIN）说明拟合没能解释实测的**变化趋势**，
    # 那组 (sign, m0) 只是代价面上的偶然低点 —— 绝不能拿来当前馈映射用，
    # 否则重力补偿方向/相位可能是错的。此类关节回退到约定值：
    #   sign 取 `SIGN_FIXED`（默认 +1），m0 取 `m0_init`（测绘零位）。
    #
    # 注意：只对 `targets`（数据支持辨识的关节）做该判定。`m0_fit` 里的关节
    # （ID4）自身力矩在噪声量级，只能靠它带动腕部时对其它关节的耦合力矩解出
    # m0 —— 它自己的相关系数没有意义，因此不做回退，只标注可信度低。
    solvable_out = {}
    for mid in ids:
        r = settle["corr"][mid]
        solvable_out[mid] = bool(
            mid in targets and r is not None and abs(r) >= CORR_MIN)
    for mid in ids:
        if mid in targets and not solvable_out[mid]:
            sign[mid] = float(fixed_sign.get(mid, 1.0))
            m0[mid] = float(m0_init.get(mid, 0.0))
    settle = _settle(sign, m0)   # 回退后重算，保证报表与最终映射一致

    return {
        "sign": sign,
        "m0": m0,
        "scale": settle["scale"],
        "bias": settle["bias"],
        "corr": settle["corr"],
        "solvable": solvable_out,
        "sign_fixed": {mid: (mid in fixed_sign) for mid in ids},
        "m0_fitted": {mid: (mid in fit_joints) for mid in ids},
        "spread_meas": spread_meas,
        "spread_pred": settle["spread_pred"],
        "rmse": {
            mid: (float(math.sqrt(sum(r * r for r in settle["resid"][mid])
                                  / len(settle["resid"][mid])))
                  if settle["resid"][mid] else 0.0)
            for mid in ids
        },
        "amplitude_ratio": {
            mid: (float(sum(settle["ratio"][mid]) / len(settle["ratio"][mid]))
                  if settle["ratio"][mid] else None)
            for mid in ids
        },
        "sign_check": sign_check,
        "feasible_signs": feas,
        "n_samples": len(samples),
    }


# ---------------------------------------------------------------------------
# 软限位建议
# ---------------------------------------------------------------------------
def suggest_soft_limits(mapping, survey_limits, existing=None, margin=0.05):
    """
    用辨识出的 (sign, m0) 把**实测机械限位**映射到 URDF 空间，给出新软限位建议。

    * 实测限位区间 ∩ 现有软限位表（现有表已编码 URDF ∩ config.yaml 的交集）
    * 再按 ``margin`` 内缩（默认 0.05 rad）

    Returns:
        {"suggest": {mid: (lo, hi)}, "real": {mid: (lo, hi)}, "warnings": [str]}
    """
    existing = existing if existing is not None else ARM_SOFT_LIMITS
    out, real, warns = {}, {}, []
    for mid, lim in (survey_limits or {}).items():
        mid = int(mid)
        a, b = lim.get("a"), lim.get("b")
        if a is None or b is None or mid not in mapping["m0"]:
            continue
        sgn = mapping["sign"][mid]
        zero = mapping["m0"][mid]
        qa = motor_to_urdf(a, sgn, zero)
        qb = motor_to_urdf(b, sgn, zero)
        lo, hi = min(qa, qb), max(qa, qb)
        real[mid] = (round(lo, 4), round(hi, 4))
        note = "实测行程 {:.1f}°".format(math.degrees(hi - lo))
        ex = existing.get(mid)
        if ex is not None:
            lo2, hi2 = max(lo, float(ex[0])), min(hi, float(ex[1]))
            if lo2 >= hi2:
                warns.append(
                    "ID{} 实测区间 [{:+.3f},{:+.3f}] 与现有表 [{:+.3f},{:+.3f}] 无交集，"
                    "已退回实测区间内缩".format(mid, lo, hi, ex[0], ex[1]))
                lo2, hi2 = lo, hi
            lo, hi = lo2, hi2
        out[mid] = (round(lo + margin, 4), round(hi - margin, 4))
        warns.append("ID{} {} → 建议 [{:+.3f}, {:+.3f}]（原表 {}）".format(
            mid, note, out[mid][0], out[mid][1],
            "({:+.2f}, {:+.2f})".format(*existing[mid]) if mid in existing else "无"))
    return {"suggest": out, "real": real, "warnings": warns}


# ---------------------------------------------------------------------------
# 样本文件读写
# ---------------------------------------------------------------------------
def load_samples(path=SAMPLES_PATH):
    """读样本文件并规范化键（JSON 里键是字符串，这里转回 int）"""
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for s in data.get("samples", []):
        out.append({
            "index": s.get("index"),
            "timestamp": s.get("timestamp"),
            "positions_motor": {int(k): v for k, v in (s.get("positions_motor") or {}).items()},
            "mech_pos": {int(k): v for k, v in (s.get("mech_pos") or {}).items()},
            "torque_nm": {int(k): v for k, v in (s.get("torque_nm") or {}).items()},
            "velocity_rad_s": {int(k): v for k, v in (s.get("velocity_rad_s") or {}).items()},
            "stable": s.get("stable"),
            "kp": s.get("kp"),
            "kd": s.get("kd"),
        })
    return out


def save_samples(samples, path=SAMPLES_PATH):
    data = {
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "units": {"positions_motor": "rad(连续)", "torque_nm": "N·m"},
        "samples": [
            {
                "index": i,
                "timestamp": s.get("timestamp"),
                "kp": s.get("kp"),
                "kd": s.get("kd"),
                "stable": s.get("stable"),
                "positions_motor": {str(k): v for k, v in s["positions_motor"].items()},
                "mech_pos": {str(k): v for k, v in (s.get("mech_pos") or {}).items()},
                "torque_nm": {str(k): v for k, v in s["torque_nm"].items()},
                "velocity_rad_s": {str(k): v for k, v in s["velocity_rad_s"].items()},
            }
            for i, s in enumerate(samples)
        ],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def fresh_reset(path=SAMPLES_PATH):
    """--fresh 会话开始：清空样本文件（写入空样本表），返回空样本列表。

    为什么立即清空：--fresh 的语义就是「丢弃全部历史、从头录」——先把文件
    清成 0 条，即使会话中途异常退出，也不会残留旧数据和新数据混在一起。
    """
    save_samples([], path)
    return []


def persist_samples(samples, path, fresh, final):
    """
    采集会话的落盘策略（cmd_record 与离线自检共用同一份口径）：

    * 累加模式（默认，向后兼容）：每采完一个姿态**立即**落盘（历史行为）
    * --fresh：文件已在会话开始时被 `fresh_reset` 清空，会话中途**不落盘**；
      会话结束（按 q 退出 / 采满 --poses 自然结束）时把本次样本**一次性**写入

    Args:
        samples: 当前会话累计的全部样本（fresh 下不含历史）
        path:    样本文件路径
        fresh:   是否 --fresh 模式
        final:   是否会话结束（按 q / 采满）

    Returns:
        True 表示本次调用实际写了文件
    """
    if fresh:
        if final and samples:
            save_samples(samples, path)
            return True
        return False
    if not final:
        save_samples(samples, path)
        return True
    return False


def load_survey_zero(path=SURVEY_PATH):
    """读测绘结果里的「零位」读数（ID1/ID4 的 m0 约定值就取它）"""
    if not os.path.isfile(path):
        return {}, None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    zero = {int(k): v for k, v in (data.get("zero") or {}).items() if v is not None}
    return zero, data


# ---------------------------------------------------------------------------
# 安全限值 / 看门狗
# ---------------------------------------------------------------------------
def build_hold_limits(start, args, ids):
    """纯保持窗口：所有关节都锁在起始位置 ± --window 内（不主动运动）"""
    limits = []
    for mid in sorted(ids):
        limits.append(JointLimit(
            mid=mid,
            name="保持",
            pos_min=start[mid] - args.window,
            pos_max=start[mid] + args.window,
            max_step=args.max_step,
            max_vel=args.speed,
            max_torque=max_torque_of(mid),
            kp_max=args.kp_max,
            kd_max=args.kd_max,
            pos_margin=args.sag,
        ))
    return limits


class Watchdog(threading.Thread):
    """独立线程监控：心跳超时 / 反馈异常 / 偏离目标超 sag → emergency_stop()"""

    def __init__(self, arm, args):
        super().__init__(name="sign-identify-watchdog", daemon=True)
        self.arm = arm
        self.args = args
        self.reason = None
        self._stop_evt = threading.Event()

    def stop(self):
        self._stop_evt.set()

    def run(self):
        while not self._stop_evt.wait(self.args.watch_interval):
            if self.reason:
                return
            age = self.arm.heartbeat_age()
            if age > self.args.heartbeat_timeout:
                self._trip("控制循环心跳超时 {:.2f}s（通信卡死）".format(age))
                return
            for mid, issues in self.arm.get_issues().items():
                if issues:
                    self._trip("ID{} 反馈异常：{}".format(mid, "；".join(issues)))
                    return
            tgt = self.arm.get_target()
            for mid, fb in self.arm.get_feedback().items():
                pos = fb.get("position_rad")
                t = tgt.get(mid)
                if pos is None or t is None:
                    continue
                if abs(pos - t) > self.args.sag:
                    self._trip(
                        "ID{} 偏离目标 {:.3f} rad（超 sag {:.3f}，kp 撑不住重力）".format(
                            mid, abs(pos - t), self.args.sag))
                    return

    def _trip(self, reason):
        self.reason = reason
        print("\n[看门狗] 触发急停：{}".format(reason))
        try:
            self.arm.emergency_stop(verbose=False)
        except Exception as exc:  # noqa: BLE001
            print("[看门狗] 急停过程出错：{}".format(exc))
        print("[看门狗] 已停循环并失能。请立即托住机械臂。")


# ---------------------------------------------------------------------------
# 采集：静态保持并读数
# ---------------------------------------------------------------------------
def sample_steady(arm, ids, args):
    """
    在静态保持状态下采一帧读数（多次取样求均值 + 稳定性判定）。

    Returns:
        (sample, stable, detail)
    """
    buf = {mid: {"pos": [], "vel": [], "tq": []} for mid in ids}
    n = max(3, int(args.stable_time / 0.05))
    for _ in range(n):
        fb = arm.get_feedback()
        for mid in ids:
            f = fb.get(mid) or {}
            if f.get("position_rad") is None:
                continue
            buf[mid]["pos"].append(float(f["position_rad"]))
            buf[mid]["vel"].append(float(f.get("velocity_rad_s") or 0.0))
            buf[mid]["tq"].append(float(f.get("torque_nm") or 0.0))
        time.sleep(0.05)

    pos, vel, tq = {}, {}, {}
    for mid in ids:
        b = buf[mid]
        if not b["pos"]:
            raise RuntimeError("ID{} 无反馈，无法采样".format(mid))
        pos[mid] = sum(b["pos"]) / len(b["pos"])
        vel[mid] = max(abs(v) for v in b["vel"])
        tq[mid] = sum(b["tq"]) / len(b["tq"])

    bad = []
    for mid in ids:
        b = buf[mid]
        p_std = math.sqrt(sum((v - pos[mid]) ** 2 for v in b["pos"]) / len(b["pos"]))
        t_std = math.sqrt(sum((v - tq[mid]) ** 2 for v in b["tq"]) / len(b["tq"]))
        if vel[mid] > args.stable_vel or p_std > args.stable_pos_std or t_std > args.stable_tq_std:
            bad.append("ID{} 速度{:.3f} 位置σ{:.4f} 力矩σ{:.3f}".format(
                mid, vel[mid], p_std, t_std))
    return (
        {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "positions_motor": pos,
            "torque_nm": tq,
            "velocity_rad_s": {mid: vel[mid] for mid in ids},
            "kp": args.kp,
            "kd": args.kd,
        },
        not bad,
        bad,
    )


def print_live(ids, pos, tq, vel):
    print("   " + "  ".join(
        "ID{} {:+.3f}/{:+.2f}Nm".format(mid, pos[mid], tq[mid]) for mid in ids))


def cmd_record(args):
    print("=" * 74)
    print("  力矩辨识 —— 采集静态姿态样本（**会使能电机，请先托住臂**）")
    print("=" * 74)
    print("  只做静态保持：目标位置 = 使能瞬间的实测位置，不主动运动")
    print("  读数前提：机械臂必须**完全由电机托住**（不能靠在支架/桌面/手上）")
    print("-" * 74)
    print("  ⚠️ 安全提示：")
    print("   1) 采样时臂不能靠在任何东西上，否则力矩反馈偏小 → 辨识结果错")
    print("   2) 每个姿态之间会失能 → 臂会因重力下坠，请托住或让其处于低姿态")
    print("   3) 手放在电源开关旁")
    print("=" * 74)

    ids = list(ARM_JOINT_IDS) + [GRIPPER_ID]
    if not args.yes:
        print("\n  运行前确认：")
        print("    [ ] 臂已固定牢靠，活动范围内无人、无杂物")
        print("    [ ] 我能托住臂（失能会下坠），手在电源开关旁")
        print("    [ ] 我理解：使能后**必须松手**，臂要完全由电机托住才准")
        ans = input("\n  确认无误输入 YES 继续（其它取消）: ").strip()
        if ans != "YES":
            print("已取消。")
            return 0

    # ---- 只读读起始位置（不使能） ----
    transport = ATTransport(port=args.port, baudrate=args.baudrate, read_only=True)
    try:
        transport.open()
        dry = Arm(transport, build_hold_limits({m: 0.0 for m in ids}, args, ids),
                  arm_params_map(), loop_hz=args.loop_hz, cmd_timeout=args.cmd_timeout)
        start = dry.read_positions(ids, timeout=0.3)
    finally:
        transport.close()
    missing = [m for m in ids if start.get(m) is None]
    if missing:
        print("\n以下关节无响应：{}，请检查接线 / CAN ID / 供电。".format(missing))
        return 4

    samples = load_samples(args.file)
    if args.fresh:
        n_old = len(samples)
        samples = fresh_reset(args.file)
        print("\n[fresh] 已清空样本文件（丢弃 {} 条历史样本），从头录制。".format(n_old))
        print("[fresh] 本次所有姿态只在按 q 退出后一次性落盘。")
    zero_survey, _ = load_survey_zero(args.survey)
    if zero_survey:
        print("\n[帧核对] 当前只读读数 vs 测绘「零位」（若姿态不同则不必相等）：")
        for mid in ARM_JOINT_IDS:
            if mid in zero_survey:
                print("   ID{}  当前 {:+.4f}   测绘零位 {:+.4f}".format(
                    mid, start[mid], zero_survey[mid]))

    transport = ATTransport(port=args.port, baudrate=args.baudrate, read_only=False)
    arm = None
    wd = None
    new_count = 0
    try:
        transport.open()
        first_start = {m: 0.0 for m in ids}
        arm = Arm(transport, build_hold_limits(first_start, args, ids),
                  arm_params_map(), loop_hz=args.loop_hz, cmd_timeout=args.cmd_timeout)

        for i in range(args.poses):
            if wd is not None and wd.reason:
                break
            if args.poses > 1 or not args.yes:
                print("\n" + "-" * 74)
                print("  第 {}/{} 个姿态：把臂摆到一个**与之前差异尽量大**的姿态，".format(
                    i + 1, args.poses))
                print("  **完全用手托住**（此刻电机未使能），然后回车开始采样。")
                try:
                    key = input("  摆好后按回车（输入 q 结束采集）: ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if key in ("q", "quit", "exit"):
                    break

            # 每次都以**当前实测位置**为窗口中心重建限值（臂可能已被挪动很多）
            cur = arm.read_positions(ids, timeout=0.3)
            if any(cur.get(m) is None for m in ids):
                print("  [!!] 关节无响应，跳过本姿态：{}".format(
                    [m for m in ids if cur.get(m) is None]))
                break
            arm.limiter = SafetyLimiter(build_hold_limits(cur, args, ids))
            try:
                arm.enable(kp=args.kp, kd=args.kd, settle=0.0, verbose=False)
                wd = Watchdog(arm, args)
                wd.start()

                print("\n[采集] 已使能（kp={:.0f} kd={:.1f}）。".format(args.kp, args.kd))
                print("  ▶ **现在请松手**，让机械臂完全由电机托住。")
                print("    若还扶着 / 仍靠在支架上，那部分重力不经过电机，")
                print("    力矩反馈会偏小 → 辨识结果就错了。")
                print("    松手后手臂会轻微下沉（≤{:.2f} rad）属正常。".format(args.sag))
                if args.settle > 0:
                    time.sleep(args.settle)
                    print("  已静置 {:.1f}s。".format(args.settle))
                if not args.yes:
                    try:
                        input("  确认已松手、且臂静止不动后按回车开始读数: ")
                    except (EOFError, KeyboardInterrupt):
                        print()
                sample, stable, detail = sample_steady(arm, ids, args)
                sample["stable"] = stable

                tgt = arm.get_target()
                sag = max((abs(sample["positions_motor"][m] - tgt[m])
                           for m in ids if tgt.get(m) is not None), default=0.0)
                print("\n  ── 第 {} 个姿态读数 ──".format(i + 1))
                print_live(ids, sample["positions_motor"], sample["torque_nm"],
                           sample["velocity_rad_s"])
                print("  最大偏离目标 {:.3f} rad（≈ τ/kp，说明电机确实在托住臂）".format(sag))
                if stable:
                    print("  [OK] 稳定判据通过")
                else:
                    print("  [!!] 稳定性不足：{}".format("；".join(detail)))
                    print("       样本仍会保存，但拟合时该关节可能被判为不可判，建议重采")

                samples.append(sample)
                new_count += 1
                if persist_samples(samples, args.file, args.fresh, final=False):
                    print("  已保存（累计 {} 个样本）→ {}".format(len(samples), args.file))
                else:
                    print("  已暂存（本次 {} 个，按 q 退出后一次性落盘）".format(
                        len(samples)))
            finally:
                if wd is not None:
                    wd.stop()
                    wd.join(timeout=2.0)
                    wd = None
                print("[本次] 失能 ...（⚠️ 臂会因重力下坠，请立即托住）")
                try:
                    arm.disable(verbose=False)
                except Exception as exc:  # noqa: BLE001
                    print("[本次] 失能出错：{}".format(exc))
                for e in arm.get_errors()[:3]:
                    print("        " + e)
                time.sleep(0.3)
    except ArmError as exc:
        print("\n[拒绝执行] {}".format(exc))
        return 5
    finally:
        if arm is not None and arm.is_enabled:
            try:
                arm.disable(verbose=False)
            except Exception:  # noqa: BLE001
                pass
        transport.close()

    if persist_samples(samples, args.file, args.fresh, final=True):
        print("  [fresh] 会话结束，已一次性落盘 {} 个样本 → {}".format(
            len(samples), args.file))

    print("\n" + "=" * 74)
    print("  本次新增 {} 个样本，累计 {} 个 → {}".format(new_count, len(samples), args.file))
    print("  下一步：把臂摆到更多不同姿态再采（建议 >= 3），然后跑：")
    print("      python -m arm_control.sign_identify --solve")
    print("=" * 74)
    return 0


# ---------------------------------------------------------------------------
# 查看 / 拟合
# ---------------------------------------------------------------------------
def cmd_list(args):
    samples = load_samples(args.file)
    print("=" * 74)
    print("  已采集样本：{} 个   文件：{}".format(len(samples), args.file))
    print("=" * 74)
    if not samples:
        print("  （空）先用 --record 采集。")
        return 0
    print("  #   时间                  " + "  ".join(
        "ID{}位置  ID{}力矩".format(m, m) for m in ARM_JOINT_IDS))
    for i, s in enumerate(samples):
        cells = []
        for mid in ARM_JOINT_IDS:
            p = s["positions_motor"].get(mid)
            t = s["torque_nm"].get(mid)
            cells.append("{:+.3f}".format(p) if p is not None else "  --  ")
            cells.append("{:+.2f}".format(t) if t is not None else " -- ")
        print("  {:<3} {:<20} {}".format(
            i, (s.get("timestamp") or "")[:19], "  ".join(cells)))
    print("-" * 74)
    print("  各关节力矩动态范围（越大越利于辨识）：")
    for mid in ARM_JOINT_IDS:
        sp = spread([s["torque_nm"].get(mid) for s in samples])
        print("   ID{}  {:.3f} N·m{}".format(
            mid, sp, "" if sp >= SPREAD_MIN_NM else "   ← 姿态差异不足，不可判"))
    return 0


def cmd_solve(args):
    samples = load_samples(args.file)
    print("=" * 74)
    print("  力矩辨识 —— 拟合（离线，不动电机）")
    print("=" * 74)
    if len(samples) < 2:
        print("  样本不足（{} 个），至少需要 2 个不同姿态，建议 >= 3。".format(len(samples)))
        return 2
    comp = GravityCompensator(urdf_path=args.urdf)
    if not comp.available:
        print("  Pinocchio / URDF 不可用：{}".format(comp.load_error))
        return 2
    print("  {}".format(comp.info()))

    zero_survey, survey = load_survey_zero(args.survey)
    if not zero_survey:
        print("  ⚠ 未找到测绘结果 {}，不可判关节的 m0 约定值退回 0".format(args.survey))
    # 覆盖全部关节：既当拟合初值，也当「不可判关节」回退时的 m0 约定值
    m0_init = {mid: zero_survey.get(mid, 0.0) for mid in ARM_JOINT_IDS}

    result = solve_mapping(samples, comp, fixed_sign=SIGN_FIXED, m0_init=m0_init,
                           coarse=args.coarse, fine=args.fine, passes=args.passes,
                           limit_tol=args.limit_tol)

    print("\n" + "-" * 74)
    print("  拟合结果")
    print("-" * 74)
    print("  ID    sign   m0(rad)     实测τ动态  预测τ动态   形状r   标度α   零偏b    可判")
    for mid in ARM_JOINT_IDS:
        r = result["corr"][mid]
        print("  ID{}   {:+d}   {:+.4f}     {:8.3f}  {:8.3f}   {}   {:6.2f}  {:+.2f}   {}".format(
            mid, int(result["sign"][mid]), result["m0"][mid],
            result["spread_meas"][mid], result["spread_pred"][mid],
            "  -- " if r is None else "{:+5.3f}".format(r),
            result["scale"][mid], result["bias"][mid],
            "是" if result["solvable"][mid] else "否",
        ))
    print("  · 形状r = 实测与预测力矩的相关系数（对幅度/偏置不敏感）→ **sign/m0 的可信度**")
    print("    r ≥ {:.2f} 才算可信（受 α≥0 约束，反相解一律记 0）；低于此值判为不可判、回退到约定值".format(CORR_MIN))
    print("  · 标度α = 实测/预测的幅度比。α ≈ 1 说明 URDF 质量参数准；")
    print("    α 明显偏离 1（或各关节 α 差异很大）说明 **URDF 静态重力模型与真机不符**，")
    print("    此时绝对值不可用，应先做惯性参数辨识")
    print("  · 零偏b = 摩擦/传感器零偏（N·m）")
    print("  · 标「否」= 该关节**自身力矩形状不足以定案**（r < 门限）：sign 取约定 {:+d}；".format(
        int(SIGN_FIXED.get(1, 1.0))))
    print("    m0 则分两种 —— 参与拟合（m0_fitted）的仍用拟合值（靠**耦合力矩**解出，样本少时不可靠），")
    print("    未参与拟合的（力矩里完全没有它的信息）才回退到测绘零位")

    print("\n  映射：q = sign × (m − m0)    （m = 电机连续位置读数）")
    for mid in ARM_JOINT_IDS:
        if result["solvable"][mid]:
            tag = ""
        elif result["m0_fitted"][mid]:
            tag = "   ← 靠耦合力矩解出，样本少时不可靠"
        else:
            tag = "   ← 约定值（力矩里无它的信息）"
        print("   ID{}:  q = {:+.0f} × (m − {:+.4f}){}".format(
            mid, result["sign"][mid], result["m0"][mid], tag))

    print("\n  可辨识性说明：")
    print("   · 可信（sign+m0 由力矩解出且形状吻合）：{}".format(
        [m for m in ARM_JOINT_IDS if result["solvable"][m]]))
    print("   · 不可判（回退到约定 sign/m0）：{}".format(
        [m for m in ARM_JOINT_IDS if not result["solvable"][m]]))
    print("   · ID1 转轴与重力平行 → 重力矩恒为 0，力矩里没有它的信息，**原理上不可判**")
    print("   · ID4 自身重力矩 ≈ 0.1 N·m（噪声量级），只能靠它带动腕部质量时")
    print("     对 ID2/ID3/ID5 的耦合力矩来解，样本少时不可靠")
    print("   · 姿态差异越大、样本越多结果越可靠（建议 ≥ 8 个差异大的姿态）")

    unsure = [m for m in SIGN_SOLVABLE if not result["solvable"][m]]
    if unsure:
        print("\n  " + "!" * 68)
        print("  ⚠️ 高风险：ID{} 的 **sign 没能确定**（回退值 +1 只是占位）。".format(unsure))
        print("     sign 错 → 重力前馈方向反 → 补偿变成「重力放大」。")
        print("     在确定这些关节的 sign 之前，**禁止**用它们跑重力补偿 /")
        print("     柔顺拖动 / --gravity，也不要相信据此算出的软限位。")
        print("     请补采更多**差异大的**姿态（ID2/ID3/ID5 的读数变化要拉开）后重跑 --solve。")
        print("  " + "!" * 68)

    # ---- 软限位建议 ----
    limits = (survey or {}).get("limits") or {}
    if limits and zero_survey:
        sug = suggest_soft_limits(result, limits, ARM_SOFT_LIMITS, margin=args.margin)
        print("\n" + "-" * 74)
        print("  ARM_SOFT_LIMITS 建议（实测机械限位 ∩ 现表，内缩 {:.2f} rad）".format(
            args.margin))
        print("-" * 74)
        for mid in sorted(sug["real"]):
            r = sug["real"][mid]
            s = sug["suggest"][mid]
            cur = ARM_SOFT_LIMITS.get(mid)
            print("   ID{}  实测 URDF 区间 [{:+.3f}, {:+.3f}]（{:5.1f}°）→ 建议 [{:+.3f}, {:+.3f}]{}".format(
                mid, r[0], r[1], math.degrees(r[1] - r[0]), s[0], s[1],
                "" if cur is None else "   原表 ({:+.2f}, {:+.2f})".format(*cur)))
        for w in sug["warnings"]:
            print("   · " + w)
        print("\n   ⚠️ 建议值仅供参考：不可判关节 {} 的 sign/m0 是约定值（非拟合所得），".format(
            [m for m in sorted(sug["real"]) if not result["solvable"].get(m, False)]))
        print("      改动 protocol.ARM_SOFT_LIMITS 前请再复核一次方向与约定。")
    else:
        print("\n  （未找到测绘限位数据，跳过软限位建议）")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "n_samples": result["n_samples"],
                "sign": {str(k): v for k, v in result["sign"].items()},
                "m0": {str(k): v for k, v in result["m0"].items()},
                "solvable": {str(k): v for k, v in result["solvable"].items()},
                "corr": {str(k): v for k, v in result["corr"].items()},
                "scale": {str(k): v for k, v in result["scale"].items()},
                "bias": {str(k): v for k, v in result["bias"].items()},
                "rmse": {str(k): v for k, v in result["rmse"].items()},
                "amplitude_ratio": {str(k): v for k, v in result["amplitude_ratio"].items()},
                "spread_meas": {str(k): v for k, v in result["spread_meas"].items()},
            }, f, indent=2, ensure_ascii=False)
        print("\n  结果已保存：{}".format(args.out))
    return 0


# ---------------------------------------------------------------------------
# 离线自检
# ---------------------------------------------------------------------------
def selftest():
    print("=" * 74)
    print("  sign_identify 离线自检（不接触硬件）")
    print("=" * 74)
    failures = []

    def check(name, cond, detail=""):
        print("  [{}] {}{}".format("PASS" if cond else "FAIL", name,
                                  "" if cond else "  <- " + str(detail)))
        if not cond:
            failures.append(name)

    # 1) 映射纯函数
    check("motor_to_urdf 正号", abs(motor_to_urdf(1.0, 1, 0.25) - 0.75) < 1e-12)
    check("motor_to_urdf 负号", abs(motor_to_urdf(1.0, -1, 0.25) + 0.75) < 1e-12)
    for sg in (1, -1):
        check("urdf_to_motor 是 motor_to_urdf 的逆 sign={:+d}".format(sg),
              abs(urdf_to_motor(motor_to_urdf(2.5, sg, 1.1), sg, 1.1) - 2.5) < 1e-12)

    # 2) spread
    check("spread 基本", abs(spread([1.0, 3.0, 2.0]) - 2.0) < 1e-12)
    check("spread 单值=0", spread([1.0]) == 0.0)
    check("spread 含 None", abs(spread([None, -1.0, 2.0]) - 3.0) < 1e-12)

    # 3) 软限位建议（纯数学，不依赖 pinocchio）
    fake_map = {"sign": {2: 1.0, 3: -1.0}, "m0": {2: 0.5, 3: 4.0}}
    sug = suggest_soft_limits(
        fake_map,
        {"2": {"a": 0.5, "b": 3.0}, "3": {"a": 5.0, "b": 4.0}},
        existing={2: (-2.0, 2.0), 3: (-1.0, 1.0)},
        margin=0.1,
    )
    # ID2: q = m-0.5 → [0.0, 2.5] ∩ (-2,2) = [0,2] → 内缩 → [0.1,1.9]
    check("软限位建议 ID2 交集+内缩",
          abs(sug["suggest"][2][0] - 0.1) < 1e-9 and abs(sug["suggest"][2][1] - 1.9) < 1e-9,
          sug["suggest"].get(2))
    # ID3: sign=-1 → q = -(m-4) → m=5→-1, m=4→0 → [-1,0] ∩ (-1,1) = [-1,0]
    check("软限位建议 ID3 负号映射",
          abs(sug["suggest"][3][0] + 0.9) < 1e-9 and abs(sug["suggest"][3][1] + 0.1) < 1e-9,
          sug["suggest"].get(3))

    # 4) 限位约束（排除形状混叠解的关键）
    check("m0_feasible 限位内/外",
          m0_feasible(0.0, [0.5], 1.0, (-1.0, 1.0), 0.0)
          and not m0_feasible(3.0, [0.5], 1.0, (-1.0, 1.0), 0.0),
          "q=0.5 在 (-1,1) 内；m0=3 时 q=-2.5 应被拒")
    check("m0_feasible 负号与容差",
          m0_feasible(0.0, [-0.5], -1.0, (-1.0, 1.0), 0.0)
          and m0_feasible(0.0, [1.2], 1.0, (-1.0, 1.0), 0.3)
          and not m0_feasible(0.0, [1.2], 1.0, (-1.0, 1.0), 0.1))
    check("m0_feasible 无限位/空序列 → True",
          m0_feasible(1.234, [], 1.0, None, 0.3)
          and m0_feasible(99.0, [0.0], 1.0, None, 0.3))

    # 5) 样本文件往返
    tmp = os.path.join(_HERE, "_selftest_samples.json")
    try:
        save_samples([{
            "timestamp": "t", "kp": 50.0, "kd": 2.0, "stable": True,
            "positions_motor": {1: 0.5},
            "mech_pos": {1: 0.5},
            "torque_nm": {1: 1.5},
            "velocity_rad_s": {1: 0.01},
        }], tmp)
        back = load_samples(tmp)
        check("样本 JSON 往返", len(back) == 1
              and abs(back[0]["torque_nm"][1] - 1.5) < 1e-12
              and isinstance(list(back[0]["torque_nm"])[0], int), back)
    finally:
        if os.path.isfile(tmp):
            os.remove(tmp)

    # 5b) --fresh 落盘策略：预置 2 条历史 → 清空为 0 → 录 1 条（不落盘）
    #     → 按 q 退出一次性保存 → 文件恰 1 条；对照：累加模式即时落盘
    tmp_fresh = os.path.join(_HERE, "_selftest_fresh_samples.json")
    try:
        hist = [
            {"timestamp": "h1", "kp": 80.0, "kd": 2.0, "stable": True,
             "positions_motor": {1: 0.1}, "mech_pos": {1: 0.1},
             "torque_nm": {1: 1.0}, "velocity_rad_s": {1: 0.0}},
            {"timestamp": "h2", "kp": 80.0, "kd": 2.0, "stable": True,
             "positions_motor": {1: 0.2}, "mech_pos": {1: 0.2},
             "torque_nm": {1: 2.0}, "velocity_rad_s": {1: 0.0}},
        ]
        save_samples(hist, tmp_fresh)
        check("fresh 前置：历史样本恰 2 条", len(load_samples(tmp_fresh)) == 2)

        cur = fresh_reset(tmp_fresh)          # --fresh 会话开始：清空
        check("fresh 清空后文件 0 条", os.path.isfile(tmp_fresh)
              and len(load_samples(tmp_fresh)) == 0 and cur == [])

        cur.append({"timestamp": "n1", "kp": 80.0, "kd": 2.0, "stable": True,
                    "positions_motor": {1: 0.3}, "mech_pos": {1: 0.3},
                    "torque_nm": {1: 3.0}, "velocity_rad_s": {1: 0.0}})
        wrote = persist_samples(cur, tmp_fresh, fresh=True, final=False)
        check("fresh 会话中途不落盘", not wrote and len(load_samples(tmp_fresh)) == 0)

        wrote = persist_samples(cur, tmp_fresh, fresh=True, final=True)  # 按 q 退出
        back = load_samples(tmp_fresh)
        check("fresh 按 q 退出后文件恰 1 条",
              wrote and len(back) == 1 and abs(back[0]["torque_nm"][1] - 3.0) < 1e-12,
              back)

        cur.append({"timestamp": "n2", "kp": 80.0, "kd": 2.0, "stable": True,
                    "positions_motor": {1: 0.4}, "mech_pos": {1: 0.4},
                    "torque_nm": {1: 4.0}, "velocity_rad_s": {1: 0.0}})
        wrote = persist_samples(cur, tmp_fresh, fresh=False, final=False)
        check("累加模式（不加 --fresh）每姿态即时落盘（向后兼容）",
              wrote and len(load_samples(tmp_fresh)) == 2)
    finally:
        if os.path.isfile(tmp_fresh):
            os.remove(tmp_fresh)

    # 5) Pinocchio 可用性 + 端到端合成数据恢复
    print("  [INFO] pinocchio 可用：{}".format(PINOCCHIO_AVAILABLE))
    comp = GravityCompensator()
    if not comp.available:
        print("  [SKIP] Pinocchio 不可用，跳过端到端拟合测试：{}".format(comp.load_error))
    else:
        # 5a) 力矩是否真的与 ID1 / ID4 无关（解释为什么它们不可判）
        base = {1: 0.0, 2: -0.6, 3: 1.2, 4: 0.3, 5: -0.4}
        t0 = tau_urdf_at(comp, base)
        t1 = tau_urdf_at(comp, {**base, 1: base[1] + 1.0})
        t4 = tau_urdf_at(comp, {**base, 4: base[4] + 1.0})
        d1 = max(abs(t1[m] - t0[m]) for m in (2, 3, 5))
        d4 = max(abs(t4[m] - t0[m]) for m in (2, 3, 5))
        print("  [INFO] 转动 ID1 对 (ID2,ID3,ID5) 力矩的最大影响：{:.3e} N·m".format(d1))
        print("  [INFO] 转动 ID4 对 (ID2,ID3,ID5) 力矩的最大影响：{:.3e} N·m".format(d4))
        check("ID1 对其它关节重力矩无影响（故 sign 不可判）", d1 < 1e-6, d1)
        check("ID4 对其它关节重力矩**有**影响（故 m0 可判）", d4 > 0.1, d4)
        print("  [INFO] |τ_urdf| ID1={:.4f} ID4={:.4f}（ID1≈0 → 力矩里无它的信息）".format(
            abs(t0[1]), abs(t0[4])))
        check("ID1 自身重力矩 ≈ 0（转轴与重力平行）", abs(t0[1]) < 0.02, t0[1])
        check("ID4 自身重力矩小（≈0.1 N·m，噪声量级）", abs(t0[4]) < 0.2, t0[4])

        # 5b) 端到端：用「真值」造合成样本，看能否还原 sign / m0
        # ⚠️ 姿态必须落在**真实软限位**内（ARM_SOFT_LIMITS），否则会被限位约束
        #    直接否决 —— 那测的就不是拟合器而是造数据的手艺了。
        truth_sign = {1: 1.0, 2: -1.0, 3: 1.0, 4: 1.0, 5: -1.0}
        truth_m0 = {1: 0.0, 2: 0.7, 3: 3.9, 4: 0.55, 5: 5.3}
        # 各关节的 URDF 角：9 个姿态、每个关节都扫到限位两端，且用**与 9 互质**的
        # 步长让各关节的取值彼此去相关（否则关节间耦合会把简并解喂出来）。
        # 检查过都落在 ARM_SOFT_LIMITS 内。
        q_lims = {1: (-3.04, 1.70), 2: (-2.05, 0.70), 3: (-0.40, 1.90),
                  4: (-1.30, 2.30), 5: (-1.20, 1.20)}
        strides = {1: 1, 2: 2, 3: 4, 4: 5, 5: 7}
        n_pose = 9
        q_poses = []
        for i in range(n_pose):
            q_poses.append({
                m: q_lims[m][0] + (q_lims[m][1] - q_lims[m][0])
                * ((i * strides[m]) % n_pose) / (n_pose - 1)
                for m in comp.joint_map
            })
        syn = []
        for q_pose in q_poses:
            t = tau_urdf_at(comp, q_pose)
            syn.append({
                "positions_motor": {m: urdf_to_motor(q_pose[m], truth_sign[m],
                                                     truth_m0[m])
                                    for m in comp.joint_map},
                "torque_nm": {m: truth_sign[m] * t[m] for m in comp.joint_map},
            })
        res = solve_mapping(syn, comp, fixed_sign=SIGN_FIXED,
                            m0_init={1: 0.0, 4: 0.0}, verbose=False)
        for mid in SIGN_SOLVABLE:
            ok_sign = (res["sign"][mid] == truth_sign[mid])
            ok_m0 = abs(res["m0"][mid] - truth_m0[mid]) < 0.03
            check("合成数据还原 ID{} sign={:+d}".format(mid, int(truth_sign[mid])),
                  ok_sign, "得到 {:+d}".format(int(res["sign"][mid])))
            check("合成数据还原 ID{} m0={:.2f}".format(mid, truth_m0[mid]),
                  ok_m0, "得到 {:.4f}".format(res["m0"][mid]))
            check("ID{} 残差 RMS 接近 0".format(mid), res["rmse"][mid] < 0.05,
                  res["rmse"][mid])
        check("合成数据还原 ID4 m0={:.2f}（sign 固定 +1，靠耦合力矩解）".format(truth_m0[4]),
              abs(res["m0"][4] - truth_m0[4]) < 0.05,
              "得到 {:.4f}".format(res["m0"][4]))

        # 5c) 单姿态 → 必然全部不可判（镜像简并无法打破）
        single = syn[:1]
        res1 = solve_mapping(single, comp, fixed_sign=SIGN_FIXED,
                             m0_init={1: 0.0, 4: 0.0}, verbose=False)
        check("单姿态下 ID2/ID3/ID5 均判为不可判",
              not any(res1["solvable"][m] for m in SIGN_SOLVABLE),
              res1["solvable"])

        # 5d) **形状不变性**：把实测量整体放大幅度、加零偏（模拟 URDF 质量参数
        #     与真机差几倍），sign/m0 不应受影响 —— 这正是改用形状拟合的目的。
        scaled = [
            {"positions_motor": dict(s["positions_motor"]),
             "torque_nm": {m: 5.0 * v + 0.7 for m, v in s["torque_nm"].items()}}
            for s in syn
        ]
        res_s = solve_mapping(scaled, comp, fixed_sign=SIGN_FIXED,
                              m0_init={1: 0.0, 4: 0.0}, verbose=False)
        for mid in SIGN_SOLVABLE:
            check("幅度×5+零偏 0.7 后仍还原 ID{} sign/m0".format(mid),
                  res_s["sign"][mid] == truth_sign[mid]
                  and abs(res_s["m0"][mid] - truth_m0[mid]) < 0.03,
                  "得到 {:+d} / {:.4f}".format(
                      int(res_s["sign"][mid]), res_s["m0"][mid]))

    print("\n  结果：{} 失败".format(len(failures)))
    return 0 if not failures else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
class _HelpFmt(argparse.ArgumentDefaultsHelpFormatter,
                argparse.RawDescriptionHelpFormatter):
    """保留 epilog 换行的同时保留各参数的 (default: xxx) 后缀"""


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="力矩辨识：解出各关节的 URDF 符号 sign 与零位偏移 m0",
        epilog="推荐流程（arm311 环境，先在网页控制台断开串口释放 COM）：\n"
               "  D:\\ProgramData\\Anaconda3\\envs\\arm311\\python.exe -m arm_control.sign_identify --record --fresh\n"
               "  D:\\ProgramData\\Anaconda3\\envs\\arm311\\python.exe -m arm_control.sign_identify --solve --out arm_control\\sign_mapping.solve_new.json\n"
               "--record --fresh：清空全部历史样本、从头一次性录完所有姿态，按 q 退出才落盘；\n"
               "不加 --fresh 则保留旧的逐姿态累加行为。",
        formatter_class=_HelpFmt,
    )
    p.add_argument("--record", action="store_true", help="采集静态姿态样本（会使能电机）")
    p.add_argument("--fresh", action="store_true",
                   help="--record 时清空样本文件从头录；本次全部姿态在按 q 退出后"
                        "一次性落盘（不加则累加历史样本，每姿态即时落盘）")
    p.add_argument("--solve", action="store_true", help="用已采样本拟合（离线）")
    p.add_argument("--list", action="store_true", help="查看已采样本")
    p.add_argument("--selftest", action="store_true", help="离线自检（不接硬件）")

    p.add_argument("--port", default=None, help="串口设备名；不给则自动扫描")
    p.add_argument("--baudrate", type=int, default=921600)
    p.add_argument("--poses", type=int, default=1, help="本次采集几个姿态")
    p.add_argument("--yes", action="store_true", help="跳过交互确认")

    g = p.add_argument_group("保持参数（保守初值）")
    g.add_argument("--kp", type=float, default=80.0,
                   help="位置环 Kp（撑住重力；ID2 极值需 ~14N·m，kp=80 → 下垂 ~0.18rad）")
    g.add_argument("--kd", type=float, default=2.0, help="阻尼 Kd")
    g.add_argument("--kp-max", type=float, default=120.0)
    g.add_argument("--kd-max", type=float, default=5.0)
    g.add_argument("--window", type=float, default=0.30, help="锁位窗口 ± rad")
    g.add_argument("--sag", type=float, default=0.35, help="偏离目标超该值即急停 rad")
    g.add_argument("--speed", type=float, default=0.10, help="速度上限 rad/s")
    g.add_argument("--max-step", type=float, default=0.005, help="单帧目标最大增量 rad")
    g.add_argument("--settle", type=float, default=1.5, help="使能后静置等待 s")
    g.add_argument("--stable-time", type=float, default=0.6, help="读数取样时长 s")
    g.add_argument("--stable-vel", type=float, default=0.05, help="稳定判据：速度上限 rad/s")
    g.add_argument("--stable-pos-std", type=float, default=0.002, help="稳定判据：位置σ")
    g.add_argument("--stable-tq-std", type=float, default=0.05, help="稳定判据：力矩σ")
    g.add_argument("--loop-hz", type=float, default=100.0)
    g.add_argument("--cmd-timeout", type=float, default=0.02)

    g2 = p.add_argument_group("看门狗")
    g2.add_argument("--watch-interval", type=float, default=0.1)
    g2.add_argument("--heartbeat-timeout", type=float, default=0.5)

    g3 = p.add_argument_group("拟合参数")
    g3.add_argument("--coarse", type=float, default=0.02, help="m0 粗扫步长 rad")
    g3.add_argument("--fine", type=float, default=0.002, help="m0 细扫步长 rad")
    g3.add_argument("--passes", type=int, default=40,
                    help="坐标下降最大轮数（扫到 m0 收敛即提前停）")
    g3.add_argument("--margin", type=float, default=0.05, help="软限位内缩 rad")
    g3.add_argument("--limit-tol", type=float, default=0.30,
                    help="限位容差 rad（用于排除形状混叠解）")
    g3.add_argument("--urdf", default=None, help="覆盖 URDF 路径")
    g3.add_argument("--file", default=SAMPLES_PATH, help="样本文件路径")
    g3.add_argument("--survey", default=SURVEY_PATH, help="测绘结果路径")
    g3.add_argument("--out", default=None, help="把拟合结果写入该 JSON")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.selftest:
        return selftest()
    if args.list:
        return cmd_list(args)
    if args.solve:
        return cmd_solve(args)

    # --record
    if not pyserial_available():
        print("未安装 pyserial，请先执行: pip install pyserial")
        return 2

    port = args.port
    if not port:
        print("未指定 --port，开始自动扫描串口（只读探测）...")
        port, _d = find_at_port(baudrate=args.baudrate, probe_id=ARM_JOINT_IDS[0])
        if not port:
            print("未找到可通信的串口。请用 --port 显式指定。")
            return 3
        print("已选中串口: {}\n".format(port))
    args.port = port
    return cmd_record(args)


if __name__ == "__main__":
    sys.exit(main())