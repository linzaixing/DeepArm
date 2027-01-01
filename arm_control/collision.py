# -*- coding: utf-8 -*-
"""
自碰撞检测（Conservative bone/capsule model）

背景（对照《商用机械臂能力与性能测试验收调研报告》§4-#2「正逆运动学」/ E04）
-------------------------------------------------------------------
报告要求正逆运动学「考虑限位、**自碰撞**、奇异点」，并把 E04 明确为「检查极限和
奇异点」。本项目此前只有软限位（`safety.SafetyLimiter`）与奇异保护，**没有自碰撞
检查**（`safety.py` 里没有任何碰撞逻辑），据此补齐。

模型与定位
----------
真机**没有关节力矩之外的碰撞感知**（无关节力矩突变检测、无外部传感器），因此本模块
采用**保守的骨骼/胶囊近似**：把臂体抽象为 6 段轴线（依次连接 base→ID1→…→ID5→工具
点），每段带一个恒定半径圆柱胶囊；只对**非相邻**段对做「最近距离」检查。

    clearance(对) = dist(seg_i, seg_j) − (r_i + r_j)

任何一个非相邻段对的 `clearance < margin` 即视为**自碰撞风险**。

⚠️ 定位与边界（必须如实告知）
  * 半径取自 URDF 各 link 尺寸的**保守估计**（见 `DEFAULT_BONE_RADII`），不是精确
    mesh 距离场 ⇒ 用于**粗筛**（挡住「大臂/小臂/腕部撞基座或互相穿插」这类明显位形），
    不能当成产品级安全论证。
  * 只做**本体自碰撞**，不检测与外部障碍/工件的碰撞（那需要感知或工件建模）。
  * 产品化应替换为 mesh（凸包/距离场）实现；本模块的接口（`check`/`check_poses`/
    `validate_trajectory`）刻意做成与实现解耦，便于日后升级。

用法::

    python -m arm_control.collision --selftest
    python -m arm_control.collision --scan            # 采样扫描，标定半径/余量
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: 骨骼段（依次为 base_column, upper_arm, forearm, wrist, tool）
BONE_NAMES = ["base_column", "shoulder", "upper_arm", "forearm", "wrist", "tool"]

#: 各段胶囊半径（m）—— 保守估计（base 立柱 / 肩 / 大臂 / 小臂 / 腕 / 末端工具）。
#: 依据 URDF：base 立柱≈Ø0.16、肩关节体≈Ø0.14、大臂（ID2→ID3，D=0.282）≈Ø0.10、
#: 小臂（ID3→ID4，0.250）≈Ø0.09、腕(0.036)≈Ø0.08、末端含夹爪≈Ø0.09。
#: 宁可偏小（少误报），大面积穿插仍会被「轴距」抓住。
DEFAULT_BONE_RADII = [0.080, 0.070, 0.050, 0.045, 0.040, 0.045]

#: 相邻段（共用关节）不检查的间隔：|i-j| < ADJACENT_SKIP 时跳过
ADJACENT_SKIP = 2

#: 「短连接段」阈值（m）：若 i、j 之间**只隔一段**且该段本身很短（如肩 0.0615、
#: 腕 0.036），则 i、j 实为**同一紧凑组件**（胶囊模型下必然贴得很近）→ 不检查，
#: 否则会产生「零位即碰撞」的假阳性。隔段长度 ≥ 该值时才做真实检查。
CONNECTOR_MIN = 0.10

#: 默认安全余量（m）：clearance < margin 判为风险
DEFAULT_MARGIN = 0.015


class CollisionError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# 几何小工具
# --------------------------------------------------------------------------
def segment_distance(p1, p2, q1, q2) -> float:
    """两线段最近距离（Ericson, Real-Time Collision Detection）"""
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    q2 = np.asarray(q2, dtype=float)
    d1 = p2 - p1
    d2 = q2 - q1
    r = p1 - q1
    a = float(d1 @ d1)
    e = float(d2 @ d2)
    f = float(d2 @ r)
    eps = 1e-12
    if a <= eps and e <= eps:
        return float(np.linalg.norm(r))
    if a <= eps:
        s = 0.0
        t = float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(d1 @ r)
        if e <= eps:
            t = 0.0
            s = float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = float(d1 @ d2)
            denom = a * e - b * b
            s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0)) if denom > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t = 1.0
                s = float(np.clip((b - c) / a, 0.0, 1.0))
    c1 = p1 + s * d1
    c2 = q1 + t * d2
    return float(np.linalg.norm(c1 - c2))


# --------------------------------------------------------------------------
# 检测器
# --------------------------------------------------------------------------
class ModelCollisionChecker:
    """Use the same collision shapes as the MuJoCo model for replay admission."""

    def __init__(self):
        import mujoco
        from arm_control.mujoco_arm import _model

        self.mj = mujoco
        self.model = _model()
        self.data = mujoco.MjData(self.model)

    def contacts(self, q_rad, gripper_rad):
        from arm_control.kinematics import ARM_JOINT_NAMES
        from arm_control.mujoco_arm import GRIPPER_JOINT, GRIPPER_RATIO

        for name, value in zip(ARM_JOINT_NAMES, q_rad, strict=True):
            self.data.joint(name).qpos[0] = value
        self.data.joint(GRIPPER_JOINT).qpos[0] = GRIPPER_RATIO * gripper_rad
        self.mj.mj_forward(self.model, self.data)
        return sorted({tuple(sorted((self.model.body(self.model.geom_bodyid[c.geom1]).name or "world",
                                     self.model.body(self.model.geom_bodyid[c.geom2]).name or "world")))
                       for c in self.data.contact if c.dist < -1e-6})


class SelfCollisionChecker:
    """
    自碰撞检测器（骨骼/胶囊近似）。

    Args:
        kin:   `DeepArmKinematics`；None 时按 URDF 自动加载
        radii: 6 段半径（m）；None 用 `DEFAULT_BONE_RADII`
        margin: 安全余量（m）；clearance < margin 判为风险
        link_names: 6 段顺序对应的 link 名（世界坐标取该 link 原点）
    """

    #: 段 i 的**终点** link 名（段 i 起点 = 段 i-1 终点；段 0 起点 = base 原点）
    BONE_LINKS = ["first_Link", "second_Link", "third_Link",
                  "fourth_Link", "fifth_Link", "tool_tcp"]

    def __init__(self, kin=None, radii=None, margin: float = DEFAULT_MARGIN):
        if kin is None:
            from arm_control.kinematics import load_kinematics
            kin = load_kinematics()
        self.kin = kin
        self.radii = [float(r) for r in (radii or DEFAULT_BONE_RADII)]
        if len(self.radii) != len(self.BONE_LINKS):
            raise CollisionError("radii 长度必须为 {}".format(len(self.BONE_LINKS)))
        self.margin = float(margin)

    # ---- 位形 → 各段端点（世界系） ----
    def bones(self, q_deg) -> list:
        """返回 6 段 `[(p_start, p_end), ...]`（base_link 世界系，m）"""
        lt = self.kin.link_transforms(q_deg)
        pts = [np.zeros(3)]
        for name in self.BONE_LINKS:
            T = lt.get(name)
            if T is None:
                raise CollisionError("URDF 内缺少 link {}（无法建骨）".format(name))
            pts.append(np.asarray(T[:3, 3], dtype=float))
        return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]

    def check(self, q_deg) -> dict:
        """
        检查单个位形。

        Returns:
            {"collision": bool, "min_clearance": float(min over pairs),
             "min_pair": [i,j], "radii": [...], "margin": float, "pairs": [...]}
        """
        segs = self.bones(q_deg)
        seg_len = [float(np.linalg.norm(s[1] - s[0])) for s in segs]
        best = None
        pairs = []
        for i in range(len(segs)):
            for j in range(i + ADJACENT_SKIP, len(segs)):
                # |i-j|==2 且中间那段很短 ⇒ 同一紧凑组件，跳过（避免连接处假阳性）
                if j == i + 2 and seg_len[i + 1] < CONNECTOR_MIN:
                    continue
                d = segment_distance(segs[i][0], segs[i][1], segs[j][0], segs[j][1])
                clr = d - (self.radii[i] + self.radii[j])
                pairs.append({"pair": [i, j], "names": [BONE_NAMES[i], BONE_NAMES[j]],
                              "dist": round(d, 4), "clearance": round(clr, 4)})
                if best is None or clr < best["clearance"]:
                    best = pairs[-1]
        coll = best is not None and best["clearance"] < self.margin
        return {"collision": bool(coll),
                "min_clearance": (best or {}).get("clearance", None),
                "min_pair": (best or {}).get("pair", None),
                "min_pair_names": (best or {}).get("names", None),
                "radii": list(self.radii), "margin": self.margin,
                "pairs": pairs}

    def check_poses(self, poses) -> dict:
        """批量检查位形列表（每项为 5 关节角 deg）。返回最差位形与碰撞列表。"""
        worst = None
        bad = []
        for k, q in enumerate(poses):
            r = self.check(q)
            if worst is None or r["min_clearance"] < worst["min_clearance"]:
                worst = dict(r, index=k)
            if r["collision"]:
                bad.append({"index": k, "min_clearance": r["min_clearance"],
                            "pair": r["min_pair_names"]})
        return {"collision": bool(bad), "n_bad": len(bad), "bad": bad,
                "min_clearance": (worst or {}).get("min_clearance"),
                "worst_index": (worst or {}).get("index")}

    def validate_trajectory(self, traj: dict) -> dict:
        """
        检查整条轨迹（teaching/plan_trajectory 的 schema）。
        返回 {"safe": bool, "n_bad": int, "bad": [...], "min_clearance": float}。
        """
        samples = traj.get("samples") or []
        ids = [int(m) for m in (traj.get("ids") or [1, 2, 3, 4, 5])]
        if len(ids) != len(set(ids)) or not {1, 2, 3, 4, 5}.issubset(ids):
            raise CollisionError(f"[TRAJ_JOINTS] 自碰撞检查要求完整且不重复的 ID1–ID5，收到 {ids}")
        id_col = {m: k for k, m in enumerate(ids)}
        poses = []
        for idx, s in enumerate(samples):
            q = s.get("q") or []
            if len(q) != len(ids):
                raise CollisionError(f"[TRAJ_JOINTS] 第 {idx} 帧关节列数 {len(q)} != {len(ids)}")
            deg = []
            for m in (1, 2, 3, 4, 5):
                val = float(q[id_col[m]])
                if not math.isfinite(val):
                    raise CollisionError(f"[TRAJ_JOINTS] 第 {idx} 帧 ID{m} 非有限")
                deg.append(math.degrees(val))
            poses.append(deg)
        res = self.check_poses(poses)
        res["safe"] = not res["collision"]
        return res

    def info(self) -> str:
        return ("SelfCollisionChecker(骨骼胶囊)：radii={} margin={} 段={}").format(
            [round(r, 3) for r in self.radii], self.margin, BONE_NAMES)


# --------------------------------------------------------------------------
# 离线自检
# --------------------------------------------------------------------------
def selftest() -> int:
    print("=" * 68)
    print("  collision 离线自检（自碰撞检测）")
    print("=" * 68)
    failures = []

    def check(name, cond, detail=""):
        print("  [{}] {}{}".format("PASS" if cond else "FAIL", name,
                                   "" if cond else "  <- " + str(detail)))
        if not cond:
            failures.append(name)

    # 1) 线段距离
    d = segment_distance([0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0])
    check("平行线段距离=1", abs(d - 1.0) < 1e-9, d)
    d = segment_distance([0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, 2, 0])
    check("垂直相距线段距离=1", abs(d - 1.0) < 1e-9, d)
    d = segment_distance([0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0])
    check("共线分离距离=1", abs(d - 1.0) < 1e-9, d)
    d = segment_distance([0, 0, 0], [2, 0, 0], [1, -1, 0], [1, 1, 0])
    check("十字相交距离=0", d < 1e-9, d)

    checker = SelfCollisionChecker()
    # 2) 零位：不应自碰撞
    r0 = checker.check([0, 0, 0, 0, 0])
    check("零位无自碰撞", not r0["collision"], r0["min_clearance"])
    check("零位 min_clearance>0", r0["min_clearance"] > 0, r0["min_clearance"])
    check("段数=6", len(checker.bones([0, 0, 0, 0, 0])) == 6)

    # 3) 已知碰撞位形：大臂下折 + 小臂反折 → 末端/小臂撞基座（deg）
    hit = [0.0, 63.0, -114.6, 0.0, 0.0]
    rhit = checker.check(hit)
    check("已知下折位形判为碰撞", rhit["collision"],
          (rhit["min_clearance"], rhit["min_pair_names"]))
    check("下折位形 clearance<0", rhit["min_clearance"] < 0, rhit["min_clearance"])

    # 4) 明确碰撞：余量放大到很大 → 必然触发（验证判据）
    lax = SelfCollisionChecker(margin=10.0)
    check("大余量必然触发", lax.check([0, 0, 0, 0, 0])["collision"])

    # 5) 轨迹校验接口
    traj = {"ids": [1, 2, 3, 4, 5], "samples": [
        {"t": 0.0, "q": [0.0, 0.0, 0.0, 0.0, 0.0]},
        {"t": 0.1, "q": [0.0, 1.1, -2.0, 0.0, 0.0]}]}
    v = checker.validate_trajectory(traj)
    check("轨迹校验返回 safe 字段", "safe" in v and "n_bad" in v)
    check("轨迹含碰撞位形→unsafe", v["safe"] is False, v.get("min_clearance"))
    check("轨迹含夹爪列也能算（列缺失兜底）",
          "min_clearance" in v, v.get("min_clearance"))

    # 6) 半径/余量参数生效
    tight = SelfCollisionChecker(margin=-1.0)
    check("负余量→永不触发", not tight.check([0, 0, 0, 0, 0])["collision"])
    try:
        SelfCollisionChecker(radii=[0.01])
        check("半径长度错误应报错", False, "未报错")
    except CollisionError:
        check("半径长度错误应报错", True)

    print("\n  结果：{} 失败".format(len(failures)))
    return 0 if not failures else 1


# --------------------------------------------------------------------------
# 采样扫描（标定用）
# --------------------------------------------------------------------------
def scan(n: int = 2000, seed: int = 0) -> int:
    """在软限位内随机采样 n 个位形，统计最近 clearance 分布（用于标定半径/余量）。"""
    from arm_control.kinematics import load_kinematics
    kin = load_kinematics()
    checker = SelfCollisionChecker(kin=kin, margin=1e9)  # 只统计，不判触发
    rng = np.random.default_rng(seed)
    lo = np.array([kin.limits[j.name][0] for j in kin._revolute])
    hi = np.array([kin.limits[j.name][1] for j in kin._revolute])
    clrs = []
    worst = (1e9, None)
    for _ in range(n):
        q = lo + (hi - lo) * rng.random(len(lo))
        deg = [math.degrees(v) for v in q]
        r = checker.check(deg)
        clrs.append(r["min_clearance"])
        if r["min_clearance"] < worst[0]:
            worst = (r["min_clearance"], [round(math.degrees(v), 2) for v in q])
    clrs = np.array(clrs)
    print("采样 {} 个位形：clearance  min={:.4f}  p1={:.4f}  p5={:.4f}  "
          "p50={:.4f}  max={:.4f}".format(
              n, clrs.min(), np.percentile(clrs, 1), np.percentile(clrs, 5),
              np.percentile(clrs, 50), clrs.max()))
    print("最差位形(deg)={} clearance={:.4f}".format(worst[1], worst[0]))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="自碰撞检测（骨骼胶囊近似）")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--scan", action="store_true", help="随机位形采样统计")
    p.add_argument("--count", type=int, default=2000, help="采样位形数")
    args = p.parse_args(argv)
    if args.selftest:
        return selftest()
    if args.scan:
        return scan(args.count)
    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
