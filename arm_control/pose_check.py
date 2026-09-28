#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Stage 1.5 —— 逐关节姿态核对（电机 ID ↔ 连杆映射 + 转向符号）

目的（给重力补偿打地基）
------------------------
在**只动一点点**（默认 ±0.05 rad）的前提下，逐个关节确认三件事：

  1. **映射**：ID n 到底驱动哪一根连杆？      → `DEFAULT_JOINT_MAP`
  2. **方向**：目标取正时，转向是否与 URDF 轴的正向（右手定则）一致？
                                              → `DEFAULT_JOINT_SIGNS`
  3. **定量留档**：保持姿态时的稳态误差 Δ，满足 kp·Δ ≈ 该姿态下的重力力矩
     （符号约定与 `joint_signs` 无关，留作后续复核 / 前馈定标）

⚠️ 本工具**不能**代替零位标定：`joint_map`/`joint_signs` 与零点无关，
   可以先做；但重力前馈还需要"URDF q=0 姿态"的零点（见文末提示）。

安全设计（沿用 jog.py 的六道闸 + 两项专门防护）
-----------------------------------------------
1. 全关节使能保持姿态，**一次只动一个关节**，动完立即回原位
2. 活动窗口 = 起始位置 ± `--range`（默认 0.05 rad），软限位硬挡
3. 增量钳制：阶跃变斜坡（`--max-step` 0.005 @100 Hz ≈ 0.5 rad/s 上限）
4. **参考系对齐探测**：使能后先用 kp=0 的零力矩帧取回运控帧连续位置，
   避免 `MECH_POS`（`zero_sta=0`，0~2π 单圈）在边界处造成 2π 跳变；
   探测失败的关节会退回报值，此时**只允许朝远离 0/2π 边界的方向点动**
5. 独立看门狗：心跳超时 / 反馈异常 / 保持误差超限 / 速度超限 / 位置离位 → 急停
6. 任何退出路径（正常 / Ctrl-C / 异常）都执行失能
   ⚠️ 失能后电机不再出力，**机械臂会因重力下坠** —— 请托住或保持低姿态

用法::

    python -m arm_control.pose_check --dry-run             # 只读：打印核对表，不动
    python -m arm_control.pose_check --port COM10          # 交互核对 ID1~ID5
    python -m arm_control.pose_check --port COM10 --ids 2 --step 0.03   # 只核对某个关节

交互（每个关节一轮）::

    [ID2] 目标 +0.0500 rad ...
      观测连杆> 2        1~5 = 第 1~5 关节对应的连杆；0 = 没动 / 看不出
      方向    > p        p=与 URDF 轴正向一致 / n=相反 / u=看不出
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import threading
import time

if __package__ in (None, ""):  # 支持直接 python pose_check.py 运行
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control.arm import Arm, ArmError
    from arm_control.gravity import (
        ARM_JOINT_IDS,
        DEFAULT_JOINT_MAP,
        DEFAULT_JOINT_SIGNS,
        DEFAULT_URDF,
        URDF_JOINT_NAMES,
    )
    from arm_control.protocol import (
        ARM_MOTOR_TYPES,
        MOTOR_TYPE_NAMES,
        arm_params_map,
        max_torque_of,
    )
    from arm_control.safety import JointLimit
    from arm_control.transport import ATTransport, find_at_port, pyserial_available
else:
    from .arm import Arm, ArmError
    from .gravity import (
        ARM_JOINT_IDS,
        DEFAULT_JOINT_MAP,
        DEFAULT_JOINT_SIGNS,
        DEFAULT_URDF,
        URDF_JOINT_NAMES,
    )
    from .protocol import (
        ARM_MOTOR_TYPES,
        MOTOR_TYPE_NAMES,
        arm_params_map,
        max_torque_of,
    )
    from .safety import JointLimit
    from .transport import ATTransport, find_at_port, pyserial_available


#: 每个关节的物理说明（帮用户回答"哪根连杆在动"）
JOINT_HINTS = {
    1: "整条臂绕竖直轴回转（底座上第一个回转）",
    2: "大臂俯仰（肩，水平轴）",
    3: "小臂俯仰（肘，水平轴）",
    4: "腕部回转（绕小臂轴向）",
    5: "腕部俯仰（末端，水平轴）",
}

BANNER = r"""
================================================================================
  Stage 1.5 —— 逐关节姿态核对（映射 + 转向符号）
================================================================================
  本脚本会让机械臂**逐个关节小幅运动**（默认 ±0.05 rad，约 3°）。开始前确认：

    [ ] 机械臂已固定牢靠，底座不会翘起
    [ ] 活动范围内无人、无杂物、无缠绕线缆
    [ ] 手放在电源开关上，随时可断电
    [ ] 最好是**低姿态或已被支撑**（失能退出时会因重力下坠）
    [ ] 目视能看到全部 5 根连杆（用于回答"哪根连杆在动"）

  安全机制：全关节使能 / 窗口钳制 / 增量钳制 / 参考系对齐 / 看门狗急停 / 退出必失能
================================================================================
"""


# ---------------------------------------------------------------------------
# URDF 关节轴（连同父连杆），用于"方向"提问
# ---------------------------------------------------------------------------
def load_urdf_axes(urdf_path=None):
    """
    读 URDF 得到 {关节名: (父连杆, 轴向量字符串)}。

    用正则而非 `xml.etree`：本项目的 URDF 头部注释里有 `----` 分隔线，
    `--` 在 XML 注释中非法，严格解析器会直接报 not well-formed
    （urdfdom / pinocchio 用的是宽松解析器，所以模型本身没问题）。
    """
    path = urdf_path or DEFAULT_URDF
    axes = {}
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    except OSError:
        return axes

    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    for m in re.finditer(r"<joint\b(.*?)</joint>", text, flags=re.S):
        block = m.group(1)
        name = re.search(r'name\s*=\s*"([^"]+)"', block)
        jtype = re.search(r'type\s*=\s*"([^"]+)"', block)
        if not name or (jtype and jtype.group(1) == "fixed"):
            continue
        parent = re.search(r'<parent\b[^>]*?link\s*=\s*"([^"]+)"', block, flags=re.S)
        axis = re.search(r'<axis\b[^>]*?xyz\s*=\s*"([^"]+)"', block, flags=re.S)
        axes[name.group(1)] = (
            parent.group(1) if parent else "?",
            axis.group(1).strip() if axis else "?",
        )
    return axes


# ---------------------------------------------------------------------------
# 参考系 / 边界防护
# ---------------------------------------------------------------------------
def boundary_headroom(pos: float):
    """返回 (向下余量, 向上余量)：距最近的下/上一个 2π 边界还有多少 rad"""
    k = math.floor(pos / (2 * math.pi))
    return pos - k * 2 * math.pi, (k + 1) * 2 * math.pi - pos


def allowed_directions(mid, start, range_, ref_info, args):
    """
    决定该关节允许点动的方向。

    探测成功（拿到运控帧连续位置）→ 两个方向都允许（连续量没有 2π 边界）；
    探测失败（沿用 0~2π 报告值）→ 只允许远离边界的那个方向。
    """
    if mid in ref_info["probed"] or args.wrap_guard == "off":
        return {"+": True, "-": True}
    down, up = boundary_headroom(start)
    need = range_ + args.wrap_margin
    ok_up, ok_down = up >= need, down >= need
    return {"+": ok_up, "-": ok_down}


# ---------------------------------------------------------------------------
# 看门狗（姿态核对专用判据）
# ---------------------------------------------------------------------------
class PoseWatchdog(threading.Thread):
    """
    独立线程监控，任一条件触发即 `emergency_stop()`：

      * 控制循环心跳超时（通信卡死）
      * 任一关节反馈异常（故障 / 过温 / 模式异常 / 超出软限位）
      * 保持误差 |实测 − 目标| 超 `--hold-err`（位置环撑不住重力）
      * 速度 |v| 超 `--vel-max` 持续 0.3 s（失控 / 飞车）
      * 位置离起始姿态超 `--range` + `--hold-err`（整体跑偏）
    """

    def __init__(self, arm, start, args):
        super().__init__(name="pose-check-watchdog", daemon=True)
        self.arm = arm
        self.start_pos = dict(start)
        self.args = args
        self.reason = None
        self._stop_evt = threading.Event()
        self._fast = {}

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

            fb = self.arm.get_feedback()
            tgt = self.arm.get_target()
            for mid, f in fb.items():
                pos = f.get("position_rad")
                vel = f.get("velocity_rad_s")
                if pos is None:
                    continue

                t = tgt.get(mid)
                if t is not None and abs(pos - t) > self.args.hold_err:
                    self._trip(
                        "ID{} 保持误差 {:.3f} rad（超 {:.3f}，位置环撑不住重力）".format(
                            mid, abs(pos - t), self.args.hold_err)
                    )
                    return

                if abs(pos - self.start_pos.get(mid, pos)) > (
                        self.args.range + self.args.hold_err):
                    self._trip("ID{} 偏离起始姿态超限（{:.3f} > {:.3f}）".format(
                        mid, abs(pos - self.start_pos.get(mid, pos)),
                        self.args.range + self.args.hold_err))
                    return

                if vel is not None and abs(vel) > self.args.vel_max:
                    n = self._fast.get(mid, 0) + 1
                    self._fast[mid] = n
                    if n >= self.args.vel_persist:
                        self._trip("ID{} 速度 {:.2f} rad/s 持续超限（失控）".format(
                            mid, abs(vel)))
                        return
                else:
                    self._fast[mid] = 0

    def _trip(self, reason):
        self.reason = reason
        print("\n\n[看门狗] 触发急停：{}".format(reason))
        try:
            self.arm.emergency_stop(verbose=False)
        except Exception as exc:  # noqa: BLE001
            print("[看门狗] 急停过程出错：{}".format(exc))
        print("[看门狗] 已停止控制循环、发送零力矩并失能。请立即托住机械臂。")


# ---------------------------------------------------------------------------
# 打印
# ---------------------------------------------------------------------------
def print_table(start, axes, ref_info, args):
    print("\n  ID  电机      起始位置(rad)   URDF 关节    轴(父连杆)          动作含义")
    print("  " + "-" * 96)
    for mid in sorted(start):
        mt = ARM_MOTOR_TYPES.get(mid)
        mtn = MOTOR_TYPE_NAMES.get(mt, "?") if mt else "?"
        idx = DEFAULT_JOINT_MAP.get(mid, mid - 1)
        jname = URDF_JOINT_NAMES[idx] if idx < len(URDF_JOINT_NAMES) else "?"
        parent, axis = axes.get(jname, ("?", "?"))
        mark = "（对齐）" if mid in ref_info["probed"] else "（退回报值）"
        print("  ID{}  {:<8}  {:+10.4f}   {:<12}  {:<18}  {}".format(
            mid, mtn, start[mid], jname, "{} @ {}".format(axis, parent),
            JOINT_HINTS.get(mid, "")))
        if mid in ref_info["fell_back"]:
            print("        ⚠ 参考系探测失败{}：读数贴近 0/2π 时只能反向点动".format(mark))
    print("  " + "-" * 96)
    if ref_info["mismatch"]:
        print("  ⚠ 报告值(MECH_POS) 与 运控帧连续值 跨 2π 边界：{}".format(
            ", ".join("ID{} {:+.3f}".format(m, d)
                      for m, d in sorted(ref_info["mismatch"].items()))))
        print("    → 本次目标是连续值，无需担心边界；但别把 MECH_POS 直接当目标下发。")
    print()


def print_state(arm, start, args):
    fb = arm.get_feedback()
    tgt = arm.get_target()
    print("  " + "-" * 88)
    for mid in sorted(start):
        f = fb.get(mid) or {}
        pos = f.get("position_rad")
        t = tgt.get(mid)
        if pos is None:
            print("   ID{}  --（无反馈）".format(mid))
            continue
        print("   ID{}  实测 {:+.4f}  目标 {:+.4f}  保持误差 {:+.4f}  "
              "速度 {:+.3f}  力矩 {:+.3f}Nm  {:.0f}℃".format(
                  mid, pos, t or 0.0, pos - (t or 0.0),
                  f.get("velocity_rad_s") or 0.0, f.get("torque_nm") or 0.0,
                  f.get("temperature_c") or 0.0))
    print("  " + "-" * 88)


# ---------------------------------------------------------------------------
# 运动辅助
# ---------------------------------------------------------------------------
def wait_settled(arm, mid, wd, args, timeout=None, min_time=None):
    """
    等该关节停下来（速度连续 5 次低于阈值）或超时；返回最后一次反馈。

    `min_time`（默认由 step/speed 推算）用于排除"目标刚下发、斜坡还没起步"
    时速度恰好为 0 造成的**假到位**。
    """
    timeout = timeout if timeout is not None else args.settle_timeout
    if min_time is None:
        min_time = args.step / max(args.speed, 1e-6) + 0.3
    t0 = time.time()
    calm = 0
    fb = None
    while time.time() - t0 < timeout:
        if wd.reason:
            return None
        fb = arm.get_feedback(mid) or {}
        v = fb.get("velocity_rad_s")
        if (time.time() - t0) >= min_time and v is not None and abs(v) < args.settle_vel:
            calm += 1
            if calm >= 5:
                return fb
        else:
            calm = 0
        time.sleep(0.05)
    return fb


def ask(prompt, valid):
    """交互输入；返回合法值（Ctrl-C / EOF 由调用方处理）"""
    while True:
        try:
            ans = input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if ans in valid:
            return ans
        print("    请输入 {} 之一".format("/".join(sorted(valid))))


def run_joint(arm, wd, mid, start, args, axes):
    """单个关节的一轮核对：+step → 观察 → 回原位 → -step → 观察 → 回原位"""
    rec = {"start": start[mid], "link": None, "dir": None, "obs": []}
    dirs = allowed_directions(mid, start[mid], args.range, arm.get_reference_info(), args)
    if not (dirs["+"] or dirs["-"]):
        print("  ID{} 距 0/2π 边界不足 {:.3f} rad，且参考系探测失败 → 跳过\n".format(
            mid, args.range + args.wrap_margin))
        return rec

    for sign, name in ((+1, "+"), (-1, "-")):
        if args.one_way and sign < 0:
            continue
        if not dirs[name]:
            print("  方向 {} 被 2π 边界保护挡住（该关节参考系探测失败）\n".format(name))
            continue

        target = start[mid] + sign * args.step
        print("\n  [ID{}] 目标 {}{:.4f} rad（起始 {:+8.4f}，约 {:.1f}°）".format(
            mid, name, args.step, start[mid], math.degrees(args.step)))
        print("         {:.3f} rad/s 斜坡逼近，预计 {:.1f}s ...".format(
            args.speed, args.step / max(args.speed, 1e-6)))
        arm.set_target(mid, target)
        fb = wait_settled(arm, mid, wd, args)
        if fb is None:
            print("         ⚠ 看门狗已急停，中止本轮")
            return rec
        pos = fb.get("position_rad")
        vel = fb.get("velocity_rad_s")
        torque = fb.get("torque_nm")
        print("         到位：实测 {:+.4f}  保持误差 {:+.4f}  力矩 {:+.3f}Nm  速度 {:+.3f}".format(
            pos or 0.0, (pos or 0.0) - target, torque or 0.0, vel or 0.0))
        kp_est = args.kp * ((pos or 0.0) - target)
        print("         换算重力力矩 ≈ kp·Δ = {:+.3f} N·m（留档，用于后续复核）".format(
            kp_est))

        ans_link = ask("      观测连杆（1~5，0=没动/看不出）: ",
                       {"0", "1", "2", "3", "4", "5"})
        if ans_link is None:
            return rec
        ans_dir = ask("      方向（p=与 URDF 轴正向一致 / n=相反 / u=看不出）: ",
                      {"p", "n", "u"})
        if ans_dir is None:
            return rec

        rec["obs"].append({
            "dir_cmd": name, "target": target, "pos": pos,
            "hold_err": (pos or 0.0) - target, "torque_nm": torque,
            "kp_torque_nm": kp_est, "link": int(ans_link), "sign_ok": ans_dir,
        })
        if ans_link != "0":
            rec["link"] = int(ans_link)
        if ans_dir in ("p", "n"):
            # 目标取正时的观测方向决定符号；本轮若是负向，语义取反
            same = (ans_dir == "p")
            rec["dir"] = "+1" if (same == (sign > 0)) else "-1"

        # 回原位
        arm.set_target(mid, start[mid])
        wait_settled(arm, mid, wd, args)
    return rec


# ---------------------------------------------------------------------------
# 结果汇总
# ---------------------------------------------------------------------------
def summary(records, args):
    print("\n" + "=" * 88)
    print("  核对结果")
    print("=" * 88)
    print("  ID   起始位置    观测连杆  方向(目标取正时)   → joint_map   → joint_signs")
    print("  " + "-" * 84)
    js_map, js_signs, warn = {}, {}, []
    for mid in sorted(records):
        rec = records[mid]
        link = rec["link"]
        d = rec["dir"]
        idx = (link - 1) if link else DEFAULT_JOINT_MAP.get(mid, mid - 1)
        sg = (1.0 if d == "+1" else -1.0) if d else DEFAULT_JOINT_SIGNS.get(mid, 1.0)
        js_map[mid] = idx
        js_signs[mid] = sg
        print("  ID{}  {:+9.4f}    {}        {}                {}             {:+.0f}".format(
            mid, rec["start"],
            link if link else "?（未观测到）",
            {"+1": "与轴正向一致", "-1": "与轴反向"}.get(d, "?（不确定）"),
            idx, sg))
        if link and link != mid:
            warn.append("ID{} 实际驱动第 {} 根连杆（默认假设是第 {} 根）→ 映射需修正".format(
                mid, link, mid))
        if d is None:
            warn.append("ID{} 转向符号未确定 → 先按默认 {:+.0f}，须用重力前馈复核".format(
                mid, sg))
    print("  " + "-" * 84)

    dup = {}
    for mid, idx in js_map.items():
        dup.setdefault(idx, []).append(mid)
    for idx, mids in sorted(dup.items()):
        if len(mids) > 1:
            warn.append("ID{} 都指向 URDF 索引 {}（一个电机只能驱动一个关节）"
                        "→ 观测有矛盾，请复核".format("/".join(str(m) for m in mids), idx))

    if warn:
        print("\n  ⚠ 需要处理：")
        for w in warn:
            print("    · " + w)

    print("\n  ── 建议写入 arm_control/gravity.py（如与观测一致则无需改动）──")
    print("  DEFAULT_JOINT_MAP = {}".format(
        "{ " + ", ".join("{}: {}".format(m, js_map[m]) for m in sorted(js_map)) + " }"))
    print("  DEFAULT_JOINT_SIGNS = {}".format(
        "{ " + ", ".join("{}: {:.1f}".format(m, js_signs[m])
                         for m in sorted(js_signs)) + " }"))

    print("\n  定量留档（kp·Δ ≈ 该姿态下电机侧重力力矩，与符号无关）：")
    for mid in sorted(records):
        for o in records[mid]["obs"]:
            print("    ID{}  目标 {}{:.4f} → 实测 {:+.4f}  Δ={:+.4f}  "
                  "反馈力矩 {:+.3f}Nm  kp·Δ={:+.3f}Nm".format(
                      mid, o["dir_cmd"], args.step, o["pos"] or 0.0, o["hold_err"],
                      o["torque_nm"] or 0.0, o["kp_torque_nm"]))

    print("\n  ── 下一步 ──")
    print("    1. 把 DEFAULT_JOINT_MAP / DEFAULT_JOINT_SIGNS 写回 gravity.py，")
    print("       再跑 python -m arm_control.gravity --selftest 确认配置自洽")
    print("    2. 把机械臂**手动摆到 URDF q=0 姿态**（CAD 里的初始位形），")
    print("       执行 python -m arm_control.set_zero --port <PORT> 标定零点")
    print("       （set_zero 把『当前姿态』定义为 0，务必先摆正，之后再 SAVE 到 Flash）")
    print("    3. 标定后先小比例试重力前馈（ratio=0.3），")
    print("       若某关节反而加速下坠 → 该关节 joint_signs 取反")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Stage 1.5 逐关节姿态核对（映射 + 转向符号）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--port", default=None, help="串口设备名；不给则自动扫描")
    p.add_argument("--baudrate", type=int, default=921600)
    p.add_argument("--ids", type=int, nargs="+", default=ARM_JOINT_IDS,
                   help="要核对的关节（全部都会被使能以保持姿态）")
    p.add_argument("--urdf", default=None, help="URDF 路径（读关节轴用）")

    g = p.add_argument_group("运动限制（保守初值，见文档 §7.2）")
    g.add_argument("--step", type=float, default=0.05, help="单次点动幅度 rad")
    g.add_argument("--range", type=float, default=0.06,
                   help="允许的活动半径 rad（略大于 step，留余量）")
    g.add_argument("--speed", type=float, default=0.08, help="速度上限 rad/s")
    g.add_argument("--max-step", type=float, default=0.005,
                   help="单帧目标最大增量 rad（@100Hz ≈ 0.5 rad/s 上限）")
    g.add_argument("--kp", type=float, default=60.0, help="位置环 Kp（撑住重力用）")
    g.add_argument("--kd", type=float, default=2.0, help="阻尼 Kd")
    g.add_argument("--kp-max", type=float, default=100.0)
    g.add_argument("--kd-max", type=float, default=10.0)
    g.add_argument("--torque", type=float, default=1.0, help="前馈力矩上限 N·m")
    g.add_argument("--loop-hz", type=float, default=100.0)
    g.add_argument("--cmd-timeout", type=float, default=0.02)
    g.add_argument("--one-way", action="store_true",
                   help="每个关节只做 +step 一次（省时间，符号仍可判）")

    g2 = p.add_argument_group("看门狗 / 收敛判据")
    g2.add_argument("--hold-err", type=float, default=0.35,
                   help="允许的保持误差 rad（= 重力下垂量上限）")
    g2.add_argument("--vel-max", type=float, default=0.6, help="速度硬上限 rad/s")
    g2.add_argument("--vel-persist", type=int, default=6, help="速度超限连续帧数")
    g2.add_argument("--settle-vel", type=float, default=0.02,
                   help="判定『已到位』的速度阈值 rad/s")
    g2.add_argument("--settle-timeout", type=float, default=6.0, help="单次到位等待上限 s")
    g2.add_argument("--watch-interval", type=float, default=0.1)
    g2.add_argument("--heartbeat-timeout", type=float, default=0.5)

    p.add_argument("--wrap-guard", choices=["on", "off"], default="on",
                   help="参考系探测失败时是否启用 2π 边界方向保护")
    p.add_argument("--wrap-margin", type=float, default=0.05, help="边界保护余量 rad")
    p.add_argument("--dry-run", action="store_true",
                   help="只读读取起始位置并打印，不使能、不运动")
    p.add_argument("--yes", action="store_true", help="跳过交互确认")
    return p.parse_args(argv)


def build_limits(start, args):
    """所有关节统一 ±range 窗口；保持误差由看门狗的 --hold-err 单独把关"""
    limits = []
    for mid in sorted(start):
        limits.append(JointLimit(
            mid=mid,
            name="ID{}".format(mid),
            pos_min=start[mid] - args.range,
            pos_max=start[mid] + args.range,
            max_step=args.max_step,
            max_vel=args.speed,
            max_torque=min(args.torque, max_torque_of(mid)),
            kp_max=args.kp_max,
            kd_max=args.kd_max,
            # 物理下垂（kp·Δ）允许超出软限位，否则会被反馈检查误报"越界"
            pos_margin=args.hold_err,
        ))
    return limits


def main(argv=None):
    args = parse_args(argv)
    print(BANNER)

    if not pyserial_available():
        print("未安装 pyserial，请先执行: pip install pyserial")
        return 2

    axes = load_urdf_axes(args.urdf)

    port = args.port
    if not port:
        print("未指定 --port，开始自动扫描串口 ...")
        port, _ = find_at_port(baudrate=args.baudrate, probe_id=args.ids[0])
        if not port:
            print("未找到可通信的串口。请用 --port 显式指定。")
            return 3
        print("已选中串口: {}\n".format(port))

    params_map = arm_params_map()

    # ---- 只读读起始位置 ----
    transport = ATTransport(port=port, baudrate=args.baudrate, read_only=True)
    arm = Arm(transport, build_limits({m: 0.0 for m in args.ids}, args),
              params_map, loop_hz=args.loop_hz, cmd_timeout=args.cmd_timeout)
    try:
        transport.open()
        print("[只读] 读取 {} 个关节的起始位置（MECH_POS 报告值）...".format(len(args.ids)))
        rep = arm.read_positions(args.ids, timeout=0.3)
    finally:
        transport.close()

    missing = [m for m in args.ids if rep.get(m) is None]
    if missing:
        print("\n以下关节无响应：{}".format(missing))
        print("请检查接线 / CAN ID / 供电后重试。")
        return 4
    print_table(rep, axes, {"probed": [], "fell_back": [], "mismatch": {}}, args)

    if args.dry_run:
        print("--dry-run：仅只读读取，未使能、未运动。退出。")
        print("（本次打印的是 MECH_POS 报告值；接真机跑时还会做参考系对齐探测）")
        return 0

    if not args.yes:
        print("即将使能 {} 个关节，逐个点动 ±{:.3f} rad；"
              "kp={} kd={}".format(len(args.ids), args.step, args.kp, args.kd))
        print("每个关节动完即回原位；请目视观察是哪根连杆在动、往哪个方向转。")
        print("⚠️ 失能退出时机械臂会因重力下坠，请提前托住或保持低姿态。")
        ans = input("\n确认已做好安全准备？输入 yes 继续：").strip().lower()
        if ans != "yes":
            print("已取消。")
            return 0

    # ---- 使能 ----
    transport = ATTransport(port=port, baudrate=args.baudrate, read_only=False)
    arm = Arm(transport, build_limits(rep, args), params_map,
              loop_hz=args.loop_hz, cmd_timeout=args.cmd_timeout)
    wd = None
    records = {}
    try:
        transport.open()
        start = arm.enable(kp=args.kp, kd=args.kd, settle=0.4, verbose=True)
        ref_info = arm.get_reference_info()
        print_table(start, axes, ref_info, args)

        wd = PoseWatchdog(arm, start, args)
        wd.start()

        print("[提示] 每个关节一轮：先 +step 并回答『哪根连杆在动 + 方向』，"
              "再 -step 复核，最后自动回原位。")
        print("[提示] 方向判据：右手拇指指向该关节 URDF 轴向量，四指弯曲方向 = 正向。")
        print_state(arm, start, args)

        for mid in sorted(args.ids):
            if wd.reason:
                break
            print("\n" + "=" * 88)
            print("  核对 ID{} —— {}".format(mid, JOINT_HINTS.get(mid, "")))
            print("=" * 88)
            records[mid] = run_joint(arm, wd, mid, start, args, axes)

    except ArmError as exc:
        print("\n[拒绝执行] {}".format(exc))
        return 5
    finally:
        if wd is not None:
            wd.stop()
            wd.join(timeout=2.0)
        print("\n[退出] 停止控制循环并失能 ...")
        try:
            arm.disable(verbose=False)
        except Exception as exc:  # noqa: BLE001
            print("[退出] 失能出错：{}".format(exc))
        transport.close()
        if wd is not None and wd.reason:
            print("[退出] 本次因看门狗急停结束：{}".format(wd.reason))
        print("[退出] ⚠️ 电机已失能，机械臂会因重力下坠。")
        errs = arm.get_errors()
        if errs:
            print("[退出] 控制循环记录的问题（{} 条，前 5 条）：".format(len(errs)))
            for e in errs[:5]:
                print("        " + e)

    if records:
        summary(records, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())