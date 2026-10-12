# -*- coding: utf-8 -*-
"""
灵足 Robstride 私有协议定义与帧编解码（纯 Python，无 ROS 依赖）

来源（以官方手册为准）：
  - F:\\Robot\\URDF_robot\\EDULITE_A3\\el_a3_sdk\\docs\\电机通信协议汇总.md
  - F:\\Robot\\URDF_robot\\EDULITE_A3\\el_a3_sdk\\el_a3_sdk\\protocol.py
  - F:\\vibe_coding\\Python_Sample\\robstride_dynamics\\protocol.py
  - F:\\Robot\\URDF_robot\\DeepDiaryRos\\...\\deep_arm\\protocol.py（AT 封装参考）

CAN ID 结构（CAN 2.0 扩展帧，29 位）::

    Bit28~24 : 通信类型 (0~26)
    Bit23~8  : 数据区2
                 请求帧 -> 主机 CAN ID（如 0xFD）
                 应答帧 -> Bit15~8 = 电机 CAN ID
                           Bit23~16 = 故障位(Bit16~21) / 模式状态(Bit22~23)
    Bit7~0   : 目标地址
                 请求帧 -> 电机 CAN ID
                 应答帧 -> 主机 CAN ID

字节序（易错点）：
  - 运控(Type 1) / 反馈(Type 2) 数据区：**大端**
  - 参数读写(Type 17/18) 数据区：**小端**
"""

from __future__ import annotations

import struct
from enum import IntEnum


# --------------------------------------------------------------------------
# 通信类型
# --------------------------------------------------------------------------
class CommType(IntEnum):
    GET_DEVICE_ID = 0      # 获取设备 ID + 64 位 MCU 唯一标识
    MOTION_CONTROL = 1     # 运控模式(MIT)：目标角度/角速度/Kp/Kd，力矩在 CAN ID 中
    FEEDBACK = 2           # 电机反馈：位置/速度/力矩/温度 + 故障位 + 模式状态
    ENABLE = 3             # 使能运行
    DISABLE = 4            # 停止运行（data[0]=1 清故障）
    SET_ZERO = 6           # 设置当前位置为零位（data[0]=1）
    SET_CAN_ID = 7         # 修改电机 CAN ID（立即生效）
    READ_PARAM = 17        # 0x11 读取单个参数
    WRITE_PARAM = 18       # 0x12 写入单个参数（掉电丢失，需 Type 22 保存）
    FAULT_FEEDBACK = 21    # 详细故障帧
    SAVE_PARAMS = 22       # 保存所有可存储变量
    SET_BAUDRATE = 23      # 修改 CAN 波特率（重上电生效）
    SET_AUTO_REPORT = 24   # 主动上报开关（默认 10ms）
    SET_PROTOCOL = 25      # 切换协议（0 私有 / 1 CANopen / 2 MIT，重上电生效）
    READ_VERSION = 26      # 读取固件版本号


#: 只读通信类型白名单 —— 只读模式(transport.read_only)下仅允许这些
READ_ONLY_COMM_TYPES = frozenset({
    CommType.GET_DEVICE_ID,
    CommType.READ_PARAM,
    CommType.READ_VERSION,
})


class RunMode(IntEnum):
    """运行模式（参数 0x7005）"""
    MIT = 0            # 运控模式（PD + 前馈力矩）
    POSITION_PP = 1    # 位置模式 PP（梯形规划）
    VELOCITY = 2       # 速度模式
    CURRENT = 3        # 电流模式
    POSITION_CSP = 5   # 位置模式 CSP（连续位置）


class ModeState(IntEnum):
    """电机模式状态（Type 2 反馈帧 Bit22~23）"""
    RESET = 0
    CALIBRATION = 1
    MOTOR = 2


#: 故障位定义（Type 2 反馈帧 Bit16~21 / Type 21 详细故障）
#: 注：EDULITE SDK 的 FaultBit 枚举与官方手册在 Bit0/Bit1 上略有出入，此处以手册为准。
FAULT_BITS = {
    0: "电机过温故障(>145℃)",
    1: "驱动芯片故障",
    2: "欠压故障(<12V)",
    3: "过压故障(>60V)",
    4: "B相电流采样过流",
    5: "C相电流采样过流",
    7: "编码器未标定",
    8: "硬件识别故障",
    9: "位置初始化故障",
    14: "堵转过载保护",
    16: "A相电流采样过流",
}


def decode_fault_bits(fault_code: int) -> list:
    """把故障位掩码翻译成可读字符串列表"""
    return [desc for bit, desc in FAULT_BITS.items() if fault_code & (1 << bit)]


# --------------------------------------------------------------------------
# 参数索引（通信类型 17/18）
# --------------------------------------------------------------------------
class ParamIndex:
    RUN_MODE = 0x7005
    IQ_REF = 0x7006
    SPD_REF = 0x700A
    LIMIT_TORQUE = 0x700B
    CUR_KP = 0x7010
    CUR_KI = 0x7011
    CUR_FILT_GAIN = 0x7014
    LOC_REF = 0x7016
    LIMIT_SPD = 0x7017
    LIMIT_CUR = 0x7018
    MECH_POS = 0x7019
    IQF = 0x701A
    MECH_VEL = 0x701B
    VBUS = 0x701C
    LOC_KP = 0x701E
    SPD_KP = 0x701F
    SPD_KI = 0x7020
    SPD_FILT_GAIN = 0x7021
    ACC_RAD = 0x7022
    VEL_MAX = 0x7024
    ACC_SET = 0x7025
    EPSCAN_TIME = 0x7026
    CAN_TIMEOUT = 0x7028
    ZERO_STA = 0x7029
    ADD_OFFSET = 0x702B
    # 以下由 Python_Sample/robstride_dynamics 额外定义（非官方手册主表）
    MECHANICAL_OFFSET = 0x2005
    MEASURED_POSITION = 0x3016
    MEASURED_VELOCITY = 0x3017
    MEASURED_TORQUE = 0x302C


#: 参数数据类型；未列出的默认按 float32 解码
PARAM_DTYPE = {
    ParamIndex.RUN_MODE: "u8",
    ParamIndex.ZERO_STA: "u8",
    ParamIndex.EPSCAN_TIME: "u16",
    ParamIndex.CAN_TIMEOUT: "u32",
}
DEFAULT_DTYPE = "f32"

#: 参数可读名称：(标识, 中文说明, 单位)
PARAM_NAMES = {
    ParamIndex.RUN_MODE: ("run_mode", "运行模式", ""),
    ParamIndex.IQ_REF: ("iq_ref", "电流指令", "A"),
    ParamIndex.SPD_REF: ("spd_ref", "速度指令", "rad/s"),
    ParamIndex.LIMIT_TORQUE: ("limit_torque", "转矩限制", "N·m"),
    ParamIndex.LOC_REF: ("loc_ref", "位置指令", "rad"),
    ParamIndex.LIMIT_SPD: ("limit_spd", "CSP速度限制", "rad/s"),
    ParamIndex.LIMIT_CUR: ("limit_cur", "电流限制", "A"),
    ParamIndex.CUR_KP: ("cur_kp", "电流环Kp", ""),
    ParamIndex.CUR_KI: ("cur_ki", "电流环Ki", ""),
    ParamIndex.CUR_FILT_GAIN: ("cur_filt_gain", "电流滤波系数", ""),
    ParamIndex.MECH_POS: ("mech_pos", "机械角度(计圈)", "rad"),
    ParamIndex.MECH_VEL: ("mech_vel", "机械转速", "rad/s"),
    ParamIndex.VBUS: ("vbus", "母线电压", "V"),
    ParamIndex.LOC_KP: ("loc_kp", "位置环Kp", ""),
    ParamIndex.SPD_KP: ("spd_kp", "速度环Kp", ""),
    ParamIndex.SPD_KI: ("spd_ki", "速度环Ki", ""),
    ParamIndex.SPD_FILT_GAIN: ("spd_filt_gain", "速度滤波系数", ""),
    ParamIndex.ACC_RAD: ("acc_rad", "速度模式加速度", "rad/s²"),
    ParamIndex.VEL_MAX: ("vel_max", "PP模式速度", "rad/s"),
    ParamIndex.ACC_SET: ("acc_set", "PP模式加速度", "rad/s²"),
    ParamIndex.EPSCAN_TIME: ("epscan_time", "上报间隔", ""),
    ParamIndex.CAN_TIMEOUT: ("can_timeout", "CAN超时阈值", ""),
    ParamIndex.ZERO_STA: ("zero_sta", "零位状态(0:0~2π / 1:-π~π)", ""),
    ParamIndex.ADD_OFFSET: ("add_offset", "零位偏置", "rad"),
    ParamIndex.MECHANICAL_OFFSET: ("mech_offset", "机械零偏", "rad"),
    ParamIndex.MEASURED_POSITION: ("measured_position", "实测位置", "rad"),
    ParamIndex.MEASURED_VELOCITY: ("measured_velocity", "实测速度", "rad/s"),
    ParamIndex.MEASURED_TORQUE: ("measured_torque", "实测力矩", "N·m"),
}


# --------------------------------------------------------------------------
# 电机型号与 MIT 量化量程
# --------------------------------------------------------------------------
class MotorType(IntEnum):
    """灵足电机型号（仅用于选择 MIT 量化量程，**不是协议字段**）"""
    EL05 = 0   # ±6 N·m,   ±50 rad/s,  Kp≤500,  Kd≤5
    RS00 = 1   # ±14 N·m,  ±33 rad/s,  Kp≤500,  Kd≤5
    RS01 = 2   # ±17 N·m,  ±44 rad/s,  Kp≤500,  Kd≤5
    RS02 = 3   # ±17 N·m,  ±44 rad/s,  Kp≤500,  Kd≤5
    RS03 = 4   # ±60 N·m,  ±20 rad/s,  Kp≤5000, Kd≤100
    RS04 = 5   # ±120 N·m, ±15 rad/s,  Kp≤5000, Kd≤100
    RS05 = 6   # ±5.5 N·m, ±50 rad/s,  Kp≤500,  Kd≤5
    RS06 = 7   # ±36 N·m,  ±50 rad/s,  Kp≤5000, Kd≤100


class MotorParams:
    """MIT 帧 float<->uint16 线性映射量程"""

    def __init__(self, p_min, p_max, v_min, v_max, t_min, t_max, kp_max, kd_max):
        self.p_min, self.p_max = p_min, p_max
        self.v_min, self.v_max = v_min, v_max
        self.t_min, self.t_max = t_min, t_max
        self.kp_max, self.kd_max = kp_max, kd_max

    def __repr__(self):
        return "MotorParams(p±{:.2f}, v±{:.1f}, t±{:.1f}, kp≤{:.0f}, kd≤{:.0f})".format(
            self.p_max, self.v_max, self.t_max, self.kp_max, self.kd_max
        )


def _mk_params(t_max, v_max, kp_max, kd_max, p_max=12.57):
    return MotorParams(-p_max, p_max, -v_max, v_max, -t_max, t_max, kp_max, kd_max)


#: ⚠️ 量程数据源冲突 —— **已裁定（2026-09-22）：采用官方手册**
#:
#: 冲突双方：
#:   * 官方手册《电机通信协议汇总.md》表「MIT 控制参数范围」
#:   * `Python_Sample/robstride_dynamics/table.py`（官方 SDK 附带）
#:
#: SDK 表存在明显错位/错误，**不采用**：
#:   - rs-00 t=17（手册 RS00 为 14）、rs-05 t=17（手册 RS05 为 5.5）
#:   - rs-03 v=50（手册 RS03 为 20）、rs-06 t=60/v=20（实为手册 RS03 的参数）
#:
#: 实测旁证（本机 Stage 0 `limit_torque`）：60/60/17/14/14/6
#:   → RS03 / RS03 / RS01-02 / RS00 / RS00 / EL05，**全部与手册一致，与 SDK 不符**
#:
#: ⚠️ 量程用错会让实际输出力矩/增益**放大数倍**，属高危问题。
#:    Kp/Kd 量程差异尤其大（500/5 vs 5000/100），选错会让增益差 10~20 倍。
MIT_RANGE_CONFLICT_NOTE = (
    "MIT 量程以官方手册为准（SDK table.py 有错位）。"
    "Kp/Kd 量程 RS03/RS04/RS06 为 5000/100，其余为 500/5，选错会让增益差 10~20 倍"
)

MOTOR_PARAMS = {
    MotorType.EL05: _mk_params(6.0, 50.0, 500.0, 5.0),
    MotorType.RS00: _mk_params(14.0, 33.0, 500.0, 5.0),
    MotorType.RS01: _mk_params(17.0, 44.0, 500.0, 5.0),
    MotorType.RS02: _mk_params(17.0, 44.0, 500.0, 5.0),
    MotorType.RS03: _mk_params(60.0, 20.0, 5000.0, 100.0),
    MotorType.RS04: _mk_params(120.0, 15.0, 5000.0, 100.0),
    MotorType.RS05: _mk_params(5.5, 50.0, 500.0, 5.0),
    MotorType.RS06: _mk_params(36.0, 50.0, 5000.0, 100.0),
}

#: 型号可读名
MOTOR_TYPE_NAMES = {
    MotorType.EL05: "EL05",
    MotorType.RS00: "RS00",
    MotorType.RS01: "RS01",
    MotorType.RS02: "RS02",
    MotorType.RS03: "RS03",
    MotorType.RS04: "RS04",
    MotorType.RS05: "RS05",
    MotorType.RS06: "RS06",
}

#: 本机实测推断的「关节 ID → 电机型号」分配
#: 依据：Stage 0 实测 limit_torque 恰好等于各型号峰值力矩（见文档 §2.5）
ARM_MOTOR_TYPES = {
    1: MotorType.RS03,
    2: MotorType.RS03,
    3: MotorType.RS01,   # RS01 / RS02 量程完全相同，任选其一
    4: MotorType.RS00,
    5: MotorType.RS00,
    6: MotorType.EL05,
}


def arm_params_map(types=None) -> dict:
    """返回 {关节ID: MotorParams}，可直接传给 `Arm(params_map=...)`"""
    src = ARM_MOTOR_TYPES if types is None else types
    return {mid: MOTOR_PARAMS[mt] for mid, mt in src.items()}


#: 各关节「前馈/指令力矩上限」N·m（即 `SafetyLimiter` 的 `max_torque`）
#:
#: 依据：`arm_control.gravity` 用 `URDF_armv001_a3tip.urdf`（末端已等效替换为
#: EDULITE_A3 的 EL05 末端电机 + 夹爪）在关节行程内做极值扫描，最大**静态重力
#: 需求**为：ID2 13.88（q2=+1.02/q3=+1.99）、ID3 6.01（q2=−1.18/q3=+1.08）、
#: ID5 1.20；ID1/ID4 ≈ 0。
#:
#: 取值原则：≥ 重力需求（否则前馈被钳住 → 大臂/小臂下坠），并留 ~10~15% 余量；
#: 同时不超过电机峰值力矩（避免过载发热）。
#: ⚠️ URDF 惯量是厂商标称值，**未含末端相机、线缆、紧固件**，上电后应以实测
#: 力矩反馈复核（见文档 §8.2）。
ARM_MAX_TORQUE = {
    1: 8.0,    # 底座旋转：轴竖直，重力分量≈0，只承受摩擦
    2: 16.0,   # 大臂 RS03：极值 13.88（额定 20）
    3: 6.5,    # 小臂 RS02：极值 6.01（额定 6，已接近额定，注意温度）
    4: 5.0,    # 前臂旋转 RS00：≈0
    5: 5.0,    # 腕 RS00：极值 1.20
    6: 3.0,    # 夹爪 EL05（额定 1.8 / 峰值 6）
}


def max_torque_of(mid: int, default: float = 3.0) -> float:
    """取某关节的前馈力矩上限；未知 ID 返回 `default`"""
    try:
        return ARM_MAX_TORQUE[int(mid)]
    except (KeyError, TypeError, ValueError):
        return float(default)


#: 各关节「绝对位置软限位」rad（即 `SafetyLimiter` 的 `pos_min` / `pos_max`）
#:
#: 来源与算法（见文档 §3.2 / §3.4 / §7.2）：
#: 取 **URDF `<limit>` ∩ DeepDiaryRos `config.yaml::motor.range.jointN` 的交集**，
#: 再两侧各内缩 0.1 rad（`joint_limit_margin`，沿用 EDULITE_A3 `servo_config.yaml`）。
#:
#: | 关节 | URDF lower~upper | config.yaml | 本表（交集 −0.1） |
#: |------|------------------|-------------|-------------------|
#: | ID1  | −3.14 ~ 3.14     | −3.2 ~ 1.8  | −3.04 ~ 1.70 |
#: | ID2  | −2.15 ~ 1.26     | −2.4 ~ 0.8  | −2.05 ~ 0.70 |
#: | ID3  | −0.75 ~ 2.38     | −0.5 ~ 2.0  | −0.40 ~ 1.90 |
#: | ID4  | −3.14 ~ 3.14     | −1.4 ~ 2.4  | −1.30 ~ 2.30 |
#: | ID5  | −1.57 ~ 1.57     | −1.3 ~ 1.3  | −1.20 ~ 1.20 |
#:
#: ⚠️ 三个前提，任一条不成立本表即失效（未满足前请继续用「实测位置 ± 窗口」的相对限位）：
#: 1. **两套限位使用相同的关节方向约定** —— 先用 `arm_control.pose_check` 核对；
#:    若某关节方向相反，该关节的交集值需镜像重算，不能直接使用；
#: 2. **零点已标定** —— 本表是相对 URDF `q=0` 的绝对机械角，靠 `arm_control.set_zero` 建立；
#: 3. 本表是**调试期保守初值**，真机核实机械限位后应以实测为准。
#:
#: ID6（夹爪）**不在此表**：夹爪开合由 EL05 直接驱动，机械行程由爪体结构决定，
#: 与 URDF `joint6` 的 ±3.14 没有对应关系，其保护在夹爪逻辑内单独处理。
ARM_SOFT_LIMITS = {
    1: (-3.04, 1.70),
    2: (-2.05, 0.70),
    3: (-0.40, 1.90),
    4: (-1.30, 2.30),
    5: (-1.20, 1.20),
}


def soft_limit_of(mid: int):
    """取某关节的绝对位置软限位 ``(lo, hi)``；表中无此项（如夹爪 ID6）返回 None"""
    try:
        return ARM_SOFT_LIMITS[int(mid)]
    except (KeyError, TypeError, ValueError):
        return None


#: 各关节「实测机械全行程」软限位（**电机读数空间**，rad）—— arm_web 真机默认
#:
#: 2026-09-24 用户真机实测（手拖到两端读网页「实测角」）：
#:
#: | 关节 | 读数下限 | 读数上限 |
#: |------|----------|----------|
#: | ID1  | 0.0      | 5.5      |
#: | ID2  | −3.5     | 0.0      |
#: | ID3  | 3.1      | 6.2      |
#: | ID4  | 0.5      | 4.0      |
#: | ID5  | 5.1      | 8.1      |
#: | ID6  | 0.0      | 1.71     |
#:
#: ⚠️ 单位是**电机读数 m**（= Type 2 反馈 `position_rad` = 网页「实测角」），
#:    **不是** URDF 关节角 q。两者差 `m = m0 + sign × q`（见
#:    `gravity.motor_limits_from_soft()`）。`SafetyLimiter` 比较的正是电机读数，
#:    所以本表**可直接**当绝对软限位用，**无需** m0 换算。
#:    （ID5 上限 8.1 > 2π 也正常：读数是连续位置，不是 0~2π 单圈报告。）
#:
#: 与 `ARM_SOFT_LIMITS` 的分工：
#:   * `ARM_SOFT_LIMITS` —— URDF 空间约束，**需 `--mapping` 换算**后才能用；
#:   * 本表 —— 实测电机空间全行程，**零位未标定也能用**，是 arm_web 真机默认。
#:
#: ⚠️ 旧行为是「相对使能位姿 ±0.6 rad」的窗口，会把行程人为缩小一半
#:    （2026-09-24 实测：ID3 中心 3.814 时下界被卡在 3.214，而机械还能更低）。
ARM_MOTOR_LIMITS = {
    1: (0.0, 5.5),
    2: (-3.5, 0.0),
    3: (3.1, 6.2),
    4: (0.5, 4.0),
    5: (5.1, 8.1),
    #: 夹爪行程按用户 2026-09-28 要求改为 0~1.71（原 1.7）。
    #: 实测机械死点在 ≈1.689（PD 稳态误差 ≈0.011 rad），所以 close 指令改为 1.71 后
    #: 夹爪会**顶在死点上**，靠 kp=8 的压紧力矩保持夹持 —— 这是夹爪的预期行为。
    6: (0.0, 1.71),
}


def motor_limit_of(mid: int):
    """取某关节的实测电机空间软限位 ``(lo, hi)``；表中无此项返回 None"""
    try:
        return ARM_MOTOR_LIMITS[int(mid)]
    except (KeyError, TypeError, ValueError):
        return None


# --------------------------------------------------------------------------
# float <-> uint16 线性映射
# --------------------------------------------------------------------------
def float_to_uint(x: float, x_min: float, x_max: float, bits: int = 16) -> int:
    span = x_max - x_min
    x = min(max(x, x_min), x_max)
    return int((x - x_min) * ((1 << bits) - 1) / span)


def uint_to_float(raw: int, x_min: float, x_max: float, bits: int = 16) -> float:
    span = x_max - x_min
    return raw * span / ((1 << bits) - 1) + x_min


# --------------------------------------------------------------------------
# CAN ID 编解码
# --------------------------------------------------------------------------
CAN_EFF_MASK = 0x1FFFFFFF
COMM_TYPE_MASK = 0x1F
DATA_AREA2_MASK = 0xFFFF
TARGET_MASK = 0xFF


def build_can_id(comm_type: int, data_area2: int, target_id: int) -> int:
    """构造 29 位扩展 CAN ID（不含 CAN_EFF_FLAG）"""
    return (
        ((int(comm_type) & COMM_TYPE_MASK) << 24)
        | ((int(data_area2) & DATA_AREA2_MASK) << 8)
        | (int(target_id) & TARGET_MASK)
    )


def parse_can_id(can_id: int) -> dict:
    """解析 29 位扩展 CAN ID（自动屏蔽 CAN_EFF_FLAG）"""
    can_id &= CAN_EFF_MASK
    return {
        "can_id": can_id,
        "comm_type": (can_id >> 24) & COMM_TYPE_MASK,
        "data_area2": (can_id >> 8) & DATA_AREA2_MASK,
        # 应答帧：Bit15~8 为应答电机 ID
        "responder_id": (can_id >> 8) & 0xFF,
        "target_id": can_id & TARGET_MASK,
        # 反馈帧专用
        "fault_code": (can_id >> 16) & 0x3F,
        "mode_state": (can_id >> 22) & 0x03,
    }


# --------------------------------------------------------------------------
# 帧载荷构造（只读指令）
# --------------------------------------------------------------------------
def payload_read_param(index: int) -> bytes:
    """Type 17 读参数载荷：小端 index + 6 字节保留"""
    p = bytearray(8)
    p[0:2] = struct.pack("<H", int(index))
    return bytes(p)


def payload_read_version() -> bytes:
    """Type 26 读固件版本载荷"""
    return bytes([0x00, 0xC4]) + bytes(6)


# --------------------------------------------------------------------------
# 帧载荷构造（控制类指令 —— 仅在非只读模式下使用）
# --------------------------------------------------------------------------
def payload_motion_control(pos: float, vel: float, kp: float, kd: float,
                           params: MotorParams) -> bytes:
    """
    Type 1 运控模式(MIT)载荷：8 字节**大端**，依次为 pos / vel / kp / kd 的 uint16 量化值。

    ⚠️ 目标前馈力矩**不在载荷里**，而是编码进 CAN ID 的「数据区2」，
       见 `encode_torque()` 与 `build_can_id(CommType.MOTION_CONTROL, tq_uint, motor_id)`。
    """
    return struct.pack(
        ">HHHH",
        float_to_uint(pos, params.p_min, params.p_max),
        float_to_uint(vel, params.v_min, params.v_max),
        float_to_uint(kp, 0.0, params.kp_max),
        float_to_uint(kd, 0.0, params.kd_max),
    )


def encode_torque(torque: float, params: MotorParams) -> int:
    """把前馈力矩量化成 uint16，用作运控帧 CAN ID 的数据区2"""
    return float_to_uint(torque, params.t_min, params.t_max)


def payload_enable() -> bytes:
    """Type 3 使能运行载荷"""
    return bytes(8)


def payload_disable(clear_fault: bool = True) -> bytes:
    """Type 4 停止运行载荷；data[0]=1 表示同时清除故障"""
    p = bytearray(8)
    p[0] = 1 if clear_fault else 0
    return bytes(p)


def payload_write_param(index: int, value) -> bytes:
    """Type 18 写参数载荷：小端 index + value（按 PARAM_DTYPE 编码）"""
    p = bytearray(8)
    p[0:2] = struct.pack("<H", int(index))
    dtype = PARAM_DTYPE.get(index, DEFAULT_DTYPE)
    if dtype == "u8":
        p[4] = int(value) & 0xFF
    elif dtype == "u16":
        p[4:6] = struct.pack("<H", int(value) & 0xFFFF)
    elif dtype == "u32":
        p[4:8] = struct.pack("<I", int(value) & 0xFFFFFFFF)
    else:
        p[4:8] = struct.pack("<f", float(value))
    return bytes(p)


def payload_set_zero() -> bytes:
    """Type 6 设零位载荷；data[0]=1 生效"""
    p = bytearray(8)
    p[0] = 1
    return bytes(p)


def payload_save_params() -> bytes:
    """Type 22 保存参数到 Flash 载荷"""
    return bytes(8)


# --------------------------------------------------------------------------
# 帧载荷解析
# --------------------------------------------------------------------------
def decode_param_value(index: int, payload: bytes):
    """按参数索引对应的数据类型解码 value 字段（payload[4:8]）"""
    dtype = PARAM_DTYPE.get(index, DEFAULT_DTYPE)
    if dtype == "u8":
        return payload[4]
    if dtype == "u16":
        return struct.unpack("<H", payload[4:6])[0]
    if dtype == "u32":
        return struct.unpack("<I", payload[4:8])[0]
    return struct.unpack("<f", payload[4:8])[0]


def parse_param_read_response(payload: bytes):
    """解析 Type 17 应答：返回 (index, value)"""
    if len(payload) < 8:
        return None, None
    index = struct.unpack("<H", payload[0:2])[0]
    return index, decode_param_value(index, payload)


def parse_version_response(payload: bytes):
    """解析 Type 26 应答：返回 (版本字符串, 原始字节元组)"""
    if len(payload) < 7:
        return None, ()
    b = payload[2:7]
    return ".".join(str(x) for x in b), tuple(b)


def parse_feedback(can_id: int, payload: bytes, params: MotorParams = None) -> dict:
    """
    解析 Type 2 反馈帧。

    params 为 None 时只返回 raw 值；给出量程时同时返回换算后的物理量。
    """
    if len(payload) < 8:
        return None
    pos_raw, vel_raw, tq_raw, temp_raw = struct.unpack(">HHHH", payload[0:8])
    info = parse_can_id(can_id)
    fb = {
        "motor_id": info["responder_id"],
        "pos_raw": pos_raw,
        "vel_raw": vel_raw,
        "torque_raw": tq_raw,
        "temperature_c": temp_raw / 10.0,
        "mode_state": info["mode_state"],
        "fault_code": info["fault_code"],
        "faults": decode_fault_bits(info["fault_code"]),
    }
    if params is not None:
        fb["position_rad"] = uint_to_float(pos_raw, params.p_min, params.p_max)
        fb["velocity_rad_s"] = uint_to_float(vel_raw, params.v_min, params.v_max)
        fb["torque_nm"] = uint_to_float(tq_raw, params.t_min, params.t_max)
    return fb


def parse_at_frame(frame: bytes, use_uart2can: bool = True):
    """
    解析 AT-over-UART 帧（不含帧头帧尾的中间部分需自行处理）。

    完整帧格式::

        [ "AT" ] [ can_id (4B, 大端) ] [ payload_len (1B) ] [ payload ] [ "\\r\\n" ]

    返回 dict 或 None。
    """
    if len(frame) < 7 or not frame.startswith(b"AT"):
        return None
    can_id = struct.unpack(">I", frame[2:6])[0]
    if use_uart2can:
        can_id = can_id >> 3
    payload_len = frame[6]
    payload = frame[7:7 + payload_len] if payload_len > 0 else b""
    info = parse_can_id(can_id)
    info["payload"] = payload
    return info
