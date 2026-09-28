# -*- coding: utf-8 -*-
"""
AT-over-UART 串口传输层（USB 转 CAN 模块）

PC 通过串口发 ASCII "AT" 帧给 USB 转 CAN 模块，模块再转成灵足私有 CAN 扩展帧。

帧格式::

    [ "AT" (0x41 0x54) ] [ can_id (4B, 大端 uint32) ] [ payload_len (1B) ] [ payload ] [ "\\r\\n" ]

can_id 构造（与 DeepDiaryRos/deep_arm/protocol.py 一致）::

    can_id = (comm_type << 24) | (data_area2 << 8) | target_id
    若 use_uart2can:  can_id = (can_id << 3) + 0x04

设计要点（来自既有调试经验，见 机械臂项目_信息汇总.md §7.3）：
  1. 串口为半双工，**所有收发必须在同一把锁内串行完成**，否则响应会被吞
  2. 每次发送前清空输入缓冲，避免读到上一条命令的残留响应
  3. `read_only=True` 时**只允许只读通信类型**，从代码层面杜绝误发运动指令
"""

from __future__ import annotations

import struct
import threading
import time

try:
    import serial
    from serial.tools import list_ports
except ImportError:  # pragma: no cover
    serial = None
    list_ports = None

from .protocol import (
    CommType,
    READ_ONLY_COMM_TYPES,
    build_can_id,
    parse_at_frame,
)

AT_HEADER = b"AT"
AT_END = b"\r\n"
HANDSHAKE_FRAME = b"AT+AT\r\n"


class ATTransportError(RuntimeError):
    pass


def pyserial_available() -> bool:
    return serial is not None


def list_serial_ports() -> list:
    """返回 [(设备名, 描述), ...]"""
    if list_ports is None:
        return []
    return [(p.device, p.description or "") for p in list_ports.comports()]


def find_at_port(
    baudrate: int = 921600,
    probe_id: int = 1,
    use_uart2can: bool = True,
    timeout: float = 0.3,
    verbose: bool = True,
):
    """
    自动扫描系统串口，返回第一个能读到灵足电机参数的串口设备名。

    做法：对每个串口依次尝试「打开 → 读电机 probe_id 的 run_mode」，
    读到有效参数即认为命中。全过程只发送 Type 17 只读指令，
    **不会改变任何电机状态**（transport 以 read_only=True 构造，双重保险）。

    Returns:
        (端口名 或 None, 探测明细 list[dict])
    """
    from .protocol import ParamIndex

    details = []
    for dev, desc in list_serial_ports():
        tr = ATTransport(
            port=dev, baudrate=baudrate, use_uart2can=use_uart2can, read_only=True,
        )
        ok = False
        status = "无响应"
        try:
            tr.open()
            idx, val = tr.read_param(probe_id, ParamIndex.RUN_MODE, timeout=timeout)
            if idx is not None:
                ok = True
                status = "命中（电机 {} run_mode={}）".format(probe_id, val)
        except Exception as exc:  # noqa: BLE001
            status = "打开失败: {}".format(exc)
        finally:
            tr.close()
        details.append({"port": dev, "description": desc, "ok": ok, "status": status})
        if verbose:
            print("    {:<8} {:<30} {}".format(dev, desc, status))
        if ok:
            return dev, details
    return None, details


class ATTransport:
    """AT-over-UART 传输层（线程安全，半双工）"""

    def __init__(
        self,
        port: str,
        baudrate: int = 921600,
        timeout: float = 0.1,
        use_uart2can: bool = True,
        host_can_id: int = 0xFD,
        read_only: bool = False,
    ):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.use_uart2can = use_uart2can
        self.host_can_id = host_can_id
        self.read_only = read_only

        self._ser = None
        self._lock = threading.Lock()
        self._rx_buf = bytearray()

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    @property
    def is_open(self) -> bool:
        return self._ser is not None and self._ser.is_open

    def open(self):
        if serial is None:
            raise ATTransportError(
                "未安装 pyserial，请先执行: pip install pyserial"
            )
        if self.is_open:
            return
        try:
            self._ser = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=self.timeout,
            )
        except Exception as exc:  # noqa: BLE001
            raise ATTransportError(
                "打开串口 {} 失败: {}（检查端口是否被占用）".format(self.port, exc)
            )
        self._ser.reset_input_buffer()
        self._ser.reset_output_buffer()
        self._rx_buf = bytearray()

    def close(self):
        with self._lock:
            if self._ser is not None:
                try:
                    self._ser.close()
                finally:
                    self._ser = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc_info):
        self.close()

    # ------------------------------------------------------------------
    # CAN ID <-> 模块格式转换
    # ------------------------------------------------------------------
    def _encode_can_id(self, can_id: int) -> int:
        if self.use_uart2can:
            can_id = (can_id << 3) + 0x04
        return can_id & 0xFFFFFFFF

    def _decode_can_id(self, can_id: int) -> int:
        if self.use_uart2can:
            can_id = can_id >> 3
        return can_id

    # ------------------------------------------------------------------
    # 帧构造
    # ------------------------------------------------------------------
    def build_frame(self, comm_type: int, target_id: int, payload: bytes = b"",
                    data_area2: int = None) -> bytes:
        if data_area2 is None:
            data_area2 = self.host_can_id
        can_id = build_can_id(comm_type, data_area2, target_id)
        can_id = self._encode_can_id(can_id)

        frame = bytearray()
        frame += AT_HEADER
        frame += struct.pack(">I", can_id)
        frame.append(len(payload))
        frame += payload
        frame += AT_END
        return bytes(frame)

    # ------------------------------------------------------------------
    # 发送 / 接收
    # ------------------------------------------------------------------
    def _assert_allowed(self, comm_type: int):
        if self.read_only and CommType(comm_type) not in READ_ONLY_COMM_TYPES:
            raise ATTransportError(
                "只读模式下禁止发送通信类型 {}（仅允许 {}）".format(
                    int(comm_type), sorted(int(t) for t in READ_ONLY_COMM_TYPES)
                )
            )

    def send(self, comm_type: int, target_id: int, payload: bytes = b"",
             data_area2: int = None):
        """发送一帧（不等待响应）"""
        self._assert_allowed(comm_type)
        frame = self.build_frame(comm_type, target_id, payload, data_area2)
        with self._lock:
            self._write_locked(frame)

    def _write_locked(self, frame: bytes):
        if not self.is_open:
            raise ATTransportError("串口未打开")
        self._ser.reset_input_buffer()
        self._ser.write(frame)
        self._ser.flush()

    def _read_frame_locked(self, deadline: float):
        """从串口读出一个完整的 AT 帧（不含帧尾），超时返回 None"""
        while time.time() < deadline:
            waiting = self._ser.in_waiting
            chunk = self._ser.read(waiting if waiting > 0 else 1)
            if not chunk:
                continue
            self._rx_buf += chunk

            while True:
                idx = self._rx_buf.find(AT_END)
                if idx < 0:
                    break
                raw = bytes(self._rx_buf[:idx])
                del self._rx_buf[:idx + len(AT_END)]
                parsed = parse_at_frame(raw, use_uart2can=self.use_uart2can)
                if parsed is not None:
                    parsed["raw"] = raw
                    return parsed
        return None

    def request(self, comm_type: int, target_id: int, payload: bytes = b"",
                timeout: float = 0.3, match=None, data_area2: int = None):
        """
        发送一帧并等待响应（整段事务持锁，保证半双工安全）。

        Args:
            comm_type: 通信类型
            target_id: 目标电机 CAN ID
            payload:   载荷
            timeout:   等待响应超时（秒）
            match:     可调用对象，签名 (parsed_frame) -> bool，用于筛选响应
            data_area2: 数据区2，默认主机 ID

        Returns:
            解析后的帧 dict，超时返回 None
        """
        self._assert_allowed(comm_type)
        frame = self.build_frame(comm_type, target_id, payload, data_area2)

        with self._lock:
            self._write_locked(frame)
            deadline = time.time() + timeout
            while time.time() < deadline:
                parsed = self._read_frame_locked(deadline)
                if parsed is None:
                    return None
                if match is None or match(parsed):
                    return parsed
            return None

    def read_param(self, target_id: int, index: int, timeout: float = 0.3):
        """读单个参数，返回 (index, value) 或 (None, None)"""
        from .protocol import payload_read_param, parse_param_read_response

        def _match(p):
            if p["comm_type"] != CommType.READ_PARAM:
                return False
            if len(p["payload"]) < 2:
                return False
            return struct.unpack("<H", p["payload"][0:2])[0] == index

        resp = self.request(
            CommType.READ_PARAM, target_id, payload_read_param(index),
            timeout=timeout, match=_match,
        )
        if resp is None:
            return None, None
        return parse_param_read_response(resp["payload"])

    def read_version(self, target_id: int, timeout: float = 0.3):
        """
        读固件版本（Type 26 请求）。

        ⚠️ 实测发现（2026-09-22，自研六轴臂 / CH340 USB转CAN 模块）：
        电机对 Type 26 请求的应答是**普通 Type 2 反馈帧**（comm=2, payload 为
        pos/vel/torque/temp 四组 uint16），**不含版本号**。
        因此本方法在载荷不以 `00 C4` 开头时返回 (None, 原始载荷hex)。

        Returns:
            (版本字符串或 None, 应答载荷 hex 字符串或 None)
        """
        from .protocol import payload_read_version, parse_version_response

        def _match(p):
            return p["comm_type"] == CommType.FEEDBACK and p["responder_id"] == target_id

        resp = self.request(
            CommType.READ_VERSION, target_id, payload_read_version(),
            timeout=timeout, match=_match,
        )
        if resp is None:
            return None, None
        payload = resp["payload"]
        if not payload.startswith(b"\x00\xC4"):
            return None, payload.hex(" ")
        version, _raw = parse_version_response(payload)
        return version, payload.hex(" ")

    def read_feedback(self, target_id: int, timeout: float = 0.3, params=None):
        """
        以只读方式获取一次电机反馈（位置/速度/力矩/温度/故障）。

        实现说明：自研臂上电机对 Type 26（读版本）请求会回一帧 Type 2 反馈，
        这是**在不发送任何运控指令的前提下**获取反馈的唯一途径。
        本方法因此复用该请求；不改变电机任何状态。

        Args:
            params: protocol.MotorParams，给出后同时返回物理量换算结果

        Returns:
            protocol.parse_feedback 的结果 dict，超时返回 None
        """
        from .protocol import payload_read_version, parse_feedback

        def _match(p):
            return p["comm_type"] == CommType.FEEDBACK and p["responder_id"] == target_id

        resp = self.request(
            CommType.READ_VERSION, target_id, payload_read_version(),
            timeout=timeout, match=_match,
        )
        if resp is None:
            return None
        # 反馈帧的 CAN ID 需用原始（未移位）值解析故障位/模式状态
        raw_can_id = int.from_bytes(resp["raw"][2:6], "big")
        if self.use_uart2can:
            raw_can_id = raw_can_id >> 3
        return parse_feedback(raw_can_id, resp["payload"], params)

    # ------------------------------------------------------------------
    # 握手
    # ------------------------------------------------------------------
    def handshake(self, retries: int = 5, timeout: float = 0.3) -> bool:
        """发送 AT+AT 握手帧，收到任意 AT 帧即认为成功"""
        with self._lock:
            for _ in range(retries):
                self._write_locked(HANDSHAKE_FRAME)
                deadline = time.time() + timeout
                while time.time() < deadline:
                    parsed = self._read_frame_locked(deadline)
                    if parsed is not None:
                        return True
                # 握手的应答可能不是标准帧（例如回显 "AT+AT"），单独判断
                if len(self._rx_buf) >= 2 and self._rx_buf.startswith(AT_HEADER):
                    self._rx_buf = bytearray()
                    return True
            return False
