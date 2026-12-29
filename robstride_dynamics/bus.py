"""
Bus definitions.
电机总线定义

This file contains the definitions of the RobstrideBus class, which wraps around the socket-can interface.
"""


from dataclasses import dataclass
from functools import cached_property, wraps
import struct
from threading import RLock
import time
from typing import TypeAlias

import can
import numpy as np
from tqdm import tqdm

from .table import (
    MODEL_MIT_POSITION_TABLE,
    MODEL_MIT_VELOCITY_TABLE,
    MODEL_MIT_TORQUE_TABLE,
    MODEL_MIT_KP_TABLE,
    MODEL_MIT_KD_TABLE,
)
from .protocol import CommunicationType, ParameterType
from .motor_link import (AT_END, AT_EXTENDED, AT_HEADER, SerialATLink, build_can_id,
                         decode_at_frame, decode_feedback, encode_at_frame, motion_payload,
                         split_can_id)


Value: TypeAlias = int | float


def _transaction(method):
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._transaction_lock:
            return method(self, *args, **kwargs)
    return locked


@dataclass
class Motor:
    id: int
    model: str


class RobstrideATSerialBus:
    """Serial bus using Robstride's proprietary ``AT`` frame protocol.

    The Robstride USB-CAN adapter speaks a custom binary framing protocol
    over UART — *not* the standard SLCAN / LAWICEL ASCII protocol that
    ``python-can``'s ``slcan`` interface uses.

    Frame layout (17 bytes for a full 8-byte payload)::

        offset  0-1   header          b"AT"
        offset  2-5   raw_id (be32)   ((can_id_29bit & 0x1FFFFFFF) << 3) | 0x04
        offset  6     dlc             data length (0-8)
        offset  7-14  data            0-8 bytes (padded to 8 in practice)
        offset 15-16  tail            b"\\r\\n"

    This class mimics the small subset of the ``can.BusABC`` surface that
    ``RobstrideBus`` relies on (``send``, ``recv``, ``shutdown``), so it can
    be used as a drop-in when ``interface="robstride_at"``.
    """

    FRAME_HEADER = AT_HEADER
    FRAME_TAIL = AT_END
    _EXT_FLAG = AT_EXTENDED

    def __init__(
        self,
        channel: str,
        tty_baudrate: int = 921600,
        timeout: float = 1.0,
        **kwargs,
    ) -> None:
        self.channel = channel
        self.tty_baudrate = tty_baudrate
        self.timeout = timeout
        self._link = SerialATLink(channel, tty_baudrate, timeout)

    # -------------------------------------------------- open / close
    def _open(self) -> None:
        self._link.open(settle=0.1)

    def _encode_frame(self, msg: "can.Message") -> bytes:
        return encode_at_frame(msg.arbitration_id, msg.data, pad=True)

    def _decode_frame(self, frame: bytes) -> "can.Message | None":
        decoded = decode_at_frame(frame[:-2]) if frame.endswith(AT_END) else None
        if decoded is not None:
            arb_id, data = decoded
            return can.Message(arbitration_id=arb_id, is_extended_id=True, data=data)
        return None

    # -------------------------------------------------- BusABC-compatible API
    def send(self, msg: "can.Message", timeout: float | None = None) -> None:
        self._link.write(self._encode_frame(msg))

    def recv(self, timeout: float | None = None) -> "can.Message | None":
        deadline = None if timeout is None else time.monotonic() + timeout
        frame = self._link.receive(deadline)
        if frame is not None:
            arb_id, data, _ = frame
            return can.Message(arbitration_id=arb_id, is_extended_id=True, data=data)
        return None

    def shutdown(self) -> None:
        self._link.close()

    def flush_input(self) -> None:
        """Discard any pending data in the serial receive buffer."""
        self._link.flush_input()


class RobstrideBus:
    """
    A RobstrideBus allows to efficiently read and write to the attached motors.
    """
    def __init__(
        self,
        channel: str,
        motors: dict[str, Motor],
        calibration: dict[str, dict] | None = None,
        bitrate: int = 1000000,
        interface: str = "socketcan",
        tty_baudrate: int = 921600,
    ):
        self.channel = channel
        self.motors = motors
        self.calibration = calibration
        self.bitrate = bitrate
        # CAN interface backend. Options:
        #   "socketcan"  — Linux native CAN (channel = "can0")
        #   "slcan"      — generic SLCAN/LAWICEL ASCII USB-CAN adapters
        #   "robstride_at" — Robstride's proprietary "AT" binary frame
        #                   protocol over UART. Use this for the official
        #                   Robstride USB-CAN module on Windows (channel =
        #                   "COM9", tty_baudrate = 921600).
        self.interface = interface
        self.tty_baudrate = tty_baudrate

        if self.calibration:
            print(f"Using calibration: {self.calibration}")
        else:
            print("WARNING: No calibration provided")

        self.channel_handler = None
        self._transaction_lock = RLock()
        self._comm_success: int
        self._no_error: int

        # host ID needs to be greater than actuator ID to achieve optimal performance
        # here we simply set it to the maximum possible value
        self.host_id = 0xFF

    def __len__(self):
        return len(self.motors)

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(\n"
            f"    Channel: '{self.channel}',\n"
            f"    Motors: \n{self.motors},\n"
            ")',\n"
        )

    def __del__(self):
        if self.is_connected:
            self.disconnect()

    @cached_property
    def models(self) -> list[str]:
        return [m.model for m in self.motors.values()]

    @property
    def ids(self) -> list[int]:
        return [m.id for m in self.motors.values()]

    @property
    def is_connected(self) -> bool:
        """bool: `True` if the underlying CAN bus is open."""
        return self.channel_handler is not None

    @_transaction
    def connect(self, handshake: bool = False) -> None:
        """Open the CAN interface and initialise communication.

        The interface backend is selected by `self.interface`:

        * ``"socketcan"`` (default, Linux): `channel` is the can device name
          (e.g. ``"can0"``).
        * ``"slcan"`` (Windows / macOS / Linux): `channel` is the serial port
          (e.g. ``"COM9"`` or ``"/dev/ttyUSB0"``) and `tty_baudrate` is the
          adapter's UART baudrate. Used by USB-CAN adapters that speak the
          SLCAN / LAWICEL ASCII protocol.
        * ``"robstride_at"``: Robstride's proprietary ``AT`` binary frame
          protocol over UART. Use this for the official Robstride USB-CAN
          module (channel = COM port, tty_baudrate = 921600).
        """
        if self.is_connected:
            raise Exception(
                f"{self.__class__.__name__}('{self.channel}') is already connected. "
                f"Do not call `{self.__class__.__name__}.connect()` twice."
            )

        if self.interface == "robstride_at":
            # Robstride's own USB-CAN module uses a proprietary "AT" frame
            # protocol, not standard SLCAN. Talk to it directly via pyserial.
            adapter = RobstrideATSerialBus(
                channel=self.channel,
                tty_baudrate=self.tty_baudrate,
            )
            adapter._open()
            self.channel_handler = adapter
        else:
            bus_kwargs: dict = {
                "interface": self.interface,
                "channel": self.channel,
            }
            # socketcan / slcan / most native interfaces accept `bitrate`.
            if self.interface in ("socketcan", "slcan", "kvaser", "pcan", "vector", "ixxat"):
                bus_kwargs["bitrate"] = self.bitrate
            # serial-backed interfaces additionally need the UART baudrate.
            if self.interface == "slcan":
                bus_kwargs["ttyBaudrate"] = self.tty_baudrate

            self.channel_handler = can.interface.Bus(**bus_kwargs)

        if handshake:
            try:
                for mid in {motor.id for motor in self.motors.values()}:
                    if self.ping_by_id(mid, timeout=.3) is None:
                        raise RuntimeError(f"[SDK_HANDSHAKE] Motor {mid} did not answer")
            except Exception:
                self.disconnect(disable_torque=False)
                raise
        print(
            f"{self.__class__.__name__} connected "
            f"(interface={self.interface}, channel={self.channel})."
        )

    @_transaction
    def disconnect(self, disable_torque: bool = True) -> None:
        """Close the serial port (optionally disabling torque first).
        """
        if not self.is_connected:
            raise Exception(
                f"{self.__class__.__name__}('{self.channel}') is not connected. "
                f"Try running `{self.__class__.__name__}.connect()` first."
            )

        failures = []
        try:
            if disable_torque:
                for motor in self.motors:
                    try:
                        self.disable(motor)
                    except Exception as exc:
                        failures.append(f"{motor}: {exc}")
        finally:
            try:
                self.channel_handler.shutdown()
            finally:
                self.channel_handler = None
        if failures:
            raise RuntimeError("[STOP_UNCONFIRMED] " + "; ".join(failures))
        print(f"{self.__class__.__name__} disconnected.")

    @classmethod
    def scan_channel(cls, channel: str, start_id: int = 1, end_id: int = 255) -> dict[int, list[int]]:
        """Probe channel and list responding IDs.
        """
        bus = cls(channel, {})
        bus.connect(handshake=False)

        device_ids = {}

        try:
            for device_id in tqdm(range(start_id, end_id + 1), desc="Scanning channel"):
                response = bus.ping_by_id(device_id, timeout=0.1)
                if response is not None:
                    tqdm.write(f"Motors found for {device_id=}: {response}")
                    device_ids[device_id] = list(response)
        finally:
            bus.disconnect(disable_torque=False)
        return device_ids

    @_transaction
    def read(self, motor: str, parameter_type: tuple[int, np.dtype, str]) -> Value:
        """Read a parameter from the motor.
        """
        device_id = self.motors[motor].id
        param_id, param_dtype, param_name = parameter_type

        data = struct.pack("<HHL", param_id, 0x00, 0x00)
        self.transmit(CommunicationType.READ_PARAMETER, self.host_id, device_id, data)
        response = self.receive_read_frame(device_id, param_id)

        match param_dtype:
            case np.uint8:
                value, _, _ = struct.unpack("<BBH", response)
            case np.int8:
                value, _, _ = struct.unpack("<bBH", response)
            case np.uint16:
                value, _ = struct.unpack("<HH", response)
            case np.int16:
                value, _ = struct.unpack("<hH", response)
            case np.uint32:
                value, = struct.unpack("<L", response)
            case np.int32:
                value, = struct.unpack("<l", response)
            case np.float32:
                value, = struct.unpack("<f", response)
            case _:
                raise ValueError(f"Unsupported parameter type of {param_name}: {param_dtype}")

        return value

    @_transaction
    def write(self, motor: str, parameter_type: tuple[int, np.dtype, str], value: Value) -> None:
        """Write a value to a single motor's parameter.
        """
        device_id = self.motors[motor].id
        param_id, param_dtype, param_name = parameter_type

        match param_dtype:
            case np.uint8:
                value_buffer = struct.pack("<BBH", value, 0, 0)
            case np.int8:
                value_buffer = struct.pack("<bBH", value, 0, 0)
            case np.uint16:
                value_buffer = struct.pack("<HH", value, 0)
            case np.int16:
                value_buffer = struct.pack("<hH", value, 0)
            case np.uint32:
                value_buffer = struct.pack("<L", value)
            case np.int32:
                value_buffer = struct.pack("<l", value)
            case np.float32:
                value_buffer = struct.pack("<f", value)
            case _:
                raise ValueError(f"Unsupported parameter type of {param_name}: {param_dtype}")

        data = struct.pack("<HH", param_id, 0x00) + value_buffer

        self.transmit(CommunicationType.WRITE_PARAMETER, self.host_id, device_id, data)
        self.receive_status_frame(motor)

    # RobstrideMethods

    @_transaction
    def transmit(
        self,
        communication_type: int,
        extra_data: int,
        device_id: int,
        data: bytes = b"\x00\x00\x00\x00\x00\x00\x00\x00",
    ):
        """
        Transmit data to the motor.
        Args:
            communication_type (int): Type of communication (通信类型).
            extra_data (int): Secondary data field (数据区 2).
            device_id (int): ID of the target actuator (目标地址).
            data (bytes): Primary data field (数据区 1).
        """

        assert (communication_type >= 0) and (communication_type <= 0x1F), "Communication type out of range"
        assert (extra_data >= 0) and (extra_data <= 0xFFFF), "Extra data out of range"
        assert (device_id > 0) and (device_id <= 0xFF), "Device ID out of range"
        assert len(data) <= 8, "Data length exceeds maximum size of 8 bytes"

        # build can fields
        ext_id = build_can_id(communication_type, extra_data, device_id)
        dlc = len(data)

        frame = can.Message(
            arbitration_id=ext_id,
            is_extended_id=True,
            dlc=dlc,
            data=data,
        )

        # Flush stale data before each transmit so the next recv() only
        # sees the fresh response (AT serial protocol only).
        if isinstance(self.channel_handler, RobstrideATSerialBus):
            self.channel_handler.flush_input()

        self.channel_handler.send(frame)

    def receive(self, timeout: float | None = 0.1) -> tuple[int, int, int, bytes] | None:
        """
        Receive a response from the motor.

        The CAN Extended ID field is separated into three parts:
        - Communication type (bit 28~24)
        - Extra data (bit 23~8)
        - Device ID (bit 7~0)

        CAN ID fields are Little Endian, and the data field is Big Endian.

        A default ``timeout`` of 0.1 s is used so that serial-backed backends
        (e.g. ``slcan`` over a COM port) wait long enough for a motor reply
        instead of returning immediately. Pass ``timeout=None`` to block
        indefinitely (socketcan behaviour).

        Returns:
            tuple: (communication_type, extra_data, device_id, data)
        """

        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return None
            frame = self.channel_handler.recv(timeout=remaining)

            if not frame:
                return None

            if (not frame.is_extended_id or frame.is_error_frame or frame.is_remote_frame
                    or frame.is_fd or len(frame.data) != frame.dlc or frame.dlc > 8):
                continue

            break

        return (*split_can_id(frame.arbitration_id), frame.data)

    def _matching_reply(self, predicate, timeout):
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            response = self.receive(timeout=remaining)
            if response is None or predicate(*response):
                return response
        return None

    @_transaction
    def receive_status_frame(self, motor: str, *, expected_mode=None) -> tuple[float, float, float, float]:
        """
        Receives the response frame and update the status of the motor.

        Returns:
            tuple: (position, velocity, torque, temperature)
        """
        mid = self.motors[motor].id
        received_frame = self._matching_reply(
            lambda kind, extra, host, data: kind in (CommunicationType.OPERATION_STATUS, CommunicationType.FAULT_REPORT)
            and host == self.host_id and (extra & 0xff) == mid and len(data) == 8, .5)
        if not received_frame:
            raise RuntimeError(f"No response from the motor {motor}")
        communication_type, extra_data, host_id, data = received_frame

        model = self.motors[motor].model
        # unpack the extra data field
        # since we already pre-unpacked the extra data field out, the shifting
        # will be 8 less than the number specified in the datasheet
        status_uncalibrated = (extra_data >> 13) & 0x01
        status_stall = (extra_data >> 12) & 0x01
        status_magnetic_encoder_fault = (extra_data >> 11) & 0x01
        status_overtemperature = (extra_data >> 10) & 0x01
        status_overcurrent = (extra_data >> 9) & 0x01
        status_undervoltage = (extra_data >> 8) & 0x01

        if status_uncalibrated:
            print(f"WARNING: {motor} is uncalibrated")
        if status_stall:
            print(f"WARNING: {motor} is stalled")
        if status_magnetic_encoder_fault:
            print(f"WARNING: {motor} has a magnetic encoder fault")
        if status_overtemperature:
            print(f"WARNING: {motor} is overtemperature")
        if status_overcurrent:
            print(f"WARNING: {motor} is overcurrent")
        if status_undervoltage:
            print(f"WARNING: {motor} is undervoltage")
        if communication_type == CommunicationType.FAULT_REPORT:
            fault_value, warning_value = struct.unpack("<LL", data)
            warning_motor_overtemperature = (warning_value >> 0) & 0x01
            fault_stall_current = (warning_value >> 14) & 0x01
            fault_encoder_uncalibrated = (fault_value >> 7) & 0x01
            fault_overvoltage = (fault_value >> 3) & 0x01
            fault_undervoltage = (fault_value >> 2) & 0x01
            fault_gate = (fault_value >> 1) & 0x01
            fault_motor_overtemperature = (fault_value >> 0) & 0x01

            if fault_motor_overtemperature:
                print(f"FAULT: {motor} overtemperature")
            if fault_gate:
                print(f"FAULT: {motor} drive gate fault")
            if fault_undervoltage:
                print(f"FAULT: {motor} undervoltage")
            if fault_overvoltage:
                print(f"FAULT: {motor} overvoltage")
            if fault_encoder_uncalibrated:
                print(f"FAULT: {motor} uncalibrated")
            if fault_stall_current:
                print(f"FAULT: {motor} stalled")
            if warning_motor_overtemperature:
                print(f"WARNING: {motor} overtemperature")
            raise RuntimeError(f"Received fault frame from {motor}: {data}")

        _, mode, faults, position_u16, velocity_u16, torque_i16, temperature = decode_feedback(
            build_can_id(communication_type, extra_data, host_id), data)
        if expected_mode is not None and mode != expected_mode:
            raise RuntimeError(f"[SDK_MODE_UNCONFIRMED] Motor {motor} did not confirm mode {expected_mode}")
        if expected_mode == 2 and faults:
            raise RuntimeError(f"[SDK_DRIVE_FAULT] Motor {motor} reports a fault on enable")

        # normalize the data
        position = (float(position_u16) / 0x7FFF - 1.) * MODEL_MIT_POSITION_TABLE[model]
        velocity = (float(velocity_u16) / 0x7FFF - 1.) * MODEL_MIT_VELOCITY_TABLE[model]
        torque = (float(torque_i16) / 0x7FFF - 1.) * MODEL_MIT_TORQUE_TABLE[model]
        return position, velocity, torque, temperature

    @_transaction
    def receive_read_frame(self, device_id: int, param_id: int) -> bytes:
        """
        Receive a parameter read response from the motor.
        """
        response = self._matching_reply(
            lambda kind, extra, host, data: kind == CommunicationType.READ_PARAMETER
            and host == self.host_id and (extra & 0xff) == device_id and len(data) == 8
            and struct.unpack_from("<H", data)[0] == param_id, .3)
        if response is None:
            raise RuntimeError("No response from motor (read parameter)")

        communication_type, extra_data, host_id, data = response

        return data[4:]

    @_transaction
    def ping_by_id(self, device_id: int, timeout: float | None = None):
        """
        Ping the motor by ID.
        """
        self.transmit(CommunicationType.GET_DEVICE_ID, self.host_id, device_id)
        response = self._matching_reply(
            lambda kind, extra, host, data: kind == CommunicationType.GET_DEVICE_ID
            and (extra & 0xff) == device_id and len(data) == 8, .3 if timeout is None else timeout)
        if not response:
            return None
        communication_type, device_id, check, uuid = response
        print(f"ID: {device_id}, UUID: {uuid}")
        return device_id, uuid

    def read_id(self, motor: str, timeout: float | None = None):
        """
        Read the ID of the motor.
        """
        device_id = self.motors[motor].id
        response = self.ping_by_id(device_id, timeout)
        return response

    @_transaction
    def enable(self, motor: str):
        """
        Enable the motor.
        """
        device_id = self.motors[motor].id
        self.transmit(CommunicationType.ENABLE, self.host_id, device_id)
        self.receive_status_frame(motor, expected_mode=2)

    @_transaction
    def disable(self, motor: str):
        """
        Disable the motor.
        """
        device_id = self.motors[motor].id
        self.transmit(CommunicationType.DISABLE, self.host_id, device_id)
        self.receive_status_frame(motor, expected_mode=0)

    @_transaction
    def write_id(self, motor: str, new_id: int):
        """
        Write the ID of the motor.
        """
        device_id = self.motors[motor].id
        # Type-7 ID change uses the 16-bit extra field as:
        # high byte = new actuator ID, low byte = host ID.
        extra_data = (new_id << 8) | self.host_id
        self.transmit(CommunicationType.SET_DEVICE_ID, extra_data, device_id)
        response = self._matching_reply(
            lambda kind, extra, host, data: kind == CommunicationType.GET_DEVICE_ID
            and len(data) == 8 and (extra & 0xff) == new_id, .5)
        if not response:
            return None
        communication_type, extra_data, host_id, uuid = response
        new_device_id = extra_data & 0xff
        print(f"new ID: {new_device_id}, UUID: {uuid}")

        self.motors[motor].id = new_id
        return new_device_id, uuid

    @_transaction
    def write_operation_frame(
        self,
        motor: str,
        position: float,
        kp: float,
        kd: float,
        velocity: float = 0,
        torque: float = 0,
    ):
        """
        Send an MIT frame to the motor.

        Args:
            motor (str): Motor name.
            position (float): Target position of the motor.
            kp (float): Proportional gain.
            kd (float): Derivative gain.
            velocity (float): Feedforward velocity of the motor.
            torque (float): Feedforward torque of the motor.
        """
        device_id = self.motors[motor].id
        model = self.motors[motor].model

        if self.calibration:
            # convert to raw motor frame
            calibration = self.calibration[motor]
            position = position * calibration["direction"] + calibration["homing_offset"]
            velocity = velocity * calibration["direction"]
            torque = torque * calibration["direction"]

        position = np.clip(position, -MODEL_MIT_POSITION_TABLE[model], MODEL_MIT_POSITION_TABLE[model])
        position_u16 = int(np.clip(int(((position / MODEL_MIT_POSITION_TABLE[model]) + 1.) * 0x7FFF), 0x0, 0xFFFF))
        velocity = np.clip(velocity, -MODEL_MIT_VELOCITY_TABLE[model], MODEL_MIT_VELOCITY_TABLE[model])
        velocity_u16 = int(np.clip(int(((velocity / MODEL_MIT_VELOCITY_TABLE[model]) + 1.) * 0x7FFF), 0x0, 0xFFFF))
        kp = np.clip(kp, 0., MODEL_MIT_KP_TABLE[model])
        kp_u16 = int(np.clip(int((kp / MODEL_MIT_KP_TABLE[model]) * 0xFFFF), 0x0, 0xFFFF))
        kd = np.clip(kd, 0., MODEL_MIT_KD_TABLE[model])
        kd_u16 = int(np.clip(int((kd / MODEL_MIT_KD_TABLE[model]) * 0xFFFF), 0x0, 0xFFFF))
        torque_u16 = int(np.clip(int((torque / MODEL_MIT_TORQUE_TABLE[model] + 1.) * 0x7FFF), 0x0, 0xFFFF))

        data = motion_payload(position_u16, velocity_u16, kp_u16, kd_u16)

        self.transmit(CommunicationType.OPERATION_CONTROL, torque_u16, device_id, data)

    def read_operation_frame(self, motor: str) -> tuple[float, float, float, float]:
        """
        Receive the MIT status frame from the motor.

        Returns:
            tuple: (position, velocity, torque, temperature)
        """
        # receive the status frame
        status = self.receive_status_frame(motor)
        position, velocity, torque, temperature = status

        if self.calibration:
            calibration = self.calibration[motor]
            position = (position - calibration["homing_offset"]) * calibration["direction"]
            velocity = velocity * calibration["direction"]
            torque = torque * calibration["direction"]
            temperature = temperature

        return position, velocity, torque, temperature

    @_transaction
    def write_and_read_operation_frame(
        self,
        motor: str,
        position: float,
        kp: float,
        kd: float,
        velocity: float = 0,
        torque: float = 0,
    ) -> tuple[float, float, float, float]:
        """
        Send an MIT control frame and read back the status response.

        This is an atomic write-then-read: the motor replies to every
        OPERATION_CONTROL frame with an OPERATION_STATUS frame, so the
        response must be consumed immediately after the write — before
        any other bus traffic (e.g. parameter reads from the streaming
        loop) can flush it from the serial receive buffer.

        Returns:
            tuple: (position, velocity, torque, temperature)
        """
        self.write_operation_frame(motor, position, kp, kd, velocity, torque)
        return self.read_operation_frame(motor)

    def set_run_mode(self, motor: str, run_mode: int) -> None:
        """
        Set the motor's run mode.

        Per the RobStride manual, the mode must be switched while the motor
        is in the disabled (Reset) state. Callers should `disable` the motor
        before changing modes if it is currently running.

        Args:
            motor (str): Motor name registered with the bus.
            run_mode (int): One of
                0 = Operation control mode (MIT, default after power-up)
                1 = Position mode (PP, profile position)
                2 = Velocity mode
                3 = Current mode
                5 = Position mode (CSP, cyclic synchronous position)
        """
        assert run_mode in (0, 1, 2, 3, 5), f"Invalid run_mode: {run_mode}"
        self.write(motor, ParameterType.MODE, run_mode)

    def move_to_position_pp(
        self,
        motor: str,
        position: float,
        velocity_max: float | None = None,
        acceleration: float | None = None,
    ) -> None:
        """
        Command the motor to move to a target position using PP (profile
        position) mode. The motor must already be in run_mode = 1 and enabled.

        Per RobStride manual section 4.3.5, the recommended write order is:
            vel_max  -> acc_set -> loc_ref

        Args:
            motor (str): Motor name registered with the bus.
            position (float): Target absolute position, in rad.
            velocity_max (float | None): Profile maximum velocity in rad/s.
                If None, the value previously written to the motor is reused
                (factory default 10 rad/s).
            acceleration (float | None): Profile acceleration in rad/s^2.
                If None, the previously written value is reused (factory
                default 10 rad/s^2).
        """
        if velocity_max is not None:
            self.write(motor, ParameterType.PP_VELOCITY_MAX, float(velocity_max))
        if acceleration is not None:
            self.write(motor, ParameterType.PP_ACCELERATION_TARGET, float(acceleration))

        target = float(position)
        if self.calibration:
            calibration = self.calibration[motor]
            target = target * calibration["direction"] + calibration["homing_offset"]

        self.write(motor, ParameterType.POSITION_TARGET, target)

    def move_to_position_csp(
        self,
        motor: str,
        position: float,
        velocity_limit: float | None = None,
    ) -> None:
        """
        Command the motor to move to a target position using CSP (cyclic
        synchronous position) mode. The motor must already be in run_mode = 5
        and enabled.

        Per RobStride manual section 4.3.4, the recommended write order is:
            limit_spd -> loc_ref

        Args:
            motor (str): Motor name registered with the bus.
            position (float): Target absolute position, in rad.
            velocity_limit (float | None): Velocity limit in rad/s. If None,
                the previously written value is reused.
        """
        if velocity_limit is not None:
            self.write(motor, ParameterType.VELOCITY_LIMIT, float(velocity_limit))

        target = float(position)
        if self.calibration:
            calibration = self.calibration[motor]
            target = target * calibration["direction"] + calibration["homing_offset"]

        self.write(motor, ParameterType.POSITION_TARGET, target)

    def set_target_velocity(
        self,
        motor: str,
        velocity: float,
        acceleration: float | None = None,
        current_limit: float | None = None,
    ) -> None:
        """
        Command the motor to spin at a target velocity using velocity mode
        (run_mode = 2). The motor must already be in run_mode = 2 and enabled.

        Per RobStride manual section 4.3.3, the recommended write order is:
            limit_cur -> acc_rad -> spd_ref

        Args:
            motor (str): Motor name registered with the bus.
            velocity (float): Target velocity, in rad/s.
            acceleration (float | None): Velocity-mode acceleration in
                rad/s^2. If None, the previously written value is reused
                (factory default 20 rad/s^2).
            current_limit (float | None): Phase current limit in A. If None,
                the previously written value is reused.
        """
        if current_limit is not None:
            self.write(motor, ParameterType.CURRENT_LIMIT, float(current_limit))
        if acceleration is not None:
            self.write(motor, ParameterType.VEL_ACCELERATION_TARGET, float(acceleration))

        target = float(velocity)
        if self.calibration:
            calibration = self.calibration[motor]
            target = target * calibration["direction"]

        self.write(motor, ParameterType.VELOCITY_TARGET, target)

    def set_target_current(self, motor: str, iq: float) -> None:
        """
        Command the motor to track a target Iq current using current mode
        (run_mode = 3). The motor must already be in run_mode = 3 and enabled.

        WARNING: under no/low load, even a small Iq will accelerate the motor
        very quickly because there is no closed-loop velocity feedback in
        this mode. Always start from low values and write iq=0 before
        disabling.

        Args:
            motor (str): Motor name registered with the bus.
            iq (float): Target Iq current in A. Range -23 ~ +23 A
                (saturated by `limit_cur` if the latter is smaller).
        """
        target = float(iq)
        if self.calibration:
            calibration = self.calibration[motor]
            target = target * calibration["direction"]

        self.write(motor, ParameterType.IQ_TARGET, target)
