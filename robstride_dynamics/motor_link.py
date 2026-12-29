"""Shared Robstride wire primitives. No application policy or motor calibration."""

from __future__ import annotations

import struct
import time

AT_HEADER = b"AT"
AT_END = b"\r\n"
AT_EXTENDED = 4
CAN_EFF_MASK = 0x1FFFFFFF


def build_can_id(kind, extra, target):
    return ((int(kind) & 31) << 24) | ((int(extra) & 65535) << 8) | (int(target) & 255)


def split_can_id(can_id):
    return (can_id >> 24) & 31, (can_id >> 8) & 65535, can_id & 255


def encode_at_frame(can_id, payload, *, shifted=True, pad=False):
    data = bytes(payload)
    if len(data) > 8:
        raise ValueError("CAN payload exceeds eight bytes")
    can_id = int(can_id) & CAN_EFF_MASK
    raw_id = (can_id << 3) | AT_EXTENDED if shifted else can_id
    if pad:
        data = data.ljust(8, b"\0")
    return AT_HEADER + struct.pack(">IB", raw_id, len(data)) + data + AT_END


def decode_at_frame(raw, *, shifted=True):
    """Decode a frame excluding its terminator; accept short and padded adapters."""
    if len(raw) < 7 or not raw.startswith(AT_HEADER):
        return None
    raw_id, dlc = struct.unpack_from(">IB", raw, 2)
    if dlc > 8 or len(raw) not in (7 + dlc, 15):
        return None
    if shifted and raw_id & 7 != AT_EXTENDED:
        return None  # Reject standard and remote frames.
    can_id = raw_id >> 3 if shifted else raw_id
    if can_id > CAN_EFF_MASK:
        return None
    return can_id, bytes(raw[7:7 + dlc])


def pop_at_frame(buffer, *, shifted=True):
    """Read framing by DLC, so a CR/LF in the binary data is never a delimiter."""
    while True:
        start = buffer.find(AT_HEADER)
        if start < 0:
            buffer[:] = b"A" if buffer.endswith(b"A") else b""
            return None
        del buffer[:start]
        if len(buffer) < 7:
            return None
        dlc = buffer[6]
        if dlc <= 8:
            end = 7 + dlc
            if len(buffer) < end + 2:
                return None
            if buffer[end:end + 2] != AT_END:
                end = 15
                if len(buffer) < end + 2:
                    return None
            if buffer[end:end + 2] == AT_END:
                raw = bytes(buffer[:end])
                del buffer[:end + 2]
                decoded = decode_at_frame(raw, shifted=shifted)
                if decoded is not None:
                    return (*decoded, raw)
                continue
        del buffer[:2]


class SerialATLink:
    """One exclusive UART handle, receive buffer and binary framing implementation."""

    def __init__(self, port, baudrate, timeout, *, shifted=True):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.shifted = shifted
        self._serial = None
        self._buffer = bytearray()
        self.rx_total = 0

    @property
    def is_open(self):
        return self._serial is not None and self._serial.is_open

    def open(self, *, settle=0.0):
        import serial

        if self.is_open:
            return
        # pyserial uses an exclusive OS handle on Windows, and a cooperative
        # exclusive flock on POSIX (shared by both application entry points).
        port = serial.Serial(port=self.port, baudrate=self.baudrate, timeout=self.timeout,
                             write_timeout=self.timeout, exclusive=True)
        try:
            if settle:
                time.sleep(settle)
            port.reset_input_buffer()
            port.reset_output_buffer()
        except BaseException:
            port.close()
            raise
        self._buffer.clear()
        self._serial = port

    def close(self):
        port, self._serial = self._serial, None
        self._buffer.clear()
        if port is not None:
            port.close()

    def flush_input(self):
        self._buffer.clear()
        if self._serial is not None:
            self._serial.reset_input_buffer()

    def write(self, frame):
        if not self.is_open:
            raise RuntimeError("Serial port is not open")
        self._serial.write(frame)
        self._serial.flush()

    def receive(self, deadline=None):
        port = self._serial
        if port is None:
            return None
        while True:
            parsed = pop_at_frame(self._buffer, shifted=self.shifted)
            if parsed is not None:
                return parsed
            remaining = self.timeout if deadline is None else deadline - time.monotonic()
            if deadline is not None and remaining <= 0:
                return None
            port.timeout = min(remaining, self.timeout, 0.2)
            chunk = port.read(min(max(port.in_waiting, 1), 256))
            self.rx_total += len(chunk)
            self._buffer.extend(chunk)


def motion_payload(position, velocity, kp, kd):
    return struct.pack(">HHHH", position, velocity, kp, kd)


def decode_feedback(can_id, payload):
    if len(payload) != 8:
        return None
    kind, extra, _ = split_can_id(can_id)
    if kind != 2:
        return None
    pos, vel, torque, temperature = struct.unpack(">HHHH", payload)
    return extra & 255, (extra >> 14) & 3, (extra >> 8) & 63, pos, vel, torque, temperature / 10.0
