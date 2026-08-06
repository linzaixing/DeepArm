"""Quick standalone test for the Robstride AT serial protocol.

Usage:  python -m web_demo._test_at [COM_PORT] [BAUDRATE]

Sends a GET_DEVICE_ID frame and prints the response. If the motor responds,
the AT protocol implementation is working correctly.
"""

import sys
import time

from robstride_dynamics.bus import RobstrideATSerialBus
from robstride_dynamics.protocol import CommunicationType
import can


def main(port: str = "COM9", baudrate: int = 921600, motor_id: int = 1):
    print(f"Opening {port} @ {baudrate} baud ...")
    bus = RobstrideATSerialBus(channel=port, tty_baudrate=baudrate, timeout=1.0)
    bus._open()
    print("Serial port opened. Sending GET_DEVICE_ID ...")

    # GET_DEVICE_ID: comm_type=0, extra_data(host_id)=0xFF, device_id=1
    ext_id = (CommunicationType.GET_DEVICE_ID << 24) | (0xFF << 8) | motor_id
    msg = can.Message(
        arbitration_id=ext_id,
        is_extended_id=True,
        dlc=8,
        data=b"\x00" * 8,
    )

    bus.flush_input()
    bus.send(msg)
    print(f"Sent frame: {bus._encode_frame(msg).hex(' ')}")

    print("Waiting for response (1s timeout) ...")
    resp = bus.recv(timeout=1.0)

    if resp is None:
        print("ERROR: No response received (timeout).")
        print("Check: motor power, wiring, motor_id, baudrate.")
        bus.shutdown()
        return False

    print(f"Received arbitration_id: 0x{resp.arbitration_id:08X}")
    print(f"  is_extended_id: {resp.is_extended_id}")
    print(f"  dlc: {resp.dlc}")
    print(f"  data: {bytes(resp.data).hex(' ')}")

    comm_type = (resp.arbitration_id >> 24) & 0x1F
    extra = (resp.arbitration_id >> 8) & 0xFFFF
    dev_id = resp.arbitration_id & 0xFF
    print(f"  comm_type={comm_type}, extra=0x{extra:04X}, device_id={dev_id}")

    if comm_type == CommunicationType.GET_DEVICE_ID:
        # data contains the 64-bit MCU UUID
        uuid = int.from_bytes(bytes(resp.data), "little")
        print(f"  UUID: 0x{uuid:016X}")
        print("SUCCESS: Motor responded to GET_DEVICE_ID!")
        bus.shutdown()
        return True
    else:
        print(f"WARNING: Unexpected comm_type={comm_type}")
        bus.shutdown()
        return False


if __name__ == "__main__":
    port = sys.argv[1] if len(sys.argv) > 1 else "COM9"
    baud = int(sys.argv[2]) if len(sys.argv) > 2 else 921600
    mid = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    ok = main(port, baud, mid)
    sys.exit(0 if ok else 1)
