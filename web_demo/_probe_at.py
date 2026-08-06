"""Probe COM9 at various baudrates with the AT protocol.

Tries multiple baudrates and DTR/RTS combinations to find the correct
settings for the Robstride USB-CAN module.
"""

import sys
import time
import serial
import struct


def make_frame(comm_type: int, host_id: int, motor_id: int, data: bytes = b"\x00" * 8) -> bytes:
    can_id = (comm_type << 24) | (host_id << 8) | motor_id
    raw_id = ((can_id & 0x1FFFFFFF) << 3) | 0x04
    return b"AT" + struct.pack(">I", raw_id) + bytes([len(data)]) + data + b"\r\n"


def try_baudrate(port: str, baudrate: int, motor_id: int = 1) -> bool:
    """Try a single baudrate and return True if we got a response."""
    try:
        ser = serial.Serial(port, baudrate, timeout=0.5)
    except Exception as e:
        print(f"  {baudrate}: cannot open port: {e}")
        return False

    # Try different DTR/RTS combos
    for dtr in [True, False]:
        for rts in [True, False]:
            try:
                ser.dtr = dtr
                ser.rts = rts
            except Exception:
                pass

            time.sleep(0.2)
            ser.reset_input_buffer()
            ser.reset_output_buffer()

            frame = make_frame(0, 0xFF, motor_id)  # GET_DEVICE_ID
            try:
                ser.write(frame)
                ser.flush()
            except Exception as e:
                continue

            time.sleep(0.3)
            resp = ser.read(64)

            if resp and len(resp) > 0:
                # Check if it looks like an AT response
                if b"\r\n" in resp:
                    print(f"  baud={baudrate} DTR={dtr} RTS={rts}: GOT RESPONSE ({len(resp)} bytes)")
                    print(f"    hex: {resp.hex(' ')}")
                    # Parse the frame
                    idx = resp.find(b"\r\n")
                    if idx > 0:
                        frame_data = resp[:idx + 2]
                        if frame_data.startswith(b"AT") and len(frame_data) >= 9:
                            raw_id = struct.unpack(">I", frame_data[2:6])[0]
                            arb_id = (raw_id >> 3) & 0x1FFFFFFF
                            comm = (arb_id >> 24) & 0x1F
                            print(f"    arb_id=0x{arb_id:08X} comm_type={comm}")
                    ser.close()
                    return True
                else:
                    print(f"  baud={baudrate} DTR={dtr} RTS={rts}: raw data ({len(resp)} bytes): {resp.hex(' ')}")
                    ser.close()
                    return True
    ser.close()
    return False


def main(port: str = "COM9", motor_id: int = 1):
    baudrates = [921600, 115200, 500000, 1000000, 2000000, 230400, 460800, 1500000]
    print(f"Probing {port} with motor_id={motor_id} ...")
    for baud in baudrates:
        print(f"Trying baudrate {baud} ...")
        if try_baudrate(port, baud, motor_id):
            print(f"  -> SUCCESS at {baud} baud!")
            return
        print(f"  -> no response at {baud}")
    print("\nNo response at any baudrate.")
    print("Possible causes:")
    print("  1. Motor not powered")
    print("  2. Motor ID is not 1 (try scanning other IDs)")
    print("  3. CAN bus not properly terminated")
    print("  4. Adapter firmware uses a different protocol")


if __name__ == "__main__":
    port = sys.argv[1] if len(sys.argv) > 1 else "COM9"
    mid = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    main(port, mid)
