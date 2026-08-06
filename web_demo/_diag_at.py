"""Deep diagnostic for the Robstride USB-CAN module on COM9.

1. Listens for spontaneous data (heartbeats).
2. Tries AT protocol with multiple motor IDs.
3. Tries standard SLCAN protocol.
4. Reports any raw bytes received.
"""

import sys
import time
import serial
import struct


def listen(port: str, baudrate: int, duration: float = 3.0) -> None:
    """Just listen for any spontaneous data on the port."""
    print(f"\n--- Listening on {port} @ {baudrate} for {duration}s ---")
    try:
        ser = serial.Serial(port, baudrate, timeout=0.5)
    except Exception as e:
        print(f"  Cannot open: {e}")
        return

    time.sleep(0.2)
    ser.reset_input_buffer()
    start = time.time()
    total = bytearray()
    while time.time() - start < duration:
        chunk = ser.read(128)
        if chunk:
            total.extend(chunk)
            print(f"  [{time.time()-start:.2f}s] received {len(chunk)} bytes: {chunk.hex(' ')}")
    if not total:
        print("  (no spontaneous data)")
    else:
        print(f"  Total: {len(total)} bytes")
    ser.close()


def make_at_frame(comm_type: int, host_id: int, motor_id: int, data: bytes = b"\x00" * 8) -> bytes:
    can_id = (comm_type << 24) | (host_id << 8) | motor_id
    raw_id = ((can_id & 0x1FFFFFFF) << 3) | 0x04
    return b"AT" + struct.pack(">I", raw_id) + bytes([len(data)]) + data + b"\r\n"


def try_at_scan(port: str, baudrate: int, id_range: range) -> None:
    """Try AT GET_DEVICE_ID for multiple motor IDs."""
    print(f"\n--- AT scan @ {baudrate}, IDs {id_range.start}-{id_range.stop-1} ---")
    try:
        ser = serial.Serial(port, baudrate, timeout=0.3)
    except Exception as e:
        print(f"  Cannot open: {e}")
        return

    for mid in id_range:
        ser.reset_input_buffer()
        frame = make_at_frame(0, 0xFF, mid)  # GET_DEVICE_ID
        ser.write(frame)
        ser.flush()
        time.sleep(0.05)
        resp = ser.read(64)
        if resp:
            print(f"  ID={mid}: RESPONSE ({len(resp)} bytes): {resp.hex(' ')}")
            ser.close()
            return
    print("  No response for any ID")
    ser.close()


def try_slcan(port: str, baudrate: int, can_bitrate: int = 1000000) -> None:
    """Try standard SLCAN protocol."""
    print(f"\n--- SLCAN @ {baudrate}, CAN bitrate={can_bitrate} ---")
    try:
        ser = serial.Serial(port, baudrate, timeout=0.5)
    except Exception as e:
        print(f"  Cannot open: {e}")
        return

    time.sleep(0.5)
    ser.reset_input_buffer()

    # SLCAN bitrate codes: S0=10k, S1=20k, ..., S8=1M
    bitrate_codes = {10000: "S0", 20000: "S1", 50000: "S2", 100000: "S3",
                     125000: "S4", 250000: "S5", 500000: "S6", 750000: "S7",
                     1000000: "S8"}
    code = bitrate_codes.get(can_bitrate, "S8")

    # Close, set bitrate, open
    for cmd in [f"C\r", f"{code}\r", f"O\r"]:
        ser.write(cmd.encode())
        ser.flush()
        time.sleep(0.2)
        resp = ser.read(64)
        if resp:
            print(f"  cmd '{cmd.strip()}': resp = {resp.hex(' ')} (ascii: {resp!r})")

    # Send extended frame: T<8hex_id><1hex_dlc><hex_data>\r
    # GET_DEVICE_ID: arb_id=0x0000FF01, dlc=8, data=0x00*8
    cmd = f"T0000FF0180000000000000000\r"
    ser.write(cmd.encode())
    ser.flush()
    time.sleep(0.3)
    resp = ser.read(128)
    if resp:
        print(f"  SLCAN frame resp ({len(resp)} bytes): {resp.hex(' ')}")
        print(f"    ascii: {resp!r}")
    else:
        print("  No SLCAN response")

    ser.close()


def main(port: str = "COM9"):
    # 1. Listen at common baudrates
    for baud in [921600, 115200, 500000, 2000000]:
        listen(port, baud, duration=2.0)

    # 2. AT scan at 921600 (most likely baudrate)
    try_at_scan(port, 921600, range(1, 11))

    # 3. AT scan at 115200
    try_at_scan(port, 115200, range(1, 11))

    # 4. SLCAN at 115200 (common for CH340 adapters)
    try_slcan(port, 115200, 1000000)

    # 5. SLCAN at 921600
    try_slcan(port, 921600, 1000000)


if __name__ == "__main__":
    port = sys.argv[1] if len(sys.argv) > 1 else "COM9"
    main(port)
