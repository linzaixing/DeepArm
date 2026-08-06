"""
Probe COM9 to find the working SLCAN serial baudrate for the Robstride motor.
Tries a list of common UART baudrates and pings motor id 1 at each.
"""
import sys
import time

from robstride_dynamics import Motor, RobstrideBus

COM = "COM9"
MOTOR_ID = 0x01
MODEL = "rs-00"
BAUDRATES = [2000000, 1000000, 921600, 500000, 115200]


def probe(tty_baudrate: int) -> bool:
    bus = RobstrideBus(
        channel=COM,
        motors={"joint_1": Motor(id=MOTOR_ID, model=MODEL)},
        interface="slcan",
        tty_baudrate=tty_baudrate,
    )
    try:
        bus.connect()
    except Exception as exc:
        print(f"  [{tty_baudrate}] open failed: {exc}")
        return False
    try:
        resp = bus.read_id("joint_1", timeout=0.5)
        if resp is not None:
            print(f"  [{tty_baudrate}] MOTOR RESPONDED: {resp}")
            return True
        print(f"  [{tty_baudrate}] no response (ping timeout)")
        return False
    except Exception as exc:
        print(f"  [{tty_baudrate}] ping error: {exc}")
        return False
    finally:
        try:
            bus.disconnect(disable_torque=False)
        except Exception:
            pass


def main() -> None:
    print(f"Probing {COM} (motor id={MOTOR_ID}, model={MODEL}) via slcan")
    found = False
    for br in BAUDRATES:
        print(f"Trying tty_baudrate={br} ...")
        if probe(br):
            found = True
            print(f"\nSUCCESS: working baudrate = {br}")
            break
        time.sleep(0.3)
    if not found:
        print("\nNo baudrate worked. Possible causes:")
        print("  - adapter does not speak SLCAN (custom protocol)")
        print("  - motor not powered / wrong ID / not connected")
        print("  - wrong CAN bitrate (need 1 Mbps)")
        sys.exit(1)


if __name__ == "__main__":
    main()
