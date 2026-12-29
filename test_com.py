"""Explicit, read-only RobStride AT serial diagnostic. Safe to import."""

import argparse


def main(argv=None):
    from robstride_dynamics import Motor, RobstrideBus

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--motor-id", type=int, default=1)
    parser.add_argument("--baudrate", type=int, default=921600)
    args = parser.parse_args(argv)
    bus = RobstrideBus(args.port, {"joint": Motor(args.motor_id, "rs-00")},
                       interface="robstride_at", tty_baudrate=args.baudrate)
    try:
        bus.connect(handshake=False)
        reply = bus.read_id("joint", timeout=1.0)
        if reply is None:
            print("未收到指定电机的设备 ID 回执")
            return 1
        print(f"电机 ID {reply[0]} 已响应")
        return 0
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    raise SystemExit(main())
