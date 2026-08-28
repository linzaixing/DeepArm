"""Diagnostic script: directly test COM9 communication with the motor."""
import sys
import time

sys.path.insert(0, ".")

from robstride_dynamics.bus import RobstrideBus, Motor

motor = Motor(id=1, model="rs-00")
bus = RobstrideBus(
    channel="COM9",
    motors={"joint_1": motor},
    interface="robstride_at",
    tty_baudrate=921600,
)

print("=== 1. 打开串口 COM9 ===")
try:
    bus.connect()
    print("OK: 串口已打开")
except Exception as e:
    print(f"FAIL: {e}")
    sys.exit(1)

# Give the adapter time to settle
time.sleep(0.2)

print("\n=== 2. 发送 GET_DEVICE_ID 帧 (Ping) ===")
try:
    response = bus.read_id("joint_1", timeout=1.0)
    if response:
        print(f"OK: Ping 成功! ID={response[0]}, UUID={response[1]}")
    else:
        print("FAIL: Ping 无响应 (1秒超时)")
except Exception as e:
    print(f"ERROR: {e}")

print("\n=== 3. 直接读取串口原始数据 (2秒) ===")
serial = bus.channel_handler._serial
serial.reset_input_buffer()
total = 0
start = time.time()
while time.time() - start < 2.0:
    chunk = serial.read(64)
    if chunk:
        total += len(chunk)
        print(f"  收到 {len(chunk)} 字节: {chunk.hex(' ')}")
if total == 0:
    print("  (无任何数据)")
else:
    print(f"  总计 {total} 字节")

print("\n=== 4. 尝试发送 ENABLE 帧 ===")
try:
    bus.enable("joint_1")
    print("OK: 使能成功!")
except Exception as e:
    print(f"FAIL: {e}")

print("\n=== 5. 清理 ===")
try:
    bus.disconnect()
    print("已断开")
except Exception:
    pass
print("\n诊断完成。")
