# -*- coding: utf-8 -*-
"""
Qwen 大模型语音控制 —— 文本指令 → 意图 JSON → 严格校验 → 安全执行

设计原则（安全第一）
--------------------
1. **大模型只做意图解析，不做轨迹生成** —— LLM 输出被限定为一小份白名单
   JSON（动作 + 参数），任何不在白名单内 / 参数越界 / 格式错误的输出一律拒绝，
   绝不猜测执行
2. **执行仍走 `SafetyLimiter`** —— jog 增量经 `Arm.set_target()` 下发，
   软限位 / 增量钳制 / 限速 / 限矩全部生效；home 复用 `homing.home_to()`
3. **默认拒绝** —— 解析失败 / 校验失败 → 返回『已拒绝』+ 原因，机械臂不动
4. **急停永远可达** —— 意图白名单含 `estop` / `stop`

语音识别（STT）：`QwenClient.transcribe(wav_bytes)` 走 DashScope 多模态接口
（stdlib urllib，无第三方依赖）把 WAV 字节转成文本；录音与重采样由网页端负责。

用法
----
    python -m arm_control.voice --selftest                 # 离线自检（mock）
    python -m arm_control.voice --mock                     # 模拟对话（不接硬件）
    python -m arm_control.voice --port COM10               # 真机（需 QWEN_API_KEY）

环境变量：
    QWEN_API_KEY   阿里云百炼 API Key（或用 --api-key）
    QWEN_BASE_URL  OpenAI 兼容端点（默认 dashscope compatible-mode）
    QWEN_MODEL     模型名（默认 qwen-plus）
    QWEN_ASR_MODEL 语音识别模型名（默认 qwen3-asr-flash）
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from arm_control.gravity import DEFAULT_JOINT_MAP, DEFAULT_JOINT_SIGNS
else:
    from .gravity import DEFAULT_JOINT_MAP, DEFAULT_JOINT_SIGNS


# ---------------------------------------------------------------------------
# 意图白名单与校验
# ---------------------------------------------------------------------------
#: 动作白名单 —— LLM 只能输出这些动作，其余一律拒绝
ACTIONS = ("home", "stop", "estop", "jog", "grip", "grab", "status", "reject")

#: jog 幅度上限（rad）—— 单条语音指令最多动这么多，再大拆成多条
MAX_JOG_DELTA = 0.3

#: grab 的 target 描述上限（字符）—— 只做描述，不允许塞坐标/脚本
MAX_GRAB_TARGET = 60

#: 语音识别默认模型（DashScope 多模态 /chat/completions）
DEFAULT_ASR_MODEL = "qwen3-asr-flash"

SYSTEM_PROMPT = """你是一个六轴机械臂的语音指令解析器。把用户的中文指令转换成**一个** JSON 对象，不要输出任何其它文字。

可用的动作（action 字段，只能取以下值）：
- {"action": "home"}                          # 回零（回到标定零位）
- {"action": "stop"}                          # 停止运动（保持使能）
- {"action": "estop"}                         # 急停（立即失能）
- {"action": "jog", "joint": 1..5, "delta": ±0.3以内}   # 单关节小幅点动，joint=电机ID（1底座,2大臂,3小臂,4腕回转,5腕俯仰），delta 单位 rad
- {"action": "grip", "dir": "open"|"close"}   # 夹爪开/合
- {"action": "grab", "target": "物体的简短中文描述"}   # 抓取指定物体：由视觉伺服自动对准并闭合夹爪，target 只写物体描述（≤60字）
- {"action": "status"}                        # 查询当前状态
- {"action": "reject", "reason": "原因"}      # 指令含糊、危险或超出能力时拒绝

规则：
1. 只输出一个 JSON 对象，不要 markdown 代码块、不要解释。
2. delta 的绝对值不得超过 0.3；用户要求大幅度运动时输出 reject 并说明需要分步。
3. 用户要求抓取某个物体（如「抓杯子」「把红色方块拿起来」）时输出 grab，target 只写物体的简短描述，不要编造坐标或关节角。
4. 涉及具体笛卡尔坐标、脚本、或其它不在白名单内的复杂任务时输出 reject。
5. 任何危险指令（甩臂、超速、撞击）输出 reject。

示例：
用户：把大臂抬高一点 → {"action": "jog", "joint": 2, "delta": 0.1}
用户：停下来 → {"action": "stop"}
用户：帮我抓桌上那个杯子 → {"action": "grab", "target": "桌上的杯子"}
用户：把机械臂移动到 x=0.3, y=0.1 的位置 → {"action": "reject", "reason": "不支持直接指定笛卡尔坐标"}
"""


def extract_json(text):
    """从 LLM 输出中提取 JSON 对象；提取不到返回 None"""
    if not text:
        return None
    t = text.strip()
    # 去掉 markdown 代码块围栏
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", t, flags=re.S)
    if m:
        t = m.group(1)
    try:
        v = json.loads(t)
        return v if isinstance(v, dict) else None
    except (ValueError, TypeError):
        pass
    # 兜底：截取第一个平衡的大括号块
    m = re.search(r"\{.*\}", t, flags=re.S)
    if m:
        try:
            v = json.loads(m.group(0))
            return v if isinstance(v, dict) else None
        except (ValueError, TypeError):
            return None
    return None


def validate_intent(obj):
    """
    严格校验意图。Returns: (ok, intent, reason)
    ok=False 时 intent=None、reason 说明原因（调用方必须拒绝执行）。
    """
    if not isinstance(obj, dict):
        return False, None, "意图不是 JSON 对象"
    action = obj.get("action")
    if not isinstance(action, str) or action not in ACTIONS:
        return False, None, "动作不在白名单内：{!r}".format(action)

    if action == "jog":
        joint = obj.get("joint")
        delta = obj.get("delta")
        if not isinstance(joint, int) or isinstance(joint, bool) \
                or joint not in DEFAULT_JOINT_MAP:
            return False, None, "joint 必须是 1~5 的整数，收到 {!r}".format(joint)
        if not isinstance(delta, (int, float)) or isinstance(delta, bool):
            return False, None, "delta 必须是数字，收到 {!r}".format(delta)
        delta = float(delta)
        if abs(delta) > MAX_JOG_DELTA:
            return False, None, "delta 超过 ±{:.1f} rad 上限：{:+.3f}".format(
                MAX_JOG_DELTA, delta)
        if delta == 0.0:
            return False, None, "delta 为 0，无动作"
        return True, {"action": "jog", "joint": joint, "delta": delta}, ""

    if action == "grip":
        d = obj.get("dir")
        if d not in ("open", "close"):
            return False, None, "grip 方向必须是 open/close，收到 {!r}".format(d)
        return True, {"action": "grip", "dir": d}, ""

    if action == "grab":
        target = obj.get("target")
        if not isinstance(target, str) or not target.strip():
            return False, None, "grab 缺少 target（物体描述），收到 {!r}".format(target)
        target = target.strip()
        if len(target) > MAX_GRAB_TARGET:
            return False, None, "target 超过 {} 字上限：{} 字".format(
                MAX_GRAB_TARGET, len(target))
        return True, {"action": "grab", "target": target}, ""

    if action == "reject":
        reason = obj.get("reason")
        return True, {"action": "reject",
                      "reason": str(reason) if reason else "模型未给出原因"}, ""

    # home / stop / estop / status：无参数
    return True, {"action": action}, ""


# ---------------------------------------------------------------------------
# LLM 客户端
# ---------------------------------------------------------------------------
class LLMClient:
    """基类：chat(messages) -> str（模型原始回复）"""

    def chat(self, messages):
        raise NotImplementedError


class QwenClient(LLMClient):
    """
    通义千问（OpenAI 兼容 /chat/completions，stdlib urllib，无第三方依赖）。
    """

    def __init__(self, api_key=None, model=None, base_url=None, timeout=20.0):
        self.api_key = api_key or os.environ.get("QWEN_API_KEY", "")
        self.model = model or os.environ.get("QWEN_MODEL", "qwen-plus")
        self.base_url = (base_url or os.environ.get(
            "QWEN_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1")).rstrip("/")
        self.timeout = float(timeout)

    def build_request(self, messages):
        """构造 HTTP 请求（独立出来便于离线自检，不发网络）"""
        url = self.base_url + "/chat/completions"
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
        }).encode("utf-8")
        headers = {
            "Authorization": "Bearer {}".format(self.api_key),
            "Content-Type": "application/json",
        }
        return url, headers, body

    @staticmethod
    def parse_response(raw):
        """解析 /chat/completions 响应体 → 消息文本"""
        data = json.loads(raw.decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    def asr_model(self, model=None):
        """ASR 模型名优先级：参数 > 环境变量 QWEN_ASR_MODEL > 默认 qwen3-asr-flash"""
        return model or os.environ.get("QWEN_ASR_MODEL") or DEFAULT_ASR_MODEL

    def build_asr_request(self, wav_bytes, model=None):
        """
        构造语音识别请求（独立出来便于离线自检，不发网络）。

        走与 chat 相同的 OpenAI 兼容端点，内容用 `input_audio` 多模态块，
        把 WAV 以 data URL 形式内联（DashScope 的 asr 不接受 multipart 上传）。
        """
        import base64

        url = self.base_url + "/chat/completions"
        audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
        body = json.dumps({
            "model": self.asr_model(model),
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "input_audio",
                    "input_audio": {
                        "data": "data:audio/wav;base64," + audio_b64,
                        "format": "wav",
                    },
                }],
            }],
        }).encode("utf-8")
        headers = {
            "Authorization": "Bearer {}".format(self.api_key),
            "Content-Type": "application/json",
        }
        return url, headers, body

    def transcribe(self, wav_bytes, model=None):
        """语音 → 文本（16kHz 单声道 WAV 字节）。网络异常原样抛出，由调用方兜底。"""
        if not self.api_key:
            raise RuntimeError("未配置 API Key（QWEN_API_KEY 或 --api-key）")
        url, headers, body = self.build_asr_request(wav_bytes, model=model)
        req = urllib.request.Request(url, data=body, headers=headers,
                                     method="POST")
        # ASR 要上传整段音频，比文本 chat 慢，超时至少给 60s
        with urllib.request.urlopen(req, timeout=max(self.timeout, 60.0)) as resp:
            return self.parse_response(resp.read()).strip()

    def chat(self, messages):
        if not self.api_key:
            raise RuntimeError("未配置 API Key（QWEN_API_KEY 或 --api-key）")
        url, headers, body = self.build_request(messages)
        req = urllib.request.Request(url, data=body, headers=headers,
                                     method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return self.parse_response(resp.read())


class MockClient(LLMClient):
    """脚本化回复（自检 / 演示用）"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        if not self.replies:
            raise RuntimeError("MockClient 没有更多预设回复")
        return self.replies.pop(0)


# ---------------------------------------------------------------------------
# 执行器
# ---------------------------------------------------------------------------
class VoiceController:
    """
    意图执行接口（鸭子类型）。每个方法返回执行结果字符串。
    上层（CLI / 网页）按需实现；不支持的动作返回『不支持』说明即可。
    """

    def home(self):
        return "当前控制器不支持回零"

    def stop(self):
        return "当前控制器不支持停止"

    def estop(self):
        return "当前控制器不支持急停"

    def jog(self, joint, delta):
        return "当前控制器不支持点动"

    def grip(self, direction):
        return "当前控制器不支持夹爪"

    def grab(self, target):
        return "当前控制器不支持抓取（需要视觉伺服）"

    def status(self):
        return "当前控制器不支持状态查询"


class ArmVoiceController(VoiceController):
    """把意图接到 `Arm`（jog）与 `homing.home_to`（home）"""

    def __init__(self, arm, joint_signs=None, home_speed=0.15, home_m0=None):
        self.arm = arm
        self.signs = dict(joint_signs or DEFAULT_JOINT_SIGNS)
        self.home_speed = float(home_speed)
        self._home_m0 = home_m0

    def home(self):
        try:
            from .homing import home_to, motor_targets
        except ImportError:
            from arm_control.homing import home_to, motor_targets
        if not self.arm.is_enabled:
            return "机械臂未使能，无法回零"
        targets = motor_targets({m: 0.0 for m in self.signs}, joint_signs=self.signs, m0=self._home_m0)
        res = home_to(self.arm, targets, speed=self.home_speed, verbose=False)
        return "回零完成" if res["ok"] else "回零失败：{}".format(res["reason"])

    def stop(self):
        # 位置模式下『停止』= 目标冻结在当前值（增量钳制自然停住）
        for mid in self.signs:
            fb = self.arm.get_feedback(mid)
            if fb is not None:
                self.arm.set_target(mid, fb["position_rad"])
        return "已停止（目标冻结在当前位置）"

    def estop(self):
        self.arm.emergency_stop(verbose=False)
        return "!!! 已急停（全部关节失能）"

    def jog(self, joint, delta):
        if not self.arm.is_enabled:
            return "机械臂未使能，无法点动"
        mid = int(joint)
        cur = self.arm.get_target(mid)
        if cur is None:
            return "ID{} 无目标基准".format(mid)
        new = cur + self.signs.get(mid, 1.0) * float(delta)
        self.arm.set_target(mid, new)     # SafetyLimiter 钳制软限位/增量/速度
        return "ID{} 目标 {:+.4f} → {:+.4f} rad".format(mid, cur, new)

    def status(self):
        fb = self.arm.get_feedback()
        if not fb:
            return self.arm.status_line()
        parts = []
        for mid in sorted(fb):
            f = fb[mid]
            if f:
                parts.append("ID{}={:+.2f}rad".format(mid, f["position_rad"]))
        return (self.arm.status_line() + " | " + " ".join(parts)).strip()


class MockVoiceController(VoiceController):
    """记录调用并返回固定文案（自检用）"""

    def __init__(self):
        self.calls = []

    def home(self):
        self.calls.append(("home",))
        return "回零完成"

    def stop(self):
        self.calls.append(("stop",))
        return "已停止"

    def estop(self):
        self.calls.append(("estop",))
        return "已急停"

    def jog(self, joint, delta):
        self.calls.append(("jog", joint, delta))
        return "点动 ID{} {:+.2f}".format(joint, delta)

    def grip(self, direction):
        self.calls.append(("grip", direction))
        return "夹爪{}".format(direction)

    def grab(self, target):
        self.calls.append(("grab", target))
        return "抓取 {}".format(target)

    def status(self):
        self.calls.append(("status",))
        return "状态正常"


# ---------------------------------------------------------------------------
# 管线：文本 → LLM → 意图 → 校验 → 执行
# ---------------------------------------------------------------------------
def handle_text(text, client, controller, verbose=False):
    """
    处理一条文本指令。

    Returns:
        (intent, reply)：intent 为最终意图 dict（拒绝时 action=reject），
        reply 为给用户的回复文本。任何失败都不会让机械臂动起来。
    """
    try:
        raw = client.chat([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ])
    except Exception as exc:
        return ({"action": "reject", "reason": "模型调用失败"},
                "已拒绝：模型调用失败（{}）".format(exc))

    if verbose:
        print("  [模型原始输出] {}".format(raw))

    obj = extract_json(raw)
    if obj is None:
        return ({"action": "reject", "reason": "无法解析为JSON"},
                "已拒绝：模型输出无法解析为 JSON（{}）".format(raw[:60]))

    ok, intent, reason = validate_intent(obj)
    if not ok:
        return {"action": "reject", "reason": reason}, "已拒绝：{}".format(reason)

    return execute_intent(intent, controller)


def execute_intent(intent, controller):
    """Dispatch a validated intent without consulting a model again."""
    if intent["action"] == "reject":
        return intent, "已拒绝：{}".format(intent.get("reason", ""))

    try:
        if intent["action"] == "home":
            reply = controller.home()
        elif intent["action"] == "stop":
            reply = controller.stop()
        elif intent["action"] == "estop":
            reply = controller.estop()
        elif intent["action"] == "jog":
            reply = controller.jog(intent["joint"], intent["delta"])
        elif intent["action"] == "grip":
            reply = controller.grip(intent["dir"])
        elif intent["action"] == "grab":
            reply = controller.grab(intent["target"])
        else:
            reply = controller.status()
    except Exception as exc:
        return ({"action": "reject", "reason": "执行异常"},
                "已拒绝：执行异常（{}）".format(exc))
    return intent, reply


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="voice.py",
        description="Qwen 大模型语音控制（文本 → 意图 → 安全执行）",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", help="串口设备名；不给则自动扫描")
    p.add_argument("--baudrate", type=int, default=921600)
    p.add_argument("--api-key", default=None, help="阿里云百炼 API Key（默认取 QWEN_API_KEY）")
    p.add_argument("--model", default=None, help="模型名（默认 qwen-plus）")
    p.add_argument("--base-url", default=None, help="OpenAI 兼容端点")
    p.add_argument("--mock", action="store_true",
                   help="模拟对话（MockClient + MockController，不接硬件不出网）")
    p.add_argument("--max-vel", type=float, default=0.15,
                   help="点动速度上限 rad/s")
    p.add_argument("--loop-hz", type=float, default=100.0)
    p.add_argument("--cmd-timeout", type=float, default=0.2)
    p.add_argument("--selftest", action="store_true", help="离线自检")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.selftest:
        return selftest()

    if args.mock:
        controller = MockVoiceController()
        print("=" * 60)
        print("  voice 模拟对话（不接硬件不出网）")
        print("  直接输入意图 JSON（如 {\"action\": \"jog\", \"joint\": 2, \"delta\": 0.1}）")
        print("  quit 退出")
        print("=" * 60)
        while True:
            try:
                line = input("指令> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line or line.lower() in ("quit", "exit", "退出"):
                break
            obj = extract_json(line) or {"action": "reject",
                                         "reason": "模拟模式：请直接输入意图 JSON"}
            ok, intent, reason = validate_intent(obj)
            if not ok:
                print("  已拒绝：{}".format(reason))
                continue
            if intent["action"] == "reject":
                print("  已拒绝：{}".format(intent.get("reason", "")))
                continue
            _intent, reply = handle_text(
                "", MockClient([json.dumps(obj, ensure_ascii=False)]), controller)
            print("  → {}".format(reply))
        print("再见。")
        return 0

    # ---- 真机 + 真模型 ----
    try:
        from .arm import Arm
        from .protocol import ParamIndex, arm_params_map
        from .safety import JointLimit
        from .transport import ATTransport, find_at_port
    except ImportError:
        from arm_control.arm import Arm
        from arm_control.protocol import ParamIndex, arm_params_map
        from arm_control.safety import JointLimit
        from arm_control.transport import ATTransport, find_at_port

    if not (os.environ.get("QWEN_API_KEY") or args.api_key):
        print("未配置 API Key：请设置 QWEN_API_KEY 或传 --api-key")
        return 2
    client = QwenClient(api_key=args.api_key, model=args.model,
                        base_url=args.base_url)

    port = args.port
    if not port:
        print("未指定 --port，开始自动扫描串口 ...")
        port, _d = find_at_port(baudrate=args.baudrate, probe_id=1)
        if not port:
            print("未找到可通信的串口。请用 --port 显式指定。")
            return 3
        print("已选中串口: {}".format(port))

    probe = ATTransport(port=port, baudrate=args.baudrate, read_only=True)
    probe.open()
    try:
        cur = {}
        from arm_control.protocol import ParamIndex
        for mid in DEFAULT_JOINT_MAP:
            _i, val = probe.read_param(mid, ParamIndex.MECH_POS, timeout=0.3)
            cur[mid] = val
    finally:
        probe.close()
    if any(v is None for v in cur.values()):
        print("有关节无响应，中止。")
        return 4

    # 语音点动的活动窗口：当前位置 ± 0.6 rad（相对窗口；方向核对后可换绝对表）
    limits = []
    for mid in sorted(cur):
        limits.append(JointLimit(
            mid=mid, name="voice",
            pos_min=cur[mid] - 0.6, pos_max=cur[mid] + 0.6,
            max_step=0.01, max_vel=args.max_vel,
            max_torque=1.0, kp_max=60.0, kd_max=5.0))

    transport = ATTransport(port=port, baudrate=args.baudrate, read_only=False)
    arm = Arm(transport, limits, arm_params_map(),
              loop_hz=args.loop_hz, cmd_timeout=args.cmd_timeout)
    controller = ArmVoiceController(arm)
    try:
        transport.open()
        print("\n" + "!" * 60)
        print("  即将使能机械臂并进入语音控制。")
        print("  请确认：机械臂已被支撑好、周围无人、可随时断电。")
        print("!" * 60)
        if input("  输入 YES 继续: ").strip() != "YES":
            print("已取消。")
            return 0
        arm.enable(kp=60.0, kd=2.0)
        print("\n输入中文指令回车；quit 退出（退出时失能）\n")
        while True:
            try:
                line = input("指令> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line or line.lower() in ("quit", "exit", "退出"):
                break
            intent, reply = handle_text(line, client, controller, verbose=True)
            print("  意图 {} → {}\n".format(
                json.dumps(intent, ensure_ascii=False), reply))
            if intent.get("action") == "estop":
                break
    finally:
        try:
            if arm.is_enabled:
                print("\n即将失能退出。⚠️ 请托住机械臂！")
            arm.disable(verbose=True)
        except Exception as exc:
            print("失能退出异常：{}".format(exc))
        try:
            transport.close()
        except Exception:
            pass
    return 0


# ---------------------------------------------------------------------------
# 离线自检
# ---------------------------------------------------------------------------
def selftest():
    PASS, FAIL = "  [PASS]", "  [FAIL]"
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print("{} {}{}".format(PASS if ok else FAIL, name,
                               ("  " + detail) if detail else ""))
        return ok

    print("=" * 64)
    print("  voice 离线自检（不接硬件、不出网络）")
    print("=" * 64)

    # ---- extract_json ----
    check("纯 JSON 解析", extract_json('{"action": "stop"}') == {"action": "stop"})
    check("代码块围栏剥离",
          extract_json('```json\n{"action": "home"}\n```') == {"action": "home"})
    check("夹带文本提取",
          extract_json('好的，结果如下：{"action": "status"} 请查收') ==
          {"action": "status"})
    check("非对象 JSON 拒绝", extract_json("[1,2,3]") is None)
    check("乱码拒绝", extract_json("我今天不想输出 JSON") is None)
    check("空输入拒绝", extract_json("") is None)

    # ---- validate_intent ----
    ok, it, _ = validate_intent({"action": "jog", "joint": 2, "delta": 0.1})
    check("合法 jog 通过", ok and it == {"action": "jog", "joint": 2, "delta": 0.1})
    ok, it, r = validate_intent({"action": "jog", "joint": 6, "delta": 0.1})
    check("joint=6（夹爪）被拒", not ok and "joint" in r)
    ok, it, r = validate_intent({"action": "jog", "joint": 1, "delta": 0.5})
    check("delta 超限被拒", not ok and "上限" in r)
    ok, it, r = validate_intent({"action": "jog", "joint": 1, "delta": 0.0})
    check("delta=0 被拒", not ok)
    ok, it, r = validate_intent({"action": "dance"})
    check("白名单外动作被拒", not ok and "白名单" in r)
    ok, it, r = validate_intent({"action": "grip", "dir": "up"})
    check("夹爪非法方向被拒", not ok)
    ok, it, _ = validate_intent({"action": "estop"})
    check("estop 通过", ok and it["action"] == "estop")
    ok, it, _ = validate_intent({"action": "reject", "reason": "太含糊"})
    check("模型主动拒绝通过（不执行）", ok and it["action"] == "reject")

    # ---- handle_text：mock 全链路 ----
    ctl = MockVoiceController()
    c = MockClient(['{"action": "jog", "joint": 2, "delta": 0.1}'])
    it, reply = handle_text("把大臂抬高一点", c, ctl)
    check("jog 意图被执行", it["action"] == "jog"
          and ctl.calls == [("jog", 2, 0.1)], str(ctl.calls))

    ctl2 = MockVoiceController()
    c2 = MockClient(['{"action": "grip", "dir": "close"}'])
    it2, _ = handle_text("合上夹爪", c2, ctl2)
    check("grip 意图被执行", ctl2.calls == [("grip", "close")])

    ctl3 = MockVoiceController()
    c3 = MockClient(["我觉得你应该转得快一点"])
    it3, reply3 = handle_text("转快点", c3, ctl3)
    check("模型输出非 JSON → 拒绝且不执行",
          it3["action"] == "reject" and ctl3.calls == [], reply3[:12])

    ctl4 = MockVoiceController()
    c4 = MockClient(['{"action": "jog", "joint": 2, "delta": 9.9}'])
    it4, reply4 = handle_text("大臂猛抬", c4, ctl4)
    check("越界参数 → 拒绝且不执行",
          it4["action"] == "reject" and ctl4.calls == [])

    ctl5 = MockVoiceController()
    c5 = MockClient(['{"action": "estop"}'])
    it5, _ = handle_text("急停", c5, ctl5)
    check("estop 意图被执行", ctl5.calls == [("estop",)])

    # ---- QwenClient 请求构造（不发网络） ----
    qc = QwenClient(api_key="sk-test", model="qwen-turbo",
                    base_url="https://example.com/v1/")
    url, headers, body = qc.build_request([{"role": "user", "content": "hi"}])
    check("请求 URL 拼接正确", url == "https://example.com/v1/chat/completions", url)
    check("鉴权头正确", headers["Authorization"] == "Bearer sk-test")
    req = json.loads(body.decode("utf-8"))
    check("请求体含模型与消息",
          req["model"] == "qwen-turbo" and req["messages"][0]["content"] == "hi")
    raw = json.dumps({"choices": [{"message": {"content": '{"action": "stop"}'}}]}
                     ).encode("utf-8")
    check("响应解析正确", QwenClient.parse_response(raw) == '{"action": "stop"}')

    # ---- ArmVoiceController.jog 接模拟 Arm ----
    from arm_control.arm import Arm
    from arm_control.protocol import arm_params_map
    from arm_control.safety import default_limits
    from arm_control.selftest_offline import MockTransport

    params_map = arm_params_map()
    mock = MockTransport({m: 0.0 for m in params_map}, params_map)
    arm = Arm(mock, default_limits(ids=[1, 2, 3, 4, 5]), params_map,
              loop_hz=200.0, cmd_timeout=0.05)
    arm.enable(kp=60.0, kd=2.0, settle=0.2, verbose=False)
    avc = ArmVoiceController(arm, home_m0=dict.fromkeys(range(1, 6), 0.0))
    initial_target = arm.get_target(2)
    reply = avc.jog(2, 0.1)
    check("ArmVoiceController.jog 目标前移",
          abs(arm.get_target(2) - initial_target - 0.1) < 1e-9, reply)
    avc.jog(2, -0.05)
    check("连续点动按增量叠加", abs(arm.get_target(2) - initial_target - 0.05) < 1e-9)
    avc.jog(2, 5.0)          # 目标值本身不被篡改；钳制发生在指令层
    time.sleep(0.3)          # 等增量斜坡推进，实测位置必须被绝对软限位挡住
    check("点动实测位置被绝对软限位钳住（≤0.70）",
          mock.positions[2] <= 0.70 + 0.01,
          "pos={:+.3f}".format(mock.positions[2]))
    res = avc.home()
    check("ArmVoiceController.home 回零成功", res == "回零完成", res)
    check("回零后目标全为 0",
          all(abs(arm.get_target(m)) < 1e-9 for m in range(1, 6)))
    arm.disable(verbose=False)

    # ---- grab 意图（新增） ----
    ok, it, _ = validate_intent({"action": "grab", "target": "桌上的杯子"})
    check("合法 grab 通过", ok and it == {"action": "grab", "target": "桌上的杯子"})
    ok, it, r = validate_intent({"action": "grab"})
    check("grab 缺 target 被拒", not ok and "target" in r)
    ok, it, r = validate_intent({"action": "grab", "target": "   "})
    check("grab 空白 target 被拒", not ok and "target" in r)
    ok, it, r = validate_intent({"action": "grab", "target": "杯" * 61})
    check("grab target 超长被拒", not ok and "上限" in r)
    ok, it, _ = validate_intent({"action": "grab", "target": " 方块 "})
    check("grab target 两端空白被裁掉", ok and it["target"] == "方块")

    ctl6 = MockVoiceController()
    c6 = MockClient(['{"action": "grab", "target": "红色方块"}'])
    it6, _ = handle_text("把红色方块拿起来", c6, ctl6)
    check("grab 意图被执行", it6["action"] == "grab"
          and ctl6.calls == [("grab", "红色方块")], str(ctl6.calls))

    # ---- QwenClient.transcribe 请求构造（不发网络） ----
    qc2 = QwenClient(api_key="sk-test",
                     base_url="https://example.com/v1/")
    url2, headers2, body2 = qc2.build_asr_request(b"\x00\x01fakewav")
    check("ASR URL 与 chat 同端点",
          url2 == "https://example.com/v1/chat/completions", url2)
    check("ASR 鉴权头正确", headers2["Authorization"] == "Bearer sk-test")
    req2 = json.loads(body2.decode("utf-8"))
    block = req2["messages"][0]["content"][0]
    check("ASR 模型默认 qwen3-asr-flash",
          req2["model"] == DEFAULT_ASR_MODEL, req2["model"])
    check("ASR 内容为 input_audio 且格式 wav",
          block["type"] == "input_audio"
          and block["input_audio"]["format"] == "wav"
          and block["input_audio"]["data"].startswith("data:audio/wav;base64,"))
    import base64 as _b64
    check("ASR 音频 Base64 正确",
          _b64.b64decode(block["input_audio"]["data"].split(",", 1)[1])
          == b"\x00\x01fakewav")
    check("ASR 模型参数优先于默认", qc2.asr_model("my-asr") == "my-asr")
    _old_asr = os.environ.pop("QWEN_ASR_MODEL", None)
    try:
        check("ASR 模型默认值正确",
              QwenClient(api_key="k").asr_model() == DEFAULT_ASR_MODEL)
    finally:
        if _old_asr is not None:
            os.environ["QWEN_ASR_MODEL"] = _old_asr
    asr_raw = json.dumps({"choices": [{"message": {"content": " 抓取杯子 "}}]}
                         ).encode("utf-8")
    check("ASR 响应解析并去空白",
          QwenClient.parse_response(asr_raw).strip() == "抓取杯子")
    try:
        QwenClient(api_key="").transcribe(b"x")
        check("无 Key 时 transcribe 抛错", False)
    except RuntimeError as exc:
        check("无 Key 时 transcribe 抛错", "API Key" in str(exc), str(exc))

    total, passed = len(results), sum(results)
    print("\n  结果：{}/{} 通过{}".format(
        passed, total, "" if passed == total else "  ❌ 有失败项"))
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
