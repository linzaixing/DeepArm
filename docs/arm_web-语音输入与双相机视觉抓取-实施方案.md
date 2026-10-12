# arm_web 语音输入 + 双相机 + 视觉识别抓取 —— 实施方案

## Context（为什么做这件事）

用户要求：在六轴机械臂网页控制台（`arm_web`）的**相机界面下方增加语音输入**功能，参考已有的夹爪独立网页控制（`web_demo`）的做法；同时机械臂上有一颗相机、另有一颗全局视野相机，要求**语音识别到「抓取」指令时，能通过视觉识别完成抓取**。

现状：
- `arm_web` 里**完全没有语音代码**（已 grep 确认），相机是**单实例**（`manager.camera`）。
- `web_demo/app.py` 已有**完整可参考的语音+视觉实现**（DashScope `qwen3-asr-flash` 识别 + `qwen3.7-flash` 多模态决策 + 前端 WAV 重采样/TTS），但它用 `httpx`，而目标环境 `arm311` **未装 httpx**。
- `arm_control/voice.py` 已有**纯 stdlib** 的「文本→Qwen→意图 JSON→白名单校验→执行」管线，可复用；但其 `SYSTEM_PROMPT` **明确要求拒绝抓取/视觉任务**，白名单里也没有抓取动作。
- **相机标定 / 手眼标定尚未做** → 不能做「像素→笛卡尔绝对坐标→IK」的定位抓取，必须走**无标定视觉伺服**。

预期结果：语音说「抓取」→ 全局相机识别目标 → 腕部相机闭环对准 → 下降 → 闭合夹爪；全程有安全闸门与日志，仿真模式可离线验证。

---

## 已核实的关键事实（实测）

| 事实 | 证据 |
|---|---|
| 物理上有两颗相机可用 | `python -m arm_control.camera --list --max-index 6` → 可读帧索引 **#0（640×480@25fps）**、**#3（640×480@30fps NV12）** |
| `UsbCamera` 多实例并存安全 | `arm_control/camera.py` 无单例、无全局锁；但同一 index 不能同进程双开 |
| 基线全绿 | `arm_web.run --selftest` exit=0；`arm_control.voice --selftest` 28/28 exit=0；`arm_control.camera --selftest` exit=0 |
| `snapshot()["camera"]` 可安全扩展 | 现为 `{available,index,width,height,msg}`；回归用例只断言顶层 `available` 与 key 存在 |
| sign/m0 **部分已辨识**（修正我原先的判断） | `arm_control/sign_mapping.json`：ID2/3/5 `solvable=true`（corr 0.925~0.994，sign 均 +1，m0 已解）；ID1/ID4 `solvable=false`；`gravity.py` 中 `SIGN_CRITICAL=[2,3,5]` |
| 笛卡尔差分逆解可用 | `teleop_cartesian.py` `CartesianSolver.step(q_by_id, dp, droll, dpitch, dt, box) -> (dq_by_id, info)`，返回 **URDF q 空间**增量；pinocchio 在 arm311 可用 |
| pinocchio 有硬崩陷阱 | 必须走 `computeJointJacobians`+`getFrameJacobian`；BLAS 路径不对会 0xC0000409 → 运行前必须修 PATH |
| 项目内无任何目标检测代码 | 无 `findContours/inRange/cvtColor` 命中，检测须新建 |
| `arm_web` 不 import `teleop_cartesian` | grep 零命中 |
| `SimArm` 无视觉能力 | `arm_web/sim_arm.py` 只做关节动力学 |

---

## 设计决策

1. **双相机**：`manager.cameras = {"wrist": ..., "global": ...}`，`manager.camera` 保留为 property 指向 wrist（**不破坏现有调用点**）。视频/截图路由加 `?cam=wrist|global`，默认 wrist。两路配成同一 index 时**拒绝第二路**并告警。
2. **语音**：**复用 `arm_control/voice.py`**，不重写。给 `QwenClient` 增加 `transcribe()`（ASR，仍走 stdlib urllib），给白名单增加 `grab` 意图；`arm_web` 侧新增 `WebVoiceController` 与 `POST /api/voice_command`；前端从 `web_demo` 移植 `blobToWav16k` / TTS / API Key 记忆。
3. **视觉抓取（核心）**：**不做绝对标定**。
   - **检测**：经典 CV（HSV 阈值 + 轮廓质心/最小外接矩形），纯函数、可合成帧离线单测、延迟 <5ms；VLM 只作**兜底**（阈值失败时低频问一次 bbox，失败即中止）。
   - **控制**：**在线图像雅可比视觉伺服** —— 先对 2 个通道各做一次小探针（≤0.02 rad），实测「微动→像素位移」得到 J，再 `dq = -(JᵀJ+λI)⁻¹Jᵀe` 迭代。**探针实测出的 J 天然自带正确符号**，正好绕过 sign 不确定性。需要按笛卡尔轴下降时才用 `CartesianSolver.step`（且必须先 `load_mapping(require_solvable=True)`）。
   - **不把 VLM 放进控制回路**：网络延迟 3~8s 且不确定，闭环必须本地、确定性、可中止。
4. **分阶段交付**：P1（双相机+语音）→ P2（检测只显示不动手）→ P3（伺服+抓取）。每阶段独立可验证，P2 起才有「看」的能力，P3 才动手。

---

## 实施步骤

### P1a 双相机改造
**`arm_web/app.py`**
- `ArmWebManager.__init__`：新增 `self.cameras = {"wrist": None, "global": None}`、`self.camera_errors = {}`；`self.camera` 改为 property → `cameras["wrist"]`。
- `open_camera(index)` → `open_camera(kind, index)`；同 index 已在另一路打开时拒绝并 `log("warn", ...)`。
- `connect(...)` 增 `camera_index2`；两路独立打开/失败，单路失败不阻断连接（与现有行为一致）。
- `_camera_snapshot()` 保留原 5 字段（wrist 口径）+ 新增 `wrist`/`global` 子对象。
- 路由：`/video.mjpg`、`/api/camera/snapshot` 接受 `?cam=`，非法值回落 wrist。

**`arm_web/static/index.html`**：连接配置里 `#cameraIndex` 旁加 `#cameraIndex2`；相机卡片加 `#camSelect`（腕部/全局）。
**`arm_web/static/app.js`**：切换时改 `#camImg.src`。

### P1b 语音输入
**`arm_control/voice.py`**
- `QwenClient.transcribe(wav_bytes, model=None)`：复用同 `base_url` 的 `/chat/completions`，content 用 `[{"type":"input_audio","input_audio":{"data":b64,"format":"wav"}}]`；模型优先级 参数 > `QWEN_ASR_MODEL` > `"qwen3-asr-flash"`。
- `ACTIONS` 增 `"grab"`；`SYSTEM_PROMPT` 第 3 条改为允许输出 `{"action":"grab","target":"物体描述"}`（视觉未就绪时输出 reject）；`validate_intent` 增 grab 分支（`target` 非空、限长）。
- **jog/grip/reject 分支与错误文案字面不变**（selftest 断言了 "白名单"/"上限"/"joint" 字样）；仅在末尾**新增** grab 断言。

**`arm_web/app.py`**
- 新增 `WebVoiceController(VoiceController)`：`home/stop/estop/jog/grip/status` 映射到 manager 的既有方法；`grab` 转交 P3 流程（P3 前返回「视觉未就绪」拒绝）。
- 新增 `POST /api/voice_command`：`{audio_b64, cam, chat_model?, asr_model?}` → ASR → `handle_text()` → `{ok,transcript,intent,reply,executed,timings}`（字段对齐 `web_demo`）。ASR/chat 走 `asyncio.to_thread` 以免阻塞事件循环。

**`arm_web/static/{index.html,app.js,style.css}`**：相机卡片下方新增语音卡片，DOM id：`#aiKey #btnAiRec #aiStatus #aiTranscript #aiAction #aiLog #aiCamSelect #aiForce`。交互：点一次开始录音、再点停止并发送；<0.3s 拒发；fetch 带 AbortController 30s 超时；`ok:false` 显示原因 + TTS；抓取/急停二次确认。

### P2 视觉检测（只显示，不动手）
**新增 `arm_control/vision.py`**（纯函数，便于离线自检）：
- `detect_target(frame_bgr, hsv_range) -> {found,cx,cy,area,bbox,mask}`
- `pixel_error(...)`、`converged(...)`、`estimate_jacobian(...)`、`solve_step(...)`
- `draw_overlay(frame, det)` 用于 MJPEG 叠加

**`arm_web/app.py`**：新增 `GET /api/vision/detect?cam=global` → `{found,cx,cy,bbox,ms}`。**该路由不调用任何运动方法**。
**前端**：在 `#camImg` 上叠 SVG 框 + 显示像素坐标。

### P3 视觉伺服对准 + 抓取
- 抽象 `PixelSource`：真机 = `UsbCamera`，仿真 = `SyntheticScene`（SimArm 关节角经 URDF FK 投影为虚拟像素）。
- 控制回路：探针估 J → 迭代 `dq` → 收敛后按笛卡尔轴小幅下降 → 闭合夹爪。
- **收敛判据**：`|e|<8px` 连续 2 帧；**迭代上限 25**；单步 `|dq|≤0.05 rad`、预计像素位移 ≤40px；**总超时 20s**；单关节累计 ≤0.3 rad。
- **中止条件**：目标丢失 >3 帧、误差连续 3 次不降、触软限位、断线、急停。
- **安全闸门**：必须已 enable；UI 二次确认；服务端 `_grab_busy` 互斥；全部增量走同一 `SafetyLimiter`；**异常一律 `stop`（冻结目标）而非继续动**；每轮迭代落一行日志（误差/dq/耗时/中止原因）。

---

## 验证方法

每阶段都必须跑（**按退出码判定，不能搜「失败」字样**）：
```
# 先修 PATH，否则 numpy BLAS 硬崩
$env:PATH="D:\ProgramData\Anaconda3\envs\arm311;D:\ProgramData\Anaconda3\envs\arm311\Library\bin;D:\ProgramData\Anaconda3\envs\arm311\Scripts;"+$env:PATH
python -m arm_control.voice --selftest      # 必须 exit=0
python -m arm_control.camera --selftest     # 必须 exit=0
python -m arm_control.vision --selftest     # P2 起新增，必须 exit=0
python -m arm_web.run --selftest            # 必须 exit=0
```

| 阶段 | 通过标准（证据） |
|---|---|
| P1a | 上述 selftest 全 exit=0；两路截图**内容不同且 index/width 不同**；把两路配成同一 index 被拒且有日志 |
| P1b | selftest 全 exit=0；无 Key 时返回明确错误；说「夹爪张开」→ `grep` 意图且夹爪真动；说「抓杯子」→ `grab`（P3 前返回「视觉未就绪」） |
| P2 | `vision --selftest` exit=0；`/api/vision/detect?cam=global` 返回 `{found,cx,cy,bbox,ms}`；连续 30 帧检测率 ≥90%；空桌面零假阳性；**全程无运动** |
| P3 | sim 下 20 组随机初始误差收敛率 100%；真机先限速空跑对准、再闭合；日志中像素误差单调下降；任意时刻急停生效 |

---

## 风险与缓解

| 风险 | 缓解 |
|---|---|
| pinocchio BLAS 硬崩 | 固定走 `computeJointJacobians`+`getFrameJacobian`；启动前 `warn_if_no_blas()`；必要时子进程隔离 |
| sign/m0 未实机闭环核对（ID1/ID4 无解） | 主回路用**在线估计的 J**（自带符号）；用 `step` 前必须过 `load_mapping(require_solvable=True)` |
| 相机被其它程序占用 | 同 index 拒绝；单路失败不影响另一路；报错文案保留现有风格 |
| 仿真无真实图像 → 光照/畸变/符号无法验证 | `PixelSource` 抽象可跑通逻辑，**成像相关必须真机** |
| DashScope 需 API Key | Key 只存 localStorage / 环境变量；无 Key 时可纯文本调试 |
| 网络延迟 3~8s | 全链路 loading + 可取消超时；**抓取闭环本地、不依赖网络** |
| 两路 MJPEG 带宽翻倍 | 默认单路显示 + 切换；必要时限 fps |

**必须真机确认（我无法自行验证）**：
1. 两颗相机的 index 与「腕部/全局」的对应关系（默认 腕部=#0、全局=#3）；
2. 腕部相机安装位姿与视场 —— 决定目标从全局切到腕部后是否仍在视野内；
3. 探针微动方向与像素位移方向是否一致；
4. 夹爪实际行程与闭合力度；
5. 相对软限位窗口（±0.6 rad）是否够伺服迭代用。

---

## 我采用的默认假设（如需改动请直接说）

1. **抓取目标**：先用**固定颜色的物体**（HSV 阈值可调、网页可取色）。若要抓任意物体，需改用 VLM 或专用检测模型，方案要调整。
2. **相机分工**：腕部 = `#0`，全局 = `#3`（网页可改）。
3. **API Key**：沿用 DashScope 兼容模式，环境变量 `QWEN_API_KEY` / 页面输入并存 localStorage。