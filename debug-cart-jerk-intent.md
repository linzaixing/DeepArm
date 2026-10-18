# debug-cart-jerk-intent

## 会话信息
- sessionId: `cart-jerk-intent`
- PROJECT_ROOT: `f:\vibe_coding\DeepArm`
- DEBUG_EVIDENCE_DIR: `%USERPROFILE%\AppData\Local\Temp\trae-debug\cart-jerk-intent`
- 日志/证据: `DEBUG_EVIDENCE_DIR/trae-debug-log-cart-jerk-intent.ndjson`（若启用）；本项目既有本地证据 = `arm_web/logs/cart_bb_*.json`
- 创建时间: 2026-10-14
- 状态: progress_status = collecting-evidence

## 症状（Actual vs Expected）
1. **笛卡尔“控制意图对不上”**：推摇杆的方向/幅度，与末端实际运动不一致（方向错、或“很肉”、或某方向不动）。
2. **正/逆运动学点动顿挫感**：关节模式与笛卡尔模式都有明显“点动”式的顿挫，不顺畅、不连贯。
- 已排除：柔顺控制、重力补偿（用户确认已验证无误）。

## 环境
- 控制栈 conda `arm311`；服务 `arm_web`（WebSocket 20 Hz 下发）。
- 控制循环 [arm.py](file:///f:/vibe_coding/DeepArm/arm_control/arm.py#L523-L544) `loop_hz=100`（真机实测可能更低，受串口往返影响）。
- 目标下发路径：[app.py](file:///f:/vibe_coding/DeepArm/arm_web/app.py#L2564-L2562) `cart_jog → _cart_tick → arm.set_target(prev_target + sign×dq)`。
- 前端节流：[app.js](file:///f:/vibe_coding/DeepArm/arm_web/static/app.js#L28) `GP_SEND_INTERVAL=50ms`、`RT_SEND_INTERVAL=50ms`、点动 `JOG_REPEAT_MS`（均约 20 Hz）。
- 本地证据：`arm_web/logs/cart_bb_*.json`（每帧 `t/axes/dt/q/p/dq/target/sigma/blocked`），最近一次 2026-10-13。

## 假设（可证伪）
- **H1 命令阶梯化（无插值）**：目标以 20 Hz 阶跃更新，控制循环 100 Hz 之间**恒定复读同一目标**；速度前馈 `vel=0`（[arm.py](file:///f:/vibe_coding/DeepArm/arm_control/arm.py#L590-L619) 传 `0.0`）⇒ 物理轨迹是台阶 ⇒ 顿挫。判据：黑匣子帧间隔 ≈50ms、`|Δtarget|` 与 `|dq|` 逐帧非零且幅值随摇杆变化。
- **H2 前端/网络时基抖动**：`dt` 与帧间隔抖动大（>±10%），或掉帧 ⇒ 每帧步长不均 ⇒ 顿挫。判据：帧间隔 `Δt` 标准差、`dt` 与实测 `Δt` 不一致。
- **H3 控制循环调度抖动**：`_loop` 用 `time.sleep` + Python 线程（GIL），真机 `loop_hz` 波动大 ⇒ 发送节奏不均。判据：需要埋点测 `_loop` 的 `dt`（本次新增）。
- **H4 限幅/增益不连续**：`max_joint_step`/`clamp_command` 硬钳使速度剖面成方波，或 kp/kd 偏低导致“走一下停一下”。判据：`dq` 被钳到上限的比例、`|target−实测|` 波形。
- **H5 意图映射/门禁**：径向“混合框架”（贴轴用 ID1 朝向、展开用末端径向，见 [app.py](file:///f:/vibe_coding/DeepArm/arm_web/app.py#L2471-L2480)）在 r≈0.04~0.08 过渡区方向漂移；或工作空间/σ 门禁静默改向/拒绝 ⇒ “意图对不上”。判据：`blocked/workspace_edge` 字段与 `axes` 的对应关系、`Σdq` 方向与 `dp` 方向的一致性。

## 证据计划
1. 离线统计历史黑匣子：帧间隔、dt、Δtarget、|dq|、被钳比例、blocked 分布。（无需真机）
2. 静态确认“20 Hz 目标 + 100 Hz 恒定复读 + vel=0”链路（已从代码确认）。
3. 如需区分 H3：在 `_loop` 与 `cart_jog` 加时间戳埋点，真机复现一次。
4. 如需复现 H1/H2 的几何效应：用 `arm_web/sim_arm.py`（同为 100 Hz 循环）离线复现台阶。

## 实证结果（离线统计历史黑匣子，最近 12 次真实会话）
命令：`C:\...\trae-debug\cart-jerk-intent\analyze_bb.py`（读取 `arm_web/logs/cart_bb_*_exit_cart.json`）

关键量化事实：
1. **帧间隔中位数 ≈ 0.051~0.053 s（≈19 Hz）**，与前端 `dt=0.05`（20 Hz）一致；个别会话 0.027（≈37 Hz）。偶发大间隔（0.7~26 s）是人为停顿。
2. **每帧 `|dq|`（= 目标阶跃）frame-max 在 p50/p95 上恒为 `0.0200 rad`**，即 IK 的 `max_joint_step=0.02` 几乎**帧帧顶满**——慢推时也常被钳到 0.02。均值 0.005~0.008，p50 低至 0.0015~0.0058 → **慢速输入时阶跃很小**。
3. 全部剖析会话 `notok=0 blocked=0 workspace_edge=0` → **本次样本中工作空间/σ 门禁没有触发**（“意图对不上”不是这几份日志里的门禁所致）。

推断（限幅器关键行为，见 [safety.py](file:///f:/vibe_coding/DeepArm/arm_control/safety.py#L180-L213)）：
`clamp_command` 每周期允许的增量 = `min(max_step, max_vel·dt)`，`max_vel=0.5` rad/s。而目标以 **20 Hz 阶跃**到达、请求速率 ≈ `0.02/0.05 = 0.4 rad/s`（慢推时更小）。**限幅器速率(0.5) > 到达速率** ⇒ 每帧阶跃被**提前消耗完**（快推 40ms、慢推几 ms），随后**空转到下一帧** ⇒ **20 Hz 的“走一下—停一下”** ⇒ 这就是“点动顿挫感”，慢推时最明显。

## 假设判定表
| 假设 | 结论 | 证据 |
|---|---|---|
| H1 命令阶梯化（无插值/20 Hz 阶跃） | **CONFIRMED（成因之一）** | 帧间隔 0.05s + 目标阶跃逐帧、限幅器提前追平后空转 |
| H2 前端时基抖动 | **INCONCLUSIVE（次要）** | 连续段内间隔较稳（std 小）；偶发大间隔是停顿 |
| H3 控制循环/总线调度抖动（5 关节串行轮询） | **INCONCLUSIVE（待测）** | cart_bb 记录的是 20 Hz 下发点，看不到 100 Hz 环路；需真机埋点 |
| H4 限幅/增益使速度剖面成方波 | **CONFIRMED** | 速率上限 0.5 rad/s 与到达速率 0.4 rad/s 的错配 ⇒ stop-go |
| H5 意图映射/门禁 | **REJECTED（本样本）** | 剖析会话 blocked/workspace_edge/notok 全 0 |

## 最小修复（已实现，待真机验证）
- 位置：[arm.py](file:///f:/vibe_coding/DeepArm/arm_control/arm.py#L617-L641) `_step()` 内新增「帧内插值 + 速度前馈」，构造参数 `smooth=True`（默认开）。
- 机制：每控制周期取 `rem = target − limiter.last_command()`，按 `frame_dt`（`set_target` 的 EMA 间隔估计，默认 0.05 s）算 `vel_ff = rem/frame_dt`（钳 ±max_vel），本周期步长 `step = vel_ff·dt`（不越过目标），并把 `vel_ff` 作为 MIT 的 `vel` 前馈下发。于是 20 Hz 阶梯被**摊到整帧**，且 `vel` 不再是恒 0。
- 修复前：限幅器以 `max_vel=0.5` 提前追平台阶 → 空转到下一帧 → stop-go。
- 帧内插值同样作用于**关节模式**（`app.py jog()` 与 `cart_jog` 同源累积目标）。

## 修复验证（离线，MockTransport，非真机）
命令：`DEBUG_EVIDENCE_DIR/verify_smooth.py`（20 Hz 台阶 0.02 rad/帧，100 Hz 环，120 周期）
| 指标（稳定段 70 周期） | 旧 `smooth=False` | 新 `smooth=True` |
|---|---|---|
| 零增量周期（stop） | 14 | **0** |
| 非零周期 | 56/70 | 70/70 |
| 峰值增量/周期 | 0.005 | 0.005（不变，安全边界一致） |
| 结论 | 冲 2 周期后空转，20% 停 | 每周期都动，连续 |

## H3 埋点（已加，真机可测）
- `Arm.timing_stats()`：最近 600 周期的环周期 `dt` 与单周期耗时 `busy`（含 5 关节串行往返）分位数 + `frame_dt_ms`。
- 已接入 `snapshot()["timing"]`（[app.py](file:///f:/vibe_coding/DeepArm/arm_web/app.py#L779-L782)），前端/WS 状态帧可直接读到。

## 待办
- [x] H3 埋点：`timing_stats()` + snapshot 暴露（真机读 `busy_ms_p95` 判断环是否饱和）
- [x] 最小修复：帧内插值 + 速度前馈（`smooth` 开关，默认开）
- [x] 离线前后对比（stop 周期 14 → 0）
- [ ] **真机验证**：同一段操作对比 `smooth=True/False` 手感；读 snapshot.timing 确认 `busy/dt`
- [ ] **笛卡尔「意图对不上」**：仍未定论（门禁非主因）。待真机用 timing + 一段带方向记录的复现进一步区分（radial_frame 过渡区方向漂移 / 累积目标跟踪滞后）
- [ ] 清理临时脚本与调试产物、出结论

