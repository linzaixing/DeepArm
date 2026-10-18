# debug-trajectory-runaway

Session: trajectory-runaway
日期: 2026-10-14 ~21:36（真机）

## 症状（用户原话）
演示「轨迹规划」：打开示教开关 → 开始录制 → 拖动手臂依次记录 4 个点位 → 点「生成轨迹」
→ 点「生成并执行」时**机械臂突然失控、先回到「初始零位」，然后才开始示教（回放）**。

## 环境
- 真机模式 arm_web 8010；产物 `arm_web/trajectories/plan_20261014_213615.json`、
  `plan_20261014_213622.json`（同一次，内容一致）。
- 同期 `arm_web/logs/cart_bb_20261014_213223_exit_cart.json`（21:32 退出笛卡尔），
  最后一次记录的 target ≈ 软件零位 home_motor `{2.7229,-1.1631,4.0425,1.9581,6.5020}`。
- ⚠️ **回放/关节模式没有黑匣子**（cart_bb 只在笛卡尔模式写），故无该次失控的逐帧 target 记录。

## 已核实事实
1. 两个 plan 文件：`ids=[1..6]`、`unit=rad`、330 采样、终点=途经点4（t=3.254）。
2. 途经点1 q(电机读数) = `{4.391013,-1.858024,4.27286,2.067476,5.720611,1.6877}`；
   途经点4 ≈ `{4.145117,-1.473645,3.922623,2.067476,5.720228,1.6877}`（全程只有 ID1/2/3 变）。
3. 途经点1 **不等于** 21:32 的零位 `{2.7229,-1.1631,4.0425,1.9581,6.5020}`。
4. 回放链（[app.py](file:///f:/vibe_coding/DeepArm/arm_web/app.py) `replay→_replay_worker`
   L3155-L3227）**没有任何 home/回零调用**；前端 `btnPlanRun` 只发 `plan_run`，未发 `home`。
5. [plan_capture](file:///f:/vibe_coding/DeepArm/arm_web/app.py#L3253-L3277) 与回放
   同用 `position_rad` 空间（**排除坐标系混用**）。

## 根因（已确认：静态取证 + 公式复算）
**示教退出时未 commit 限幅器增量基准（`_last_cmd`）。**
这是已记录缺陷「关掉柔顺瞬间失控」的**同一类问题**
（[app.py](file:///f:/vibe_coding/DeepArm/arm_web/app.py#L1570-L1578) `_align_targets` 注释），
但当年**只修了柔顺退出，示教退出漏了 ID1–5**。链路：

1. 示教中 [DragTeacher._tick](file:///f:/vibe_coding/DeepArm/arm_control/teaching.py#L545)
   每帧**只写增益** `set_gains(mid, 0, kd)`，**不改目标**；目标在 `start()` 首帧被设为
   「进入示教那一刻的实测位姿 **P0**」并**一直不动**。控制环把指令钳向 P0 并 commit
   ⇒ `limiter._last_cmd ≡ P0`（P0 ≈ 21:32 初始零位）。
2. 退出示教：[DragTeacher.stop](file:///f:/vibe_coding/DeepArm/arm_control/teaching.py#L495-L514)
   只 `set_target(mid, 实测)`（**不 commit**）；
   [stop_teaching](file:///f:/vibe_coding/DeepArm/arm_web/app.py#L3076) 当时只对齐+恢复**夹爪**增益。
   ⇒ ID1–5 的 `_last_cmd` 仍是 P0，kp 仍 = 0。
3. 回放首帧（原代码 L3203-3206）`set_target(mid, 途经点1, kp=30)`。控制环的 MIT 帧误差用的是
   `cmd_pos − 实测`，而 `cmd_pos` 从 `_last_cmd(=P0)` 起头 ⇒
   **误差 = P0 − 被拖走的实测 ≈ 1.42 rad（ID1）** ⇒ kp 力矩 30×1.42 = 42 N·m 被
   `max_torque` 钳满 ⇒ 机械臂被**猛地拽回 P0（= 初始零位）**。
   随后目标才慢慢爬向途经点1 并回放 ⇒ 用户看到「**先回到初始零位，再回放**」。

### 复算证据
`%USERPROFILE%\AppData\Local\Temp\trae-debug\trajectory-runaway\verify_baseline.py`
（按 `clamp_command` L199-210 公式）：修复前首帧 ID1 误差 ≈ −1.42 rad ⇒ 力矩打满；
修复后（起播先 commit 实测为基准）首帧误差 = 单周期步长 ≈ 0.005 rad ⇒ 力矩 ≈ 0.15 N·m。

## 排除项
- **坐标系混用**：`plan_capture` 与回放同用 `position_rad`。**排除**。
- **非轨迹来源下发零位**：前端 plan 流程只发 `plan_capture/plan_build/plan_run`；
  `home` 仅由手动「回零」按钮与模式开关发出。**排除**。
- **Catmull-Rom 端点过冲（旧 H5）**：samples vs 途经点包络复算，过冲 ≤ 0.056 rad（≈3°），
  峰值速度 0.66 rad/s。**不足以造成失控，排除**。

## 修复（已实施）
1. [stop_teaching](file:///f:/vibe_coding/DeepArm/arm_web/app.py#L3076) —— 退出示教时对**全部受控关节**
   做 `_align_targets`（内部含 `limiter.commit`）+ 恢复各自增益（臂 `_kp/_kd`、夹爪 `GRIP_KP/GRIP_KD`）。
2. [_replay_worker](file:///f:/vibe_coding/DeepArm/arm_web/app.py#L3189) —— 起播前先把目标与限幅器基准
   **一起对齐当前实测**再恢复增益；随后由播放循环把目标从当前位姿**限速接入**轨迹首点（不再瞬跳）。

## 遗留（未修，另行评估）
- `DragTeacher.stop()`（teaching.py）本身仍不恢复 kp / 不 commit 基准 —— 非网页入口直接调用它
  仍会遗留 kp=0 与陈旧基准，建议同步补。
- H3：`plan_run` 静默 `stop_teaching(save=False)` 丢弃在录示教（`trajectories/` 下无 2026-10-14 的 teach_*.json）。

## 复发（第二次，2026-10-14 ~22:09，真机）—— 根因：**多实例互斗**
用户反馈"点生成并执行后又猛冲"。排查结论：

### 为什么"查日志"走不通
- 服务端**不落盘逐帧日志**：`log()` 只进内存 `self._logs`（上限 200 行）再广播，[app.py](file:///f:/vibe_coding/DeepArm/arm_web/app.py#L719-L726)。
- `arm_web/logs/` 最新只有 **21:32** 的 `cart_bb`；**回放/关节模式无黑匣子**，22:09 那次逐帧量一个都没记。
- 翻遍 trae 工具 job 日志目录：**没有任何 job 抓到 8010 服务端 stdout** ⇒ 无法事后逐帧还原。

### 实际根因（已取证）
**8010 端口上同时跑了两个独立的 `arm_web` 实例（外加 8011 一个旧实例）**：
```
PID 19580  -m arm_web.run --port 8010 --reload   起 10/13 22:18:38（昨天就在跑）
   └ 子 15300（app worker）起 10/14 21:59:22
PID 22936  -m arm_web.run --port 8010 --reload   起 10/14 22:08:37（离点击仅 1 分钟）
   └ 子 21012（app worker）起 10/14 22:08:37
PID 17496  -m arm_web.run --port 8011            起 10/14 00:38（旧代码，无 --reload）
```
- `netstat` 显示 **8010 有两个 PID 同时 LISTENING**；浏览器（Edge）连接归属 **19580** 组。
- `app.py` mtime = **21:59:22** ⇒ 两组 worker 都含修复代码 ⇒ **复发不是"修复没加载"**。

**机制**：两个实例各自持有一个 `Arm`（独立目标表 / `SafetyLimiter._last_cmd` / 100 Hz 控制环）。两个实例都被使能时，**同一台电机被两股 MIT 流同时驱动**：
- 实例 A 按轨迹把臂推走；
- 实例 B 仍死守它使能那一刻的目标（≈ 零位），每帧看到实测被拉走就用 kp=30 把臂**拽回去**；
- 两股指令互斗 ⇒ "有力地被拉回零位 + 随后又被拖动" = 用户看到的猛冲。

**代码层面的修复挡不住"第二个进程在旁边使劲"**。为何能双开：Windows 上两个 uvicorn 都开 `SO_REUSEADDR`，第二次 bind 不报错（socket hijack）。实测证明：**普通 bind（不带 SO_REUSEADDR）会返回 `WinError 10048`**，故可用作占用探测。

### 本次加固（已实施，`py_compile` 通过）
1. **单实例`+`占用守卫**（[run.py](file:///f:/vibe_coding/DeepArm/arm_web/run.py#L2057-L2081)）：启动前对 `(host, port)` 做一次普通 bind，被占用即打印告警并 **exit 3**（实测：第二实例启动被拒，exit 3）。
2. **启动版本指纹**：启动时打印 `app.py mtime/size/pid`（实测输出 `mtime=2026-10-14 22:36:18 size=219715B pid=1064`）。
3. **回放黑匣子**（[app.py](file:///f:/vibe_coding/DeepArm/arm_web/app.py#L2722-L2767)）：回放线程逐帧记 `q/meas/last/tgt`（环形 600 帧），回放结束落盘 `logs/replay_bb_*.json`。
4. **起播快照日志**（[app.py](file:///f:/vibe_coding/DeepArm/arm_web/app.py#L3283-L3292)）：逐关节打印 `meas/prev/tgt/kp/kd`。
5. **删隐患**（[app.py](file:///f:/vibe_coding/DeepArm/arm_web/app.py#L3276-L3282)）：`_replay_worker` 反馈缺失时**拒绝回放**，删除"回退到轨迹首点 `q_start[i]`"（那等于基准=远点+恢复 kp＝原 bug 形态）。

### 善后
- 已清理全部残留实例（19580/15300、22936/21012、15640/17496），确认 8010/8011 无监听。
- 重新只启一个 8010 实例（reloader PID 6984 / worker 22144，含上述全部改动）；浏览器已自动重连。
- ⚠️ 仍留待办：`DragTeacher.stop()` 本身不恢复 kp/不 commit 基准（非网页入口直调仍会遗留）；`plan_run` 静默丢弃在录示教（H3）→ **H3 已于 2026-10-15 修复，见下节**。

## 仿真端到端验证（2026-10-14 22:48，`mode="sim"`）—— 通过 ✅
临时脚本 `%TEMP%\trae-debug\trajectory-runaway\sim_e2e_check.py`：`ArmWebManager()` +
`connect("sim")` + `SimArm.preset()` 把实测与目标同时置到「拖走位姿」
`{ID1=0.30, ID2=-0.51, ID3=0.58, ID4=-0.20, ID5=0.15}`，再构造 4 途经点
（首点 `[-0.60,0.90,-0.30,0.40,-0.25]` 远离当前位姿），调 `plan_run`。

| 断言 | 实测 | 结论 |
|---|---|---|
| 起播首帧 `\|限幅器基准−实测\|` | `0.0000` rad（对齐打印里 `prev == meas`） | ✅ 无扰动接入 |
| 回放全程 `\|实测变化\|` max | `0.0096` rad / 5 ms（≈1.9 rad/s，< max_vel 0.5 步长上限） | ✅ 无猛冲 |
| 回放全程 `\|基准变化\|` max | `0.0406` rad（= ID2 的重力稳态保持误差被一次性归零，方向朝实测） | ✅ 限幅生效 |
| 回放黑匣子 | `logs/replay_bb_20261014_2248xx_stop.json`，281 帧 | ✅ 落盘 |
| 缺反馈（删 ID2 反馈） | `_replay_worker` 0.001 s 返回，限幅基准未变动 | ✅ 拒绝起播 |

> 结论：修复后「拖走 → 4 点 → 生成并执行」的起播**不再有突跳**（旧版基准=轨迹首点 + 恢复 kp＝猛拽的形态已消除）。
> 真机复测前置仍未变：降 kp、planSpeed<1、手清空、急停就绪；且**务必确保只有 1 个实例**。

## 第三次（2026-10-15）：模块间**状态混乱** —— 根因：缺失运动权限互斥

### 症状（用户原话）
> "从网页上的轨迹规划，我没有直接停止。进入试教模式后，演示完成之后，直接点保存。
> 保存还是演示的时候突然就失控了，我怀疑是不是模块之间的状态混乱导致的。"

即：**回放没停 → 进示教录制 → 拖完点「停止并保存」→ 臂自己动起来**。

### 根因（静态取证：代码路径，非现场复现）
旧代码对「示教 vs 回放 / 笛卡尔 / 柔顺 / 抓取」**没有任何互斥**：

| 缺陷 | 位置 | 说明 |
|---|---|---|
| D1 `start_teaching` 不停回放/不退笛卡尔·RCM/不停抓取 | [app.py](file:///f:/vibe_coding/DeepArm/arm_web/app.py#L3346) | 进示教时别人还在驱动同一批关节 |
| D2 对比 `set_compliant` 会先 `set_cart_mode(False)`，示教不会 | [app.py](file:///f:/vibe_coding/DeepArm/arm_web/app.py#L1790) | 同一入口的规则不一致 |
| D3 对比 `set_compliant` 会 `_grab_stop.set()`，示教不会 | 同上 | 抓取伺服仍在按 J 算增量 |
| D4（原 H3）`replay()` 静默 `stop_teaching(save=False)` | [app.py](file:///f:/vibe_coding/DeepArm/arm_web/app.py#L3495) | 用户录到一半的示教被**无声丢弃** |
| D5 前端示教按钮只被 `chkTeachEnabled` 门控、不看 `replaying` | [app.js](file:///f:/vibe_coding/DeepArm/arm_web/static/app.js#L686) | 规划侧做了互斥，示教侧只堵一半 |

**叠加后的物理**：`Arm.set_target(mid, q)` 不带 kp/kd 时**不改增益**（[arm.py](file:///f:/vibe_coding/DeepArm/arm_control/arm.py#L223-L234)），
所以回放线程逐帧 `set_target` 不会把 kp 恢复；而示教 `_tick` 每帧 `set_gains(mid, 0.0, kd)`
强制 kp=0 ⇒ **目标在跑、增益为 0**，臂在重力下瘫软着「走」轨迹；点保存恢复 kp 的
**下一帧**回放仍在发轨迹点 ⇒ 机械臂自己启动。

> 与上两次的区别：上两次是「基准/多实例」问题，本次是**模块间权限**问题。

### 修复（已实施）
**1) 单一「运动权限」（`app.py` 新增整块）** —— 不用另存标志，而是**派生**：`_motion_owner()`
只读现存权威来源（`teacher.is_active` / `_replay_thread` / `_grab_busy` / `_compliant` /
`_rcm_mode` / `_cart_mode`）。上次失控的根因正是"两份真相不同步"，派生可根治。

- `_take_motion(who, what)`：进入会驱动关节的模式前取权限。
  可视活动（示教录制 / 回放 / 抓取）→ **拒绝**，绝不静默停掉（修 D4）；
  被动模式（柔顺 / 笛卡尔 / RCM）→ 沿用本仓惯例「先无扰动退出、再接管」。
- `_require_no_owner(what)`：瞬时指令（点动 / 回位）走这道闸门（不接管位置控制，但示教/回放/抓取期间拒绝）。
- 接线 8 个入口：`set_compliant` / `set_cart_mode` / `set_rcm_mode` / `grab` / `jog` / `home` /
  `start_teaching` / `replay`。

**2) 前端辅助禁用（`app.js` / `index.html`）** —— 快照新增 `motion` 字段；
`updateTeachGate()` 在「owner 非 teach 且非 idle」时置灰录制按钮并显示
「运动权限被「XX」占用」；`renderPlan()` 在 owner==teach 时禁用 `btnPlanRun`
（**`btnPlanCapture` 保持可用**：拖到位置→捕获途经点是既定工作流）。
`owner=="teach"` 时按钮**必须保持可用** —— 否则录到一半就没法「停止并保存」，用户被锁死。

**3) 示教/保存黑匣子** —— `DragTeacher` 新增 `on_tick` 回调（`try/finally`，READY/PAUSED
也回调），落盘 `logs/teach_bb_<ts>_save|nosave.json`，帧含
`t/state/owner/meas/last/tgt/kp/kd`。判据：`tgt` 与 `meas` 分家 + `kp` 在 0/非 0 跳 +
`owner` 显示有第二个模块插进来。（配套：`Arm` 与 `SimArm` 补 `get_gains()` 读访问器。）

### 验证（离线自检，`python -m arm_web.run --selftest`）—— 全绿 ✅
新增「3g. 运动权限互斥」8 项断言，逐条覆盖：示教录制中回放被拒且**示教数据不丢**、
示教中点动被忽略、黑匣子逐帧记录且 owner/kp 正确、停止示教时黑匣子落盘、
回放中进示教被拒且回放仍持有、柔顺在示教 READY 时可无扰动接管、各链收尾回 idle。
整体 `结果：0 失败`。前端浏览器冒烟：无 JS 错误，`teachHint` 渲染为「运动权限：无」。

> 真机复测前置：人扶臂、急停在手边、先降 kp / planSpeed<1；且仍**务必确保只有 1 个实例**。
> 跨模块调用（非网页入口）直调 `start_teaching()` 时同样受 `_take_motion` 保护。

