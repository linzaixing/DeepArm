# robot_x `feature/arm` —— 机械臂方向控制 App 实施方案

## 一、Context（为什么做、要做成什么）

现有真机控制只有 `Python_Sample/arm_web` 这一套**电脑浏览器**网页控制台（FastAPI + WebSocket，端口 8010）。操作者要站在电脑前才能操控机械臂，手机上无法使用。

本次要在 **`F:\vibe_coding\robot_x`**（已有一套原生 Android App：Kotlin + Jetpack Compose）里新建分支 `feature/arm`，把它适配成**机械臂手机控制 App**：

- 手机通过 **IP** 连到电脑上的 `arm_web` 服务（`ws://<PC-IP>:8010/ws`）控制机械臂；
- 运动控制**只保留「前后左右」逆运动学（笛卡尔）方向控制**——不做关节模式、不做手柄/游戏手柄控制；
- 其余能力要有：连接配置、使能/失能/急停、实时状态与日志、相机视频、温度报警弹窗、夹爪、示教录制回放、语音指令、视觉检测抓取；
- 界面里有一个 **URDF 3D 视窗**：可拖动旋转，并随机械臂实际关节角实时动；
- 后期要能改走**公网 IP** 或**蓝牙直连控制器（离线）**，因此传输层必须可替换。

**已确认的边界**：`arm_web` 的**网页一行不改**（仅允许后端加一个只读字段，见 §五）；蓝牙本阶段只留接口不实现。

### 与你此前选项的一处差异（请留意）
你选的 3D 方案描述里写的是「把 STL 拷进 `arm_web/static/models` 由 FastAPI 托管」。既然确定「**只做 App，网页不动**」，改为把 URDF + STL + three.js **全部打包进 App 的 assets**：
- 不碰服务端静态目录、不给网页增加新文件；
- 顺带满足「后期蓝牙离线」时 3D 视窗仍可用；
- 代价是 APK 体积增加（见 §六 的体积处理）。

---

## 二、已核实的事实（方案依据，无需再试错）

**服务端协议**（`f:\vibe_coding\Python_Sample\arm_web\app.py`）
- WS 端点 `/ws`（L2852），**无鉴权、无 token**；`run.py` 默认监听 `0.0.0.0:8010`（L1584-1585）→ 手机可直接用 IP 访问。
- 客户端可发消息类型与参数（`handle_message`，L2286-2344）：
  `connect{mode,port,baudrate,camera,camera2,mapping,ratio}`、`disconnect`、`enable{kp,kd,window}`、`disable`、`estop`、`home`、`home_disable`、`set_target{id,pos}`、`jog{id,delta}`、`set_gains`、`set_window`、`set_compliant{on}`、`set_cart_mode{on}`、**`cart_jog{axes:{lx,ly,rx,ry,hx,hy},dt,factor}`**、`gripper{action,pos}`、`record{action,label}`、`replay{file,speed,loop}`、`replay_stop`、`list_traj`、`heartbeat`。
- 服务端推送（`snapshot()`，L586-661）：`{"type":"state", connected, mode, enabled, running, cart_mode, compliant, teaching, window, kp, kd, joints:[{id,name,pos,vel,torque,temp,target,lo,hi,issues[],faults[]}], gripper:{...}, errors:[最近 40 条日志], rec:{}, camera:{}, push:{frames,errors,age}}`，约 **20Hz**；另有 `type=log`、`type=temp_alarm{level,ids,temps,threshold,text}`、`type=traj_list` 等。
- **方向语义**（`_cart_tick` L1662-1672，水平面用「径向/切向」）：
  - **前 = `ly:-1`**（远离基座）、**后 = `ly:+1`**、**左 = `lx:+1`**（俯视逆时针）、**右 = `lx:-1`**；
  - `dt` 必须 `0 < dt ≤ 0.2`；`factor ∈ [0,1]` 为速度档；线速度上限 `0.12 m/s`、角速度 `0.8 rad/s`；
  - 进门与每帧都有门禁：未使能 / 柔顺 / 缺 sign-m0 / 末端在盒外 / `σ_min<0.02` → **拒绝下发，只写日志不回包**（App 必须靠日志流 + `cart_mode` 回退来提示用户）。
- HTTP：`/api/state`、`/api/config`、`/api/serial/ports`、`/api/trajectories`、`POST /api/voice_command{audio_b64?,text?,api_key?,cam?,dry_run?}`、`/api/camera/snapshot?cam=wrist|global`、`/api/vision/detect`、`POST /api/vision/grab`、`GET /video.mjpg?cam=wrist|global`（MJPEG，`multipart/x-mixed-replace; boundary=frame`）。

**robot_x 现状**
- Kotlin + Compose，`compileSdk=34`/`minSdk=26`/JVM 17，依赖已含 Compose、Navigation、CameraX、DataStore、OkHttp、kotlinx-serialization、Coil；`AndroidManifest.xml` 已声明 INTERNET/CAMERA/RECORD_AUDIO 且 `usesCleartextTraffic="true"`。
- `MainActivity.kt` 的 `NavHost` 只有 `home`（聊天式 VLA 界面）、`camera` 两页；`network/ApiConfig.kt`（DataStore + StateFlow）、`network/WebSocketCommandClient.kt`（固定拼 `/ws/commands`）、`viewmodel/HomeViewModel.kt`。
- **无任何机械臂/关节/URDF/3D 代码**。
- 构建环境可用：SDK `%USERPROFILE%\AppData\Local\Android\Sdk`（`local.properties` 已配）、**JDK17 在 `D:\Program Files\Android\Android Studio\jbr`**（`JAVA_HOME` 当前指向 Java 8，编译前必须覆盖）、Gradle 8.7 已缓存、历史上有成功的 `app-debug.apk`。

**URDF**
- `f:\vibe_coding\Python_Sample\arm_control\urdf\URDF_armv001_a3tip.urdf`：2026-09-29 **第三次修正**后为 **6 link / 5 revolute**（`base_link → first_Link → second_Link → third_Link → fourth_Link → fifth_Link`，另有一个无 mesh、无质量的隐藏 frame `tool_tcp`），geometry 全为 `package://` mesh，**无基本体**。
- 关节链与轴（已核实）：`first_joint` Z 轴（origin `0 0 0.0785`）→ `second_joint` −X（`0 0 0.0615`）→ `third_joint` −X（`0 0.16599 0.25791`）→ `fourth_joint` +Y（`0 -0.248 0.029`）→ `fifth_joint` −X（origin `0 -0.036 0`，rpy `0 0 0`，child = `fifth_Link`）。电机映射 ID1~ID5 ↔ 5 个 revolute（`arm_control/gravity.py` 的 `DEFAULT_JOINT_MAP`）。
  - ⚠️ 2026-09-29 修正历程（三次，最终口径见第 ③ 条）：① `tip_mount_joint` 的 rpy 由 `+1.5708` 改为 `-1.5708`（原值把 EL05 电机 + 夹爪整段转进腕内 148 mm，即"夹爪装反"）；② v1.0.4 曾做 A 案 —— 删 `fifth_Link`、把 `a3_gripper_jaw` 挪到第五轴位置（**已被用户推翻**）；③ **v1.0.5 最终**：**保留 `fifth_Link`（#6，原 mesh 与位置不变）**、删 `a3_l6_motor`(#7) / `a3_gripper_jaw`(#8) 两个 link 与 `tip_mount_joint` / `a3_gripper_joint` 两个 fixed 关节，**夹爪几何 `jaw.stl` 并入 `fifth_Link`**（沿 −Y 平移 0.106 m 贴齐腕端）；`fifth_Link` 惯量为三者合并值（mass **1.077292**，末端总质量保持 1.0773 kg），故重力前馈值与改动前一致。
  - 新增隐藏 link `tool_tcp`（`fifth_Link` 下 fixed 关节，origin `-0.001 0.049 0`、rpy `-1.5708 0 0`）：无 mesh、无质量、渲染不可见，**只为笛卡尔逆解提供工具坐标系**（若直接用 `fifth_Link` 当工具点，任务雅可比零位降秩 σ_min=0，会永远拒绝进笛卡尔）；`TOOL_FRAME` 已由 `a3_gripper_jaw` 改为 `tool_tcp`。详见 `机械臂项目_信息汇总.md` §3.5.1。
- mesh 文件在仓库外：`F:\Robot\URDF_robot\DeepDiaryRos\src\URDF_armv001\meshes\*.STL`（被引用的 6 个约 31MB，`sixth_Link.STL` 未引用可跳过）+ `F:\Robot\URDF_robot\EDULITE_A3\el_a3_ros\el_a3_description\meshes\{el05_l6.stl,jaw.stl}`（1.4MB）。
- 本环境**无** trimesh/open3d/numpy-stl（有 numpy + pinocchio）。

---

## 三、架构总览

```
手机 App（robot_x feature/arm）
  ui/arm/*  ── ArmViewModel ── ArmRepository ── ArmTransport（接口）
                                              ├── WsArmTransport  ← 现在：ws://PC-IP:8010/ws
                                              └── BleArmTransport ← 以后：蓝牙直连控制器（离线）
                              └─ HttpArmApi（/api/*、/video.mjpg）  ← 现在：http://PC-IP:8010
  3D 视窗：Compose 里放 WebView，加载 assets 内的 three.js 页面（WebViewAssetLoader）
          关节角由 Kotlin 经 evaluateJavascript 推入（不让 JS 自己访问 http，避免混合内容拦截）
```

关键抽象（将来换承载只改一处）：
- `ArmTransport`：`connect(endpoint)` / `send(JsonObject)` / `events: Flow<ArmFrame>` / `close()`；
- `ArmEndpoint`：`host`/`port`/`path`，`wsUrl()` 由它拼（**不复用** `WebSocketCommandClient` 的固定 `/ws/commands`，那是 DashScope 网关，语义不同，保持并存）；
- 后续加蓝牙时，`BleArmTransport` 只需把同样的 JSON 帧写进 GATT 特征、从 notify 取回，上层不动。

---

## 四、分阶段实施

### P1 连得上、看得到（骨架 + 数据层）
新增（全部在 `robot_x/app/src/main/java/com/robotx/app/`）：
- `arm/ArmConfig.kt`：**新开**一个 DataStore（键 `arm_host` / `arm_port=8010` / `arm_mode` / `arm_serial_port` / `arm_mapping`），**不动** `network/ApiConfig.kt`；在 `RobotXApp.onCreate` 里加一行初始化。
- `arm/model/*.kt`：`ArmStateDto`/`JointDto`/`GripperDto`/`TempAlarmDto`/`LogLineDto`/`TrajDto`（`@Serializable`；先按 `JsonObject["type"]` 分流再 decode，避免多态判别器坑）。
- `arm/transport/ArmTransport.kt`、`WsArmTransport.kt`（OkHttp WebSocket）、`HttpArmApi.kt`（复用 `HttpClient.json`）。
- `arm/ArmRepository.kt`：`StateFlow<ArmStateDto>`（`.conflate()`）、`SharedFlow<ArmEvent>`（log/temp_alarm/traj_list）、本地环形 200 条日志、2s 心跳、指数退避重连。
- `arm/ArmViewModel.kt`、`ui/arm/ArmConnectScreen.kt`（IP/端口/模式/映射路径 + 扫描串口按钮）、`ui/arm/ArmMainScreen.kt`（状态条 + 日志面板）。
- `MainActivity.kt`：`NavHost` 增加 `arm_connect`、`arm_main`；`home` 的 TopAppBar 加进入按钮，返回统一回 `home`。
服务端同步改动见 §五。
**验收**：服务端起来、App 填同一 IP → 能连上，温度与 `push.age` 持续变化，日志能滚动。

### P2 动得起来（核心需求：前后左右）
- `ui/arm/JoyPad.kt`：方向盘用 `Modifier.pointerInput{ detectDragGestures(...) }` 把触点相对圆心归一化得 `(lx, ly)`；另配 4 个大按钮（`detectTapGestures` 的 `onPress` + `tryAwaitRelease`）兜底，**不用** `InteractionSource`（它只有 pressed，没有方向）。
- `arm/JoySender.kt`：`LaunchedEffect` 内 `while(isActive){ delay(50); … }` 以 20Hz 发 `cart_jog`，`dt` 取真实间隔并 `coerceIn(0.005, 0.2)`；**松手补发一帧全 0**。
- 语义严格照 §二：前 `ly=-1`、后 `ly=+1`、左 `lx=+1`、右 `lx=-1`；`rx/ry/hx` 恒 0。
- 使能/失能/急停按钮 + 速度档（`factor` 0.2/0.5/1.0）；`cart_mode=false` 时方向盘置灰；方向盘上方常驻显示最近一条 warn（**这是「推不动」的唯一反馈渠道**）。
**验收**：连真机或 sim，先 `enable` 再 `set_cart_mode{on:true}`，按住方向键末端按预期方向移动；未使能/奇异时界面明确显示服务端给的原因。

### P3 看得见（3D 视窗 + 视频 + 温度弹窗）
- **3D 视窗**（详见 §六）：新增依赖 `androidx.webkit:webkit:1.11.0`；assets 放 three.js + URDF + STL；`ui/arm/UrdfView.kt` 用 `AndroidView(WebView)` + `WebViewAssetLoader`。
- **视频**：先做最简单的一版——`DisposableEffect` 内 8fps 轮询 `/api/camera/snapshot` 显示 `Bitmap`；同阶段末尾升级为 MJPEG 流式解析（需要另开一个 `readTimeout(0)`、`callTimeout(0)` 的 OkHttpClient，绝不能复用默认超时的那个）。
- **温度弹窗**：对齐 Web 行为（阈值 60℃、闪烁 5s、两次最短 20s）。两条触发路径合到一个出口：WS 的 `temp_alarm(level=alarm)` **以及**每帧 state 里 `temp≥60` 的冷→热上升沿；`ArmRepository` 内做 20s 冷却 → `StateFlow<TempPopup?>`；UI 在最外层 `Box` 中央叠加卡片，`rememberInfiniteTransition` 做 alpha 闪烁，`LaunchedEffect` 5s 后清除；卡片不注册 `pointerInput`（不消费事件 = 穿透）。
**验收**：拖动旋转模型；推方向盘时模型关节角实时随动；把阈值临时调到 30℃ 验证 5s 消失 + 20s 冷却；手机能看到相机画面。

### P4 补齐其余功能
- 夹爪：`gripper{action,pos}`（开/合/停）。
- 示教：`record{action,label}` / `replay{file,speed,loop}` / `replay_stop` / `list_traj` + `/api/trajectories` 列表与回放控制。
- 语音：`POST /api/voice_command`（需 `api_key`，且必须已连接机械臂；沿用「先 `dry_run=true` 看意图、用户确认后再真执行」的两阶段确认）。
- 视觉：`/api/vision/detect` 只读展示 → 用户确认后再 `POST /api/vision/grab`。
**验收**：逐项在真机上走通一遍。

---

## 五、服务端最小改动（唯一允许的后端改动）

在 `f:\vibe_coding\Python_Sample\arm_web\app.py` 的 `snapshot()`（L586-661）里，为每个 joint 增加一个**只读**字段：

```python
"q": (None if <该关节 pos 非有限> else sign * (pos - m0))   # 数据源用 self._mapping（连接时已建好，L779-794）
```

- 为什么需要：state 里的 `joints[].pos` 是**电机读数**，不是 URDF 关节角；3D 视窗必须用 `q = sign×(m−m0)` 才能摆对姿态（m0 差异最大到 1.5 rad）。
- 为什么不用 `self._cart_sign`：那组只在笛卡尔模式生效后才赋值（L1566），关节模式下是空的。用 `self._mapping`（仿真模式为全 +1/0）。
- 影响面：`/api/state` 与 20Hz 推送各多 5 个 float；网页 JS 不认识该键会自动忽略，**行为零变化，`static/` 一个字节都不动**。夹爪不加 `q`。
- 该改动需要重启服务才生效（`D:\ProgramData\Anaconda3\envs\arm311\python.exe -m arm_web.run --port 8010`，cwd = `f:\vibe_coding\Python_Sample`）。

---

## 六、URDF 3D 视窗细节

**依赖**：`androidx.webkit:webkit:1.11.0`（提供 `WebViewAssetLoader`，把 assets 托管到 `https://appassets.androidplatform.net/assets/...`，绕开 `file://` 下 `fetch`/XHR 被禁的问题）。除此之外**不加任何依赖**。

**assets 结构**（`robot_x/app/src/main/assets/`）：
```
three/three.module.js, three/STLLoader.js, three/OrbitControls.js   # jsm 里的 import 'three' 改成本地相对路径
viewer/index.html                                                   # 视窗页面
urdf/URDF_armv001_a3tip.urdf
meshes/{base_link,first_Link,second_Link,third_Link,fourth_Link,fifth_Link}.STL
meshes/jaw.stl
```
2026-09-29 **第三次修正**后 URDF **仍引用** `fifth_Link.STL` 与 `jaw.stl`（都挂在 `fifth_Link` 上）；
只有 `el05_l6.stl` 不再被引用（文件仍留在 assets 里，仅未被加载）。隐藏 frame `tool_tcp` 无 mesh。
复制来源：`F:\Robot\URDF_robot\DeepDiaryRos\src\URDF_armv001\meshes\`（跳过未被引用的 `sixth_Link.STL`）与 `F:\Robot\URDF_robot\EDULITE_A3\el_a3_ros\el_a3_description\meshes\`。

**JS 要点**：用 `DOMParser` 解析 URDF 建关节表（本项目 URDF 结构很规整）；每个关节做两层 `THREE.Group`——外层放 `origin` 的 xyz/rpy，内层用 `setFromAxisAngle(axis, q)` 施加关节角，link 的 mesh 挂在内层（各 link 的 visual origin 全为 0，无需再偏移）；轴按 §二 已核实的值；`AmbientLight` + 2×`DirectionalLight`、`MeshStandardMaterial`；`OrbitControls` 开 `enableDamping`（拖动旋转）；导出 `window.setJoints(qArr)` 供 Kotlin 调用，**节流到 10Hz 且变化 > 1e-4 才推**。

**体积**：6 个 STL 约 31MB，APK 会涨到 ~45MB，首帧解析可能卡 3~6s。处理方式（二选一，默认做前者）：
1. 加一个**一次性**的纯 numpy 抽稀脚本（`robot_x/tools/slim_meshes.py`，非 App 运行时依赖）：按二进制 STL 格式读取（84B 头 + 50B/三角形），bbox 归一化后做顶点聚类（如 64³ 网格，取格内首顶点、重建索引、丢弃退化面），写回二进制 STL，目标每 link < 500KB、合计 < 3MB；
2. 若不想动 mesh，则必须加**加载遮罩**并只在视窗可见时装配。

无论选哪条，都保留一个**简化几何兜底**（`assets/simplified/` 用 bbox 生成 Box/Cylinder，几 KB）：`renderer.capabilities.isWebGL2 === false` 或 STL 加载失败时自动切换，保证模拟器/老机型也能用。

---

## 七、分支与提交

```powershell
cd F:\vibe_coding\robot_x
# 先把 main 上已有的两处未提交改动暂存（不要用 -u，避免搅进未跟踪的 server-gateway*）
git stash push -m "wip: home/strings" -- app/src/main/java/com/robotx/app/ui/HomeScreen.kt app/src/main/res/values/strings.xml
git checkout -b feature/arm
git stash pop
```
- `server-gateway/`、`server-gateway.rar`、`server-gateway.zip` 保持未跟踪、**不提交**；如需干净可另加 `.gitignore` 条目（可选）。
- 后续 commit 一律**按文件名 add**，不用 `git add -A`；**未经你明确要求不提交**。

---

## 八、验证方式

```powershell
# 1) 服务端（cwd 必须是 Python_Sample；改过 app.py 后必须重启才生效）
cd f:\vibe_coding\Python_Sample
D:\ProgramData\Anaconda3\envs\arm311\python.exe -m arm_web.run --port 8010

# 2) Android 编译（JAVA_HOME 当前指向 Java 8，必须覆盖成 JDK17）
$env:JAVA_HOME = "D:\Program Files\Android\Android Studio\jbr"
cd F:\vibe_coding\robot_x
.\gradlew.bat assembleDebug     # 产物 app\build\outputs\apk\debug\app-debug.apk
```
- 每阶段改了 Python 侧就跑一次回归：`D:\ProgramData\Anaconda3\envs\arm311\python.exe -m arm_web.run --selftest`（当前基线 **0 失败**）。
- 手机连不上时先查 Windows 防火墙入站 8010（管理员执行 `New-NetFirewallRule -DisplayName "arm_web 8010" -Direction Inbound -LocalPort 8010 -Protocol TCP -Action Allow`），并确认手机与电脑同一网段、服务端监听 `0.0.0.0`。
- 手机/模拟器都装 APK 后：连接 → 使能 → 进笛卡尔 → 按方向键观察末端与 3D 视窗同步。

---

## 九、风险与坑（按严重度）

1. **混合内容拦截**：3D 页面必须用 `https://appassets.androidplatform.net` 托管，且**不要**让 JS 自己去 fetch 服务端 http；关节角一律由 Kotlin 推入。
2. **「推不动」没有报错回包**：`cart_jog` 被门禁拒绝时服务端只写日志，App 必须靠日志流 + `cart_mode` 被打回 false 来解释，否则用户只会觉得 App 坏了。
3. **WebGL2 可用性**：three r160 需 WebGL2，模拟器/老机型常不可用 → 必须做简化几何兜底，并以真机验收为准。
4. **31MB STL 首帧**：解析慢、内存峰值高 → 抽稀 + 加载遮罩 + 只在视窗可见时装配。
5. **20Hz 全量 state 的流量与耗电**：含 40 条日志约 60KB/s（≈216MB/h）→ `conflate()` 丢旧帧、只映射 UI 需要的字段、页面不可见时停掉 20Hz 与 MJPEG。
6. **MJPEG 超时**：必须用 `readTimeout(0)/callTimeout(0)` 的独立 client，否则几分钟后必然断流；每帧 `recycle()` 旧 Bitmap 防 OOM；`DisposableEffect` 里 `call.cancel()`。
7. **两套配置互不干扰**：`HomeScreen.kt` 首次启动会因 `ApiConfig` 为空弹出 DashScope 的设置弹窗——新页面**绝不能**复用该判据，`ArmConfig` 独立。
8. **导航与 WebView 泄漏**：进出 3D 页要 `DisposableEffect { webView.destroy() }`，返回统一回 `home`，避免返回栈堆叠。
9. **急停的链路依赖**：WS 断线时 `estop` 发不出去 → must 显式提示「以物理断电为准」并置灰按钮。

---

## 十、明确不做（本次范围外）

- 不改 `arm_web/static/*`（网页一行不动）；不新增服务端网页资源。
- App 里不做关节模式、不做手柄/游戏手柄控制。
- 不实现蓝牙（只留 `ArmTransport` 接口与 `BleArmTransport` 占位）；不做公网 IP 的鉴权（服务端目前无 token，暴露公网前需另行设计）。
- 不引入 CameraX 之外的新相机方案、不引入除 `androidx.webkit` 外的新依赖。

---

## 十一、变更记录

### 2026-09-29 — v1.0.2（versionCode 7）离线预览

**需求**：没联网也想先进去看控制台长什么样；等真要操作时再提醒去联网。

**实现（3 个文件）**：
- `MainActivity.kt`：路由 `arm_main` → `arm_main?preview={preview}`（`NavType.BoolType`，`defaultValue=false`）。
  连上服务端走 `preview=false`；首页点「跳过」走 `preview=true`。
- `ui/WelcomeScreen.kt`：底部加 `TextButton("跳过，先看控制台")` + 一句说明。
- `ui/arm/ArmMainScreen.kt`：新增 `preview: Boolean = false`；`previewOffline = preview && !linkOnline`。

**离线预览的语义（设计约束，别改坏）**：
- **只拦「会真的驱动机械臂」的动作**：使能 / 失能 / 急停 / 方向盘 / 语音输入。
  被拦时统一弹 `AlertDialog`（「需要先连接服务端」→「返回首页连接」/「继续预览」）。
- 被拦的按钮**保持可点**（`enabled = offlinePreview || …`），否则用户点了没反应、
  会以为 App 坏了；方向盘上额外盖一层透明 `clickable` 拦截层，把按下动作转成提示。
- **不拦**：3D 仿真（本地 assets，离线可用）、设置、工具栏浏览。
- 一旦通道变 ONLINE，`previewOffline` 自动变 false，无需重进页面，控制立即恢复。

**验收**：`assembleDebug` 通过，APK 元数据 `com.robotx.app versionCode=7 versionName=1.0.2`、
应用名「机械臂小助手」。产物副本 `F:\vibe_coding\robot_x\dist\机械臂小助手_v1.0.2.apk`
（22,904,155 B），已通过电脑版微信发到「文件传输助手」。

### 2026-09-29 — v1.0.3（versionCode 8）全屏 / 控制台瘦身 / 语音播报

**需求（4 条）**：① 首页图文垂直居中；② 进 App 默认全屏；③ 控制栏文字缩小、方向轮盘可触控、
右侧加高度滑条、删文字按键；④ 语音播报（语音回复 / 电机过温 / 急停）。

**改动文件（7 个）**：
- `MainActivity.kt`：新增 `ImmersiveFullScreen()` composable，`WindowCompat.getInsetsController().hide(systemBars())`；
  并在 `ON_RESUME` 重新隐藏（切回前台 / 解锁后系统会把栏放回来）。
- `ui/WelcomeScreen.kt`：`Box(contentAlignment = Center)` 包住滚动 `Column`。
- `ui/arm/JoyPad.kt`：**删掉** `DirectionCross` / `DirectionKey` 四键十字；`HeightSlider` 新增。
- `ui/arm/ArmMainScreen.kt`：`ControlDeck` 全量重写 —— 一行图标条 + 9sp 状态行 + `Row{轮盘, 滑条}`；
  新增私有 `DeckIconButton`。
- `arm/VoiceManager.kt`（新建）：TTS 单例。
- `arm/ArmRepository.kt`：`estop()` 播报、`cartJog` 签名加 `ry`、`onTempAlarm` 播报。
- `arm/JoySender.kt` / `arm/ArmViewModel.kt`：`JoyJogEffect` 与 `cartJog` 透传 `ry`。
- `ui/arm/VoiceDialog.kt`：`startRecording()` 首行 `VoiceManager.stop()`；`LaunchedEffect(result)` 播报 `reply`。
- `RobotXApp.kt` / `AndroidManifest.xml`：`VoiceManager.init(this)`；`<queries>` 声明 `TTS_SERVICE`。

**设计约束（别改坏）**：
- **高度轴是 `ry`，不是 `hy`**。后端 `_cart_tick` L1694 `dp.z = -ry * scale`，
  即 **`ry:+1` = 下降、`ry:-1` = 上升**；网页版右摇杆「末端升降」走的也是这一路。
  所以滑条**不需要任何后端改动**。
- **滑条松手必须归零**：`cart_jog` 是增量式的，`ry` 不为 0 服务端就每帧继续走，
  会一路顶到工作空间边界。做成「按住才动」与轮盘语义一致。
- **滑条用 `awaitEachGesture` + `awaitFirstDown`，不是 `detectDragGestures`** ——
  后者要越过触摸阈值才回调 `onDragStart`，手感是「点了没反应」。
- **急停键不能因为「删文字按键」被弱化**：改成红色实心圆形图标且 44dp（其余 40dp）。
- **录音前必须 `VoiceManager.stop()`**：否则扬声器里的播报会被自己的麦克风收进去，
  ASR 会把「急停已触发」当成新指令。
- **TTS 是附加能力**：语音包缺失 / 引擎被禁时静默降级，绝不影响控制功能。

**取舍（需向用户说明）**：用户原话是「**点击**空白位置时再划出状态栏」，
实际实现为 `BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE`（**边缘划出**）。
原因：系统没有「点击唤出系统栏」的官方行为常量，强行做要自己拦截点击 + 手动 animation 显示，
会与轮盘 / 滑条的触摸抢事件。若用户坚持「点击」，后续再补。

**验收**：`assembleDebug` 通过（首次编译报 `BEHAVIOR_SHOW_TRANSIENT_SYSTEM_BARS_BY_SWIPE` 未解析，
正确常量名为 `BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE`，已修正）。
APK 元数据 `com.robotx.app versionCode=8 versionName=1.0.3`、应用名「机械臂小助手」、minSdk 26 / targetSdk 34。
产物 `F:\vibe_coding\robot_x\dist\机械臂小助手_v1.0.3.apk`（22,920,579 B）。

### 2026-09-29 — v1.0.4（versionCode 9）URDF 末端一体化（仿真只显示 6 个电机体）

**触发**：用户指出 App 仿真界面里 URDF 末端「电机多了两个」，并用手标编号图指明
**#6(`fifth_Link`)、#7(`a3_l6_motor`) 多余，#8(A3 夹爪总成) 取代 #6 的位置**；用户在 A/B 两案中选 **A**。

**A 案（保留第五轴关节）**
- 删 `fifth_Link` / `a3_l6_motor` link + `tip_mount_joint` / `a3_gripper_joint` 两个 fixed 关节；
- `fifth_joint` 的 child 由 `fifth_Link` 改为 `a3_gripper_jaw`，origin 改 `-0.001 0.013 0`（rpy `-1.5708 0 0`）；
- `a3_gripper_jaw` 惯量改为合并值（mass 0.707292）——见 `机械臂项目_信息汇总.md` §3.5.1；
- `joint_map`(ID1~ID5) / `TOOL_FRAME` / 第五轴 axis 与限位 **全部不变**。

**两份 URDF 同步**：`robot_x/app/src/main/assets/urdf/` 与 `arm_control/urdf/` 字节一致
（SHA256 `a5864a3a3a840bcf439268bbe74247969f023f761e718078372172ab99d66a3c`）。

**连带改动（后端）**
- `arm_control/teleop_cartesian.py`：`DEFAULT_WORKSPACE.r_min` 0.12 → **0.05**（末端变短后 q=0 位形
  工具点 r 由 0.279 缩到 0.069，旧 r_min 会拒绝进笛卡尔）；自检里「中性位姿」期望值改为 `(-0.001,-0.069,0.4269)`。

**验收**
- 渲染核对：末端只剩 6 个电机体；`a3_gripper_jaw` 世界 AABB 由 `y[-0.415,-0.311]` 变为 `y[-0.205,-0.101]`（＝原 `fifth_Link` 位置）。
- `teleop_cartesian --selftest` **0 失败**；`gravity --selftest` **0 失败**；`arm_web.run --selftest` **0 失败**。
- APK 元数据 `com.robotx.app versionCode=9 versionName=1.0.4`、应用名「机械臂小助手」。
产物 `F:\vibe_coding\robot_x\dist\机械臂小助手_v1.0.4.apk`。

> ⚠️ 需向用户说明：末端工具点在长轴上**内移 210 mm**，末端质量 1.0773 → 0.7073 kg，
> ID2/ID3 重力力矩下降、ID5 略增；**α / `joint_signs` 必须用实机重新辨识**。

### 2026-09-29 — v1.0.5（versionCode 10）末端修正：保留第五轴机体，删多余两个"电机"

**触发（推翻 v1.0.4 的 A 案）**：用户在手标编号图上最终确认 ——
**绿色 = #6 电机（`fifth_Link`）要保留；红色 = #7(`a3_l6_motor`) / #8(`a3_gripper_jaw`) 要删除；
但夹爪几何要保留**。即 v1.0.4 的"#8 取代 #6"被推翻。

**改了什么（两份 URDF 同步，13918 B）**
- **保留 `fifth_Link`**：`fifth_joint` 的 child / origin(`0 -0.036 0`) / axis / 限位**完全还原为原 URDF 定义**；
- 删 `a3_l6_motor`(#7) / `a3_gripper_jaw`(#8) 两个 link + `tip_mount_joint` / `a3_gripper_joint` 两个 fixed 关节；
- **夹爪 `jaw.stl` 并入 `fifth_Link`** 作为第二个 visual（沿 −Y 平移 0.106 m＝被删 EL05 圆柱长度，贴齐腕端，几何连续不悬空）；
- `fifth_Link` 惯量改为三者合并值（fifth_Link 0.37 + EL05 0.657292 + 夹爪 0.05 = **1.077292 kg**，并行轴定理），
  **末端总质量仍为 1.0773 kg**（EL05 只删网格、不删质量）；
- **新增隐藏 link `tool_tcp`**（`fifth_Link` 下 fixed，origin `-0.001 0.049 0`、rpy `-1.5708 0 0`）：
  无 mesh、无质量、渲染不可见，只为笛卡尔逆解提供工具坐标系。

**为什么必须加 `tool_tcp`（关键根因）**
- 直接用 `fifth_Link` 当 `TOOL_FRAME`：其原点落在第五轴转轴上且与第四轴轴线共面 →
  `teleop_cartesian` 的 5×5 任务雅可比**在零位降秩，σ_min = 0.000000** →
  被 `CART_SIGMA_STOP`(0.02) 门禁永远拒绝进笛卡尔 → `arm_web.run --selftest` **8 项失败**。
- `tool_tcp` 复刻 v1.0.4 所用工具点（原 `a3_gripper_jaw` 帧）位姿 → 零位 σ_min = **0.0690**（≥ 0.06），
  笛卡尔行为与 v1.0.4 **完全一致**。

**连带改动（后端）**
- `arm_control/teleop_cartesian.py`：`TOOL_FRAME` `"a3_gripper_jaw"` → **`"tool_tcp"`**；
  自检「中性位姿」期望值 `(-0.001, -0.069, 0.4269)`（与 v1.0.4 相同）。
- `DEFAULT_WORKSPACE.r_min` 维持 **0.05**；`joint_map` / 第五轴 axis 与限位 / `joint_signs` **全部不变**。

**验收**
- 渲染核对（`tip_view.py`）：`fifth_Link`（含 jaw）世界 y 由 `[-0.2050,-0.1005]` 变为 `[-0.3085,-0.1005]`，
  `a3_l6_motor` / `a3_gripper_jaw` 均已消失 → 末端只剩 **6 个电机体** ✓。
- **重力力矩与改动前逐位相同**（`q=0`：`+0.000 +0.940 +5.156 -0.004 +0.367`）→ 旧辨识不作废。
- `teleop_cartesian --selftest` / `gravity --selftest` / `arm_web.run --selftest` **全部 0 失败**。
- APK 元数据 `com.robotx.app versionCode=10 versionName=1.0.5`；包内 URDF 与后端**字节级一致**
  （SHA256 `03ef9b8a3fdd86ca5b5f3843c4701c9476d18bf482063e32d8492ccfe9497d47`）。

> ⚠️ 需向用户说明的两处设计取舍：① 合并惯量**保留末端全部真实质量 1.077292 kg**（含被删网格对应的 EL05 电机，
> 否则 ID3/ID5 重力前馈严重低估）；② **新增了一个无 mesh、无质量、渲染不可见的 `tool_tcp` 参考 link**，
> 它不显示任何机体，只为逆解提供工具坐标系（不加会让笛卡尔模式被门禁永久拒绝）。

### 2026-09-29 — v1.0.6（versionCode 11）修复 App 仿真 3D 视窗空白（URDF 注释非法 `--`）

**触发（用户报告）**：v1.0.5 装到手机后，**App 仿真界面看不到 URDF**（3D 视窗全白）。

**根因（已实证）**：v1.0.5 写 `tool_tcp` 说明注释时，把 `（arm_web --selftest 实测 8 项失败）`
写进了 XML 注释。**XML 规范禁止注释内容出现 `--`**，WebView 里 `DOMParser` 严格解析直接产生
`parsererror` → `assets/viewer/index.html` 抛 `URDF XML 解析失败` → 整个 URDF 加载不出来、视窗空白。

- 证据：本轮两份 URDF 的「注释内含 `--`」计数 = **1**（L430 的 `--selftest`）；
  对照 v1.0.3 / v1.0.4 的 APK 内 URDF 该计数均为 **0**。
- 为什么之前没暴露：Python 侧 `ElementTree` / pinocchio 对注释更宽容；`tip_view.py` 走硬编码链、
  根本不解析 XML；**只有浏览器的 `DOMParser` 会严格报错**。mesh 404 已排除（`fifth_Link.STL` /
  `jaw.stl` 均在 `assets/meshes/`）。
- 排查弯路记录：应优先用「XML 注释内是否含 `--`」这一条静态检查定位 WebView 里 URDF 加载失败，
  而不是先去怀疑 mesh 缺失（mesh 加载失败只 `console.warn` + `resolve(null)`，不会让整体失败）。

**改了什么**
- 两份 URDF（后端 + App assets）把 L430 的 `（arm_web --selftest 实测 8 项失败）`
  改为 `（arm_web 自检实测 8 项失败）`；**只动注释文字，模型一字未改**。
- 新体积 **13913 B**，SHA256 `57f96b37ac888bbb228d9253e1dffd6844cf2d979566d9fd77fe6e60ab5a50f7`（两份字节级一致）。
- 版本 `versionCode 10 → 11`、`versionName 1.0.5 → 1.0.6`。

**验收**
- 两份 URDF 均可被 `[xml]` 强类型解析通过：`links=7 joints=6`（含隐藏 `tool_tcp`），注释内 `--` 计数 = 0。
- pinocchio 载入正常：`nq=5 nv=5 njoints=6`、总质量 `5.963292 kg`、末帧含 `tool_tcp`。
- APK 元数据 `com.robotx.app versionCode=11 versionName=1.0.6`；包内 URDF 与后端字节级一致。

> ⚠️ **写进约束**：`URDF_armv001_a3tip.urdf` 的注释里**永远不要出现 ASCII `--`**（含 `--selftest` 这类
> 命令行串），否则 App 的 WebView 会因 `parsererror` 直接白屏。要用中文「自检」或半角间隔写。

### 2026-09-29 — v1.0.7（versionCode 12）断开键归位 / 双相机 ID / 关节卡顿 / 逆运动学解锁

**触发（用户报告 4 条）**
1. 断开连接的按键应放在首页「连接」下面（连接成功后同一位置切换成「断开连接」）；
2. 两个相机都没打开，检索到 ID 后固定打开；
3. 正运动学关节运动时**真机本体**的卡顿与震颤比之前劣化；
4. 逆运动学标定完成后是否解锁，且标定文件要与正运动学一致。

**根因与改法**

1. **断开键归位**（第 1 条）
   - `ArmMainScreen` 的 `ControlDeck` 删掉 `Icons.Filled.LinkOff` 图标与 `onDisconnect` 参数，
     控制台只剩 使能 / 失能 / 急停 / 工具 / 设置 五个（顺带缓解该行 7 个图标被 48dp 最小可点区顶满的压力）。
   - `WelcomeScreen` 第 3 步的按钮**按连接状态原位切换**：`link == ONLINE` → 「断开连接」
     （只调 `vm.disconnect()`，**不触发 `onConnected`**，所以点完留在本页）；否则 → 「连接 / 连接中…」+「取消」。
   - 从控制台按「返回」**不断开**，回首页即可看到同一位置的「断开连接」——这就是用户要的语义。

2. **两路相机 ID 固定下发**（第 2 条）
   - 根因：`ArmRepository.connect()` 里**写死 `put("camera", 0)` 且从不发 `camera2`**，服务端因此只开 wrist=0，
     global 永远不开；而 0 号在本机是「能打开、读不到帧」的假设备 → 表现为「两个相机都打不开」。
   - 本机 `enumerate_cameras(max_index=6, warmup=True)` 实测（耗时 45.5 s）：
     `#0 readable=false`（假设备）、`#1 readable=true`、`#4 readable=true`（NV12）。
   - 改法：`ArmConfig` 新增持久化字段 `camWrist` / `camGlobal`（prefs key `arm_cam_wrist` / `arm_cam_global`，
     钳制 `0..MAX_CAM_INDEX=9`），默认 **1 / 4**；首页第 2 步加两个数字输入框；连接时下发
     `camera = camWrist` 与 `camera2 = camGlobal`。**检索结果记下来固定用，不必每次重扫**。

3. **关节运动卡顿 / 震颤**（第 3 条，观察点＝真机本体）
   - 机制：App 以 **8 fps** 不停打 `/api/camera/snapshot`；命中「能开不能读」的 0 号假设备时，服务端每次
     都要走一遍**阻塞且疯狂重试的 MSMF 读取**（扫描时单个索引就耗约 40 s），与同进程的控制循环 / 事件循环
     争用 → 网页端下发的关节指令到达变慢、成串 → 真机运动发顿。默认标签就是「相机」（`ArmViewWindow`
     默认 `ViewTab.CAMERA`），所以只要 App 在控制台就一直在打。
     次要因素：`broadcast()` 串行 `await ws.send_text`，App 作为第二个 WS 客户端会加重这条路径。
   - 改法：
     a) 第 2 条已让相机指向**真正可读**的 1 / 4（根因消除）；
     b) `ArmCameraView` 抓不到图时**退避**：间隔 ×2，上限 2 s（点一下切相机时立即重置），
        不再以 8fps 猛打；同时把服务端 `camera.*.msg` 原文显示出来，
        底部标签补上 `#索引 宽×高`，便于一眼确认用的是哪一路、有没有真的开起来。
   - 验证抓手：服务端快照里的 `loop_hz`（`_update_loop_hz` 的实测值）在 App 连接前后不应掉档；
     App 侧 `ArmStateDto.loopHz` 已可读。

4. **逆运动学解锁 + 标定文件统一**（第 4 条）
   - 结论：**可以解锁**。`arm_control/sign_mapping.json` 存在，`load_mapping(..., require_solvable=True)`
     只对 `SIGN_CRITICAL = ID2/3/5` 门禁，三者 `solvable` 全为 true → 校验通过。
   - 真正卡住的是：服务端**只在 `mode=="hardware"` 且客户端传了 `mapping` 时才加载它**，而 App 的
     「映射文件路径」默认留空 → `_mapping` 退化成占位值 → `_cart_mapping_ok()` 不通过 → 进不了笛卡尔。
   - 改法（`arm_web/app.py`）：新增 `DEFAULT_MAPPING_FILE`（`Path(__file__).parent.parent/arm_control/sign_mapping.json`，
     用绝对路径解析，不依赖 cwd）；`connect()` 的 hardware 分支里，客户端**没给**路径就回退到它，
     **给了但不可用仍硬失败**（`return`）以保留显式意图。日志会写明是「客户端指定」还是「服务端默认」。
   - `_mapping` **同一份**还被 `_motor_to_q()` 用来算 3D 视窗的 `q = sign×(pos−m0)`，
     所以正/逆运动学天然用同一份标定——这一点明确满足用户第 4 条的后半句。

**验收（本轮实测）**
- `arm_web.run --selftest`：**0 失败**；`teleop_cartesian --selftest`：**0 失败**；`gravity --selftest`：**0 失败**。
- 回退路径实测：`DEFAULT_MAPPING_FILE` 解析到 `F:\vibe_coding\Python_Sample\arm_control\sign_mapping.json`，
  `is_file()=True`，`load_mapping(..., require_solvable=True)` 通过（sign/m0 覆盖 ID1~ID5）。
- APK：22,921,031 B，SHA256 `AE3C0EA8051D14C60DD204E3818BD18847F83E7B6E62EFE3C1D8EA759045A191`；
  `versionCode=12 versionName=1.0.7`，label `机械臂小助手`。
- 包内 `assets/urdf/URDF_armv001_a3tip.urdf` 13913 B，与后端**字节级一致**（SHA256
  `57f96b37ac888bbb228d9253e1dffd6844cf2d979566d9fd77fe6e60ab5a50f7`）；`revolute=5`，
  `[xml]` 强类型解析通过（`links=7 joints=6`）。
- 产物：`F:\vibe_coding\robot_x\dist\机械臂小助手_v1.0.7.apk`；服务端已用新代码重启（端口 8010）。

> ⚠️ **写进约束**：App 侧的相机设备号必须指向**能真正读到帧**的索引。只要把 8fps 的抓图轮询打到假设备上，
> 服务端的阻塞重试就会拖慢同进程的关节控制链路，真机运动立刻发顿。
> ⚠️ **上面 v1.0.7 里「#4 可读」的结论已于 v1.0.8 推翻**，以 v1.0.8 的判活结论为准（见下）。

### 2026-09-29 — v1.0.8（versionCode 13）相机「不开」开关 + 真机总线不通定论

**触发**
1. 深夜真机连不上：`RuntimeError: COM10 @ 921600 上 6 个电机全部无应答 —— 总线整体不通`；
2. 「失能点了电机也没反应」；
3. v1.0.7 把全局相机默认改成 4，实际拿到的是一张**假的静态占位图**（用户报「两个相机都没打开」由此而来）。

**排查链与定论（真机连接）**
- 服务端日志在报错**之前**已打印「重力映射已加载（客户端指定）」→ v1.0.7 的回退路径先跑通，
  失败在后面的 CAN 探测，**不是 v1.0.7 的软件回归**。
- 同一时刻日志里是 `仿真模式已连接（无硬件）`，之后 6 次「已失能」、随后「未连接，无法使能」
  → **「失能点了没反应」是因为当时连的是仿真模式**（本就没有真实电机），不是失能指令丢了。
- `arm_control/pose_survey_result.json` 显示今天 02:01 在 **同一 COM10 @ 921600** 成功枚举 ID1~6
  → 端口/波特率/参数本身没问题。
- 旧 COM10 上独立复现：端口能开、6 电机全静默、`_rx_buf` **零字节**、被动监听 5 s 零字节、
  8 个波特率 × 两种帧格式全零字节。但**裸写 `AT+AT` 收到 `4f 4b 0d 0a`（`OK\r\n`）**
  → **适配器活着、921600 正确、板子有电，问题在 CAN 侧或 USB 侧**。
- 用户更换 USB 口后端口变为 **COM12**，`python -m arm_control.transport --port COM12`：
  **适配器自检 ✅、6/6 电机有应答（run_mode=0）**。端到端 WS 验证 `mode=hardware connected=True`。
- **结论**：本次是 **USB 口/接触**导致的总线不通；排除了「换了另一根 CH340 适配器」的猜测（用户确认是同一根）。

**顺带修掉的两个真 bug（`arm_control/transport.py`）**
- `handshake()` 原来**恒返回 False**：回退分支看 `self._rx_buf.startswith(b"AT")`，但
  `_read_frame_locked` 已按 `\r\n` 把 `OK\r\n` 整段消费掉，`_rx_buf` 必为空 → 该分支永不命中。
  改为用新增的 `_rx_total` 字节计数判断「这轮到底有没有回话」。影响 `stage0_detect.py:353`。
- `python -m arm_control.transport` 此前是**空操作**（模块没有 `__main__`），而报错文案却在推荐它。
  已补 CLI：列串口 →（可选自动扫描）→ 开端口 → **`handshake()` 先判「适配器是否活着」** →
  逐 ID 只读探测 → 结论分三支：全通 / 适配器活但电机全静默（查 CAN 侧）/ 适配器也无应答（查电脑↔适配器）。

**相机（第 3 条）—— 判活标准改写**
- 旧标准 `enumerate_cameras(warmup=True)` 的 `readable=true` **只说明「能读到一帧」，不代表是活相机**。
- 新标准：**连续多帧内容是否变化**。实测（各 6 帧）：
  `#0` 能打开**读不到帧**、一次失败重试要 **39 s**；`#1` 6 帧各不相同（YUY2）→ **真腕部相机**；
  `#4` 6 帧**字节完全相同**（NV12，Windows「相机已关闭」蓝底图）→ **虚拟/占位设备**；
  `#2/#3/#5~7` 打不开。→ **本机当前只有 #1 一个真实相机，全局相机不在总线上**。
- 改法：`ArmConfig` 新增哨兵 **`CAM_OFF = -1`**（不打开该路），`DEFAULT_CAM_GLOBAL` 由 `4` 改为 `CAM_OFF`；
  两处钳制由 `0..MAX` 改为 `CAM_OFF..MAX`；首页第 2 步两个输入框**留空即 CAM_OFF**，
  `connect(...)` 不再 `?: DEFAULT_CAM_*` 而是 `?: ArmConfig.CAM_OFF`。
- `ArmRepository.connect()`：`camWrist/camGlobal >= 0` 才发 `camera` / `camera2` ——
  **不填就一个字段都不发**，服务端缺省即「不开这一路」，比塞一个假索引干净（旧版恒发 0 → 0 号是假设备）。
- 提示文案改为「留空 = 不打开该路；必须填活相机索引，本机只有 #1 是真的」。

**验收（本轮实测）**
- APK：22,921,027 B，SHA256 `A33F917952140F75F770DE891BC7899BB0797C2223EEEF6F92DD2C3C6A4BDF95`；
  `versionCode=13 versionName=1.0.8`，label `机械臂小助手`。
- 包内 `assets/urdf/URDF_armv001_a3tip.urdf` 13913 B，与后端**字节级一致**
  （SHA256 `57f96b37ac888bbb228d9253e1dffd6844cf2d979566d9fd77fe6e60ab5a50f7`）；`revolute=5`。
- `arm_control.selftest_offline`：**81/81 通过**（验证 `transport.py` 改动无回归）。
- 产物：`F:\vibe_coding\robot_x\dist\机械臂小助手_v1.0.8.apk`。

> ⚠️ **写进约束（真机）**：换 USB 口会让 COM 号变化，**App 首页第 1 步里的串口必须跟着改**
> （COM10 → 现在是 **COM12**），否则服务端开的是不存在的口。
> 排查真机链路固定用 `python -m arm_control.transport --port COM<N>`：它先判适配器死活，再判电机死活，
> 能一次分清「电脑↔适配器」和「适配器↔CAN 总线」两段。

### 2026-09-29 — 纯服务端修复：笛卡尔「所有按键都只向下运动」（无 App 改动，APK 仍 v1.0.8）

**用户报障（verbatim）**
> 「笛卡尔运动还是所有按键控制时只向下运动，感觉控制不对，是不是公式算错了存在其他bug等，检查定位」

**先排除的两件事（结论：公式没错、门禁没拦）**
1. 用黑匣子 `arm_web/logs/cart_bb_20260929_233531_exit_cart.json`（131 帧 / 21.92 s）离线复算：
   `CartesianSolver.fk` 逐帧与黑匣子 `p` **完全一致（0/131 不一致）**，`dq` 复算最大偏差 **1.4e-6**
   ⇒ 记录自洽、求解器确定性无问题。
2. 正向验证「按轴施加黑匣子 dq 后末端往哪走」：`ry=-1` → Δp.z **+0.0032 m（上升）**、
   `ly=-1` → 沿径向 **远离基座**、`lx=+1` → 切向。**方向全部正确**。
3. 全 131 帧 `ok=True`、`blocked=""`；每关节 `target` 始终在 `ARM_MOTOR_LIMITS` 内（越界 0 帧）；
   把每帧 `q` 送 `solver.limit_excess()` → **0/131 帧**越出 `ARM_SOFT_LIMITS`
   ⇒ 不是 workspace/singular 门禁，也不是软限位硬钳制在推。

**真因（一句话）**
`_cart_tick` 把关节目标写成「**实测角 + Δq**」（`m0 + sign×(q_实测 + Δq)`），
于是位置环看到的误差**只有 |Δq|**（每帧 ~0.005 rad，受 `max_joint_step`=0.02 封顶）
⇒ kp=30 最多给 **0.6 N·m**。而本臂非柔顺模式下**不挂重力前馈**
（`set_torque_provider(None)`，`gravity.attach()` 全项目没被调用），
在 `ARM_SOFT_LIMITS` 盒内扫 9⁵ 点得到的静态重力矩最大值为
**ID2 7.26 N·m（τ_g/kp = 0.242 rad）、ID3 3.10 N·m（0.103 rad）**（ID1/ID4/ID5 可忽略）。
差一个数量级 ⇒ 位置环**根本扶不住**，臂在重力下自由下坠，方向与推哪个键无关。

黑匣子实测佐证：整段 `max|target − 实测| = 0.0128 rad`（位置环上限 **0.32 N·m**），
而该位形 ID2 重力矩是 **6.7–7.0 N·m**；结果 ID2 掉 0.237 rad、ID3 掉 0.195 rad、
ID5 涨 1.082 rad（三者把末端拉低，z 单调 0.527 → 0.365，−16.2 cm，归因
ID2 −6.8 / ID5 −4.8 / ID3 −4.7 cm）。且**移动的正好是带重力负载的 ID2/ID3/ID5**，
ID1（竖直轴回转，τ_g≡0）只动 0.029 rad、ID4（工具自转，τ_g≈0.02 N·m）只动 0.035 rad
—— 这是「重力」而非「符号错」的signature。

**为什么关节模式没事**：`jog()` 写的是 `target = 上一个目标 + delta`（**累积**），
目标与实测可以拉开 `τ_g/kp ≈ 0.24 rad` 的**静态**偏差，位置环才有力矩把臂扶住；
笛卡尔模式每帧把目标重新锚回实测，这段偏差**永远建立不起来** → 零刚度 → 自由下坠。

**修法（与 `jog()` 同源）**
- `arm_web/app.py::_cart_tick`：目标改为 `target += sign × Δq`（累积式）；
- `arm_control/teleop_cartesian.py::_apply_dq` 同一个缺陷一并改（签名去掉已无用的 `q_actual`）；
- 新增**超前释放门禁** `CART_TARGET_LAG_MAX = 0.8` / `TARGET_LAG_MAX = 0.8`：
  `max|target − 实测| > 0.8 rad` ⇒ 判定「末端顶住了东西」，先把目标与限幅器基准对齐实测
  （`_align_targets`，把攒下的位置环误差释放掉）再继续，并出一条 2s 节流的 WARN。
  阈值依据：正常静态下垂最大 0.242 rad（ID2），0.8 rad 是它的 3 倍以上，正常操作绝不触发；
  而放任累积到限位窗口宽度（~3 rad）时 kp×3 ≈ 90 N·m 会持续打满（对应 2026-09-29 00:12 事故里
  ID3 顶到 60℃ 的机理）。
- 摇杆回中 → Δq≈0 → 目标不变 → 臂停住（不再蠕动）；漂下去之后不用干预，臂自己会被拉回目标。

**回归**
- `arm_web.run --selftest` 新增 ②g 两条：反馈**冻结**后连发两帧，第 2 帧目标必须再前进
  `sign×Δq`（锚回实测的写法两帧目标会完全相同）+ 正常 Δq 不误触超前释放。**0 失败**。
- `arm_control.teleop_cartesian --selftest`、`arm_control.gravity --selftest`、
  `arm_control.teleop --selftest`：全 **0 失败**。
- **服务端改动，App 无需重编**（现有 v1.0.8 APK 直接可用）；但**必须重启 `arm_web` 进程**
  才生效（`--reload` 会自动重载）。

**同轮顺带量化、尚未修的既有隐患（留档）**
- `ARM_SOFT_LIMITS`（URDF 空间）与 `ARM_MOTOR_LIMITS`（电机读数全行程）**基准不一致**：
  换算到 URDF 空间后，ID1 物理行程多出 +1.04 rad、ID2 多出 +0.79 rad、ID3 向下多出 0.74 rad，
  而 ID5 的物理行程（−1.634…+1.366）**两边都超出** `ARM_SOFT_LIMITS`（−1.20…+1.20）。
  一旦臂停在这些「物理内、URDF 外」的位形上，`step()` 末尾的软限位硬钳制会每帧给出
  与摇杆无关的 Δq（就是复盘清单里第 ⑥ 条那个机理）。本次 131 帧**没触发**（0/131 越界）。
- `sign_mapping.json` 的 `m0` 仍是**重力前馈辨识**的副产物（ID1/ID4 `solvable=false`），
  不是运动学零位标定 —— 逆解的 `fk/task_jacobian` 位形基准仍不可信，建议补 `homing` 标定。

### 2026-09-30 — v1.0.9（versionCode 14）仿真视窗：机械限位硬停止 / 关节分色 / 地面网格 / 双击复位

**用户需求（verbatim）**
> 「1. APP仿真界面的机械臂在零位时和 id1 电机发生干涉没做碰撞检查，都穿模了，实际位置两者接触后这里是硬限位停止；
> 2. 仿真界面机械臂不同关节换成不同颜色，同时显示地面网格，双击窗口空白处视角自动回到原始位置」

**改动位置**：只有 App 的 3D 视窗页面 `robot_x/app/src/main/assets/viewer/index.html`
（`arm_web/static/` 一行未动，约束保持），URDF / 网格 / 其它资产**均未改**。

**① 穿模根因（离线几何实测，非猜测）**
写了临时脚本（`arm311` + 自实现的 URDF 正运动学 + Möller–Trumbore 射线法点在内判定）
对 App assets 里的 7 个 STL 逐对做穿模统计，取实机当前位形
（`/api/state` 实测 `[q1..q5] = [0.033, 1.489, −1.061, 0.264, 5.809]`，即失能后臂靠自重停在
机械挡块上的位形）：

| 位形 | 结果 |
|---|---|
| **原样套用服务端 q（旧行为）** | **真穿模**：`fourth_Link` 有 **77 个顶点**落在 `first_Link` 内、`fifth_Link` 有 **64 个**、`second_Link` 与 `base_link/first_Link` 也互相侵入 ⇒ 就是看到的「臂转进底座（ID1 电机那一段）里」 |
| 把 q2/q3 钳到 URDF `<limit>` 后 | 只剩肘部装配固有的 **9/1 个顶点**重叠（CAD 里相邻连杆的配合面本来就互相嵌一点，属正常）⇒ **无真穿模** |
| `URDF 零位 q=0`（对照） | 也只有那 9/1 个固有重叠 ⇒ 零位本身没问题 |

**关键数字**：URDF 的 `second_joint` 限位是 `[−2.15, 1.26]`，实机 q2 = **1.489**（超上限 **0.23 rad**）；
`third_joint` 限位 `[−0.75, 2.38]`，实机 q3 = **−1.061**（超下限 **0.31 rad**）。
**根源**：`q = sign×(pos − m0)` 里的 `m0` 来自**重力前馈辨识**、不是运动学零位标定
（末端相机/线缆等未建模质量会给 m0 带来相位偏置），所以实机位形换算出来的 URDF 关节角会**系统性越出 CAD 限位**。
旧页面把服务端给的 q 原样套用（`setFromAxisAngle` 不做任何钳制），于是模型被转到 CAD 里不存在的姿态 ⇒ 穿模。

**② 修法（`viewer/index.html`）**
- `parseUrdf` 顺带读出每个 revolute 关节的 `<limit lower/upper>`（缺失/非法记 `null`）；
- `applyAngles`：先把角度 `wrapPi` 归到 ±π（ID5=5.809 ≡ −0.474，多圈读数必须归一），
  再**钳到机械限位**。越界即**停在接触位置** —— 这正是真机「碰到挡块就顶住不动」的硬限位行为；
  被钳的关节号写进底部提示：「已达机械限位：J2 J3」。
- **为什么用关节限位而不是三角面级实时碰撞检测**：URDF 的 `<limit>` 在 CAD 里**就是**两个零件
  接触的位置，用它做「硬停止」等价且零成本；而 10 Hz 的 WebView 里对 ~9400 面 × 两两连杆
  做实时 mesh-mesh 检测既拖帧率、又会因相邻连杆固有的 9 个顶点装配重叠而**误判卡死**。
  实测也确认：钳到限位后该位形**不再有真穿模**。

**③ 视觉三项**
- **按 link 分色**：`LINK_COLORS`（底座 `#5c6b7a` / 一轴 `#2e86de` / 二轴 `#f5a623` / 三轴 `#27ae60` /
  四轴 `#9b59b6` / 五轴 `#e74c3c`），不再用 URDF 里那套大片重复的青白色；URDF 没列的 link 回退到原色。
- **地面网格**：`GridHelper(1.2 m, 24 格)`；场景是 **Z 轴朝上**，而 GridHelper 默认铺在 XZ 平面，
  故 `rotation.x = π/2` 铺到 XY 平面，`z=0` 正好是底座底面。
- **双击空白处复位视角**：`fitCamera` 首帧取景结果记为 `camHome`；双击后 420 ms smoothstep
  把 `camera.position` 与 `controls.target` 一起插值回去。**用「两次快速 pointerup」判定而不是 `dblclick`**
  —— Android WebView 的 touch 序列不保证派发 `dblclick`，而鼠标双击同样是两次快速 pointerdown/up。

**④ 验证（真实浏览器，非仅静态检查）**
把 assets 复制到临时目录、给**副本**注入调试钩子（仓库资产不留任何测试代码），
用自写的静态服务器（Windows 下 `python -m http.server` 会把 `.js` 发成 `text/plain`，
ES module 会被浏览器拒绝；App 里走 `WebViewAssetLoader` 不受影响）起页面，浏览器实测 **6/6 PASS**：

```
PASS  页面就绪：ready:joints=5
PASS  每个 link 一种颜色且互不相同：{base_link:#5c6b7a, first_Link:#2e86de, second_Link:#f5a623,
      third_Link:#27ae60, fourth_Link:#9b59b6, fifth_Link:#e74c3c}
PASS  地面网格已加入场景
PASS  越界位形被钳到机械限位（应为 J2/J3）：[2,3]
PASS  视角已被移开（位移 0.689 m）
PASS  双击后视角回到原始位置（残差 0.0000 m）
```
截图确认：五段机体灰→蓝→橙→绿→紫→红、底座下方网格清晰可见。

**踩坑记录（下次省时间）**
- 浏览器会把「MIME 错误的那次模块响应」按 URL 缓存住，改服务器 MIME 后**同端口不生效**
  （访问日志里连 `three.module.js` 的请求都没有）→ 换端口才绕过。
- 临时验证副本用完即删；仓库内的 `viewer/index.html` 只有正式代码。

**仍未修（本轮量化，未获授权不动）**：`m0` 非运动学零位标定 ⇒ 3D 视窗显示的姿态与实机
仍有 **0.23 / 0.31 rad** 的系统偏差（本轮靠钳制把「穿模」挡住了，但姿态本身没校准）。
要彻底对齐需补 `homing` 运动学零位标定。

**⑤ 出包与校验（本轮实测）**
- 构建：`F:\vibe_coding\robot_x\build.ps1` → `BUILD SUCCESSFUL in 1m 23s`，`38 actionable tasks: 14 executed, 24 up-to-date`。
- `aapt2 dump badging` 实测：`package name='com.robotx.app' versionCode='14' versionName='1.0.9'`、
  `sdkVersion:'26' targetSdkVersion:'34'`、`application-label:'机械臂小助手'`、`launchable-activity: com.robotx.app.MainActivity`。
- 解包校验：APK 内 `assets/urdf/URDF_armv001_a3tip.urdf`（13913 B）SHA256
  = `57F96B37AC888BBB228D9253E1DFFD6844CF2D979566D9FD77FE6E60AB5A50F7`
  = 后端 `arm_control/urdf/URDF_armv001_a3tip.urdf` **字节级一致**；URDF 内 `type="revolute"` **5 个**。
- 包内 `assets/viewer/index.html`（13855 B）已含本轮全部标记：`LINK_COLORS`(L65)、`GridHelper`(L76)、
  `parseLimit`(L142)、`lo/hi`(L175-176)、`LINK_COLORS` 上色(L215)、`camHome`(L273/277)、`resetView`(L281/298)、
  复位插值(L318-322)。
- 产物归档：`F:\vibe_coding\robot_x\dist\机械臂小助手_v1.0.9.apk`（22923147 B / 21.86 MB），
  SHA256 `03C6CC24ECF4A33610FBB57F107F2A8C3276E873E4E68FE223E945314F90F4AC`（与构建输出同文件）。

> ⚠️ 另一件事需用户操作：**上一轮笛卡尔「所有按键只向下」的服务端修复**（`_cart_tick` 累积目标 +
> 超前释放门禁 `CART_TARGET_LAG_MAX / TARGET_LAG_MAX = 0.8`）**必须重启 `arm_web` 才生效**；
> 重启前请先 `disable`（当前 `/api/state` 为 `enabled=False`，可直接重启）。

### 2026-09-30 — v1.0.10（versionCode 15）修「轮盘左右相反」+ 修「上下滑块完全不动」

**用户需求（verbatim）**
> 「1. id1电机仿真运动和遥控器控制左右方向是反过来的，把遥控器的id1电机按键翻转过来；
> 2. 逆运动学可以工作了，但是app上的上下滑块按键不起作用，只有前后左右有反应，但是和预期也有些不一致，继续检查逻辑」

#### ① 任务 1 的落点（先排除误解）

App 全项目**只发 `cart_jog` 一种运动指令，不存在任何「ID1 关节按键」**
（`grep` 全仓 `MainActivity/ArmRepository/ArmMainScreen/*.kt` 无 `joint_jog` 之外针对 ID1 的发送点）；
`arm_control/gamepad.py` 只是 PS4 手柄读取器（pygame/SDL2），**不含 ID1 映射**，不是「遥控器」。
⇒ App 侧能控制 ID1 的**唯一入口就是方向轮盘的 `lx` 轴**，改点即 `JoyPad.axesOf` 的 lx 符号。

**改动**（`robot_x/.../ui/arm/JoyPad.kt` L261-263）：`lx = -n.x` → **`lx = +n.x`**
（屏幕右 → `lx:+1`）。KDoc 同步改写，并注明「`lx` 符号没有绝对对错，只由『和实机转向是否一致』决定，
以后再相反只需翻转这一个符号」。

#### ② 任务 2 的根因 —— 真机黑匣子铁证（本轮核心）

读当次黑匣子 `arm_web/logs/cart_bb_20260930_005012_exit_cart.json`（600 帧 ≈ 30 s）+ 实时 `/api/state`：

| 帧区间 | 现象 |
|---|---|
| idx 0 → 222 | 用户推前后左右，`r` 从 0.110 单调收到 **0.0483**（推「后」`ly=+0.92` 把末端推向基座），**全部 `ok=True` 正常** |
| idx 222 → 600 | `r=0.0483 < r_min=0.05` ⇒ 门禁①触发，**之后 379 帧（含 155 帧上下滑块 `ry` + 200+ 帧来回推）逐帧全拒**，`q` 冻结在 `{1:-0.379,2:0.193,3:0.436,4:0.207,5:5.867}` **一动不动**，`reason` 恒为「末端不在工作空间盒内」 |

- 统计：`ok` 帧 `r∈[0.0525,0.3057]`(n=221) vs 拒绝帧 `r∈[0.0475,0.0488]`(n=379)；
  **600 帧里「ok 且关节越软限位」= 0 帧** ⇒ 排除「软限位钳制」这个候选。
- ⇒ 用户看到的「上下滑块不起作用」= **门禁①的永久死锁**：拒绝恰恰剥夺了「离开坏区」的唯一手段
  （与代码里已修过两次的 σ 冻结同类）；「只有前后左右有反应」= 0.110→0.048 那段确实能动；
  「和预期不一致」= 推「后」会把末端一直推到基座并锁死。

**修法**
1. `teleop_cartesian.py`：`task_twist` / `step` 新增 `max_lin_step` 参数，把 `p_clamped − p_cur`
   的**整体长度**限幅（`app.py` 传 `scale`=每帧正常步长）。这样即使末端已在盒外，
   纠正量也只按**正常遥操作速度**执行，不会出现速度尖峰。**既有调用点全部向后兼容**
   （`grasp.py:577`、`run.py:1561`、`teleop_cartesian.py:1005/1285` 均未传该参数）。
2. `app.py`：新增 `CART_WORKSPACE_RECOVER = 0.05`；门禁① 由「一律整帧拒绝」改为
   「超出量 ≤ 50 mm → **带限幅回收**；> 50 mm → 仍整帧拒绝」。
   阈值依据：正常每帧步长 ≤ 6 mm ⇒「刚蹭出边界」必然 ≤ 6 mm；50 mm 以上只可能来自 sign/m0
   映射错，那时逆解方向本身就不可信，必须拒绝。
3. `app.py::cart_jog`：新增 `workspace_edge` 的 **2 s 节流**告警，让用户知道「已到边界外侧、正在收回」，
   且不刷屏。

**离线验证（在「冻死」位形上重放，非仅静态检查）**
位形 `{1:-0.379,2:0.193,3:0.436,4:0.207,5:5.867}`（`excess=0.00234 m`），6 个方向：

| 输入 | 结果 |
|---|---|
| 上（升）`ry=-1` | `ok=True`，`dz=+0.00137` ✓ 向上 |
| 下（降）`ry=+1` | `ok=True`，`dz=-0.00138` ✓ 向下 |
| 左 `lx=+1` | `ok=True`，`dq1=+0.00968` |
| 右 `lx=-1` | `ok=True`，`dq1=-0.01087` |
| 大越界（人为置 `z=1.20`, `excess=0.380 m`） | 仍 **REJECT** ✓ |

全部位移 1.16~1.90 mm **≤ scale(3 mm)**，且 `dr=+0.0011~+0.0019`（径向**外收**，正在回盒内）。
`py_compile` 两个 Python 文件通过。

#### ③ 任务 2 的第二个 bug —— 高度滑条极性反了

- 旧 `HeightSlider.toValue`：顶部 = **+1**，UI 标注「升」；
- 服务端 `dp.z = -ry*scale` 且 `JoySender`/`ArmRepository` 明确「`ry:+1` = 下降」；
- ⇒ **往上拖反而下降**。

**改动**（`JoyPad.kt`）：`toValue` → **`toRy`**，控件**直接输出服务端 `ry`**（顶部 = 升 = **负**、
底部 = 降 = 正、中位 = 0）；拇指绘制同步由 `mid - value*half` 改为 **`mid + value*half`**；
`ArmMainScreen` 的 `onLift = { lift = it }` 原样透传（本就正确，无需改）。

#### ④ 出包与校验（本轮实测）

- 构建：`F:\vibe_coding\robot_x\build.ps1` → `BUILD SUCCESSFUL in 1m 9s`。
- `aapt2 dump badging`：`package name='com.robotx.app' versionCode='15' versionName='1.0.10'`、
  `sdkVersion:'26' targetSdkVersion:'34'`、`application-label:'机械臂小助手'`、
  `launchable-activity: com.robotx.app.MainActivity`。
- 产物归档：`F:\vibe_coding\robot_x\dist\机械臂小助手_v1.0.10.apk`（22 923 159 B / 21.86 MB），
  SHA256 `98D6EB285BD8A11B8D0C5C8FEB8218AFCA21E377F099474099DF9F56084F9E3D`（与构建输出同文件）。
- ⚠️ **本轮的 App 修复也必须重启 `arm_web` 才生效**（门禁①在服务端）。

#### ⑤ 本轮发现、尚未修的第 3 个问题（阻塞「进入笛卡尔模式」）

实时 `/api/state`：`connected/enabled/running/compliant` 均 true，但 **`cart_mode=false`**，
`joints` 为 ID1 `q=-0.083`、**ID2 `q=1.488`**、**ID3 `q=-0.995`**、ID4 `q=0.028`、**ID5 `q=5.485`**。
`ARM_SOFT_LIMITS` 是 ID2(-2.05,**0.70**)、ID3(**-0.40**,1.90)、ID5(-1.20,1.20)
⇒ `limit_excess(q, 0.02) = {2:0.808, 3:0.615}`，日志反复出现
「拒绝进入笛卡尔模式：当前位姿在软限位盒外（ID2 越界 0.808、ID3 越界 0.678）」。

该位形下离线复算：`p=[0.0067,0.0808,0.1706]`、`r=0.081`、`z=0.171`、`excess=0`、
`σ_min=0.0220`（贴近 `CART_SIGMA_STOP=0.02`）；`ry=+1`（降）→ `dq2` 被 `step()` 末尾
**软限位方向性硬钳制**压成 0.0、`dz≈-0.00003`（几乎不动）；`ry=-1`（升）→ `dz=+0.00044`。

**根因**：`ARM_SOFT_LIMITS`（URDF 空间）对本臂**过紧**，且 `m0` 非运动学零位标定（同 v1.0.9 已量化）。
该表自述为「调试期保守初值，真机核实机械限位后应以实测为准」，其前提「零点已标定」未满足。

**候选修法（未实施，需真机核实）**
1. 用 `ARM_MOTOR_LIMITS` 经 sign/m0 换算成 q 空间表作为 solver 的 `soft_limits`
   （换算后 ID2 `q∈[-2.008, 1.492]`，本臂 `q2=1.488` 恰好贴住上界）—— 会波及重力前馈与 homing；
2. 重做 `homing` 运动学零位标定，重算 `m0`。

**其它现场告警（阻塞项）**：`电机温度报警：ID3 = 60.0℃`、`回零超时：最大偏差 1.583 rad`、
`使能失败：关节 [1] 无响应`。

> 用户侧提醒：App 首页第 2 步串口 `COM10` → **`COM12`**；服务重启后需在页面重新点「连接」。

**仍未修（本轮量化，未获授权不动）**：③⑤ 两节所述 `ARM_SOFT_LIMITS` / `m0` 问题。

### 2026-09-30 — 零位标定调查：反转结论与执行方案（承 v1.0.10 ⑤）

**反转**：v1.0.10 ⑤ 判「`m0` 有偏」，本轮**推翻**。`/api/state` 实测（臂失能靠自重停在挡块上）：
**ID2 `pos=-0.005`**（`ARM_MOTOR_LIMITS` ID2 上端 = `0.0`）、**ID3 `pos=3.243`**（ID3 下端 = `3.1`）
⇒ 与归档 §B5「用 m0 把实测机械限位映回 URDF：ID2 上限 +1.490」**独立复现一致**。
⇒ **`m0` 与物理挡块自洽，`ARM_MOTOR_LIMITS` 是物理行程的忠实记录。**

**真正的阻塞**：`ARM_SOFT_LIMITS`（ID2 上限 **0.70**）比物理行程换算值（ID2 上限 **+1.492**）
**窄得多** ⇒ 臂失能后停在挡块上就天然落在盒外 ⇒ `_cart_pose_gate` 永远拒进笛卡尔，
`step()` 末尾软限位方向性硬钳制又把 `dq2` 压成 0。

**为什么不能「顶挡块反推零位」**：物理行程 vs URDF `<limit>` —— ID2 3.5/3.41、ID4 3.5/3.6、
ID5 3.0/3.14 都近；但 **ID3 物理 3.1 vs URDF 2.3（差 0.8）**、ID1 5.5 vs 4.74（差 0.76）
⇒ **URDF 限位是保守 CAD 值、不是物理挡块**，不能当基准。

**用户确认实机每个关节有零位刻线/定位销** ⇒ 运动学零位标定可行。
**做法（只读，不写电机 Flash，只改 `sign_mapping.json` 的 `m0`）**：刻线对齐姿态即 **URDF q=0**，
而 `q = sign×(m−m0)` ⇒ **新 `m0_j` = 该姿态的电机连续读数 `m_j`**。
落盘前必须先看新旧 m0 差值（应为符号一致的小偏移；出现 ~1.5 rad 级怪值 ⇒ 刻线假设错，不落盘）。

**⚠️ 两条硬约束（执行前必读）**
1. **即使零位标定完美也不能直接进笛卡尔**：臂停在挡块上时标定后 q2≈1.26 **仍 > 0.70 软限位**
   ⇒ 必须先用**关节模式/回零**把臂移进软限位盒内，再进笛卡尔。
2. `homing.py::motor_targets` 用 `DEFAULT_JOINT_SIGNS`（占位全 +1）且**不减 m0**，按 `m=q` 解释；
   真机回零要沿用 `teleop.py::exit_home_targets` 的 `zero` 模式（目标 = `m0`），否则 ID2 偏 1.49 rad。

### 2026-10-08 — v1.0.11（versionCode 16）控制台科技感改版

**用户需求（verbatim）**
> 「按照当前App的ui界面设计风格来优化机械臂的app，让其更具有科技感，方向按键的优化是重点，语音输入按键移动到右侧」

**基准**：用户附了一张深色科幻风参考图（左：相机/仿真 tab + 3D 机械臂；右：发光圆环方向盘 + 升降滑条）。
参考图里出现的「黄色四向按键十字」在 v1.0.3 已被有意删除（见上），**本轮不复活四键十字**，
只把方向盘做成参考图那种**发光刻度环**；也不在盘面写「前/后/左/右」文字，避免与
服务端 `lx`/`ly` 命名冲突（轮盘只画四向箭头，纯 UI 指示「往这边推」）。

**改动文件（4 个）**

#### ① `ui/arm/JoyPad.kt` —— 整文件重写（本轮重点）

- **方向盘视觉：从「扁平圆 + 细十字线」升级为七层发光结构**
  1. 三层同心光晕描边：`radius = r*(1f-i*0.05f)`、`width = 15f-i*4f`、alpha `0.05/0.09/0.15 * a`（`a` 为亮度系数）
  2. `Brush.radialGradient(listOf(plate, plateDeep))` 金属盘面（原先纯色填充）
  3. **48 格刻度环**：每 6 格一根主刻度（`width=3f`、alpha `0.42f`），其余 `1.5f`/`0.20f`
  4. 主环 `r*0.90f` + 内环 `r*0.74f`
  5. 十字参考线
  6. 四向箭头（`0=上 1=右 2=下 3=左`），**按住时高亮离触摸点最近的那一向**
  7. 中心轴座 + 径向渐变球面摇杆帽（`Color.White.copy(alpha=0.30f)` 高光 + 按住时 `kr*1.9f` 光晕）

  亮度三档：`active -> 1f` / `enabled -> 0.78f` / `else -> 0.38f`。
  新增私有辅助 `DrawScope.drawArrowHead(base, dir, len, half, color)` 与 `nearestDir(n: Offset): Int`
  （后者 `return -1` 表示无方向；用 `atan2(n.y, n.x)/(PI/2)` 四舍五入到 4 象限再映射到箭头编号）。

- **交互：`detectDragGestures` → `awaitEachGesture` + `awaitFirstDown`**，新增 `var active by remember { mutableStateOf(false) }`。
  原因与本项目 v1.0.3 在 `HeightSlider` 上踩过的坑完全相同：`detectDragGestures` 要越过触摸阈值
  才回调 `onDragStart`，手感是「点了没反应」。改成按下即生效。

- `HeightSlider` **手势逻辑不动**（本就是 `awaitEachGesture`），仅补同风格光晕：
  轨道外发光 `0.10f * glow`、高亮段 `0.35f * glow`、中位刻度 `0.55f * glow`、拇指按住时外扩 6 px；
  新增 `var active` 与 `val glow = if (active) 1f else 0.7f`。

- `normalizeToUnit` / `axesOf` **一行未动** ⇒ **方向语义完全不变**（`lx = +n.x`、前 `ly:-1`、后 `ly:+1`、
  滑条顶部 = 升 = `ry` 负）。本轮是纯视觉 + 手感改动，**不涉及任何运动学语义**。

#### ② `ui/arm/ArmViewWindow.kt` —— 移出语音按钮

- 删除窗口底部整块 `Button(...) { Icon(Mic); Spacer; Text("语音输入") }`；
  签名去掉 `onVoiceClick: () -> Unit`；删掉随之无用的 import（`Spacer`/`size`/`width`/`Icons`/`Mic`/`Button`/`Icon`）。
- `Card` 加 HUD 描边：`border = BorderStroke(1.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.28f))`。
- 效果：**左侧画面窗口的纵向空间全部还给画面**（原先底部按钮占一条）。

#### ③ `ui/arm/ArmMainScreen.kt` —— 语音按钮落到右侧图标行

- `ArmViewWindow` 调用去掉 `onVoiceClick`；`ControlDeck` 调用新增
  `onVoice = { if (previewOffline) showNeedNet = true else showVoice = true }`。
- `ControlDeck` 签名新增 `onVoice: () -> Unit`（排在 `onEstop` 之后），新增 `val canVoice = offlinePreview || linkOnline`。
- `ControlDeck` 根 `Column` 外包一层 HUD 面板（与左窗同一套语言）：
  ```kotlin
  Surface(
      modifier = modifier,
      color = MaterialTheme.colorScheme.surface,
      shape = MaterialTheme.shapes.medium,
      border = BorderStroke(1.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.28f)),
  ) { Column(...) }
  ```
- 图标行新增麦克风按钮（**插在急停与工具之间**，即最右侧一排），用主色 `MaterialTheme.colorScheme.primary`
  与灰色工具图标区分：

  ```kotlin
  DeckIconButton(
      onClick = onVoice,
      enabled = canVoice,
      contentDescription = "语音输入",
      icon = Icons.Filled.Mic,
      tint = if (canVoice) MaterialTheme.colorScheme.primary else dim,
  )
  ```

- 图标行总数由「返回 + 6 个」构成（KDoc 已同步）。

#### ④ `ui/arm/ArmToolsPanel.kt` —— 1 行过期文案

- L426：`"主界面窗口下方的「语音输入」按钮可以直接录音识别；..."` → `"主界面右上角的麦克风图标可以直接录音识别；..."`

#### ⑤ `app/build.gradle.kts`

- `versionCode 15 → 16`、`versionName "1.0.10" → "1.0.11"`。

**设计约束（别改坏）**
- **离线预览语义不变**：语音仍属「会真的驱动机械臂」的动作，离线时点麦克风仍弹「需要先连接服务端」；
  被拦的按钮**保持可点**（`canVoice = offlinePreview || linkOnline`）。
- **轮盘不写「前/后/左/右」文字**，只画箭头 —— 名称与服务端 `lx`/`ly` 的对应关系只在代码里，UI 不暴露，避免歧义。
- **不复活四键十字**（v1.0.3 已删）。
- **`axesOf` / `toRy` 一行不动**：`lx` 符号仍只由「与实机转向是否一致」决定（2026-09-30 定为 `lx = +n.x`）。

**验收（本轮实测）**
- 构建：`F:\vibe_coding\robot_x\build.ps1` → `BUILD SUCCESSFUL in 1m 4s`（`38 actionable tasks: 38 up-to-date`），
  调用方 `$LASTEXITCODE = 0`。
- `aapt2 dump badging`：`package name='com.robotx.app' versionCode='16' versionName='1.0.11'`、
  `sdkVersion:'26' targetSdkVersion:'34'`、`application-label:'机械臂小助手'`、
  `launchable-activity: com.robotx.app.MainActivity`。
- 产物归档：`F:\vibe_coding\robot_x\dist\机械臂小助手_v1.0.11.apk`（22 923 159 B / 21.86 MB），
  SHA256 `BACB957DB132DDB7FE7F2DDB2F026620A89E8CC0BAC07C55D2342EF0D075031E`
  （与 v1.0.10 同字节数但哈希不同，已用哈希而非大小判定）。
- **本轮 App 侧完全不涉及服务端**，无需重启 `arm_web`。
- 交付：已通过电脑版微信（`Weixin.exe`）把 `机械臂小助手_v1.0.11.apk` 发给「文件传输助手」
  （沿用 2026-09-29 验证过的「资源管理器 Ctrl+C → 会话 Ctrl+V → 回车」流程）。
- 视觉与手感需真机确认：轮盘刻度环/光晕、"按下即生效"、语音麦克风图标位置。

### 2026-10-08 — v1.0.12（versionCode 17）深空 HUD 主题：修「背景纯白」+ 全套科技感重设计

**触发（用户原话）**：「调用UI设计的skills来进行app界面优化，当前背景为纯白色，要求要有科技感，
重新进行优化设计，语音输入按键放在方向按键的左上角」（按 UICraft skill 的
Inspect → baseline → 单一主参考 → 最小连贯改动 → Preview 后迭代 → 报告改动/已验证/未测项 工作流执行）。

**根因（背景纯白）**：`Theme.kt` 原为 `RobotXTheme(darkTheme = isSystemInDarkTheme())`，
手机处于亮色模式时整个 App 走 `LightColors`（`background = SurfaceLight(#F6F8FB)`、`surface = White`）→ 全屏白底。
反证：`assets/viewer/index.html` 本就是 `background:#12161c` / `scene.background = 0x12161c` 深色
—— 白底来自**主题**而非 WebView。

**改动文件（7 改 + 2 新建）**

① `ui/theme/Color.kt` — 整文件重写
- 删除旧双主题调色板 `BrandBlue` / `BrandBlueDark` / `BrandBlueLight` / `SurfaceLight` / `SurfaceDark` /
  `BubbleUser*` / `BubbleAi*`（grep 确认无其它引用），换成唯一一套「深空 HUD」token：
  `HudVoid #04070C`（四角最深处）/ `HudDeep #070E16`（页面底）/ `HudPanel #0C1620`（面板面）/
  `HudRaised #13212E` / `HudRaisedHi #1A2C3C` / `HudGrid #14304A` / `HudOutline #2A4A63` /
  `HudCyan #35E0FF`（荧光主色）/ `HudCyanDeep #0E4C60` / `HudText #D8E7F4` / `HudTextDim #7C93A8` /
  `HudAmber #FFC24B`（告警琥珀）/ `EnableGreen #2FD672` / `RecordingRed #FF4D5E`（急停红）。
- 口径：**荧光色只用在「活的」东西上**（在线 / 已使能 / 可操作），静态装饰只用低饱和的 `HudGrid` / `HudOutline`。

② `ui/theme/Theme.kt` — 整文件重写
- **删掉 `darkTheme` 参数**，签名变为 `RobotXTheme(content)` —— 让「只此一套深色」成为编译期事实，
  结构上不可能再跟随系统亮暗。
- `HudColors = darkColorScheme(...)` **显式铺满所有角色**，特别是 M3 的
  `surfaceContainerLowest/Low/default/High/Highest` 与 `surfaceDim` / `surfaceBright`
  （不铺会落回中性灰基线，切角面板会灰一块）。
- 根级加 `CompositionLocalProvider(LocalContentColor provides HudColors.onBackground)` 兜底。
- `SideEffect` 设 `window.statusBarColor = HudColors.background` + `isAppearanceLightStatusBars = false`。

③ `ui/theme/Hud.kt` — **新建**
- `Modifier.hudBackdrop()`：`drawBehind` 画径向渐变（`HudPanel → HudDeep → HudVoid`，
  中心 `(w*0.5, h*0.28)`、半径 `maxDimension*0.95`）+ 40dp 网格，每 5 格一条主线（alpha 0.55 / 1.5px vs 0.26 / 1px）。
- `Modifier.hudFrame(...)`：用 `drawWithContent` 先 `drawContent()` 再画 1dp 细描边 + 四角 2dp 切角短线。
  **必须用 `drawWithContent` 而非 `drawBehind`** —— 后者会被 `Surface` 自己的背景盖掉。
- 配套要求：用 `hudFrame` 的面板必须用直角 `RectangleShape`（圆角与直角标记会互相打架）。

④ `ui/arm/ArmMainScreen.kt`
- 根 `Box`：`.background(colorScheme.background)` → `.hudBackdrop()`。
- `ControlDeck` 外框：`Surface(border = BorderStroke(...) + shapes.medium)` → `Surface(modifier.hudFrame(), shape = RectangleShape)`。
- 图标行**移除麦克风键**（变 返回 + 荧光竖条 + 标题 + 使能 + 失能 + 急停 + 工具 + 设置）；
  标题前加主色竖条（3×13dp）+ 字距 1sp；状态行改 `FontFamily.Monospace`，超限时用 `HudAmber`。
- **新增私有 `VoiceKey`**：42dp 圆形荧光描边 + `Icons.Filled.Mic` + 下方 8sp「语音」小字，
  用 `Modifier.align(Alignment.TopStart)` 定位到轮盘**左上角**（对应用户第 4 条要求）。
- 删除文件末尾旧的私有 `private val EnableGreen = Color(0xFF2E9E4F)`，改用主题 token。

⑤ `ui/arm/ArmViewWindow.kt` — `Card + BorderStroke` → `Surface + hudFrame() + RectangleShape`；
`TabRow` 容器透明、指示器走 `primary`，Tab 文字 12sp / 字距 1sp。

⑥ `ui/arm/JoyPad.kt`
- 新增**最外一道硬边环**（`HudCyan` alpha 0.35、0.985r / 1.5px）—— 否则光晕与深色网格底糊在一起、
  可用范围看不出来；三层外圈光晕 alpha 由 `0.05/0.09/0.15` 提到 `0.06/0.11/0.19`。
- 四向箭头点亮时先铺一层柔光圆再画箭头。
- `HeightSlider` 轨道色 `surfaceVariant → surfaceContainerHighest`（前者与面板底几乎同色，滑条槽会整条看不见）。
- **`normalizeToUnit` / `axesOf` / `toRy` 一行未动** ⇒ 方向语义完全不变。

⑦ `ui/WelcomeScreen.kt` — 根 `Box` 换 `hudBackdrop()`；`StepCard` / `MethodTile` 由 `Card` 换
`Surface + hudFrame + RectangleShape`；`LinkOkColor = EnableGreen`、`LinkWaitColor = HudAmber` 替换硬编码色。

⑧ `ui/arm/ArmToolsPanel.kt` — 音频说明文案由「主界面右上角的麦克风图标…」改为
「主界面方向轮盘左上角的麦克风键可以直接录音识别」；告警 / 连接色改用 `HudAmber` / `EnableGreen`。

⑨ `app/build.gradle.kts` — `versionCode 16 → 17`、`versionName "1.0.11" → "1.0.12"`。

**设计取舍（需向用户说明）**
- **不复活参考图里的黄色四向按键十字**：v1.0.3 已因「比轮盘还宽、把方向盘挤没」被有意删除，
  本轮只把轮盘做成发光刻度环。
- **轮盘不写「前/后/左/右」文字**，只画箭头，避免与服务端 `lx` / `ly` 命名冲突。
- **强制深色是唯一可行方案**：青色荧光 `#35E0FF` 在浅底上对比度不足，压不住「科技感」。

**本轮踩到的坑（实测）**
- 深色底上欢迎页标题「机械臂小助手」几乎不可读。根因：**Material 3 只在 `Surface` 内部设置 `LocalContentColor`**，
  而 `WelcomeScreen` 的 `Column` 直接挂在根 `Box` 下，裸 `Text` 退回 `Color.Black`。
  修法是在主题根级加一次 `CompositionLocalProvider(LocalContentColor provides onBackground)`
  （结构性兜底，避免每个界面各记一次）。

**验收（本轮实测）**
- 构建：`& F:\vibe_coding\robot_x\build.ps1 *> build_last.log` → `BUILD SUCCESSFUL in 1m 14s`（首建）/
  `in 23s`（修 contentColor 后），调用方 `EXIT=0`。
- `aapt2 dump badging`：`package name='com.robotx.app' versionCode='17' versionName='1.0.12'`、
  `application-label:'机械臂小助手'`。
- 产物归档：`F:\vibe_coding\robot_x\dist\机械臂小助手_v1.0.12.apk`（22 950 153 B），
  SHA256 `138C9E7AFF81FC0CC7EF5B3B24E9E9540375BD56A329C6453942A1C56CD3CBDA`。
- 模拟器实测（AVD `Pixel_3a_API_34_extension_level_7_x86_64`，**`Night mode: no` 亮色模式
  —— 正是复现白底 bug 的条件**）：
  - 欢迎页：深空网格底、青色切角框、标题浅色可读、青色「跳过，先看控制台」。
    截图 `robot_x/screenshots/v1.0.12_welcome.png`。
  - 控制台（横屏）：两块面板均有切角框、荧光竖条标题、图标行（返回 / 使能绿 / 失能灰 / 急停红实心 /
    工具 / 设置）、琥珀等宽状态行、青色离线预览横幅、右侧升降滑条槽清晰可见、
    **麦克风键 +「语音」小字确实落在轮盘左上角且不压轮盘**。
    截图 `robot_x/screenshots/v1.0.12_control.png`。
- **未验证项（诚实记录）**：轮盘的「已使能」亮态（`a = 0.78f`）—— 离线预览下 `jogEnabled = false`，
  轮盘呈 `0.38f` 置灰态；亮态与灰态只差透明度，几何与色相一致。需真机或连上服务端复验。
- **本轮只改 App，不涉及服务端**，无需重启 `arm_web`。

**工具链注意事项（写进约束）**
- `build.ps1 ... | Select-Object -Last 40` 会被 **Gradle 守护进程继承的 stdout 句柄永久挂住**
  （job 永不结束、output.log 恒 0 字节）；正确姿势是 `& build.ps1 *> file` 直写文件。
- **不能用文件大小判定是否为新产物**（v1.0.11 与 v1.0.10 字节数完全相同，但 SHA256 不同）；
  用 `aapt2 dump badging` 看 `versionCode` / 或直接比 SHA256。

### 2026-10-09 — v1.0.13（versionCode 18）3D 视窗数据状态告警：修「没收到数据也照画软件零位」的误导

**背景（2026-10-09 实机误判的根因）**：电机使能后 App 3D 显示 URDF 软件零位、真机却停在
初始零位（折叠位）。排查 `UrdfView.kt` / 服务端 `_motor_to_q` / snapshot 链路**全部无 bug**
—— 真正的问题：**页面在收到 `setJoints` 之前所有关节停在初始姿态（全 0），渲染出来的恰是
URDF 软件零位**，而画面上没有任何「没数据」的提示 ⇒ 把「没数据」误读成「真机在软件零位」。

**改动（只动 `app/src/main/assets/viewer/index.html`）**
- 新增 `lastQAt`（最后一次收到**含有限数值**关节角的时刻，0 = 从未）+ `STALE_MS = 2000`
  （App 侧 10Hz 推、静止时本来就不推，阈值不能太小）。
- `dataStatus()` 三态：模型加载中 / **「未收到关节数据 —— 3D 停在 URDF 初始姿态，不代表真机」**
  / 「关节数据已停止 Ns —— 显示的不是真机姿态」；异常态 `#hint.warn` 琥珀色（`#ffc24b`）。
- `setJoints` 只有存在有限数值才刷新 `lastQAt` —— 服务端缺 sign/m0 映射时 q 发 null，
  那一帧必须判掉，否则会误报「数据正常」。
- `animate()` 循环内 4Hz `updateHint()` —— 否则「一直没收到数据」这条状态永远不上屏。
- `app/build.gradle.kts`：`versionCode 17 → 18`、`versionName "1.0.12" → "1.0.13"`。

**验收（本轮实测）**
- `node --check` 语法通过；构建 `BUILD SUCCESSFUL in 1m 25s`，`EXIT=0`。
- `aapt2 dump badging`：`versionCode='18' versionName='1.0.13'`。
- 包内 `assets/viewer/index.html`（16,228 B）确认含 `lastQAt` / 「未收到关节数据」/ `hint.warn`。
- 产物归档：`F:\vibe_coding\robot_x\dist\机械臂小助手_v1.0.13.apk`（22 940 687 B），
  SHA256 `6B8D9428A74D59FB9D0C940BAC71ED8FFC42C955C78D5F0720072A2B8888C5AC`。
- 已按长期规则投递微信「文件传输助手」。
- **未验证项（诚实记录）**：告警的实际显示效果需真机确认 —— 装上后不连服务端开 3D 视窗，
  应看到琥珀色「未收到关节数据」提示；连上后提示消失、3D 跟随真机姿态。