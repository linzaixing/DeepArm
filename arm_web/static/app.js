"use strict";

/* =========================================================================
 * 六轴机械臂 网页控制台 —— 前端逻辑（纯原生 JS，无框架/无依赖）
 * 后端：FastAPI，WebSocket /ws + REST /api/*
 * ========================================================================= */
(function () {
  "use strict";

  // ---------------------------------------------------------------- 工具
  const $ = (id) => document.getElementById(id);
  const fmt3 = (v) => (typeof v === "number" && isFinite(v) ? v.toFixed(3) : "--");
  const fmt1 = (v) => (typeof v === "number" && isFinite(v) ? v.toFixed(1) : "--");
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const num = (id) => parseFloat($(id).value);
  const nowTs = () => new Date().toLocaleTimeString("zh-CN", { hour12: false });

  // 手柄速度档（5 档，默认第 3 档 = 索引 2）
  const SPEED_LEVELS = [
    { name: "极慢", f: 0.10 },
    { name: "慢", f: 0.25 },
    { name: "中", f: 0.50 },
    { name: "快", f: 0.75 },
    { name: "最大", f: 1.00 },
  ];

  const GP_DEADZONE = 0.12;   // 摇杆死区
  const GP_SEND_INTERVAL = 50; // 手柄点动节流：20Hz
  // ---- RCM 定点旋转（2026-10-11）----
  // droll/dpitch 角速度上限（rad/s），与后端 `app.py::RCM_ANG_VEL` 一致，改了必须两边同步。
  const RCM_ANG_VEL = 1.0;
  // rcm_jog 发送节奏：30Hz（33ms/帧），与 App 端 JoyJogEffect 同节奏（含回中零帧）。
  const RCM_SEND_INTERVAL = 33;
  const RT_SEND_INTERVAL = 50; // 滑块「实时跟随」节流：20Hz
  const JOG_REPEAT_MS = 50;    // 点动按钮按住连发周期

  // ---------------------------------------------------------------- 全局状态
  const S = {
    ws: null,
    wsOpen: false,
    reconnectTimer: null,
    cfg: { max_vel: 0.5, max_step: 0.02, default_window: 0.6, default_kp: 30.0, default_kd: 1.0 },
    connected: false,
    mode: "sim",
    enabled: false,
    compliant: false,
    gravityTrimDragging: false,  // 用户正在拖「重力补偿微调」滑条（挡住状态回写）
    teaching: "idle",
    cameraAvailable: true,
    camHidden: false,
    realtimeFollow: false,
    jointRows: new Map(),   // id -> { id, refs }
    prevLoopCount: null,
    prevLoopTs: 0,
    hz: 0,
    lastStateTs: 0,     // 最近一次收到 state 的时刻（用于检测状态流停滞）
    lastState: null,    // 最近一帧 state（用于显示服务端推送计数）
    camKind: "wrist",   // 当前查看/视觉用的相机路：wrist（臂上）| global（全局）
    rxFrames: 0,        // 成功解析的帧数
    rxBad: 0,           // 解析失败的帧数（服务端发了非合法 JSON）
    seenErrors: new Set(),
    debugOn: false,
    aiRecorder: null,   // MediaRecorder（录音中）
    aiChunks: [],
    aiRecStart: 0,
    visionOn: false,        // 视觉检测轮询开关
    visionTimer: null,      // setTimeout 句柄（串行轮询，不用 setInterval）
    visionPicking: false,   // 取色模式：下一次点画面取该点颜色
    visionCustom: null,     // 取色得到的自定义 HSV 阈值 {h_min,...}
    gp: {
      enabled: false,
      connected: false,
      speedIdx: 2,          // 默认「中」档 0.50
      prevButtons: {},
      accum: new Map(),     // id -> 累积增量
      lastFlush: 0,
      lastTs: 0,
      cartMode: false,      // 当前是否笛卡尔（逆运动学）模式（以服务端快照为准）
      cartEntering: false,
      modeRequest: 0,
      modeSequence: 0,
      needsNeutral: false,
      lastCartTs: 0,        // 上一次笛卡尔下发时刻（算每帧 dt）
      bias: null,           // 摇杆轴静态偏置（启用时自动校准，ax() 里扣除）
      calib: null,          // 校准累积器 {n, sum[4]}；null=未在校准
      rcmMode: false,       // 当前是否定点旋转（RCM）模式（以服务端快照为准）
      lastRcmTs: 0,         // 上一次 rcm_jog 下发时刻（算每帧 dt）
    },
  };

  // ---------------------------------------------------------------- WebSocket
  function wsUrl() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    return proto + "://" + location.host + "/ws";
  }

  function connectWS() {
    if (S.reconnectTimer) { clearTimeout(S.reconnectTimer); S.reconnectTimer = null; }
    let ws;
    try { ws = new WebSocket(wsUrl()); } catch (e) { scheduleReconnect(); return; }
    S.ws = ws;

    ws.onopen = () => {
      S.wsOpen = true;
      setWsBadge(true);
      alertLog("info", "WebSocket 已连接");
      send({ type: "list_traj" });   // 连上后拉一次轨迹列表
    };
    ws.onclose = () => {
      S.wsOpen = false;
      S.gp.modeRequest = 0;
      S.gp.cartEntering = false;
      S.gp.needsNeutral = true;
      S.gp.accum.clear();
      updateGpMode();
      setWsBadge(false);
      alertLog("warn", "WebSocket 断开，2s 后自动重连…");
      scheduleReconnect();
    };
    ws.onerror = () => { /* 由 onclose 统一处理 */ };
    ws.onmessage = (ev) => {
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch (e) {
        // ⚠️ 浏览器 JSON.parse 比 Python 严格：JSON 规范不允许裸 Infinity/NaN。
        // 旧代码在这里直接 `return`，**静默丢弃整帧且不留任何痕迹** —— 服务端一旦发出
        // 非有限浮点（如未使能时 heartbeat_age=inf），界面就会永久冻结、按钮点不动、
        // 且控制台没有任何报错，远程时几乎无法排查（2026-09-23 实测确认）。
        S.rxBad++;
        if (S.rxBad <= 3 || S.rxBad % 100 === 0) {
          alertLog("error", "收到无法解析的状态帧（累计 " + S.rxBad + " 帧）：" +
                   String((e && e.message) || e) + " —— 界面状态可能停止更新");
        }
        return;
      }
      S.rxFrames++;
      if (msg.type === "state") { S.lastStateTs = performance.now(); S.lastState = msg; }
      debugRecord("rx", msg);
      handleMessage(msg);
    };
  }

  function scheduleReconnect() {
    if (S.reconnectTimer) return;
    S.reconnectTimer = setTimeout(() => { S.reconnectTimer = null; connectWS(); }, 2000);
  }

  function setWsBadge(on) {
    S.wsOpen = on;
    updateLinkBadge();
  }

  /**
   * 链路健康徽标：显示「距上一帧 state 的秒数」。
   *
   * 为什么必须有：旧徽标只说「已连接」，而 WebSocket 连着不等于状态在更新 ——
   * 远程操作者无法区分「臂没连（正常）」和「服务端推送已死/帧被丢弃（故障）」。
   * 现在停滞超 2.5s 会直接标红并提示，配合服务端 push 计数可定位到具体环节。
   */
  function updateLinkBadge() {
    const el = $("wsBadge");
    if (!S.wsOpen) {
      el.textContent = "链路: 重连中…";
      el.className = "badge badge-off";
      el.title = "WebSocket 未连上，2s 后自动重连";
      return;
    }
    const age = S.lastStateTs ? (performance.now() - S.lastStateTs) / 1000 : Infinity;
    const stale = !(age < 2.5);
    // ⚠️ 秒数用 2 位小数 + 附带累计帧号：状态流是 20Hz（真机 10Hz），
    // `toFixed(1)` 会恒显示 "0.0s"，看起来像「冻结」，实测时容易被误判为故障
    // （2026-09-23 浏览器实测：断开后帧号仍在涨，但秒数一直显示 0.0s）。
    // 帧号持续增长才是「链路在活」的无歧义证据。
    el.textContent = "链路: 已连接 · 状态 " +
      (isFinite(age) ? age.toFixed(2) + "s" : "--") + " · 帧 " + S.rxFrames +
      (stale ? " ⚠停滞" : "");
    el.className = "badge " + (stale ? "badge-off" : "badge-on");
    const p = (S.lastState && S.lastState.push) || null;
    el.title = "收到帧 " + S.rxFrames + "，解析失败 " + S.rxBad +
      (p ? "；服务端已推送 " + p.frames + " 帧，序列化失败 " + p.errors +
           "，推送循环异常 " + p.loop_errors : "；尚无服务端计数");
  }

  /** 发送 JSON；未连接时静默丢弃（避免抛错） */
  function send(obj) {
    if (!S.ws || S.ws.readyState !== WebSocket.OPEN) return false;
    try { S.ws.send(JSON.stringify(obj)); } catch (e) { return false; }
    debugRecord("tx", obj);
    return true;
  }

  // ---------------------------------------------------------------- 消息分发
  function handleMessage(msg) {
    switch (msg.type) {
      case "state": onState(msg); break;
      case "log": alertLog(msg.level || "info", msg.msg || ""); break;
      case "temp_alarm": onTempAlarm(msg); break;
      case "grasp_result": onGraspResult(msg); break;
      case "traj_list": renderTrajList(msg.files || []); break;
      case "teleop_mode_result":
        if (msg.request_id === S.gp.modeRequest) {
          S.gp.modeRequest = 0;
          setGpModes(msg);
        }
        break;
      case "camera": updateCamera(msg); break;
      case "ok": alertLog("info", (msg.action ? "[" + msg.action + "] " : "") + (msg.msg || "ok")); break;
      default: break;
    }
  }

  /**
   * 夹爪闭合抓取检测结果（服务端 `_monitor_gripper_grasp` 广播）。
   * 网页上做两件事：日志轻提示（不用翻日志就能看到结果）+ **语音播报** ——
   * 服务端 text 已是现成文案（「已夹到物体/未夹到物体」等），App 端同名事件
   * 走 TTS，网页此前漏了播报。
   * ⚠️ 浏览器策略：speechSynthesis 必须用户**先与页面交互过**才出声，未交互/
   *    不支持时静默失败（speak 内部 try/catch），绝不能影响控制。
   */
  function onGraspResult(msg) {
    if (msg.grasped === true) alertLog("info", msg.text || "夹爪闭合：已夹到物体");
    else if (msg.grasped === false) alertLog("warn", msg.text || "夹爪闭合：未夹到物体");
    else alertLog("warn", msg.text || "夹爪闭合：状态未知");
    speak(msg.text, 1.0);
  }

  // ---------------------------------------------------------------- 状态渲染
  /**
   * 状态帧渲染入口。
   *
   * ⚠️ 必须整体包 try：onState 跑在 `ws.onmessage` 里，任何一句抛错都会让**整个
   *    消息处理器**失效（后续帧照样进来、照样抛，界面停在上一帧且控制台之外看不到）。
   *    这正是「点了急停页面像崩了一样」最容易出现的形态：状态推到 `enabled=false`
   *    的那一帧触发异常 → 之后再也渲染不动。现在异常会写进告警面板并计数。
   */
  function onState(st) {
    try {
      onStateInner(st);
    } catch (e) {
      logJsError("状态渲染异常（界面可能停在上一帧）：" + ((e && e.message) || e));
    }
  }

  function onStateInner(st) {
    S.connected = !!st.connected;
    S.mode = st.mode || "sim";
    if (S.enabled !== !!st.enabled) S.gp.needsNeutral = true;
    S.enabled = !!st.enabled;
    S.stopState = st.stop_state || "idle";
    S.compliant = !!st.compliant;
    S.gp.cartEntering = !!st.cart_entering;
    setGpModes(st);
    S.teaching = st.teaching || "idle";
    // 运动权限持有者（服务端 `_motion_owner()` 派生，见 app.py「运动权限」块）。
    // 示教 / 回放 / 抓取 / 笛卡尔 / RCM / 柔顺 互斥；前端只用它提前置灰按钮，
    // 真正的裁决在服务端 `_take_motion` / `_require_no_owner`。
    S.motion = st.motion || "idle";

    // 顶部徽标
    const cb = $("connBadge");
    cb.textContent = S.connected ? "已连接" : "未连接";
    cb.className = "badge " + (S.connected ? "badge-on" : "badge-off");

    const mb = $("modeBadge");
    mb.textContent = "模式: " + (S.mode === "hardware" ? "真机" : "仿真");
    mb.className = "badge " + (S.mode === "hardware" ? "badge-hw" : "badge-sim");

    const eb = $("enableBadge");
    eb.textContent = S.stopState === "unconfirmed" ? "停止未确认" :
      S.stopState === "requested" ? "已请求失能" : S.enabled ? "已使能" : "未使能";
    eb.className = "badge " + (S.enabled ? "badge-on" : "badge-off");

    $("hbBadge").textContent = "心跳: " + fmt3(st.heartbeat_age) + " s";
    updateLoopHz(st.loop_count);

    renderJoints(st.joints || []);
    // 仿真窗口：关节角直接吃服务端快照的 joints[].q（URDF rad），与真机/仿真同步
    if (window.SimView && window.SimView.update) window.SimView.update(st.joints || [], !!st.connected, st.gripper);
    renderGripper(st.gripper || null);
    S.replaying = !!st.replaying;
    renderRec(st.rec || null);
    updateTeachGate();
    renderPlan(st.plan || null);
    updateErrors(st.errors || []);
    updateCamera(st.camera || null);
    updateTempBanner(st);

    // 柔顺模式开关以服务端为准（后端拒绝时会自动弹回）
    $("chkCompliant").checked = S.compliant;

    // 重力补偿微调滑条以服务端回显为准（连接/重连后不丢；用户正在拖动时不抢）
    if (typeof st.gravity_ratio === "number" && st.gravity_ratio > 0
        && !S.gravityTrimDragging) {
      const gt = $("gravityTrim");
      gt.value = st.gravity_ratio;
      $("gravityTrimVal").textContent = st.gravity_ratio.toFixed(2);
    }

    syncButtons();
  }

  // ---------------------------------------------------------------- 电机温度报警
  /** 与后端 `app.py::TEMP_ALARM_C` 一致；改了必须两边一起改 */
  const TEMP_ALARM_C = 60.0;

  /**
   * 温度报警**弹窗**（后端 `_check_temp_alarm` 推来的 `temp_alarm` 事件）。
   *
   * ⚠️ 刻意**不用 `alert()`**：`alert` 会阻塞 JS 主线程 —— 弹窗期间页面完全不刷新
   *    （状态看不见、按钮点不动），而温度报警恰恰是「还要继续盯着设备」的场景。
   *
   * ⚠️ 这张卡片是**纯提示层**：整层连卡片本身都是 `pointer-events: none`，
   *    **在几何上不可能挡住任何点击**（两轮真机实测：右上角版盖住过顶部急停、
   *    右下角版盖住过 ID3 点动按钮 —— 见 style.css 的说明）。现在它按需求改到
   *    **屏幕正中心**（遮挡面更大），所以这条约束只更重要，不能改成可点击。
   *    报警不会因为弹窗消失而消失：状态由上方那条**由实时温度算出来**的常驻横幅负责。
   *
   * 时序（需求）：**闪烁 5s** 后自动消失；两次弹窗之间**最短 20s**（冷却期内只更新
   * 横幅与日志，不重复弹）—— 温度报警是 IID 型事件，不按时间节流重复推。
   * 闪烁由 CSS（`.temp-modal-box` 的 `temp-blink` 动画）负责，这里只管 5s 后隐藏。
   */
  const TEMP_POPUP_MS = 5000;
  /** 两次弹窗之间的**最短间隔**（ms） */
  const TEMP_POPUP_MIN_INTERVAL_MS = 20000;
  let tempPopupTimer = null;
  let tempPopupLastAt = 0;
  /** 上一帧是否已经处于「有过热电机」状态（用于横幅的冷→热上升沿判据） */
  let tempBannerHot = false;

  /**
   * 显示温度报警弹窗（**后端事件与横幅上升沿共用这一个出口**）。
   *
   * ⚠️ 为什么不能只靠后端事件：`app.py::_check_temp_alarm` 是**边沿触发**的
   *    （只在「某电机刚越过阈值」时推一次），于是下面两种情况就只剩横幅、永不弹窗：
   *      1. 机械臂**失能**时过热 —— 旧版巡检被 `and self.enabled` 卡住，事件压根不推；
   *      2. 报警早已发生、页面才刚连上/刚刷新。
   *    真机 2026-09-29 实测正是这样：ID3 63℃ 只在日志和横幅里，弹窗从未出现。
   *    所以改成**两条路都通向这里**：
   *      * 后端 `temp_alarm` 事件（最快，带逐关节明细）；
   *      * 横幅的「冷 → 热」上升沿（每帧由实时温度算出，绝不丢）。
   *    20s 冷却在这里统一把关，两条路同时到达也只弹一次。
   */
  function showTempPopup(bodyText) {
    const box = $("tempModal");
    if (!box) return;
    const now = Date.now();
    // 最短 20s 间隔：冷却期内**只**刷横幅/日志，不重复弹（否则「每来一条报警就重弹」）
    if (now - tempPopupLastAt < TEMP_POPUP_MIN_INTERVAL_MS) return;
    tempPopupLastAt = now;
    const body = $("tempModalBody");
    if (body) body.textContent = bodyText;
    box.hidden = false;
    // 5s 后自动消失（闪烁由 CSS 的 temp-blink 负责，随 display:none 自然停止）
    if (tempPopupTimer) clearTimeout(tempPopupTimer);
    tempPopupTimer = setTimeout(function () {
      tempPopupTimer = null;
      box.hidden = true;
    }, TEMP_POPUP_MS);
  }

  function onTempAlarm(msg) {
    const text = msg.text || "电机温度超过阈值";
    alertLog(msg.level === "alarm" ? "warn" : "info", text);
    // 语音播报（2026-10-15 用户要求：温度报警此前只有弹窗+日志，漏了播报）。
    // 服务端同一时刻会通过手柄**长震**提醒 ⇒ 触觉与语音差不多同时到达。
    // （`_check_temp_alarm` 只会推 alarm，不会推「恢复」事件，所以这里不会误播恢复。）
    speak(text, 1.0);
    if (msg.level !== "alarm") return;
    const temps = msg.temps || {};
    // 关节名从最近一帧状态里取（后端 snap.joints[].name），不在前端硬编码一份
    const names = {};
    for (const j of (S.lastState && S.lastState.joints) || []) names[j.id] = j.name;
    const lines = (msg.ids || []).map(function (m) {
      return "  " + (names[m] || ("ID" + m)) + " = " + fmt1(temps[String(m)]) + " ℃";
    });
    showTempPopup(text + (lines.length ? "\n\n" + lines.join("\n") : ""));
  }

  /**
   * 温度报警**常驻横幅**：**由每一帧状态里的 temp 直接算出来**，而不是靠事件。
   *
   * 这样温度降回阈值以下就自己消失，不会因为丢了一条「恢复」事件而永远挂着；
   * 弹窗被关掉后它也仍然在，报警不会被「点掉了事」。
   */
  function updateTempBanner(st) {
    const el = $("tempBanner");
    if (!el) return;
    const hot = [];
    for (const j of st.joints || []) {
      if (typeof j.temp === "number" && isFinite(j.temp) && j.temp >= TEMP_ALARM_C) {
        hot.push((j.name || ("ID" + j.id)) + " " + fmt1(j.temp) + "℃");
      }
    }
    const g = st.gripper;
    if (g && typeof g.temp === "number" && isFinite(g.temp) && g.temp >= TEMP_ALARM_C) {
      hot.push((g.name || "ID6 夹爪") + " " + fmt1(g.temp) + "℃");
    }
    if (hot.length) {
      const t = $("tempBannerText");
      const text = "电机温度过高：" + hot.join("、")
        + "（阈值 " + TEMP_ALARM_C + "℃，已超过请降低负载或暂停使用）";
      if (t) t.textContent = text;
      el.hidden = false;
      // 「冷 → 热」上升沿补一次弹窗：这是**不依赖后端事件**的那条兜底路径，
      // 专门覆盖「失能时过热」「报警发生在前、页面刷新在后」两种情况
      // （详见 showTempPopup 的说明；20s 冷却在那里统一把关）。
      if (!tempBannerHot) showTempPopup(text);
    } else {
      el.hidden = true;
    }
    tempBannerHot = hot.length > 0;
  }

  /** 用 loop_count 变化量估算控制环频率 */
  function updateLoopHz(loopCount) {
    if (typeof loopCount === "number") {
      const t = performance.now();
      if (S.prevLoopCount === null) {
        S.prevLoopCount = loopCount;
        S.prevLoopTs = t;
      } else {
        const dt = (t - S.prevLoopTs) / 1000;
        if (dt > 0.05) {
          const hz = (loopCount - S.prevLoopCount) / dt;
          if (isFinite(hz) && hz >= 0) S.hz = S.hz ? S.hz * 0.7 + hz * 0.3 : hz;
          S.prevLoopCount = loopCount;
          S.prevLoopTs = t;
        }
      }
    }
    $("hzBadge").textContent = "控制环: " + (S.hz ? S.hz.toFixed(1) : "--") + " Hz";
  }

  function tagEl(cls, text) {
    const s = document.createElement("span");
    s.className = "tag " + cls;
    s.textContent = text;
    return s;
  }

  // ---- 关节 ----
  function renderJoints(joints) {
    const list = $("jointList");
    if (!joints.length) {
      // ⚠️ 必须清空：旧代码这里直接 `return`，于是断开连接（joints 为空）后表格
      // 仍显示上一帧的实测/目标/误差，远程操作者**无法分辨数据是活的还是已冻结**，
      // 会误以为「能看到状态」而实际看的是陈旧值（2026-09-23 审查发现）。
      list.innerHTML = '<div class="empty-hint">等待机械臂状态…（连接后自动加载关节）</div>';
      S.jointRows.clear();
      return;
    }
    const hint = list.querySelector(".empty-hint");
    if (hint) hint.remove();
    for (const j of joints) {
      const row = ensureJointRow(j);
      if (!row.refs.root.parentNode) list.appendChild(row.refs.root);
      updateJointRow(row, j);
    }
  }

  function ensureJointRow(j) {
    let row = S.jointRows.get(j.id);
    if (row) return row;

    const root = document.createElement("div");
    root.className = "joint-row";
    root.tabIndex = 0; // 支持键盘方向键点动
    root.innerHTML =
      '<div class="joint-head">' +
        '<span class="joint-name"></span>' +
        '<span class="joint-range"></span>' +
      '</div>' +
      '<div class="joint-metrics">' +
        '<div class="metric"><span>实测</span><b class="m-pos">--</b></div>' +
        '<div class="metric"><span>目标</span><b class="m-tgt">--</b></div>' +
        '<div class="metric"><span>误差</span><b class="m-err">--</b></div>' +
        '<div class="metric"><span>速度</span><b class="m-vel">--</b></div>' +
        '<div class="metric"><span>力矩</span><b class="m-tau">--</b></div>' +
        '<div class="metric"><span>温度</span><b class="m-temp">--</b></div>' +
      '</div>' +
      '<div class="joint-ctrl">' +
        '<input class="j-slider" type="range" step="0.005" value="0" />' +
        '<div class="jog-btns">' +
          '<button class="btn btn-mini" type="button" data-delta="-0.05">-0.05</button>' +
          '<button class="btn btn-mini" type="button" data-delta="-0.01">-0.01</button>' +
          '<button class="btn btn-mini" type="button" data-delta="0.01">+0.01</button>' +
          '<button class="btn btn-mini" type="button" data-delta="0.05">+0.05</button>' +
        '</div>' +
      '</div>' +
      '<div class="joint-tags"></div>';

    const refs = {
      root,
      name: root.querySelector(".joint-name"),
      range: root.querySelector(".joint-range"),
      pos: root.querySelector(".m-pos"),
      tgt: root.querySelector(".m-tgt"),
      err: root.querySelector(".m-err"),
      vel: root.querySelector(".m-vel"),
      tau: root.querySelector(".m-tau"),
      temp: root.querySelector(".m-temp"),
      slider: root.querySelector(".j-slider"),
      tags: root.querySelector(".joint-tags"),
      dragging: false,
      lastRealtime: 0,
      jogTimer: null,
    };

    // 滑块：input 只更新本地显示；开启「实时跟随」时才节流下发
    refs.slider.addEventListener("input", () => {
      const v = parseFloat(refs.slider.value);
      refs.tgt.textContent = fmt3(v);
      if (!S.realtimeFollow) return;
      const t = performance.now();
      if (t - refs.lastRealtime >= RT_SEND_INTERVAL) {
        refs.lastRealtime = t;
        send({ type: "set_target", id: j.id, pos: v });
      }
    });
    // 滑块：松手（change）才发一次 set_target
    refs.slider.addEventListener("change", () => {
      refs.dragging = false;
      send({ type: "set_target", id: j.id, pos: parseFloat(refs.slider.value) });
    });
    refs.slider.addEventListener("pointerdown", () => { refs.dragging = true; });

    // 点动按钮：按住连发（每 50ms 一次）
    root.querySelectorAll(".jog-btns .btn").forEach((btn) => {
      const d = parseFloat(btn.dataset.delta);
      const start = (e) => {
        e.preventDefault();
        stopJog(refs);
        send({ type: "jog", id: j.id, delta: d });
        refs.jogTimer = setInterval(() => send({ type: "jog", id: j.id, delta: d }), JOG_REPEAT_MS);
      };
      btn.addEventListener("mousedown", start);
      btn.addEventListener("touchstart", start, { passive: false });
      btn.addEventListener("mouseup", () => stopJog(refs));
      btn.addEventListener("mouseleave", () => stopJog(refs));
      btn.addEventListener("touchend", () => stopJog(refs));
      btn.addEventListener("blur", () => stopJog(refs));
    });

    // 键盘方向键点动（行获得焦点后）
    root.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
        e.preventDefault();
        send({ type: "jog", id: j.id, delta: -0.01 });
      } else if (e.key === "ArrowRight" || e.key === "ArrowUp") {
        e.preventDefault();
        send({ type: "jog", id: j.id, delta: 0.01 });
      }
    });

    row = { id: j.id, refs };
    S.jointRows.set(j.id, row);
    return row;
  }

  function updateJointRow(row, j) {
    const r = row.refs;
    const lo = typeof j.lo === "number" ? j.lo : -3.14;
    const hi = typeof j.hi === "number" ? j.hi : 3.14;
    const tgt = typeof j.target === "number" ? j.target : j.pos;

    r.name.textContent = j.name || ("ID" + j.id);
    r.range.textContent = "[" + fmt3(lo) + ", " + fmt3(hi) + "]";
    r.pos.textContent = fmt3(j.pos);
    r.vel.textContent = fmt3(j.vel);
    r.tau.textContent = fmt3(j.torque);
    r.temp.textContent = fmt1(j.temp);
    r.tgt.textContent = fmt3(tgt);

    const err = (typeof j.pos === "number" ? j.pos : 0) - (typeof tgt === "number" ? tgt : 0);
    r.err.textContent = fmt3(err);
    r.err.classList.toggle("neg", Math.abs(err) > 0.05);

    // 软限位窗口
    r.slider.min = String(lo);
    r.slider.max = String(hi);
    // 拖动中或刚下发过实时跟随时不打断用户
    if (!r.dragging && performance.now() - r.lastRealtime > 250) {
      r.slider.value = String(clamp(typeof tgt === "number" ? tgt : (j.pos || 0), lo, hi));
    }

    // 告警 / 故障标签
    r.tags.innerHTML = "";
    (j.issues || []).forEach((t) => r.tags.appendChild(tagEl("tag-issue", "⚠ " + t)));
    (j.faults || []).forEach((t) => r.tags.appendChild(tagEl("tag-fault", "✖ " + t)));
    const hasFault = (j.faults || []).length > 0;
    const hasIssue = (j.issues || []).length > 0;
    r.root.classList.toggle("error", hasFault);
    r.root.classList.toggle("warn", !hasFault && hasIssue);
  }

  function stopJog(refs) {
    if (refs.jogTimer) { clearInterval(refs.jogTimer); refs.jogTimer = null; }
  }
  /** 停止所有点动按钮的连发（鼠标松开时用，不影响手柄） */
  function stopJogButtons() {
    S.jointRows.forEach((row) => stopJog(row.refs));
  }
  /** 彻底松开所有点动（按钮 + 手柄累积量） */
  function stopAllJog() {
    stopJogButtons();
    S.gp.accum.clear();
  }
  window.addEventListener("mouseup", stopJogButtons);
  window.addEventListener("blur", stopAllJog);
  window.addEventListener("pointerup", () => {
    S.jointRows.forEach((row) => { row.refs.dragging = false; });
  });

  // ---- 夹爪（ID6）：中栏「夹爪」卡片 + 右栏「手柄控制」卡片同步显示 ----
  function renderGripper(g) {
    // 手柄面板里也要能看到夹爪状态（手柄 L2/R2 驱动 ID6，开合时要看得到当前/目标）
    const gpEl = $("gpGrip");
    if (gpEl) gpEl.textContent = g ? (fmt3(g.pos) + " / " + fmt3(g.target)) : "-- / --";
    if (!g) return;
    $("gripPos").textContent = fmt3(g.pos);
    $("gripTarget").textContent = fmt3(g.target);
    // 温度 / 故障：与关节行同源字段，让「夹爪是不是也使能了」一眼可辨
    const gh = $("gripHealth");
    if (gh) {
      const t = g.temp != null ? fmt1(g.temp) + "℃" : "-";
      const faults = (g.faults || []).concat(g.issues || []);
      gh.textContent = t + " / " + (faults.length ? faults.join("; ") : "正常");
    }
    // 滑块量程跟随**当前实际限位**（仿真 ±window / 真机实测全行程），
    // 否则真机行程 0~1.7 时滑块还会放出 -1.5 这种必被限幅器钳掉的值。
    const gs = $("gripSlider");
    if (gs && typeof g.lo === "number" && typeof g.hi === "number" && g.lo < g.hi) {
      gs.min = g.lo; gs.max = g.hi;
    }
  }

  // ---- 示教状态 ----
  function renderRec(rec) {
    if (!rec) return;
    $("teachState").textContent = rec.state || "idle";
    $("teachN").textContent = rec.n != null ? rec.n : 0;
    $("teachDur").textContent = fmt1(rec.duration);
    $("teachNotes").textContent = rec.notes || "-";
  }

  // ---- 示教录制总开关（2026-09-28 用户要求：增加一个启用选项控制是否启动） ----
  /**
   * 为什么不直接让「开始记录」可用：点它会**立刻把机械臂切进柔顺拖拽示教**
   * （零刚度、可手拖），只想点动/调参时误触就是危险动作。所以默认**不勾选**，
   * 必须显式启用后录制的按钮才可点。
   *
   * ⚠️ 取消勾选时若正在录制，**先停止并保存**再禁用按钮：否则录制会在后台一直跑，
   *    而所有能停它的按钮都变灰了 —— 用户就被锁死了（这与「急停不弹确认」同一个思路：
   *    别让安全/收尾动作被 UI 状态挡住）。
   */
  const TEACH_REC_BTNS = ["btnRecStart", "btnRecPause", "btnRecResume",
                          "btnRecStop", "btnMark"];
  const TEACH_NOT_ENABLED_MSG = "示教录制未启用：请先勾选「启用示教录制」";

  function teachEnabled() {
    const el = $("chkTeachEnabled");
    return !!(el && el.checked);
  }

  //: 运动权限持有者的中文名（与服务端 `MOTION_NAMES` 一一对应）
  const MOTION_CN = {
    teach: "示教录制", replay: "回放/规划执行", grab: "视觉抓取",
    cart: "笛卡尔模式", rcm: "定点旋转", compliant: "柔顺模式", idle: "无",
  };

  function motionOwner() { return S.motion || "idle"; }

  /**
   * 录制按钮可用性 = 「已勾选启用」且「没有别的模块占着运动权限」。
   *
   * 后者是 2026-10-14 失控事故的对策：**同一批关节被两个模块同时下发 = 失控**
   * （回放线程在发目标、示教环又把 kp 压成 0，保存恢复 kp 的下一帧回放还在发点）。
   * 服务端 `_take_motion` 会拒绝这种组合，前端这里提前把按钮置灰，避免误触。
   *
   * ⚠️ `owner === "teach"` 时按钮**必须保持可用**：正在录制时「停止并保存」是唯一
   *    收尾出口，把它置灰就等于把用户锁死（与「取消勾选先停止再禁用」同一个思路）。
   *
   * 每帧从快照调用（`owner` 会随服务端状态变化），所以这里只算 DOM 状态、不做副作用
   * ——「取消勾选时先停止」挪到了 change 监听里。
   */
  function updateTeachGate() {
    const on = teachEnabled();
    const owner = motionOwner();
    const busy = on && owner !== "idle" && owner !== "teach";
    for (const id of TEACH_REC_BTNS) {
      const el = $(id);
      if (!el) continue;
      const canStop = id === "btnRecStop" && (S.teaching === "recording" || S.teaching === "paused");
      el.disabled = !canStop && (!on || busy || !S.enabled);
    }
    const hint = $("teachHint");
    if (hint) {
      hint.textContent = busy
        ? "运动权限被「" + (MOTION_CN[owner] || owner) + "」占用：请先停止它再示教"
        : "运动权限：" + (MOTION_CN[owner] || owner);
    }
  }

  /** 录制类指令的统一出口：未启用就不下发（按钮虽已禁用，这里再挡一层） */
  function sendRecord(action, label) {
    if (action !== "stop" && !teachEnabled()) {
      alertLog("warn", TEACH_NOT_ENABLED_MSG);
      return false;
    }
    return send({ type: "record", action, label });
  }

  // ---- 错误列表（服务端 errors 数组：只补「本页没见过」的那些） ----
  /**
   * 服务端每帧都重发 `_logs[-40:]`。旧实现用「数组 + shift(400)」去重：
   * 一旦会话里累计的日志超过 400 行，被 shift 掉的旧行（仍在服务端最近 40 行里）
   * 每帧都会被当成新行重新塞进告警面板 —— 20Hz × 最多 40 行 = 每秒数百个 DOM 节点，
   * 面板疯狂滚动、页面卡死（2026-09-23 复现：急停刷日志后尤其明显）。
   * 改用**只增不删**的 Set（服务端日志上限 200 行，Set 不会无界增长）。
   */
  function updateErrors(errors) {
    if (!(S.seenErrors instanceof Set)) S.seenErrors = new Set();
    for (const e of errors) {
      const key = String(e);
      if (S.seenErrors.has(key)) continue;
      S.seenErrors.add(key);
      alertLog("error", key);
    }
  }

  // ---- 相机（双路并列常显：左腕部 / 右全局）----
  const CAM_KINDS = ["wrist", "global"];

  /** 某一路的画面元素（腕部=左路；全局=右路） */
  function camImgEl(k) { return $(k === "global" ? "camImgGlobal" : "camImgWrist"); }
  function camPhEl(k) { return $(k === "global" ? "camPhGlobal" : "camPhWrist"); }
  function camPaneEl(k) { return $(k === "global" ? "camPaneGlobal" : "camPaneWrist"); }

  /** 当前「视觉检测 / 对准抓取 / 取色」用的那一路（wrist = 装在机械臂上；global = 全局视野） */
  function curCamKind() {
    return S.camKind === "global" ? "global" : "wrist";
  }

  /** 当前视觉用那一路的画面元素（叠加层换算、取色都按它算） */
  function activeCamImg() { return camImgEl(curCamKind()); }

  /**
   * 切换「视觉用哪一路」；相机卡片与语音卡片的两个下拉始终保持同步。
   *
   * ⚠️ 与旧版的关键差别：两路画面现在**始终并列常显**，切换不再重设 `img.src`
   *    —— 旧版靠重设 src 换路，等于强杀在途的长连接，控制台里那条
   *    `net::ERR_ABORTED /video.mjpg?cam=…` 就是它（MJPEG 永不结束，必然被取消一次）。
   *    现在只把检测叠加层移到对应画面上，并同步两个下拉。
   */
  function applyCamKind(kind, quiet) {
    const k = kind === "global" ? "global" : "wrist";
    S.camKind = k;
    if ($("camSelect").value !== k) $("camSelect").value = k;
    if ($("aiCamSelect").value !== k) $("aiCamSelect").value = k;
    // 叠加层只贴在视觉用的那一路 pane 里，否则框会画到另一路画面上
    camPaneEl(k).appendChild($("visionOverlay"));
    updateVisionOverlay(null);   // 换路后旧框的坐标不再属于当前画面，必须清掉
    if (!quiet) alertLog("info", "视觉用相机已切换到：" +
      (k === "global" ? "全局视野" : "腕部（臂上）"));
  }

  /** 两路各自显示 / 占位（两路互不影响：一路坏了不影响另一路画面） */
  function updateCamera(cam) {
    if (!cam) return;
    for (const k of CAM_KINDS) {
      // 后端把两路详情放在 wrist/global 子对象里；没有子对象时退回顶层（兼容旧后端）
      const info = cam[k] || (k === "wrist" ? cam : null);
      const ph = camPhEl(k), img = camImgEl(k);
      const ok = !!info && info.available !== false;
      if (ok) {
        ph.classList.add("hidden");
        img.classList.remove("hidden");
        ph.textContent = "";
        if (k === curCamKind()) S.cameraAvailable = true;
      } else {
        ph.classList.remove("hidden");
        img.classList.add("hidden");
        ph.textContent = placeholderText(k, info);
        if (k === curCamKind()) S.cameraAvailable = false;
      }
    }
  }

  /**
   * 占位文案：把「哪一路 + 索引 + 具体原因」都写出来。
   *
   * 否则用户只看到「无相机」，根本分不清是没配索引、被占用，还是干脆没插。
   */
  function placeholderText(k, info) {
    const label = (k === "global" ? "全局相机" : "腕部相机");
    const idx = (info && info.index !== null && info.index !== undefined)
      ? "（索引 " + info.index + "）" : "";
    const why = (info && info.msg) ? "：" + info.msg
      : "（在左侧「连接配置」填写该路索引后重新连接）";
    return label + "不可用" + idx + why;
  }

  // ---------------------------------------------------------------- 视觉检测（只显示、不动手）
  // ⚠️ 本段只调用只读端点 `/api/vision/detect`（服务端只读相机、只算像素），
  //    **不发送任何运动指令**。对准与抓取属于后续阶段，必须过独立的安全闸门。
  const VISION_POLL_MS = 100;   // 10Hz：够用，且不与 20Hz 的 MJPEG 抢相机
  const VISION_MIN_AREA = 200;  // 小于此面积当噪声（与后端默认一致）
  //: 颜色预设的中文名（检测统计与抓取确认弹窗共用，避免两处文案漂移）
  const VISION_LABELS = { red: "红色", orange: "橙色", yellow: "黄色",
                          green: "绿色", blue: "蓝色", custom: "自定义" };
  //: 对准完成后沿世界 −Z 下降多少米（与后端 `app.GRAB_DESCEND_M` 一致）
  const GRAB_DESCEND_M = 0.02;

  function visionSetHint(text, isErr) {
    const el = $("visionHint");
    if (!isErr) {
      el.textContent = text;
      return;
    }
    el.textContent = "";
    const span = document.createElement("span");
    span.className = "err";
    span.textContent = text;
    el.appendChild(span);
  }

  function visionPresetName() { return $("visionPreset").value; }

  /**
   * 组装检测查询串。
   *
   * ⚠️ 「自定义」必须显式传 `preset=`（空值）—— 后端 `preset` 的默认值是 `red`，
   *    而 `build_range` 是「preset 有值就优先」，传空才能让显式 HSV 数值生效。
   */
  function visionQuery() {
    const p = visionPresetName();
    if (p !== "custom") return "preset=" + encodeURIComponent(p);
    const c = S.visionCustom;
    if (!c) return null;          // 还没取过色 → 调用方提示
    return "preset=&h_min=" + c.h_min + "&h_max=" + c.h_max +
           "&s_min=" + c.s_min + "&s_max=" + c.s_max +
           "&v_min=" + c.v_min + "&v_max=" + c.v_max;
  }

  /** RGB(0-255) → OpenCV 口径 HSV：H 0..179、S 0..255、V 0..255 */
  function rgbToHsv(r, g, b) {
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
    let h = 0;
    if (d > 0) {
      if (mx === r) h = 60 * (((g - b) / d) % 6);
      else if (mx === g) h = 60 * ((b - r) / d + 2);
      else h = 60 * ((r - g) / d + 4);
    }
    if (h < 0) h += 360;
    return [Math.round(h / 2), Math.round((mx === 0 ? 0 : d / mx) * 255), mx];
  }

  /**
   * 把检测结果画到叠加层上。
   *
   * 用 `object-fit: cover` 的**同一变换**换算：按较大的边比例缩放、居中裁掉溢出，
   * 所以即使画面比例与卡片比例不同，框也会准确落在目标上（不能简单按 viewBox 拉伸）。
   */
  function updateVisionOverlay(d) {
    const svg = $("visionOverlay"), img = activeCamImg();
    if (!d || !d.ok || !d.found || !d.bbox) { svg.innerHTML = ""; return; }
    const W = img.naturalWidth || 640, H = img.naturalHeight || 480;
    const r = svg.getBoundingClientRect();
    if (!r.width || !r.height) { svg.innerHTML = ""; return; }   // 卡片被隐藏
    const s = Math.max(r.width / W, r.height / H);
    const ox = (r.width - W * s) / 2, oy = (r.height - H * s) / 2;
    const K = 1000;                                  // 与 viewBox 一致
    const nx = (px) => ((px * s + ox) / r.width * K).toFixed(1);
    const ny = (py) => ((py * s + oy) / r.height * K).toFixed(1);
    const [x, y, w, h] = d.bbox;
    const sw = ' stroke-width="2" vector-effect="non-scaling-stroke" fill="none"';
    svg.innerHTML =
      '<rect x="' + nx(x) + '" y="' + ny(y) + '" width="' + (nx(x + w) - nx(x)) +
        '" height="' + (ny(y + h) - ny(y)) + '" stroke="#22c55e"' + sw + ' />' +
      '<line x1="' + (Number(nx(d.cx)) - 12) + '" y1="' + ny(d.cy) +
        '" x2="' + (Number(nx(d.cx)) + 12) + '" y2="' + ny(d.cy) +
        '" stroke="#22d3ee" stroke-width="2" vector-effect="non-scaling-stroke" />' +
      '<line x1="' + nx(d.cx) + '" y1="' + (Number(ny(d.cy)) - 12) +
        '" x2="' + nx(d.cx) + '" y2="' + (Number(ny(d.cy)) + 12) +
        '" stroke="#22d3ee" stroke-width="2" vector-effect="non-scaling-stroke" />';
  }

  function renderVisionStats(d) {
    const label = VISION_LABELS[d.preset] || d.preset;
    if (d.found) {
      $("visionPos").textContent = "(" + Math.round(d.cx) + ", " + Math.round(d.cy) + ")";
      $("visionMetric").textContent = Math.round(d.area) + " px² / " + d.ms + " ms";
      visionSetHint("已框出「" + label + "」目标（" + d.cam + " 路）。检测只做「看见」，不驱动关节。");
    } else {
      $("visionPos").textContent = "未检出";
      $("visionMetric").textContent = d.ms + " ms";
      visionSetHint("当前帧没找到「" + label + "」目标：换个颜色预设，或把物体放进取景框。");
    }
  }

  /** 串行轮询（setTimeout 链，而非 setInterval：请求慢时不会叠加） */
  async function visionTick() {
    if (!S.visionOn) return;
    const t0 = performance.now();
    try {
      if (!S.connected) {
        visionSetHint("先「连接」机械臂 —— 相机是在连接时才打开的", true);
      } else {
        const q = visionQuery();
        if (q === null) {
          visionSetHint("「自定义」还没有取色：点「取色」，再点一下画面里的目标", true);
          updateVisionOverlay(null);
        } else {
          const resp = await fetch("/api/vision/detect?cam=" + curCamKind() +
                                   "&min_area=" + VISION_MIN_AREA + "&" + q);
          const d = await resp.json();
          if (!d.ok) {
            visionSetHint("检测不可用：" + (d.msg || ("HTTP " + resp.status)), true);
            updateVisionOverlay(null);
          } else {
            updateVisionOverlay(d);
            renderVisionStats(d);
          }
        }
      }
    } catch (e) {
      visionSetHint("检测请求失败：" + e, true);
    }
    if (S.visionOn) {
      S.visionTimer = setTimeout(visionTick,
        Math.max(0, VISION_POLL_MS - (performance.now() - t0)));
    }
  }

  function startVision() {
    stopVision();
    S.visionOn = true;
    $("chkVision").checked = true;
    visionTick();
    alertLog("info", "视觉检测已开启（只显示，不驱动关节）");
  }

  function stopVision() {
    S.visionOn = false;
    if (S.visionTimer) { clearTimeout(S.visionTimer); S.visionTimer = null; }
    setVisionPick(false);
    updateVisionOverlay(null);
    $("visionPos").textContent = "-";
    $("visionMetric").textContent = "-";
  }

  function setVisionPick(on) {
    S.visionPicking = !!on;
    $("visionOverlay").classList.toggle("picking", S.visionPicking);
    $("btnVisionPick").textContent = S.visionPicking ? "取消取色" : "取色";
  }

  /**
   * 取色：点画面的位置 → 像素坐标 → 从**新抓一帧**里读该点 RGB → 反推 HSV 阈值。
   *
   * 为什么重新抓一帧而不是直接读 `<img>`：`<img>` 无法按像素取值（画到 canvas 再读
   * 也行，但 MJPEG 的 `<img>` 在部分浏览器会被判为跨源污染）。`/api/camera/snapshot`
   * 是同源接口，稳定可靠。
   */
  async function pickColorAt(ev) {
    const svg = $("visionOverlay"), img = activeCamImg();
    const r = svg.getBoundingClientRect();
    const W = img.naturalWidth || 640, H = img.naturalHeight || 480;
    const s = Math.max(r.width / W, r.height / H);
    const ox = (r.width - W * s) / 2, oy = (r.height - H * s) / 2;
    const px = clamp(Math.round((ev.clientX - r.left - ox) / s), 0, W - 1);
    const py = clamp(Math.round((ev.clientY - r.top - oy) / s), 0, H - 1);
    try {
      const resp = await fetch("/api/camera/snapshot?cam=" + curCamKind());
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const bmp = await createImageBitmap(await resp.blob());
      const cv = document.createElement("canvas");
      cv.width = bmp.width; cv.height = bmp.height;
      const ctx = cv.getContext("2d");
      ctx.drawImage(bmp, 0, 0);
      const d = ctx.getImageData(clamp(px, 0, bmp.width - 1),
                                clamp(py, 0, bmp.height - 1), 1, 1).data;
      const hsv = rgbToHsv(d[0], d[1], d[2]);
      // 以取到的色为中心留 ±8（H 轴）的余量：单点取色太窄，光照一变就检不到。
      // ⚠️ S/V 下限要 **同时** 被采样值本身夹住（Math.min 那一层）：
      //    否则点到暗像素（V=15）时会写出 v_min=30 的区间 —— 连它自己都不匹配，
      //    用户只会看到「取了色却什么都检不到」，而原因完全看不出来。
      S.visionCustom = {
        h_min: Math.max(0, hsv[0] - 8), h_max: Math.min(179, hsv[0] + 8),
        s_min: Math.min(hsv[1], Math.max(30, Math.round(hsv[1] * 0.4))), s_max: 255,
        v_min: Math.min(hsv[2], Math.max(30, Math.round(hsv[2] * 0.4))), v_max: 255,
      };
      $("visionPreset").value = "custom";
      setVisionPick(false);
      const txt = "已取色：RGB(" + d[0] + "," + d[1] + "," + d[2] + ") → HSV H" +
        hsv[0] + " S" + hsv[1] + " V" + hsv[2] + "，阈值已设为自定义。";
      visionSetHint(txt);
      // ⚠️ 必须同时写进告警面板：提示区会被 100ms 的轮询在下一拍覆盖掉，
      //    只写那里的结果是「用户根本没看到自己取到了什么颜色」（实测确认）。
      alertLog("info", txt);
    } catch (e) {
      setVisionPick(false);
      visionSetHint("取色失败：" + e, true);
    }
  }

  /**
   * 「对准并抓取」（P3）：视觉伺服 = 探针微动估雅可比 → 迭代对准 → 下降 → 合爪。
   *
   * ⚠️ 这是页面上**第二个会真的驱动关节**的动作（第一个是点动）。参数必须与
   *    「视觉检测」严格同源（同一路相机 + 同一套阈值）—— 否则用户按「画面里框住
   *    的那个目标」去点按钮，伺服却去追另一个颜色，是最危险的误解来源。
   * ⚠️ 必须先 `confirm()`：与「检测」按钮「只读」的性质完全不同。
   * ⚠️ 服务端一律返回 HTTP 200（成败由 `d.ok` 区分）：未使能 / 目标丢失 / 超时 /
   *    触软限位都是**业务结果**，不是接口错误。
   */
  async function visionGrab() {
    if (!S.connected) {
      visionSetHint("先「连接」机械臂 —— 抓取需要相机与关节都在线", true);
      return;
    }
    if (!S.enabled) {
      visionSetHint("先「使能」机械臂 —— 视觉伺服会真的驱动关节", true);
      return;
    }
    const q = visionQuery();
    if (q === null) {
      visionSetHint("「自定义」还没有取色：点「取色」，再点一下画面里的目标", true);
      return;
    }
    const cam = curCamKind();
    const preset = visionPresetName();
    const descend = $("chkGrabDescend").checked;
    if (!confirm("即将做视觉伺服抓取（会真的驱动关节）：\n" +
        "· 相机：" + (cam === "global" ? "全局视野" : "腕部（臂上）") + "\n" +
        "· 目标颜色：" + (VISION_LABELS[preset] || preset) + "\n" +
        "· " + (descend ? "对准后下降 " + GRAB_DESCEND_M + " m 并闭合夹爪"
                        : "只对准：不下降、不动夹爪") + "\n" +
        "对准前会先做探针微动（每个关节约 0.02 rad），全程可随时按「急停」。\n\n确认执行？")) {
      visionSetHint("已取消视觉抓取");
      return;
    }

    const body = {
      cam: cam,
      preset: (preset === "custom" ? "" : preset),
      min_area: VISION_MIN_AREA,
      descend_m: (descend ? GRAB_DESCEND_M : 0),
      close: descend,
    };
    if (preset === "custom") body.hsv = S.visionCustom;

    $("btnVisionGrab").disabled = true;
    visionSetHint("视觉抓取进行中：探针微动 → 估计雅可比 → 迭代对准" +
                  (descend ? " → 下降 → 合爪" : "") + "…（每轮误差/中止原因见告警面板）");
    try {
      const resp = await fetch("/api/vision/grab", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const d = await resp.json();
      const txt = d.ok
        ? "✔ 视觉对准完成：" + d.rounds + " 轮，残余 " + fmt1(d.err_px) + " px" +
          (d.descended_m ? "，下降 " + fmt3(d.descended_m) + " m" : "") +
          (d.close_commanded ? "，合爪指令已发出（夹爪状态未确认）" : "")
        : "✖ 视觉抓取未完成：" + (d.reason || ("HTTP " + resp.status));
      visionSetHint(txt, !d.ok);
      alertLog(d.ok ? "info" : "warn", txt);
    } catch (e) {
      visionSetHint("视觉抓取请求失败：" + e, true);
      alertLog("error", "视觉抓取请求失败：" + e);
    } finally {
      $("btnVisionGrab").disabled = false;
    }
  }

  // ---------------------------------------------------------------- 语音控制
  // 复用 `arm_control/voice.py` 的「ASR → 意图 JSON → 白名单校验 → 执行」管线；
  // 前端只负责录音（WAV 16k）、展示与播报，**不做任何意图判断**。
  const AI_KEY_STORE = "armWebQwenKey";
  //: 默认 DashScope API Key（用户自有本地工具，直接预填；**请勿外传/勿提交到公开仓库**）

  /** 同机可用的安全上下文地址（浏览器只在 https / localhost 下允许录音） */
  function localSecureUrl() {
    return "http://localhost:" + (location.port || "8010") + "/";
  }

  /**
   * 录音前置条件检查，返回「不可用原因」HTML（可用则返回空串）。
   *
   * ⚠️ 通过**局域网 IP**（如 172.23.64.1）打开的页面属非安全上下文，
   *    浏览器直接不暴露 `navigator.mediaDevices` → 录音无从谈起。
   *    所以这里不仅报错，还给出**可点击的本机 localhost 链接**（同机立即可用）。
   */
  function recordingBlockedReason() {
    if (!window.MediaRecorder || !navigator.mediaDevices) {
      return "当前浏览器不支持录音（页面需 https 或 localhost）"
           + "。若你是用局域网 IP 打开的，本机改用 "
           + "<a href=\"" + localSecureUrl() + "\">" + localSecureUrl() + "</a>。";
    }
    if (!window.isSecureContext) {
      return "当前页面不是安全上下文（" + location.origin + "），浏览器会禁用麦克风。"
           + "本机请改用 <a href=\"" + localSecureUrl() + "\">" + localSecureUrl() + "</a> 打开。";
    }
    return "";
  }

  function aiSetStatus(text) { $("aiStatus").textContent = text; }

  function aiLogLine(level, msg) {
    const el = $("aiLog");
    const line = document.createElement("div");
    line.className = "ai-log-line " + (level || "");
    line.textContent = nowTs() + "  " + msg;
    el.prepend(line);
    while (el.childNodes.length > 20) el.removeChild(el.lastChild);
  }

  /** 语音播报（浏览器 TTS；不支持/被拦截时静默跳过，不影响控制）。
   *  rate 可选：默认 1.15（AI 对话）；状态类播报（抓取结果等）传 1.0 更稳。 */
  function speak(text, rate) {
    const synth = window.speechSynthesis;
    if (!synth || !text) return;
    try {
      synth.cancel();          // 先清队列再播，防止多条结果排队连播
      synth.resume();
      const u = new SpeechSynthesisUtterance(String(text));
      u.lang = "zh-CN";
      u.rate = rate || 1.15;
      synth.speak(u);
    } catch (e) { /* 播报失败无所谓 */ }
  }

  /** 录音 blob → 16kHz 单声道 16bit WAV（DashScope ASR 要求的格式） */
  async function blobToWav16k(blob) {
    const buf = await blob.arrayBuffer();
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const decoded = await ctx.decodeAudioData(buf);
    ctx.close();
    const rate = 16000;
    const len = Math.max(1, Math.ceil(decoded.duration * rate));
    const offline = new OfflineAudioContext(1, len, rate);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start();
    const rendered = await offline.startRendering();
    const data = rendered.getChannelData(0);
    // Float32 → 16-bit PCM WAV
    const header = new ArrayBuffer(44);
    const v = new DataView(header);
    const w = (off, s) => v.setUint32(off, s, true);
    const ws = (off, s) => v.setUint16(off, s, true);
    const str = (off, s) => {
      for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i));
    };
    str(0, "RIFF"); w(4, 36 + data.length * 2); str(8, "WAVE");
    str(12, "fmt "); w(16, 16); ws(20, 1); ws(22, 1); w(24, rate);
    w(28, rate * 2); ws(32, 2); ws(34, 16);
    str(36, "data"); w(40, data.length * 2);
    const pcm = new Int16Array(data.length);
    for (let i = 0; i < data.length; i++) {
      const s = Math.max(-1, Math.min(1, data[i]));
      pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    const out = new Uint8Array(44 + pcm.length * 2);
    out.set(new Uint8Array(header), 0);
    out.set(new Uint8Array(pcm.buffer), 44);
    return out;
  }

  /** 分块转 base64（一次性 apply 大数组会爆栈） */
  function bytesToBase64(bytes) {
    let binary = "";
    const chunk = 32768;
    for (let i = 0; i < bytes.length; i += chunk) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    return btoa(binary);
  }

  /** 意图 → 一句话（展示用；未知字段原样打出来，便于排查模型输出） */
  function intentText(intent) {
    if (!intent) return "-";
    const a = intent.action || "?";
    if (a === "jog") return "jog ID" + intent.joint + " " + fmt3(intent.delta);
    if (a === "grip") return "grip " + (intent.dir || "?");
    if (a === "grab") return "grab「" + (intent.target || "?") + "」";
    if (a === "reject") return "reject：" + (intent.reason || "");
    return a;
  }

  /** 只读意图：执行它们不产生任何运动，不需要二次确认 */
  const VOICE_READONLY_ACTIONS = ["status", "reject"];

  /** POST /api/voice_command 并解析 JSON（带超时中止：请求挂住时按钮会一直禁用） */
  async function voicePost(body, timeoutMs) {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), timeoutMs);
    try {
      const r = await fetch("/api/voice_command", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: ctl.signal,
      });
      return await r.json();
    } finally {
      clearTimeout(timer);
    }
  }

  /** 最终结果 → 状态条 + 日志 + TTS（成功/失败/拒绝共用，避免三条分支文案漂移） */
  function renderVoiceResult(data, t0) {
    $("aiTranscript").textContent = data.transcript || "-";
    $("aiAction").textContent = intentText(data.intent);
    const tm = data.timings || {};
    const parts = [];
    if (tm.asr != null) parts.push("识别 " + tm.asr + "s");
    if (tm.chat != null) parts.push("解析 " + tm.chat + "s");
    parts.push("全程 " + ((performance.now() - t0) / 1000).toFixed(1) + "s");
    const ts = '⏱ ' + parts.join(" · ");
    const act = (data.intent && data.intent.action) || "?";

    if (!data.ok) {
      aiSetStatus(data.reply + ' · ' + ts);
      aiLogLine("error", data.reply);
      speak(data.reply);
      return;
    }
    if (act === "reject") {
      aiSetStatus('✖ 已拒绝 ' + (data.transcript || "-") + ' → ' + intentText(data.intent) +
                  ' · ' + data.reply + ' · ' + ts);
      aiLogLine("error", "「" + data.transcript + "」→ " + intentText(data.intent) +
                "：" + data.reply);
      speak(data.reply);
      return;
    }
    // executed=false 必须显眼：那是「听懂了但没动」（未使能/未就绪/纯查询）
    aiSetStatus(
      (data.executed ? '✔ 已提交 ' : '✖ 未执行 ') + (data.transcript || "-") + ' → ' +
      intentText(data.intent) + ' · ' + data.reply + ' · ' + ts);
    aiLogLine(data.executed ? "ok" : "warn",
              "「" + data.transcript + "」→ " + intentText(data.intent) + "：" + data.reply);
    speak(data.reply);
  }

  /**
   * 语音链路（两阶段确认）
   *
   * 先 `dry_run=true` 让服务端用 `DryVoiceController` 把意图翻译成
   * 「将执行：…」（**一步都不动**），拿到真实 `intent` 后再决定要不要真执行。
   *
   * 为什么必须先预览：链路上有两处会出错 —— ASR 会听错、LLM 会理解错，而
   * `grab` 是真的会动（探针 + 伺服 + 合爪），`jog/grip/home` 也会动。旧实现是在
   * **录音前**问一句「可能触发运动，确认发送？」，可那时用户还不知道模型听成了
   * 什么，等于让人签一张空白纸；现在改成对着**已解析的意图**确认。
   * 第二轮只提交一次性确认令牌，执行已确认的意图，不再调用模型。
   */
  async function sendVoice(audioB64) {
    const key = $("aiKey").value.trim();
    if (!key) {
      aiSetStatus('未填写语音服务凭据');
      speak("请先填写 API Key");
      return;
    }
    const cam = $("aiCamSelect").value;
    const t0 = performance.now();
    $("btnAiRec").disabled = true;
    try {
      aiSetStatus("识别并预览意图中…（这一步不会动机械臂）");
      const dry = await voicePost({ api_key: key, cam: cam, dry_run: true,
                                    audio_b64: audioB64 }, 30000);
      $("aiTranscript").textContent = dry.transcript || "-";
      $("aiAction").textContent = intentText(dry.intent);
      if (!dry.ok || !dry.confirmation) { renderVoiceResult(dry, t0); return; }
      const act = (dry.intent && dry.intent.action) || "?";
      if (!VOICE_READONLY_ACTIONS.includes(act) &&
          !confirm("识别结果：\n　" + (dry.transcript || "-") + "\n" +
                   "解析为：" + intentText(dry.intent) + "\n\n" + dry.reply + "\n\n确认执行？")) {
        aiSetStatus('✖ 已取消（未执行）：' + (dry.reply || ""));
        aiLogLine("warn", "用户取消执行：" + intentText(dry.intent));
        return;
      }
      aiSetStatus("执行中…");
      // 用 60s：抓取意图背后是完整的视觉伺服（自带 20s 总超时）+ 一次模型调用
      renderVoiceResult(await voicePost({ confirmation: dry.confirmation }, 60000), t0);
    } catch (e) {
      const msg = (e && e.name === "AbortError")
        ? "请求超时已中止（伺服可能仍在跑：可用「急停」或先看告警面板）"
        : ("请求失败：" + e);
      aiSetStatus(msg);
      aiLogLine("error", msg);
    } finally {
      $("btnAiRec").disabled = false;
    }
  }

  function setRecBtn(recording) {
    const b = $("btnAiRec");
    b.classList.toggle("recording", !!recording);
    b.textContent = recording ? "⏹ 停止并发送" : "🎤 说指令";
  }

  /** 点一次开始录音，再点一次结束并发送 */
  async function toggleRecord() {
    if (S.aiRecorder && S.aiRecorder.state !== "inactive") {
      S.aiRecorder.stop();      // onstop 里统一走「重采样 → 发送」
      return;
    }
    const blocked = recordingBlockedReason();
    if (blocked) {
      aiSetStatus(blocked);
      return;
    }
    // ⚠️ 这里**不再**问「确认发送」：那时用户还不知道模型听成了什么（等于签空白纸）。
    //    确认挪到 `sendVoice()` 预览出真实意图之后（未勾「跳过发送前确认」时）。
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      S.aiChunks = [];
      S.aiRecStart = performance.now();
      const rec = new MediaRecorder(stream);
      S.aiRecorder = rec;
      rec.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) S.aiChunks.push(ev.data);
      };
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        S.aiRecorder = null;
        setRecBtn(false);
        const dur = (performance.now() - S.aiRecStart) / 1000;
        if (dur < 0.3) {
          // 太短必然是误触（点两下）—— 发出去只会得到空文本还白花一次调用
          aiSetStatus('<span class="err">录音太短（' + dur.toFixed(2) + 's），已取消发送</span>');
          return;
        }
        if (!S.aiChunks.length) {
          aiSetStatus('<span class="err">没有录到声音</span>');
          return;
        }
        try {
          const wav = await blobToWav16k(new Blob(S.aiChunks));
          await sendVoice(bytesToBase64(wav));
        } catch (e) {
          aiSetStatus('<span class="err">音频处理失败：' + e + '</span>');
        }
      };
      rec.start();
      setRecBtn(true);
      aiSetStatus("录音中… 说「抓取杯子 / 夹爪张开 / 停止」之类，再点一次结束；" +
                  "结束后会先预览解析出的意图，确认后才执行");
    } catch (e) {
      const msg = (e && e.message) ? e.message : String(e);
      aiSetStatus('<span class="err">麦克风开启失败：' + msg +
                  '（需 https 或 localhost，且已授权麦克风）</span>');
    }
  }

  function syncButtons() {
    $("btnConnect").disabled = S.connected;
    $("btnDisconnect").disabled = !S.connected;
    $("btnEnable").disabled = !S.connected || S.enabled || S.stopState === "unconfirmed";
    $("btnDisable").disabled = !S.connected || !S.enabled;
    $("btnSetWindow").disabled = !S.connected;
    $("btnHome").disabled = !S.connected;
    // 禁用原因写进 title：此前按钮「点不动却没有任何提示」，
    // 若状态流断了（服务端快照序列化失败等）界面会静默冻结，极难排查。
    $("btnEnable").title = S.enabled ? "已使能"
      : (S.connected ? "点击使能（会二次确认）" : "请先在左侧「连接配置」点击连接");
    $("btnDisable").title = !S.connected ? "未连接"
      : (S.enabled ? "失能（机械臂会因重力下坠）" : "当前未使能");
    $("btnHome").title = S.connected ? "所有关节回位" : "未连接";
  }

  // ---------------------------------------------------------------- 日志面板
  function alertLog(level, msg) {
    const el = $("alertList");
    if (!el) return;
    const line = document.createElement("div");
    line.className = "alert-line " + (level || "info");
    const ts = document.createElement("span");
    ts.className = "ts";
    ts.textContent = nowTs();
    line.appendChild(ts);
    line.appendChild(document.createTextNode(String(msg)));
    el.appendChild(line);
    // 告警栏是页面最上方那条**横向 + 换行**的状态栏（2026-10-15 第 7 轮：高度 ×3 后条目会折行）。
    // 折行后新条目落在**底行**（换行往下走），所以滚的是 scrollTop（第 6 轮的单行横向滚动已不再适用）。
    el.scrollTop = el.scrollHeight;
    while (el.children.length > 300) el.removeChild(el.firstChild);
  }

  /**
   * 前端自身异常上报（去重）。
   *
   * 为什么必须有：JS 异常默认只进控制台 —— 远程操作者看到的只是「页面不动了」，
   * 完全无从判断是网络、后端还是前端自己出错（急停后卡死就是这么被漏掉的）。
   */
  const JS_ERR_SEEN = new Map();
  function logJsError(text) {
    const n = (JS_ERR_SEEN.get(text) || 0) + 1;
    JS_ERR_SEEN.set(text, n);
    if (n === 1) alertLog("error", text);
    else if (n === 2 || n % 100 === 0) alertLog("error", text + "（同类已发生 " + n + " 次）");
  }

  // ---------------------------------------------------------------- 协议调试
  function debugRecord(dir, obj) {
    if (!S.debugOn) return;
    const el = $("debugLog");
    const line = document.createElement("div");
    line.className = "dbg-line " + dir;
    const ts = document.createElement("span");
    ts.className = "ts";
    ts.textContent = nowTs();
    const tag = document.createElement("span");
    tag.className = "dir";
    tag.textContent = dir === "tx" ? "↑发送" : "↓接收";
    let text;
    try { text = JSON.stringify(obj); } catch (e) { text = String(obj); }
    line.appendChild(ts);
    line.appendChild(tag);
    line.appendChild(document.createTextNode(text));
    el.appendChild(line);
    while (el.children.length > 50) el.removeChild(el.firstChild);
    el.scrollTop = el.scrollHeight;
  }

  // ---------------------------------------------------------------- 安全操作
  /**
   * 急停。
   *
   * ⚠️ 整个函数体包 try：急停是**最不能失效**的按钮。旧实现在定时器 / 手柄 rAF
   *    回调里同步调用，任何一句抛错（DOM 缺失、Map 被换类型等）都会让异常逃到
   *    rAF 回调之外 —— 浏览器只在控制台留一行，用户看到的就是「点了急停页面就不动了」。
   *    现在即使前半段出错，`send()` 也一定会被调用。
   *
   * ⚠️ **不弹确认框**（2026-09-28 用户指出）：`confirm()` 会阻塞到用户点掉，
   *    紧急情况下这就是不可接受的延迟。权衡很明显 —— 误触急停只是要重新使能，
   *    延误急停可能是撞机或伤人。按了就停，事后靠日志区分「误触/真急停」。
   */
  function doEstop() {
    try {
      stopAllJog();
    } catch (e) {
      alertLog("error", "急停：停止点动失败（仍会下发急停）" + e);
    }
    try {
      if (!send({ type: "estop" })) {
        speak("急停未发送", 1.0);
        alertLog("error", "急停未发送：连接不可用，请使用现场急停");
        return;
      }
      speak("急停已请求，停止尚未确认", 1.0);
      alertLog("warn", "急停请求已提交，停止尚未确认");
    } catch (e) {
      alertLog("error", "急停指令发送失败：" + e);
    }
  }

  function doEnable() {
    const msg = "机械臂将上电出力，请确认已支撑好、周围无人、零位已标定。\n\n是否继续使能？";
    if (!confirm(msg)) return;
    send({ type: "enable", kp: num("kp"), kd: num("kd"), window: num("window") });
    alertLog("info", "请求使能 (kp=" + num("kp") + ", kd=" + num("kd") + ", window=" + num("window") + ")");
  }

  function doDisable() {
    if (!confirm("失能前机械臂将先回到初始位置（限速运动数秒），到位后自动断电。\n\n是否继续？")) return;
    send({ type: "home_disable" });
    alertLog("warn", "请求「先回初始位置再失能」");
  }

  // ---------------------------------------------------------------- 轨迹列表
  function renderTrajList(files) {
    const box = $("trajList");
    box.innerHTML = "";
    if (!files.length) {
      const d = document.createElement("div");
      d.className = "empty-hint";
      d.textContent = "暂无轨迹";
      box.appendChild(d);
      return;
    }
    for (const f of files) {
      const item = document.createElement("div");
      item.className = "traj-item";

      const info = document.createElement("div");
      info.className = "traj-info";
      const nm = document.createElement("div");
      nm.className = "traj-name";
      nm.textContent = f.name;
      const meta = document.createElement("div");
      meta.className = "traj-meta";
      meta.textContent = (f.created || "") + " · " + (f.n != null ? f.n : 0) +
        " 点 · ID[" + (f.ids || []).join(",") + "]" +
        (f.hardware_replayable === false ? " · 缺坐标标识(真机拒放)" : "");
      info.appendChild(nm);
      info.appendChild(meta);

      const btn = document.createElement("button");
      btn.className = "btn btn-mini";
      btn.type = "button";
      btn.textContent = "回放";
      btn.addEventListener("click", () => {
        const speed = parseFloat($("replaySpeed").value) || 1.0;
        const loop = parseInt($("replayLoop").value, 10) || 1;
        send({ type: "replay", file: f.name, speed, loop });
        alertLog("info", "开始回放 " + f.name + " (" + speed + "× / " + loop + " 次)");
      });

      item.appendChild(info);
      item.appendChild(btn);
      box.appendChild(item);
    }
  }

  // ---------------------------------------------------------------- 运动轨迹规划
  /**
   * 渲染途经点列表 + 按钮可用性。
   *
   * 规划复用示教轨迹 schema 与回放链，所以「执行中」= 服务端快照 `replaying`
   * （示教回放与规划执行共用同一条链），期间禁用生成/执行，避免叠加下发。
   */
  function renderPlan(plan) {
    if (!plan) return;
    const pts = plan.points || [];
    const n = pts.length;
    const running = !!S.replaying;
    // 示教录制正持有运动权限 → 不能「生成并执行」（服务端 `_take_motion` 会拒绝）。
    // ⚠️ 只禁用「执行」类按钮：「捕获当前点位」必须保持可用 ——
    //    「拖到位置 → 捕获途经点」是既定工作流，禁了就没法录点了。
    const teachBusy = motionOwner() === "teach";
    $("planN").textContent = n;
    $("planState").textContent = teachBusy ? "示教中"
      : (running ? "执行中" : (n >= 2 ? "可规划" : "待捕获"));
    const en = S.enabled;
    if ($("btnPlanCapture")) $("btnPlanCapture").disabled = !en;
    if ($("btnPlanClear")) $("btnPlanClear").disabled = n === 0 || running;
    if ($("btnPlanBuild")) $("btnPlanBuild").disabled = n < 2 || running;
    if ($("btnPlanRun")) $("btnPlanRun").disabled = n < 2 || !en || running || teachBusy;

    const box = $("planList");
    box.innerHTML = "";
    if (!n) {
      const d = document.createElement("div");
      d.className = "empty-hint";
      d.textContent = "暂无途经点";
      box.appendChild(d);
      return;
    }
    pts.forEach((p, i) => {
      const item = document.createElement("div");
      item.className = "traj-item";
      const info = document.createElement("div");
      info.className = "traj-info";
      const nm = document.createElement("div");
      nm.className = "traj-name";
      nm.textContent = "#" + (i + 1) + (p.label ? " " + p.label : "") +
        (p.t ? " · " + p.t : "");
      const meta = document.createElement("div");
      meta.className = "traj-meta";
      meta.textContent = (p.q || []).map((v) => fmt3(v)).join(", ");
      info.appendChild(nm);
      info.appendChild(meta);
      const btn = document.createElement("button");
      btn.className = "btn btn-mini";
      btn.type = "button";
      btn.textContent = "删除";
      btn.disabled = running;
      btn.addEventListener("click", () => send({ type: "plan_delete", index: i }));
      item.appendChild(info);
      item.appendChild(btn);
      box.appendChild(item);
    });
  }

  // ---------------------------------------------------------------- 手柄
  function updateGpSpeed() {
    const lv = SPEED_LEVELS[S.gp.speedIdx];
    $("gpSpeed").textContent = lv.name + " (" + lv.f.toFixed(2) + ")";
  }

  function updateGpMode() {
    const el = $("gpMode");
    // 三态：关节（默认）/ 笛卡尔 / 定点旋转（RCM）——互斥，以服务端快照为准
    const modeText = S.gp.rcmMode ? "定点旋转（RCM）"
      : (S.gp.cartMode ? "笛卡尔（逆运动学）" : "关节（正运动学）");
    const pending = S.gp.modeRequest || S.gp.cartEntering;
    if (el) el.textContent = pending ? "切换中…" : modeText;
    // RCM 开关的文本与高亮态：开 = 蓝底高亮（与急停等按钮的 btn 类区分开）
    const btn = $("btnRcmToggle");
    if (btn) {
      btn.disabled = !!pending;
      btn.textContent = "定点旋转（RCM）：" + (S.gp.rcmMode ? "开" : "关");
      btn.classList.toggle("rcm-on", S.gp.rcmMode);
    }
  }

  function setGpModes(state) {
    const gp = S.gp;
    const cart = !!state.cart_mode, rcm = !!state.rcm_mode;
    if (gp.cartMode !== cart || gp.rcmMode !== rcm) {
      gp.accum.clear();
      gp.needsNeutral = true;
      gp.lastCartTs = gp.lastRcmTs = 0;
    }
    gp.cartMode = cart;
    gp.rcmMode = rcm;
    updateGpMode();
  }

  function requestGpMode(type, on) {
    const gp = S.gp;
    if (gp.modeRequest || gp.cartEntering) return;
    const request = ++gp.modeSequence;
    if (!send({ type, on, request_id: request })) return;
    gp.modeRequest = request;
    gp.needsNeutral = true;
    gp.accum.clear();
    updateGpMode();
  }

  function gpFrame(ts) {
    requestAnimationFrame(gpFrame);
    if (!S.gp.enabled) return;

    const pads = navigator.getGamepads ? navigator.getGamepads() : [];
    let gp = null;
    for (let i = 0; i < pads.length; i++) { if (pads[i]) { gp = pads[i]; break; } }

    if (!gp) {
      if (S.gp.connected) {
        S.gp.connected = false;
        S.gp.accum.clear();
        $("gpStatus").textContent = "未连接";
        alertLog("warn", "手柄已断开");
      }
      return;
    }
    if (!S.gp.connected) {
      S.gp.connected = true;
      $("gpStatus").textContent = "已连接";
      alertLog("info", "手柄已连接: " + gp.id.slice(0, 40));
    }

    // 每帧 dt，限制最大 0.1s 防止切后台后突跳
    const dt = S.gp.lastTs ? clamp((ts - S.gp.lastTs) / 1000, 0, 0.1) : 0.016;
    S.gp.lastTs = ts;

    // ---- 摇杆偏置自动校准（启用后约 0.7s，期间不发任何点动帧）----
    // PS4 摇杆静置常带 0.1+ 漂移，超过死区（0.12）会被当成「一直在推」——
    // 关节模式里表现为 ID1/ID2 等被持续单向点动（2026-10-11 真机 bug）。
    // 做法：启用后采集各轴静止均值作为偏置，之后 ax() 一律扣除。
    if (!S.gp.bias) {
      const raw = [0, 1, 2, 3].map((i) => gp.axes[i] || 0);
      if (raw.some((v) => Math.abs(v) > 0.45)) {
        // 校准期间碰了摇杆 → 重新计时（保证采到的是「静止均值」）
        S.gp.calib = null;
      }
      if (!S.gp.calib) S.gp.calib = { n: 0, sum: [0, 0, 0, 0] };
      const c = S.gp.calib;
      c.n += 1;
      for (let i = 0; i < 4; i++) c.sum[i] += raw[i];
      if (c.n === 1) alertLog("info", "手柄: 校准摇杆中（不要碰摇杆）…");
      if (c.n >= 45) {
        S.gp.bias = c.sum.map((s) => s / c.n);
        S.gp.calib = null;
        alertLog("info", "手柄: 摇杆校准完成（偏置 " + S.gp.bias.map((b) => b.toFixed(2)).join(" / ") + "）");
      }
      return;   // 校准未完成前绝不下发点动
    }

    // 扳机判定（L1/L2/R1/R2 都是**模拟量**）：
    //   1) 标准映射下手柄把它们报成 button 6/7（以及 L1/R1 = 4/5），值 0~1；
    //   2) 少数非标准映射根本不报这些 button，只把它们放在 axes 上（静息 -1、踩满 +1）。
    // 所以：优先用 button.value，只有**确实没有扳机按键**时才回落到轴值 ——
    // 绝不无条件读轴，否则会把摇杆误当扳机（夹爪会自己乱开合）。
    const AXIS_OF_TRIG = { 4: 4, 5: 5, 6: 2, 7: 5 };
    const hasTrigBtns = !!(gp.buttons[6] || gp.buttons[7]);
    const TRIG_PRESS = 0.35;      // 模拟量扳机的「算按下」阈值
    // 扳机轴：静息 −1、踩满 +1；摇杆轴静息 0。阈值**必须卡在 0 以上**，
    // 否则静息摇杆会被算成「一直踩着」→ 连上手柄就开一次夹爪、之后 L2/R2 再也触发不了。
    const TRIG_AXIS_RAW = 0.25;
    const trigVal = (i) => {
      const b = gp.buttons[i];
      if (b) {
        if ((b.value || 0) > 0) return clamp(b.value, 0, 1);
        if (b.pressed) return 1;
      }
      if (!hasTrigBtns) {
        const av = gp.axes[AXIS_OF_TRIG[i]];
        if (typeof av === "number" && av > TRIG_AXIS_RAW) return clamp(av, 0, 1);
      }
      return 0;
    };
    const btn = (i) => trigVal(i) > TRIG_PRESS;

    // △（button 3）切换速度档
    if (btn(3) && !S.gp.prevButtons[3]) {
      S.gp.speedIdx = (S.gp.speedIdx + 1) % SPEED_LEVELS.length;
      updateGpSpeed();
    }
    // ×（button 0）「所有电机先回零再失能」：全部关节（含夹爪 ID6）先回到使能时
    //    记录的起始位姿，等各关节收敛到位或超时后**再失能**。
    //    ⚠️ 带确认：失能后机械臂不再出力（若不在起始位姿支撑点仍可能下坠）。
    //    与 ○ 的区别：○ 只回位、保持使能；× 是「回位 + 断电」的收工动作。
    if (btn(0) && !S.gp.prevButtons[0]) {
      if (confirm("确认执行【所有电机先回零再失能】？\n\n机械臂会先回到使能时的起始位姿，"
                  + "到位（或超时）后自动失能、不再出力。")) {
        stopAllJog();
        send({ type: "home_disable" });
        alertLog("warn", "手柄: 所有电机先回零再失能（到位后自动失能）");
      }
    }
    // ○（button 1）回零位（回到使能时记录的位姿，由限幅器缓慢逼近）
    if (btn(1) && !S.gp.prevButtons[1]) {
      send({ type: "home" });
      alertLog("info", "手柄: 回零位（起始位姿）");
    }
    // □ requests a mode switch; the server confirms before joystick motion resumes.
    if (btn(2) && !S.gp.prevButtons[2]) {
      requestGpMode("set_cart_mode", !S.gp.cartMode);
    }
    // Options（button 9）松开所有点动
    if (btn(9) && !S.gp.prevButtons[9]) {
      stopAllJog();
      alertLog("info", "手柄: 松开所有点动");
    }
    // Share（button 8）急停（按下**立即**执行，不弹确认）
    if (btn(8) && !S.gp.prevButtons[8]) doEstop();
    // L2（button 6）→ 夹爪张开；R2（button 7）→ 夹爪闭合
    // ⚠️ 夹爪是**位置式**指令（不是点动），所以用**边沿触发**：按住只发一次，
    //    否则每帧都发一遍、还会和 20Hz 点动节流打架。
    if (btn(6) && !S.gp.prevButtons[6]) send({ type: "gripper", action: "open" });
    if (btn(7) && !S.gp.prevButtons[7]) send({ type: "gripper", action: "close" });

    for (let i = 0; i < gp.buttons.length; i++) S.gp.prevButtons[i] = btn(i);

    const ax = (i) => {
      const b = S.gp.bias;
      const v = (gp.axes[i] || 0) - (b ? (b[i] || 0) : 0);
      return clamp(v, -1, 1);
    };
    const dz = (v) => (Math.abs(v) < GP_DEADZONE ? 0 : v);
    if (!S.enabled || S.gp.modeRequest || S.gp.cartEntering) {
      S.gp.accum.clear();
      return;
    }
    if (S.gp.needsNeutral) {
      if ([0, 1, 2, 3].some(i => dz(ax(i))) || btn(4) || btn(5)) return;
      S.gp.needsNeutral = false;
      return;
    }
    const speed = SPEED_LEVELS[S.gp.speedIdx].f;
    const maxVel = S.cfg.max_vel || 0.5;
    const maxStep = S.cfg.max_step || 0.02;
    const t = performance.now();

    if (S.gp.rcmMode) {
      // ---- 定点旋转（RCM）：右摇杆 → droll/dpitch，30Hz 连发（含回中零帧）----
      // 末端姿态绕「进入时刻的夹爪尖端」旋转（该点在空间中不动）；与笛卡尔互斥，
      // 服务端进一个自动退另一个。轮盘/关节的累积量在这里同样不适用，先清掉。
      // 符号：右摇杆推右 = roll 正（工具自转）、推上 = pitch 正（绕工具局部 X），
      // 与笛卡尔分支「右X 工具自转」的直觉一致。
      S.gp.accum.clear();
      if (t - S.gp.lastFlush >= RCM_SEND_INTERVAL) {
        const dtSend = clamp((t - (S.gp.lastRcmTs || (t - RCM_SEND_INTERVAL))) / 1000,
                             0.001, 0.1);
        S.gp.lastRcmTs = t;
        S.gp.lastFlush = t;
        // 每帧角增量 = 轴值 × RCM_ANG_VEL × 速度档 × dt（服务端还会再钳一次）
        const droll = dz(ax(2)) * RCM_ANG_VEL * speed * dtSend;
        const dpitch = -dz(ax(3)) * RCM_ANG_VEL * speed * dtSend;
        // 30Hz 连发（含回中零帧）：与 App 端 cart_jog 同节奏；服务端对零帧短路，
        // 不求逆解、目标不动 —— 连发保证松手后服务端立刻收到「停」。
        send({ type: "rcm_jog", droll: droll, dpitch: dpitch, dt: dtSend, factor: speed });
      }
    } else if (S.gp.cartMode) {
      // ---- 笛卡尔（逆运动学）：摇杆原始量直接送后端，由后端做 DLS 逆解并下发 ----
      // 关节模式下的「累积 + 逐关节 jog」在这里完全不适用，先清掉累积量。
      S.gp.accum.clear();
      if (t - S.gp.lastFlush >= GP_SEND_INTERVAL) {
        const dtSend = clamp((t - (S.gp.lastCartTs || (t - GP_SEND_INTERVAL))) / 1000,
                             0.001, 0.1);
        S.gp.lastCartTs = t;
        S.gp.lastFlush = t;
        const down = (i) => {
          const b = gp.buttons[i];
          return (b && (b.pressed || (b.value || 0) > 0.5)) ? 1 : 0;
        };
        const axes = {
          lx: dz(ax(0)), ly: dz(ax(1)),      // 左摇杆：径向（推上=远离基座）/ 切向回转
          rx: dz(ax(2)), ry: dz(ax(3)),      // 右摇杆：工具自转 / 末端升降
          hx: down(15) - down(14),           // 方向键 ←→：工具俯仰 pitch
          hy: 0,
        };
        // ⚠️ **零输入不发**：`cart_jog` 是增量式（每帧 Δq 叠加到目标），没有输入就
        //    没有增量，本不需要下发。旧版无条件 20Hz 下发会让后端每帧都做一次逆解 +
        //    `set_target`；在映射/标定不正确（`p_cur` 已在工作空间盒外）时，那个
        //    「回盒内」的幽灵速度会让机械臂在**零输入下自己蠕动**（2026-09-29 事故现象）。
        //    与关节模式一致：无输入 → 不发（见下方 moves 循环里的 `if (!m[1]) continue;`）。
        if (axes.lx || axes.ly || axes.rx || axes.ry || axes.hx) {
          send({ type: "cart_jog", axes: axes, dt: dtSend, factor: speed });
        }
      }
    } else {
      // ---- 关节（正运动学）模式：行为与原来完全一致 ----
      // 摇杆映射（左摇杆：左右→ID1 底座回转 / 上下→ID2 大臂）
      const moves = [
        [1, -dz(ax(0))],  // 左摇杆 X（左右）→ ID1 底座回转（方向取反）
        [2, dz(ax(1))],   // 左摇杆 Y（上下）→ ID2 大臂（方向取反）
        [3, -dz(ax(3))],  // 右摇杆 Y → ID3 小臂
        [4, -dz(ax(2))],  // 右摇杆 X → ID4 腕部回转（方向与旧版相反）
        [5, dz(trigVal(5) - trigVal(4))], // R1/L1 → ID5（模拟量：右扳机减左扳机）
      ];
      for (const m of moves) {
        if (!m[1]) continue;
        const delta = m[1] * maxVel * speed * dt;
        S.gp.accum.set(m[0], (S.gp.accum.get(m[0]) || 0) + delta);
      }

      // 增量式点动：累积后节流到 20Hz 下发，单次增量按 max_step 限幅
      if (t - S.gp.lastFlush >= GP_SEND_INTERVAL) {
        S.gp.lastFlush = t;
        S.gp.accum.forEach((d, id) => {
          if (Math.abs(d) < 1e-4) return;
          send({ type: "jog", id, delta: clamp(d, -maxStep, maxStep) });
        });
        S.gp.accum.clear();
      }
    }

    // 调试显示（仅手柄控制开启时可见）
    if (!$("gpDebug").classList.contains("hidden")) {
      $("gpAxes").textContent = Array.prototype.map.call(gp.axes, (v) => v.toFixed(2)).join("  ");
      const pressed = [];
      gp.buttons.forEach((b, i) => { if (b.pressed) pressed.push(i); });
      // 扳机原始值也打出来：L2/R2 控制不了夹爪时，先看这里有没有值（判断是手柄映射问题）
      const tv = [4, 5, 6, 7].map((i) => i + ":" + trigVal(i).toFixed(2)).join("  ");
      $("gpButtons").textContent = (pressed.length ? pressed.join(", ") : "-") + "  |  " + tv;
    }
  }
  requestAnimationFrame(gpFrame);

  // ---------------------------------------------------------------- REST
  async function loadConfig() {
    try {
      const r = await fetch("/api/config");
      const d = await r.json();
      if (typeof d.max_vel === "number") S.cfg.max_vel = d.max_vel;
      if (typeof d.max_step === "number") S.cfg.max_step = d.max_step;
      if (typeof d.default_window === "number") { S.cfg.default_window = d.default_window; $("window").value = d.default_window; }
      if (typeof d.default_kp === "number") { S.cfg.default_kp = d.default_kp; $("kp").value = d.default_kp; }
      if (typeof d.default_kd === "number") { S.cfg.default_kd = d.default_kd; $("kd").value = d.default_kd; }
    } catch (e) {
      alertLog("warn", "无法获取 /api/config，使用默认参数");
    }
  }

  async function refreshPorts() {
    const sel = $("portSel");
    sel.innerHTML = '<option value="">检测中…</option>';
    try {
      const r = await fetch("/api/serial/ports");
      const d = await r.json();
      const ports = d.ports || [];
      if (!ports.length) {
        sel.innerHTML = '<option value="">未检测到串口</option>';
        alertLog("warn", "未检测到串口设备");
        return;
      }
      sel.innerHTML = "";
      for (const p of ports) {
        const o = document.createElement("option");
        o.value = p.device;   // 只能是纯设备名，描述不能混进 value
        o.textContent = p.description ? `${p.device} · ${p.description}` : p.device;
        sel.appendChild(o);
      }
      alertLog("info", "检测到 " + ports.length + " 个串口");
    } catch (e) {
      sel.innerHTML = '<option value="">检测失败</option>';
      alertLog("error", "枚举串口失败");
    }
  }

  // ---------------------------------------------------------------- 初始化
  function init() {
    // ---- 前端自诊断：未捕获异常 / 未处理的 Promise 一律写进告警面板 ----
    // 没有它时，任何一处 JS 抛错都只留在控制台，远程操作者只能看到「点了没反应」
    // （「急停后页面崩溃」长期无从定位，就是因为这条信息完全不可见）。
    window.addEventListener("error", (ev) => {
      const where = ev.filename ? " @ " + String(ev.filename).split("/").pop() + ":" + ev.lineno : "";
      logJsError("前端 JS 异常：" + (ev.message || ev.type) + where);
    });
    window.addEventListener("unhandledrejection", (ev) => {
      const r = ev.reason;
      logJsError("前端异步异常：" + String((r && r.message) || r));
    });

    // ---- 急停（顶部常驻 + 安全区，两个按钮） ----
    $("btnEstopTop").addEventListener("click", doEstop);
    $("btnEstop").addEventListener("click", doEstop);

    // ---- 连接 ----
    $("btnRefreshPorts").addEventListener("click", refreshPorts);
    $("btnConnect").addEventListener("click", () => {
      const mode = document.querySelector('input[name="connMode"]:checked').value;
      const port = $("portSel").value;
      if (mode === "hardware" && !port) {
        alertLog("error", "真机模式请先选择串口");
        return;
      }
      const c2 = $("cameraIndex2").value.trim();
      send({
        type: "connect",
        mode,
        port,
        baudrate: parseInt($("baudrate").value, 10) || 921600,
        camera: parseInt($("cameraIndex").value, 10) || 0,
        camera2: c2 === "" ? null : (parseInt(c2, 10) || 0),
        mapping: $("mappingPath").value.trim() || null,
        ratio: parseFloat($("gravityRatio").value) || 1.0,
      });
      alertLog("info", "请求连接: " + mode + (port ? " / " + port : ""));
    });
    $("btnDisconnect").addEventListener("click", () => send({ type: "disconnect" }));

    // ---- 安全 / 使能 ----
    $("btnEnable").addEventListener("click", doEnable);
    $("btnDisable").addEventListener("click", doDisable);
    $("btnSetWindow").addEventListener("click", () => {
      send({ type: "set_window", window: num("window") });
      alertLog("info", "设置活动窗口 ±" + fmt3(num("window")) + " rad（相对当前位姿）");
    });
    $("chkCompliant").addEventListener("change", () => {
      const on = $("chkCompliant").checked;
      send({ type: "set_compliant", on });
      alertLog("info", "请求柔顺模式: " + (on ? "开" : "关") + "（若未做重力补偿，后端可能拒绝）");
    });

    // 重力补偿微调滑条：拖动只改显示，松手（change）才下发 —— 20Hz 的状态回显
    // 不与本地拖动抢值（S.gravityTrimDragging 挡住 onState 的回写）。
    $("gravityTrim").addEventListener("input", () => {
      $("gravityTrimVal").textContent = parseFloat($("gravityTrim").value).toFixed(2);
    });
    $("gravityTrim").addEventListener("pointerdown", () => { S.gravityTrimDragging = true; });
    $("gravityTrim").addEventListener("change", () => {
      const r = parseFloat($("gravityTrim").value) || 1.0;
      send({ type: "set_gravity_ratio", ratio: r });
      alertLog("info", "重力补偿微调 → " + r.toFixed(2)
        + "（柔顺下坠→调大、上飘→调小；根治请重跑 sign_identify 辨识）");
      S.gravityTrimDragging = false;
    });
    $("btnClearAlerts").addEventListener("click", () => { $("alertList").innerHTML = ""; });

    // ---- 关节 ----
    $("chkRealtime").addEventListener("change", () => {
      S.realtimeFollow = $("chkRealtime").checked;
      alertLog("info", "滑块实时跟随: " + (S.realtimeFollow ? "开（节流 20Hz）" : "关"));
    });
    $("btnHome").addEventListener("click", () => {
      if (!confirm("确认让所有关节回位（home）？")) return;
      send({ type: "home" });
    });

    // ---- 夹爪 ----
    $("btnGripOpen").addEventListener("click", () => send({ type: "gripper", action: "open" }));
    $("btnGripClose").addEventListener("click", () => send({ type: "gripper", action: "close" }));
    const gs = $("gripSlider");
    gs.addEventListener("input", () => {
      const v = fmt3(parseFloat(gs.value));
      $("gripSliderVal").textContent = v;
      $("gripSliderLabel").textContent = v;
    });
    gs.addEventListener("change", () => {
      send({ type: "gripper", action: "set", pos: parseFloat(gs.value) });
    });

    // ---- 相机 ----
    // 先把叠加层放进「视觉用」那一路的 pane 里（默认腕部）：它是 camBox 的直接子节点，
    // 不搬进去的话会把框画在两路画面之间。
    applyCamKind(S.camKind, true);
    $("camSelect").addEventListener("change", () => applyCamKind($("camSelect").value));
    $("aiCamSelect").addEventListener("change", () => applyCamKind($("aiCamSelect").value));
    $("btnCamToggle").addEventListener("click", () => {
      S.camHidden = !S.camHidden;
      $("camBox").classList.toggle("hidden", S.camHidden);
      $("btnCamToggle").textContent = S.camHidden ? "显示" : "隐藏";
    });
    $("btnSnapshot").addEventListener("click", () => {
      window.open("/api/camera/snapshot?cam=" + curCamKind(), "_blank");
    });

    // ---- 视觉检测（只显示、不动手）----
    $("chkVision").addEventListener("change", () => {
      if ($("chkVision").checked) startVision(); else stopVision();
    });
    $("visionPreset").addEventListener("change", () => {
      if (visionPresetName() === "custom" && !S.visionCustom) {
        visionSetHint("「自定义」还没有取色：点「取色」，再点一下画面里的目标", true);
      }
    });
    $("btnVisionPick").addEventListener("click", () => {
      setVisionPick(!S.visionPicking);
      if (S.visionPicking) {
        visionSetHint("取色模式：点一下画面里的目标（取该点颜色作为阈值）。");
      }
    });
    $("visionOverlay").addEventListener("click", (ev) => {
      if (S.visionPicking) pickColorAt(ev);
    });
    // 对准并抓取（会真的动关节，函数内部有 confirm 二次确认）
    $("btnVisionGrab").addEventListener("click", visionGrab);

    // ---- 语音 ----
    // Remove cached credentials from older versions; do not persist a new value.
    localStorage.removeItem(AI_KEY_STORE);
    $("btnAiRec").addEventListener("click", toggleRecord);
    // 开页就说明「录音为什么不可用」，避免用户点了「说指令」才发现
    const recBlocked = recordingBlockedReason();
    if (recBlocked) {
      aiSetStatus('<span class="err">录音不可用：</span>' + recBlocked);
      aiLogLine("warn", "录音不可用：" + location.origin + "（需 https 或 localhost）");
    }

    // ---- 示教 ----
    // 总开关：勾选/取消都立刻重算按钮可用性；取消时若正在录制，**先停止并保存**再禁用，
    // 否则录制会在后台继续跑、而所有能停它的按钮都变灰 → 用户被锁死。
    $("chkTeachEnabled").addEventListener("change", () => {
      const on = teachEnabled();
      if (!on && (S.teaching === "recording" || S.teaching === "paused")) {
        send({ type: "record", action: "stop" });
        alertLog("info", "已取消「启用示教录制」：正在停止并保存");
      }
      updateTeachGate();
    });
    $("btnRecStart").addEventListener("click", () => sendRecord("start", ""));
    $("btnRecPause").addEventListener("click", () => sendRecord("pause"));
    $("btnRecResume").addEventListener("click", () => sendRecord("resume"));
    $("btnRecStop").addEventListener("click", () => sendRecord("stop"));
    $("btnMark").addEventListener("click", () => {
      if (sendRecord("mark", $("markLabel").value || "")) $("markLabel").value = "";
    });
    updateTeachGate();   // 初值：未勾选 → 录制按钮置灰
    $("btnListTraj").addEventListener("click", () => send({ type: "list_traj" }));
    $("btnReplayStop").addEventListener("click", () => send({ type: "replay_stop" }));

    // ---- 运动轨迹规划：标记途经点 → 自动规划 → 执行（复用示教回放链）----
    $("btnPlanCapture").addEventListener("click", () => {
      send({ type: "plan_capture", label: $("planLabel").value || "" });
      $("planLabel").value = "";
    });
    $("btnPlanClear").addEventListener("click", () => send({ type: "plan_clear" }));
    $("btnPlanBuild").addEventListener("click", () => {
      send({ type: "plan_build",
             cruise: parseFloat($("planCruise").value) || 0.5,
             smooth: $("chkPlanSmooth").checked,
             accel: parseFloat($("planAccel").value) || 0,
             jerk: parseFloat($("planJerk").value) || 0 });
      alertLog("info", "已请求生成规划轨迹（只保存，不运动）");
    });
    $("btnPlanRun").addEventListener("click", () => {
      send({ type: "plan_run",
             cruise: parseFloat($("planCruise").value) || 0.5,
             smooth: $("chkPlanSmooth").checked,
             accel: parseFloat($("planAccel").value) || 0,
             jerk: parseFloat($("planJerk").value) || 0,
             speed: parseFloat($("planSpeed").value) || 1.0, loop: 1 });
      alertLog("info", "已请求生成并执行规划轨迹");
    });
    $("btnPlanStop").addEventListener("click", () => send({ type: "replay_stop" }));

    // ---- 手柄 ----
    // 定点旋转（RCM）开关：点击只发请求，回显以服务端快照 rcm_mode 为准
    // （进门门禁拒绝 / 与笛卡尔互斥被顶掉时，快照会把按钮弹回实际状态）。
    $("btnRcmToggle").addEventListener("click", () => {
      requestGpMode("set_rcm_mode", !S.gp.rcmMode);
    });
    $("gpEnable").addEventListener("change", () => {
      S.gp.enabled = $("gpEnable").checked;
      S.gp.lastTs = 0;
      // 每次启用都重新校准摇杆偏置：PS4 摇杆静置常带 0.1+ 的漂移，超过死区
      // 会被当成「一直在推」→ 关节模式里 ID1 被持续点动（2026-10-11 真机 bug）。
      S.gp.bias = null;
      S.gp.calib = null;
      $("gpDebug").classList.toggle("hidden", !S.gp.enabled);
      if (!S.gp.enabled) stopAllJog();
      alertLog("info", "手柄控制: " + (S.gp.enabled ? "已启用（正在校准摇杆，约 1 秒内不要碰摇杆）" : "已关闭"));
    });
    updateGpSpeed();

    // ---- 协议调试 ----
    $("debugToggle").addEventListener("change", () => {
      S.debugOn = $("debugToggle").checked;
    });
    $("btnClearDebug").addEventListener("click", () => { $("debugLog").innerHTML = ""; });

    // ---- 心跳（1Hz） ----
    setInterval(() => send({ type: "heartbeat" }), 1000);

    // ---- 链路健康徽标（0.5Hz）：停滞检测，远程排障的关键依据 ----
    setInterval(updateLinkBadge, 500);

    // ---- 启动 ----
    loadConfig();
    refreshPorts();
    updateGpSpeed();
    syncButtons();
    connectWS();
    alertLog("info", "前端已就绪。选择「仿真/真机」后点击「连接」。");
  }

  window.addEventListener("DOMContentLoaded", init);
})();
