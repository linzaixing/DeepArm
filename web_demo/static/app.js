"use strict";

// =========================================================================
// Robstride rs-00 web demo — frontend logic
// =========================================================================

const $ = (id) => document.getElementById(id);

// ---------- state ----------
let ws = null;
let wsConnected = false;
let backendConnected = false;
let motorEnabled = false;
let currentMode = 0;
let demoRunning = false;
let streaming = false;
let limits = { pos: 12.566, vel: 50, torque: 17, kp: 500, kd: 5 };

// ring buffer of feedback samples for the chart
const HISTORY = 10.0; // seconds
const samples = []; // {t, pos, vel, torque, pos_ref, vel_ref}

// ---------- websocket ----------
function connectWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onopen = () => {
    wsConnected = true;
    log("info", "WebSocket 已连接");
    send({ type: "start_stream" });
  };
  ws.onclose = () => {
    wsConnected = false;
    log("warn", "WebSocket 已断开，3s 后重连");
    setTimeout(connectWS, 3000);
  };
  ws.onerror = () => {};
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    handleMessage(msg);
  };
}

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(obj));
  }
}

// ---------- message handling ----------
function handleMessage(msg) {
  switch (msg.type) {
    case "feedback":
      onFeedback(msg);
      break;
    case "status":
      onStatus(msg);
      break;
    case "log":
      log(msg.level, msg.msg);
      break;
    case "ping":
      // logged server-side; nothing else to do
      break;
    case "demo_started":
      demoRunning = true;
      $("btnStopDemo").disabled = false;
      document.querySelectorAll(".btn-demo").forEach((b) => (b.disabled = true));
      log("info", `演示开始: ${msg.demo}`);
      break;
    case "demo_finished":
      demoRunning = false;
      $("btnStopDemo").disabled = true;
      document.querySelectorAll(".btn-demo").forEach((b) => (b.disabled = false));
      log("info", "演示结束");
      break;
  }
}

function onStatus(s) {
  backendConnected = !!s.connected;
  motorEnabled = !!s.enabled;
  currentMode = s.run_mode ?? currentMode;

  $("connBadge").textContent = backendConnected ? "已连接" : "未连接";
  $("connBadge").className = "badge " + (backendConnected ? "badge-on" : "badge-off");
  $("hwBadge").textContent = s.is_hardware ? "真机" : "仿真器";
  $("hwBadge").className = "badge " + (s.is_hardware ? "badge-mode" : "badge-sim");
  $("modeBadge").textContent = "模式: " + (s.mode_name || "-");
  $("streamBadge").textContent = "数据流: " + (s.streaming ? "开启" : "关闭");
  streaming = !!s.streaming;
  $("btnStream").textContent = streaming ? "关闭数据流" : "开启数据流";

  $("btnConnect").disabled = backendConnected;
  $("btnDisconnect").disabled = !backendConnected;
  $("btnEnable").disabled = !backendConnected || motorEnabled;
  $("btnDisable").disabled = !backendConnected || !motorEnabled;
  $("btnEStop").disabled = !backendConnected;
  $("btnStream").disabled = !backendConnected;
  $("btnPing").disabled = !backendConnected;

  if (s.run_mode !== null && s.run_mode !== undefined) {
    selectMode(s.run_mode, false);
  }

  if (s.position !== undefined) updateReadouts(s);
}

function onFeedback(s) {
  if (s.connected !== undefined) {
    // also refresh connection-level flags from feedback
    if (s.connected !== backendConnected || s.enabled !== motorEnabled) {
      onStatus(s);
    }
  }
  updateReadouts(s);
  samples.push({
    t: s.t,
    pos: s.position,
    vel: s.velocity,
    torque: s.torque,
    pos_ref: s.pos_ref,
    vel_ref: s.vel_ref,
  });
  // trim old samples
  const tmin = s.t - HISTORY;
  while (samples.length && samples[0].t < tmin) samples.shift();
}

function updateReadouts(s) {
  if (s.position !== undefined) $("statPos").textContent = s.position.toFixed(3);
  if (s.velocity !== undefined) $("statVel").textContent = s.velocity.toFixed(3);
  if (s.torque !== undefined) $("statTorque").textContent = s.torque.toFixed(3);
  if (s.iq !== undefined) $("statIq").textContent = s.iq.toFixed(3);
  if (s.temperature !== undefined) $("statTemp").textContent = s.temperature.toFixed(1);
  if (s.vbus !== undefined) $("statVbus").textContent = s.vbus.toFixed(1);

  if (s.position !== undefined) {
    $("dialPos").textContent = s.position.toFixed(3) + " rad";
    $("dialRev").textContent = (s.position / (2 * Math.PI)).toFixed(3) + " rev";
    drawDial(s.position, s.pos_ref);
  }
}

// ---------- mode tabs ----------
function selectMode(mode, sendToBackend = true) {
  currentMode = mode;
  document.querySelectorAll(".mode-tab").forEach((t) => {
    t.classList.toggle("active", parseInt(t.dataset.mode) === mode);
  });
  document.querySelectorAll(".params").forEach((p) => {
    p.classList.toggle("hidden", parseInt(p.dataset.panel) !== mode);
  });
  const names = { 0: "MIT 运控模式参数", 1: "PP 位置模式参数", 2: "速度模式参数", 3: "电流模式参数", 5: "CSP 位置模式参数" };
  $("paramsTitle").textContent = names[mode] || "模式参数";
  if (sendToBackend && backendConnected) send({ type: "set_mode", mode });
}

// ---------- control commands ----------
let mitThrottle = null;
function sendMIT() {
  if (currentMode !== 0) return;
  const params = {
    position: parseFloat($("mitPos").value),
    kp: parseFloat($("mitKp").value),
    kd: parseFloat($("mitKd").value),
    velocity: parseFloat($("mitVel").value),
    torque: parseFloat($("mitTau").value),
  };
  send({ type: "control", params });
}

function sendControlForMode() {
  switch (currentMode) {
    case 0: sendMIT(); break;
    case 1:
      send({ type: "control", params: {
        position: parseFloat($("ppPos").value),
        vel_max: parseFloat($("ppVel").value),
        acc_set: parseFloat($("ppAcc").value),
      }});
      break;
    case 2:
      send({ type: "control", params: {
        velocity: parseFloat($("velVel").value),
        acc_rad: parseFloat($("velAcc").value),
        limit_cur: parseFloat($("velCur").value),
      }});
      break;
    case 3:
      send({ type: "control", params: { iq: parseFloat($("curIq").value) }});
      break;
    case 5:
      send({ type: "control", params: {
        position: parseFloat($("cspPos").value),
        limit_spd: parseFloat($("cspSpd").value),
      }});
      break;
  }
}

// ---------- demos ----------
function startDemo(name) {
  const params = {};
  const amp = parseFloat($("demoAmp").value);
  const freq = parseFloat($("demoFreq").value);
  const dur = parseFloat($("demoDur").value);
  const step = parseFloat($("demoStep").value);
  if (name === "mit_sine") {
    params.amplitude = amp; params.frequency = freq; params.duration = dur;
    params.kp = parseFloat($("mitKp").value); params.kd = parseFloat($("mitKd").value);
  } else if (name === "mit_step") {
    params.position = step; params.duration = dur;
    params.kp = parseFloat($("mitKp").value); params.kd = parseFloat($("mitKd").value);
  } else if (name === "csp_sine") {
    params.amplitude = amp; params.frequency = freq; params.duration = dur;
    params.limit_spd = parseFloat($("cspSpd").value);
  } else if (name === "velocity_step") {
    params.acc_rad = parseFloat($("velAcc").value);
    params.limit_cur = parseFloat($("velCur").value);
    params.steps = [[3, 2], [-3, 2], [0, 1]];
  } else if (name === "current_step") {
    params.steps = [[0.3, 1.5], [0, 1], [-0.3, 1.5], [0, 1]];
  } else if (name === "pp_tour") {
    params.waypoints = [1.0, -1.0, 0.5, 0.0];
    params.vel_max = parseFloat($("ppVel").value);
    params.acc_set = parseFloat($("ppAcc").value);
    params.dwell = 1.5;
  }
  send({ type: "start_demo", demo: name, params });
}

// =========================================================================
// Real-time chart (canvas)
// =========================================================================
class Chart {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.resize();
    window.addEventListener("resize", () => this.resize());
  }
  resize() {
    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    this.canvas.width = rect.width * dpr;
    this.canvas.height = rect.height * dpr;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.w = rect.width;
    this.h = rect.height;
  }
  draw() {
    const ctx = this.ctx, w = this.w, h = this.h;
    ctx.clearRect(0, 0, w, h);
    if (!samples.length) {
      ctx.fillStyle = "#4b5563";
      ctx.font = "13px sans-serif";
      ctx.fillText("等待数据…（连接并使能电机后开启数据流）", 20, 30);
      return;
    }
    const tEnd = samples[samples.length - 1].t;
    const tStart = tEnd - HISTORY;
    const padL = 44, padR = 44, padT = 10, padB = 22;
    const bandH = (h - padT - padB) / 2;
    const topY0 = padT, topY1 = padT + bandH;
    const botY0 = padT + bandH + 10, botY1 = h - padB;
    const plotW = w - padL - padR;

    // position band
    let posMax = limits.pos * 0.5;
    for (const s of samples) {
      posMax = Math.max(posMax, Math.abs(s.pos), Math.abs(s.pos_ref));
    }
    this.drawBand("位置 (rad)", topY0, topY1, padL, padR, tStart, tEnd, posMax, [
      { key: "pos_ref", color: "#f59e0b", dash: [4, 4] },
      { key: "pos", color: "#22d3ee" },
    ]);
    // vel/torque band
    let velMax = 5, tauMax = 3;
    for (const s of samples) {
      velMax = Math.max(velMax, Math.abs(s.vel), Math.abs(s.vel_ref));
      tauMax = Math.max(tauMax, Math.abs(s.torque));
    }
    this.drawBand("速度 (rad/s) / 力矩 (Nm)", botY0, botY1, padL, padR, tStart, tEnd, velMax, [
      { key: "vel_ref", color: "#c4b5fd", dash: [3, 3] },
      { key: "vel", color: "#a78bfa" },
    ]);
    // torque overlaid, scaled to its own max mapped onto the same band
    this.drawSeries(botY0, botY1, padL, padR, tStart, tEnd, tauMax, "torque", "#f472b6", 1.5);

    // separators / time axis
    ctx.strokeStyle = "#2a2f3a";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, topY1); ctx.lineTo(w - padR, topY1);
    ctx.moveTo(padL, botY0); ctx.lineTo(w - padR, botY0);
    ctx.stroke();
    this.drawTimeAxis(botY1, padL, w - padR, tStart, tEnd);
  }

  drawBand(title, y0, y1, padL, padR, tStart, tEnd, ymax, series) {
    const ctx = this.ctx;
    ctx.fillStyle = "#1a1d26";
    ctx.font = "11px sans-serif";
    ctx.fillText(title, padL, y0 + 2);
    // grid
    ctx.strokeStyle = "#1f232c";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = y0 + ((y1 - y0) * i) / 4;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(this.w - padR, y); ctx.stroke();
    }
    // y labels
    ctx.fillStyle = "#4b5563";
    ctx.textAlign = "right";
    ctx.fillText(`+${ymax.toFixed(1)}`, padL - 4, y0 + 8);
    ctx.fillText(`0`, padL - 4, (y0 + y1) / 2 + 3);
    ctx.fillText(`-${ymax.toFixed(1)}`, padL - 4, y1 + 2);
    ctx.textAlign = "left";
    for (const s of series) {
      this.drawSeries(y0, y1, padL, padR, tStart, tEnd, ymax, s.key, s.color, 1.5, s.dash);
    }
  }

  drawSeries(y0, y1, padL, padR, tStart, tEnd, ymax, key, color, width = 1.5, dash) {
    const ctx = this.ctx;
    const plotW = this.w - padL - padR;
    const mid = (y0 + y1) / 2;
    const half = (y1 - y0) / 2 - 2;
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    if (dash) ctx.setLineDash(dash); else ctx.setLineDash([]);
    ctx.beginPath();
    let started = false;
    for (const s of samples) {
      if (s.t < tStart) continue;
      const x = padL + ((s.t - tStart) / (tEnd - tStart)) * plotW;
      const v = s[key] || 0;
      const y = mid - (v / ymax) * half;
      if (!started) { ctx.moveTo(x, y); started = true; }
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }

  drawTimeAxis(y, x0, x1, tStart, tEnd) {
    const ctx = this.ctx;
    ctx.fillStyle = "#4b5563";
    ctx.font = "10px sans-serif";
    ctx.textAlign = "center";
    for (let i = 0; i <= 5; i++) {
      const x = x0 + ((x1 - x0) * i) / 5;
      const t = tStart + ((tEnd - tStart) * i) / 5;
      ctx.fillText(`${t.toFixed(1)}s`, x, y + 14);
    }
    ctx.textAlign = "left";
  }
}

// =========================================================================
// Motor dial
// =========================================================================
function drawDial(pos, posRef) {
  const c = $("dial");
  const ctx = c.getContext("2d");
  const w = c.width, h = c.height;
  const cx = w / 2, cy = h / 2, r = Math.min(w, h) / 2 - 12;
  ctx.clearRect(0, 0, w, h);

  // outer ring
  ctx.strokeStyle = "#2a2f3a";
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(cx, cy, r, 0, 2 * Math.PI); ctx.stroke();

  // tick marks every 45°
  ctx.strokeStyle = "#3a4150";
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * 2 * Math.PI - Math.PI / 2;
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(a) * (r - 8), cy + Math.sin(a) * (r - 8));
    ctx.lineTo(cx + Math.cos(a) * r, cy + Math.sin(a) * r);
    ctx.stroke();
  }

  // reference needle (orange, thin)
  if (posRef !== undefined && posRef !== null) {
    const ra = posRef - Math.PI / 2;
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + Math.cos(ra) * (r - 14), cy + Math.sin(ra) * (r - 14));
    ctx.stroke();
  }

  // actual needle (cyan, thick)
  const a = pos - Math.PI / 2;
  ctx.strokeStyle = "#22d3ee";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(cx + Math.cos(a) * (r - 16), cy + Math.sin(a) * (r - 16));
  ctx.stroke();

  // hub
  ctx.fillStyle = "#22d3ee";
  ctx.beginPath(); ctx.arc(cx, cy, 5, 0, 2 * Math.PI); ctx.fill();
}

// =========================================================================
// logging
// =========================================================================
function log(level, msg) {
  const el = $("log");
  const line = document.createElement("div");
  line.className = "log-line " + (level || "");
  const ts = new Date().toLocaleTimeString("zh-CN", { hour12: false });
  line.innerHTML = `<span class="ts">${ts}</span>${msg}`;
  el.appendChild(line);
  el.scrollTop = el.scrollHeight;
  while (el.children.length > 200) el.removeChild(el.firstChild);
}

// =========================================================================
// init / wire up UI
// =========================================================================
function bindSlider(sliderId, valueId, fmt) {
  const sl = $(sliderId), val = $(valueId);
  const update = () => { val.textContent = fmt ? fmt(parseFloat(sl.value)) : parseFloat(sl.value).toFixed(2); };
  sl.addEventListener("input", update);
  update();
}

async function init() {
  // fetch limits
  try {
    const r = await fetch("/api/limits");
    const data = await r.json();
    limits = { pos: data.pos, vel: data.vel, torque: data.torque, kp: data.kp, kd: data.kd };
    // apply position slider ranges
    ["mitPos", "ppPos", "cspPos"].forEach((id) => {
      const el = $(id);
      el.min = -limits.pos; el.max = limits.pos;
    });
  } catch (e) {
    log("warn", "无法获取 /api/limits，使用默认范围");
  }

  // bind slider value displays
  bindSlider("mitPos", "mitPosV", (v) => v.toFixed(2));
  bindSlider("mitVel", "mitVelV", (v) => v.toFixed(2));
  bindSlider("mitTau", "mitTauV", (v) => v.toFixed(2));
  bindSlider("mitKp", "mitKpV", (v) => v.toFixed(1));
  bindSlider("mitKd", "mitKdV", (v) => v.toFixed(2));
  bindSlider("ppPos", "ppPosV", (v) => v.toFixed(2));
  bindSlider("ppVel", "ppVelV", (v) => v.toFixed(1));
  bindSlider("ppAcc", "ppAccV", (v) => v.toFixed(1));
  bindSlider("velVel", "velVelV", (v) => v.toFixed(2));
  bindSlider("velAcc", "velAccV", (v) => v.toFixed(1));
  bindSlider("velCur", "velCurV", (v) => v.toFixed(1));
  bindSlider("curIq", "curIqV", (v) => v.toFixed(2));
  bindSlider("cspPos", "cspPosV", (v) => v.toFixed(2));
  bindSlider("cspSpd", "cspSpdV", (v) => v.toFixed(1));

  // mode tabs
  document.querySelectorAll(".mode-tab").forEach((t) => {
    t.addEventListener("click", () => selectMode(parseInt(t.dataset.mode), true));
  });
  selectMode(0, false);

  // connection
  async function refreshPorts() {
    const sel = $("comPort");
    sel.innerHTML = '<option value="">检测中…</option>';
    try {
      const r = await fetch("/api/serial/ports");
      const data = await r.json();
      const ports = data.ports || [];
      if (!ports.length) {
        sel.innerHTML = '<option value="">未检测到串口</option>';
        log("warn", "未检测到串口设备，请检查驱动 / 接入适配器");
        return;
      }
      sel.innerHTML = "";
      for (const p of ports) {
        const opt = document.createElement("option");
        opt.value = p.device;
        opt.textContent = `${p.device} — ${p.description}`;
        sel.appendChild(opt);
      }
      log("info", `检测到 ${ports.length} 个串口: ${ports.map((p) => p.device).join(", ")}`);
    } catch (e) {
      sel.innerHTML = '<option value="">检测失败</option>';
      log("error", "枚举串口失败: " + e);
    }
  }

  function updateHwConfigVisibility() {
    const hw = document.querySelector('input[name="backend"]:checked').value === "hw";
    $("hwConfig").classList.toggle("hidden", !hw);
    if (hw) {
      const iface = $("canIface").value;
      // Both "robstride_at" and "slcan" need a serial port + baudrate.
      const needsSerial = iface === "robstride_at" || iface === "slcan";
      $("slcanRow").classList.toggle("hidden", !needsSerial);
      $("socketcanRow").classList.toggle("hidden", iface !== "socketcan");
      if (needsSerial && $("comPort").options.length <= 1) refreshPorts();
    }
  }

  document.querySelectorAll('input[name="backend"]').forEach((r) => {
    r.addEventListener("change", updateHwConfigVisibility);
  });
  $("canIface").addEventListener("change", updateHwConfigVisibility);
  $("btnRefreshPorts").addEventListener("click", refreshPorts);
  updateHwConfigVisibility();

  $("btnConnect").addEventListener("click", () => {
    const hardware = document.querySelector('input[name="backend"]:checked').value === "hw";
    const iface = $("canIface").value;
    let channel = "can0";
    let ttyBaud = 921600;
    if (hardware) {
      const needsSerial = iface === "robstride_at" || iface === "slcan";
      if (needsSerial) {
        channel = $("comPort").value;
        ttyBaud = parseInt($("ttyBaud").value);
        if (!channel) {
          log("error", "请先选择一个串口 (或点击「刷新」检测)");
          return;
        }
      } else {
        channel = $("channel").value || "can0";
      }
    }
    send({
      type: "connect",
      hardware,
      interface: hardware ? iface : "socketcan",
      channel,
      tty_baudrate: ttyBaud,
      motor_id: parseInt($("motorId").value),
      model: $("model").value,
    });
  });
  $("btnDisconnect").addEventListener("click", () => send({ type: "disconnect" }));
  $("btnPing").addEventListener("click", () => send({ type: "ping" }));

  // motor control
  $("btnEnable").addEventListener("click", () => send({ type: "enable" }));
  $("btnDisable").addEventListener("click", () => send({ type: "disable" }));
  $("btnEStop").addEventListener("click", () => send({ type: "emergency_stop" }));
  $("btnStream").addEventListener("click", () => {
    if (streaming) { send({ type: "stop_stream" }); } else { send({ type: "start_stream" }); }
  });

  // MIT continuous control (throttled)
  ["mitPos", "mitVel", "mitTau", "mitKp", "mitKd"].forEach((id) => {
    $(id).addEventListener("input", () => {
      if (!backendConnected || !motorEnabled) return;
      if (currentMode !== 0) return;
      if (mitThrottle) return;
      mitThrottle = setTimeout(() => { mitThrottle = null; sendMIT(); }, 40);
    });
  });
  $("btnMitSend").addEventListener("click", sendControlForMode);
  $("btnMitHold").addEventListener("click", () => {
    // hold current position: read latest position from stats
    const cur = parseFloat($("statPos").textContent) || 0;
    $("mitPos").value = cur.toFixed(2);
    $("mitPosV").textContent = cur.toFixed(2);
    $("mitVel").value = 0; $("mitVelV").textContent = "0.00";
    $("mitTau").value = 0; $("mitTauV").textContent = "0.00";
    sendMIT();
  });

  // PP
  $("btnPpSend").addEventListener("click", sendControlForMode);
  document.querySelectorAll(".btn-quick").forEach((b) => {
    b.addEventListener("click", () => {
      const v = parseFloat(b.dataset.pp);
      $("ppPos").value = v;
      $("ppPosV").textContent = v.toFixed(2);
      sendControlForMode();
    });
  });

  // Velocity
  $("btnVelSend").addEventListener("click", sendControlForMode);
  $("btnVelStop").addEventListener("click", () => {
    $("velVel").value = 0; $("velVelV").textContent = "0.00";
    sendControlForMode();
  });

  // Current
  $("btnCurSend").addEventListener("click", sendControlForMode);
  $("btnCurStop").addEventListener("click", () => {
    $("curIq").value = 0; $("curIqV").textContent = "0.00";
    sendControlForMode();
  });

  // CSP
  $("btnCspSend").addEventListener("click", sendControlForMode);
  $("btnCspHold").addEventListener("click", () => {
    const cur = parseFloat($("statPos").textContent) || 0;
    $("cspPos").value = cur.toFixed(2);
    $("cspPosV").textContent = cur.toFixed(2);
    sendControlForMode();
  });

  // demos
  document.querySelectorAll(".btn-demo").forEach((b) => {
    b.addEventListener("click", () => startDemo(b.dataset.demo));
  });
  $("btnStopDemo").addEventListener("click", () => send({ type: "stop_demo" }));

  // log clear
  $("btnClearLog").addEventListener("click", () => { $("log").innerHTML = ""; });

  // chart + dial render loop
  const chart = new Chart($("chart"));
  function frame() {
    chart.draw();
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  drawDial(0, 0);

  // initial status fetch
  fetch("/api/status").then((r) => r.json()).then(onStatus).catch(() => {});

  connectWS();
  log("info", "前端已就绪。选择「仿真器」并点击「连接」开始演示。");
}

window.addEventListener("DOMContentLoaded", init);
