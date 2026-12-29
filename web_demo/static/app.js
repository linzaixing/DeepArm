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

// Latest feedback for proportional-control grip detection
let lastFb = { torque: 0, vel: 0, pos: 0 };
let lastFbSeq = 0; // increments on every feedback message
let lastFbValid = false;
// Name of the currently running backend demo (null when idle)
let activeDemo = null;
// Proportional-control grip state
let gpGrabbed = false;
let gpStallCount = 0;
let gpGrabPos = 0;
let gpGrabTorque = 0;
let gpOpenPos = 0;      // open reference position (rad)
let gpHasZero = false;  // calibrated zero point received from backend
let gpL2Active = false;
let gpR2Active = false;
let gpWasActive = false; // trigger was active in the previous poll
let gpLastSeq = -1;      // feedback seq last evaluated for grasp detection
let gpAnnouncedGrab = false; // voice already announced for current grab
let gpPrevPos = 0;       // previous position sample (open-limit detection)
let gpLimitFound = false; // open mechanical limit reached via L2
let gpWarmup = 0;        // samples to skip after L2 press (acceleration)

// ---------- voice ----------
const synth = window.speechSynthesis || null;
let voiceUnlocked = false;

// Unlock speech synthesis on first user interaction (browser requirement)
function unlockVoice() {
  if (voiceUnlocked || !synth) return;
  voiceUnlocked = true;
  const u = new SpeechSynthesisUtterance("");
  u.volume = 0;
  synth.speak(u);
}
document.addEventListener("click", unlockVoice, { once: true });
document.addEventListener("keydown", unlockVoice, { once: true });
window.addEventListener("gamepadconnected", unlockVoice, { once: true });

function speak(text) {
  if (!synth) return;
  try {
    synth.resume();
    synth.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = "zh-CN";
    u.rate = 1.2;
    synth.speak(u);
  } catch (e) { /* ignore speech errors */ }
}
// Periodic resume to prevent Chrome from pausing speech synthesis
if (synth) setInterval(() => synth.resume(), 10000);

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
      activeDemo = msg.demo || null;
      gpGrabbed = false;
      gpStallCount = 0;
      gpGrabPos = 0;
      gpGrabTorque = 0;
      gpWasActive = false;
      gpL2Active = false;
      gpR2Active = false;
      gpAnnouncedGrab = false;
      gpLimitFound = false;
      gpWarmup = 0;
      $("btnStopDemo").disabled = false;
      document.querySelectorAll(".btn-demo").forEach((b) => (b.disabled = true));
      // Disable grip button while a demo (including grip_control) is running
      if (msg.demo === "grip_control") {
        $("btnGrip").disabled = true;
        log("info", `演示开始: ${msg.demo}`);
      } else {
        log("info", `演示开始: ${msg.demo}`);
      }
      break;
    case "demo_finished":
      demoRunning = false;
      activeDemo = null;
      gpGrabbed = false;
      gpStallCount = 0;
      gpGrabPos = 0;
      gpGrabTorque = 0;
      gpWasActive = false;
      gpL2Active = false;
      gpR2Active = false;
      gpLimitFound = false;
      gpWarmup = 0;
      $("btnStopDemo").disabled = true;
      document.querySelectorAll(".btn-demo").forEach((b) => (b.disabled = false));
      // Re-enable gripper buttons after demo finishes
      $("btnGrip").disabled = false;
      $("btnGripRelease").disabled = false;
      log("info", "演示结束");
      break;
    case "stop_unconfirmed":
      $("btnEnable").disabled = true;
      log("error", "停止未确认，请核对设备状态");
      break;
    case "grip_progress":
      onGripProgress(msg);
      break;
    case "grip_status":
      onGripStatus(msg);
      break;
  }
}

function onStatus(s) {
  lastFbValid = !!s.feedback_valid;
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
  $("btnEnable").disabled = !backendConnected || motorEnabled || s.stop_state === "unconfirmed" || s.stop_state === "stopping";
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
  lastFbValid = !!s.feedback_valid;
  if (!s.feedback_valid || !Number.isFinite(s.position)) {
    updateReadouts(s);
    return;
  }
  // Track latest feedback for proportional-control grip detection
  if (s.feedback_sequence === lastFbSeq) return;
  lastFbSeq = s.feedback_sequence;
  if (s.torque !== undefined) lastFb.torque = s.torque;
  if (s.velocity !== undefined) lastFb.vel = s.velocity;
  if (s.position !== undefined) lastFb.pos = s.position;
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
  const fields = [["position", "statPos", 3], ["velocity", "statVel", 3],
    ["torque", "statTorque", 3], ["iq", "statIq", 3],
    ["temperature", "statTemp", 1], ["vbus", "statVbus", 1]];
  for (const [key, id, digits] of fields) {
    if (key in s) $(id).textContent = Number.isFinite(s[key]) ? s[key].toFixed(digits) : "—";
  }
  if (Number.isFinite(s.position)) {
    $("dialPos").textContent = s.position.toFixed(3) + " rad";
    $("dialRev").textContent = (s.position / (2 * Math.PI)).toFixed(3) + " rev";
    drawDial(s.position, s.pos_ref);
  } else {
    $("dialPos").textContent = "无有效反馈";
    $("dialRev").textContent = "—";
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

// ---------- gripper ----------
function onGripProgress(msg) {
  if (msg.position !== undefined) {
    $("gripPos").textContent = msg.position.toFixed(3) + " rad";
  }
}

function onGripStatus(msg) {
  setGripUI(!!msg.grabbed, msg.position, msg.torque);
  // Remember the calibrated open position for gamepad control
  if (msg.zero_pos !== undefined && msg.zero_pos !== null) {
    gpOpenPos = msg.zero_pos;
    gpHasZero = true;
  }
  if (msg.grabbed) {
    if (!gpAnnouncedGrab) {
      gpAnnouncedGrab = true;
      speak("抓取成功");
    }
  } else {
    gpAnnouncedGrab = false;
    if (msg.failed) speak("未检测到物体");
  }
}

function sendGripControl() {
  if (!backendConnected || !motorEnabled) return;
  send({
    type: "grip_control",
    params: {
      torque_threshold: parseFloat($("gripTorqueThr").value),
      kp: parseFloat($("gripKp").value),
    },
  });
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
  } else if (name === "music") {
    params.beat = 0.5;
    params.amplitude = 17.0;
  } else if (name === "music_mountain_wind") {
    params.beat = 0.55;
    params.amplitude = 17.0;
  } else if (name === "music_moon_village") {
    params.beat = 0.7;
    params.amplitude = 17.0;
  } else if (name === "music_mario") {
    params.beat = 0.2;
    params.amplitude = 17.0;
    params.control_hz = 2000;
  }
  send({ type: "start_demo", demo: name, params });
}

// ---------- PS4 gamepad ----------
// Button mapping (Standard Gamepad spec):
//  0=Cross  1=Circle  2=Square  3=Triangle
//  4=L1  5=R1  6=L2(analog) 7=R2(analog)
//  8=Share 9=Options 10=L3 11=R3 12=PS

let gpPrev = {};      // previous button pressed states
let gpActive = false; // gamepad connected

// Update grip status UI (shared by proportional control & auto-grip)
function setGripUI(grabbed, pos, torque) {
  const el = $("gripStatus");
  if (grabbed) {
    const p = (pos ?? 0).toFixed(3);
    const t = (torque ?? 0).toFixed(2);
    el.textContent = `已抓取物体 (位置 ${p} rad, 力矩 ${t} Nm)`;
    el.className = "grip-indicator grip-grabbed";
  } else {
    el.textContent = "夹爪已释放";
    el.className = "grip-indicator grip-open";
  }
  if (pos !== undefined && pos !== null) {
    $("gripPos").textContent = pos.toFixed(3) + " rad";
  }
}

function gpPoll() {
  const pads = navigator.getGamepads();
  const gp = pads[0];
  if (!gp) {
    if (gpActive) {
      gpActive = false;
      $("gpStatus").textContent = "未连接";
      log("info", "PS4 手柄已断开");
    }
    return;
  }
  if (!gpActive) {
    gpActive = true;
    $("gpStatus").textContent = "已连接";
    log("info", "PS4 手柄已连接: " + gp.id.substring(0, 30));
  }

  // L1 (button 4) — enable motor (edge trigger)
  if (gp.buttons[4].pressed && !gpPrev[4]) {
    send({ type: "enable" });
    speak("电机已使能");
  }
  // R1 (button 5) — disable motor (edge trigger)
  if (gp.buttons[5].pressed && !gpPrev[5]) {
    send({ type: "disable" });
    speak("电机已失能");
  }
  // Cross (button 0) — auto grab (edge trigger)
  if (gp.buttons[0].pressed && !gpPrev[0]) {
    sendGripControl();
    speak("开始自动抓取");
  }
  // Circle (button 1) — release (edge trigger)
  if (gp.buttons[1].pressed && !gpPrev[1]) {
    gpLimitFound = false;
    // Backend release works for both auto-grip (stops the hold loop)
    // and proportional grabs (opens ~1.3 rad, then stops the motor).
    send({ type: "grip_release" });
    speak("释放夹爪");
  }

  // L2 (button 7) — proportional OPEN (velocity mode)
  // R2 (button 6) — proportional CLOSE (position mode + grasp detect)
  const l2 = gp.buttons[7] ? gp.buttons[7].value : 0;
  const r2 = gp.buttons[6] ? gp.buttons[6].value : 0;
  $("gpL2").textContent = Math.round(l2 * 100) + "%";
  $("gpR2").textContent = Math.round(r2 * 100) + "%";

  // Allow the triggers to interrupt a running grip-hold demo (after a
  // successful auto-grab the backend hold loop runs forever and would
  // otherwise block gamepad control until ○ is pressed).
  if (demoRunning && activeDemo === "grip_control" && (l2 > 0.05 || r2 > 0.05)) {
    send({ type: "stop_demo" });
  }

  // Proportional control: only when no demo is running and motor is enabled
  if (!lastFbValid && gpWasActive) {
    gpWasActive = gpL2Active = gpR2Active = false;
    if (motorEnabled && backendConnected && !demoRunning) send({ type: "emergency_stop" });
  }
  if (!demoRunning && motorEnabled && backendConnected && lastFbValid) {
    const threshold = parseFloat($("gripTorqueThr").value) || 0.3;

    // Ensure MIT mode
    if (currentMode !== 0) {
      send({ type: "set_mode", mode: 0 });
    }

    const active = l2 > 0.05 || r2 > 0.05;

    if (active) {
      gpWasActive = true;

      if (l2 > 0.05) {
        // L2 — open proportionally: velocity mode (kp=0, vel<0).
        // Safe at the mechanical limit (stall torque = kd·vel ≈ 0.7 Nm)
        // and doubles as open-limit detection for later close control.
        gpR2Active = false;
        if (!gpL2Active) {
          gpL2Active = true;
          gpStallCount = 0;
          gpWarmup = 0;
          gpPrevPos = lastFb.pos;
          gpLastSeq = lastFbSeq;
          speak("按比例打开夹爪");
        }
        if (gpGrabbed) {
          gpGrabbed = false;
          gpStallCount = 0;
          setGripUI(false, 0, 0);
        }

        if (gpLimitFound) {
          // Already at the open limit — keep the motor stopped
          send({
            type: "control",
            params: { position: 0, kp: 0, kd: 0.8, velocity: 0, torque: 0 },
          });
        } else {
          send({
            type: "control",
            params: { position: 0, kp: 0, kd: 0.8, velocity: -1.746 * l2, torque: 0 },
          });
          // Open-limit detection: position stops changing (skip the
          // acceleration warmup and very slow presses)
          if (lastFbSeq !== gpLastSeq && l2 > 0.4) {
            gpLastSeq = lastFbSeq;
            gpWarmup++;
            if (gpWarmup > 5) {
              if (Math.abs(lastFb.pos - gpPrevPos) < 0.003) {
                gpStallCount++;
              } else {
                gpStallCount = 0;
              }
              if (gpStallCount >= 5) {
                gpLimitFound = true;
                gpOpenPos = lastFb.pos;
                gpHasZero = true;
                log("info", `已到最大开合位置: ${lastFb.pos.toFixed(3)} rad (手柄校准)`);
              }
            }
            gpPrevPos = lastFb.pos;
          }
        }
      } else {
        // R2 — proportional close (position mode: kp=10, smooth tracking)
        gpL2Active = false;
        gpLimitFound = false;
        if (!gpR2Active) {
          gpR2Active = true;
          gpStallCount = 0;
          gpWarmup = 0;
          gpPrevPos = lastFb.pos;
          gpLastSeq = lastFbSeq;
          if (!gpHasZero) gpOpenPos = lastFb.pos;
          speak("按比例关闭夹爪");
        }

        if (gpGrabbed) {
          // Already grabbed — torque feedforward hold (no position correction)
          send({
            type: "control",
            params: { position: 0, kp: 0, kd: 0.5, velocity: 0, torque: gpGrabTorque },
          });
        } else {
          // Close target: proportional travel from the open reference,
          // capped slightly beyond the mechanical stroke so a full press
          // always reaches complete closure (fixes the residual gap).
          const target = gpOpenPos + r2 * 1.6;
          send({
            type: "control",
            params: { position: target, kp: 10.0, kd: 0.8, velocity: 0, torque: 0 },
          });

          // Grasp detection — evaluate once per fresh feedback sample.
          // Position-mode torque is unreliable for detection (kp tracking
          // lag alone easily exceeds the threshold), so use POSITION STALL.
          // Crucially, require the target to still be AHEAD of the actual
          // position: when the motor simply reaches the commanded target
          // it also stalls — that's "done moving", not "hit an object".
          // Without this check every completed travel was misdetected as
          // a grab and the release hold kept the gripper floating in
          // place with no bounce-back.
          if (lastFbSeq !== gpLastSeq && r2 > 0.4) {
            gpLastSeq = lastFbSeq;
            gpWarmup++;
            if (gpWarmup > 5) {
              const posStalled = Math.abs(lastFb.pos - gpPrevPos) < 0.003;
              const targetAhead = target - lastFb.pos > 0.05;
              if (posStalled && targetAhead) {
                gpStallCount++;
              } else {
                gpStallCount = 0;
              }
              if (gpStallCount >= 3) {
                // Distinguish "grabbed an object" from "fully closed on
                // nothing": near the end of the calibrated stroke it's the
                // mechanical limit, not an object.
                const nearFullClose =
                  gpHasZero && lastFb.pos > gpOpenPos + 1.3;
                if (!nearFullClose) {
                  gpGrabbed = true;
                  gpGrabPos = lastFb.pos;
                  gpGrabTorque = Math.max(-3, Math.min(3, lastFb.torque));
                  setGripUI(true, gpGrabPos, gpGrabTorque);
                  speak("抓取成功");
                }
              }
            }
            gpPrevPos = lastFb.pos;
          }
        }
      }
    } else {
      // Both triggers released — send ONE final command, then stay silent
      // so the gamepad does not fight the web UI (the backend streaming
      // loop keeps re-sending the last command).
      const wasOpening = gpL2Active;
      gpL2Active = false;
      gpR2Active = false;
      if (gpWasActive) {
        gpWasActive = false;
        if (gpGrabbed) {
          // Keep holding the grabbed object with the detected torque
          send({
            type: "control",
            params: { position: 0, kp: 0, kd: 0.5, velocity: 0, torque: gpGrabTorque },
          });
        } else if (wasOpening || gpLimitFound) {
          // Was opening (velocity mode) — just stop in place / stay at limit
          send({
            type: "control",
            params: { position: 0, kp: 0, kd: 0.8, velocity: 0, torque: 0 },
          });
        } else {
          // Was closing — bounce back to the open reference. When never
          // calibrated, gpOpenPos is the position where R2 was pressed,
          // so the gripper bounces back to its closing start point.
          send({
            type: "control",
            params: { position: gpOpenPos, kp: 10.0, kd: 0.8, velocity: 0, torque: 0 },
          });
        }
      }
    }
  }

  // Save button states
  for (let i = 0; i < gp.buttons.length; i++) {
    gpPrev[i] = gp.buttons[i].pressed;
  }
}

// Poll gamepad at 50Hz for responsive proportional control
setInterval(gpPoll, 20);

// Listen for connection events
window.addEventListener("gamepadconnected", (e) => {
  log("info", "手柄连接事件: " + e.gamepad.id.substring(0, 30));
});
window.addEventListener("gamepaddisconnected", () => {
  gpActive = false;
  $("gpStatus").textContent = "未连接";
  log("info", "PS4 手柄已断开");
});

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
  const timeLabel = document.createElement("span");
  timeLabel.className = "ts";
  timeLabel.textContent = ts;
  line.append(timeLabel, document.createTextNode(msg));
  el.appendChild(line);
  el.scrollTop = el.scrollHeight;
  while (el.children.length > 200) el.removeChild(el.firstChild);
}

// =========================================================================
// AI voice + vision control (DashScope + 千问)
// =========================================================================
let aiCamera = null;        // MediaStream
let aiRecorder = null;      // MediaRecorder
let aiRecording = false;
let aiChunks = [];

function aiSetStatus(text) {
  $("aiStatus").textContent = text;
}

// 录音 blob → 16kHz 单声道 WAV（DashScope ASR 可靠支持的格式）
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
  const str = (off, s) => { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); };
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

// 抓取当前相机帧 → base64 JPEG（无前缀）
// 压缩到 480x360 / quality 0.6 —— 判断抓/放动作不需要高清图，小图上传快、模型处理快
function grabCameraFrame() {
  const video = $("camVideo");
  if (!aiCamera || video.readyState < 2) return null;
  const canvas = document.createElement("canvas");
  canvas.width = 480;
  canvas.height = 360;
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.6).split(",")[1];
}

async function sendAICommand(audioWav) {
  const apiKey = $("dashscopeKey").value.trim();
  if (!apiKey) {
    aiSetStatus('未填写语音服务凭据');
    speak("请先输入 API Key");
    return;
  }
  const image = grabCameraFrame();
  const t0 = performance.now();
  aiSetStatus("识别中…");
  try {
    const r = await fetch("/api/ai_command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        api_key: apiKey,
        dry_run: true,
        audio_b64: audioWav,
        image_b64: image,
        chat_model: $("chatModelInput").value.trim(),
        asr_model: $("asrModelInput").value.trim(),
      }),
    });
    const data = await r.json();
    if (!data.ok) {
      aiSetStatus(data.reply);
      speak(data.reply);
      return;
    }
    const actionNames = {
      gripper_grab: "自动抓取",
      gripper_release: "释放夹爪",
      none: "无动作",
    };
    if (data.confirmation) {
      const label = actionNames[data.action] || data.action;
      if (!confirm(`识别内容：${data.transcript}\n将执行：${label}\n确认提交？`)) {
        aiSetStatus("已取消，未提交动作");
        return;
      }
      const confirmed = await fetch("/api/ai_command", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirmation: data.confirmation }),
      });
      const receipt = await confirmed.json();
      aiSetStatus(receipt.reply);
      log(receipt.accepted ? "info" : "warn", receipt.reply);
      return;
    }
    // 耗时分解：前端总耗时 = 上传+ASR+chat；帮助定位慢点
    const tm = data.timings || {};
    const parts = [];
    if (tm.asr != null) parts.push(`语音识别 ${tm.asr}s`);
    if (tm.chat != null) parts.push(`决策 ${tm.chat}s`);
    if (tm.total != null) parts.push(`后端合计 ${tm.total}s`);
    const feTotal = ((performance.now() - t0) / 1000).toFixed(1);
    parts.push(`全程 ${feTotal}s`);
    aiSetStatus(
      `识别: ${data.transcript}` +
      ` → ${actionNames[data.action] || data.action} · ${data.reply}` +
      ` · ⏱ ${parts.join(" · ")}`
    );
    log("info", `AI 指令: ${data.transcript} → ${data.action} (${parts.join(", ")})`);
    speak(data.reply || actionNames[data.action] || "完成");
  } catch (e) {
    aiSetStatus(`请求失败: ${e}`);
  }
}

function initAIControl() {
  localStorage.removeItem("dashscopeKey");

  // 模型名记忆（留空 = 后端默认 qwen3.7-flash / qwen3-asr-flash）
  $("chatModelInput").value = localStorage.getItem("aiChatModel") || "";
  $("chatModelInput").addEventListener("change", () => {
    localStorage.setItem("aiChatModel", $("chatModelInput").value.trim());
  });
  $("asrModelInput").value = localStorage.getItem("aiAsrModel") || "";
  $("asrModelInput").addEventListener("change", () => {
    localStorage.setItem("aiAsrModel", $("asrModelInput").value.trim());
  });

  // 相机开关
  $("btnCamera").addEventListener("click", async () => {
    if (aiCamera) {
      // 关闭相机
      aiCamera.getTracks().forEach((t) => t.stop());
      aiCamera = null;
      $("cameraBox").classList.remove("on");
      $("btnCamera").textContent = "开启相机";
      $("btnVoiceCmd").disabled = true;
      return;
    }
    try {
      aiCamera = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
      });
      $("camVideo").srcObject = aiCamera;
      $("cameraBox").classList.add("on");
      $("btnCamera").textContent = "关闭相机";
      $("btnVoiceCmd").disabled = false;
      aiSetStatus("相机已开启。按「语音指令」说话，例如“抓取物体”、“打开夹爪”");
    } catch (e) {
      aiSetStatus(`<span class="err">相机开启失败: ${e.message}</span>`);
    }
  });

  // 语音指令：点击开始录音，再点结束并发送
  $("btnVoiceCmd").addEventListener("click", async () => {
    if (aiRecording) {
      // 停止录音 → 发送
      aiRecording = false;
      $("btnVoiceCmd").classList.remove("recording");
      $("btnVoiceCmd").textContent = "🎤 语音指令";
      if (aiRecorder && aiRecorder.state !== "inactive") aiRecorder.stop();
      return;
    }
    if (!window.MediaRecorder) {
      aiSetStatus('<span class="err">浏览器不支持录音</span>');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      aiChunks = [];
      aiRecorder = new MediaRecorder(stream);
      aiRecorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) aiChunks.push(ev.data);
      };
      aiRecorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        if (!aiChunks.length) {
          aiSetStatus('<span class="err">没有录到声音</span>');
          return;
        }
        try {
          const wav = await blobToWav16k(new Blob(aiChunks));
          // base64 (chunked 避免栈溢出)
          let binary = "";
          const chunk = 32768;
          for (let i = 0; i < wav.length; i += chunk) {
            binary += String.fromCharCode.apply(
              null, wav.subarray(i, i + chunk)
            );
          }
          await sendAICommand(btoa(binary));
        } catch (e) {
          aiSetStatus(`<span class="err">音频处理失败: ${e}</span>`);
        }
      };
      aiRecorder.start();
      aiRecording = true;
      $("btnVoiceCmd").classList.add("recording");
      $("btnVoiceCmd").textContent = "⏹ 停止并发送";
      aiSetStatus("录音中… 再次点击结束");
    } catch (e) {
      aiSetStatus(`<span class="err">麦克风开启失败: ${e.message}</span>`);
    }
  });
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

  // gripper
  $("btnGrip").addEventListener("click", sendGripControl);
  $("btnGripRelease").addEventListener("click", () => send({ type: "grip_release" }));

  // ---- AI voice + vision control ----
  initAIControl();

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
