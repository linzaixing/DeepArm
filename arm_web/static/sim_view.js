/**
 * sim_view.js —— 网页仿真窗口（URDF 3D，关节与真机/仿真状态实时同步）
 * =====================================================================
 * 职责
 * ----
 * 在相机卡片下方渲染一个 3D 视窗：加载 `arm_control/urdf/URDF_armv001_a3tip.urdf`
 * 与其 `meshes/*.stl`，按 URDF 正运动学把 5 个 revolute 关节角摆到实际角度。
 * 关节角**不从本文件自己算**，而是直接用服务端快照里的 `joints[].q`
 * （app.py `_motor_to_q`：`q = sign×(m − m0)`，真机/仿真同一套换算）——
 * 两份映射一旦不同步，仿真动作就会与真机不符，所以只认服务端那一份。
 *
 * 依赖
 * ----
 * * `/static/three.min.js`（r128，UMD，全局 `THREE`），本机 vendored，无运行时外网依赖；
 * * `/urdf/URDF_armv001_a3tip.urdf` 与 `/urdf/meshes/*.stl`（app.py 只读挂载）。
 *
 * 对外接口（被 app.js 的状态帧调用）
 * ---------------------------------
 *   window.SimView.update(joints)   // joints = 快照 st.joints（[{id,q,name}, ...]）
 *   window.SimView.resetView()      // 复位视角（“复位视角”按钮用）
 *
 * ⚠️ 关节名映射：快照 `joints[].name` 是中文显示名（“ID1 底座回转”），**不是**
 *    URDF 关节名；URDF 关节名是 first_joint…fifth_joint，故这里按 **ID→关节名** 映射。
 *    ID6 的轴、曲柄连杆和滑轨状态由 `st.gripper.model_joints` 单独传入。
 */
(function () {
  "use strict";

  if (!window.THREE) {
    console.error("[SimView] 未找到 THREE（/static/three.min.js 未加载）");
    return;
  }

  // 快照里的电机 ID → URDF 关节名（与 URDF_armv001_a3tip.urdf 一一对应）
  var ID2JOINT = {
    1: "first_joint",
    2: "second_joint",
    3: "third_joint",
    4: "fourth_joint",
    5: "fifth_joint"
  };

  var URDF_URL = "/urdf/URDF_armv001_a3tip.urdf";
  var BOX_ID = "simViewBox";

  // 视角轨道参数（three 坐标：y-up，target 为看向的点）
  var TARGET = { x: 0.0, y: 0.22, z: 0.0 };
  var DEFAULT_ORBIT = { r: 0.95, theta: -Math.PI * 0.28, phi: Math.PI * 0.42 };
  var orbit = { r: DEFAULT_ORBIT.r, theta: DEFAULT_ORBIT.theta, phi: DEFAULT_ORBIT.phi };

  // ---- 运行时句柄 ----
  var renderer = null, scene = null, camera = null, robot = null;
  var linkNodes = {};    // link 名 → 该 link 坐标系 Object3D
  var jointNodes = {};   // joint 名 → 随角度旋转的 Object3D（+axis）
  var boxEl = null, hintEl = null, badgeEl = null;

  var ready = false;            // URDF + mesh 全部就绪
  var pendingJoints = null;     // 未就绪时暂存最新一帧 joints
  var pendingGripper = null;
  var target = {};              // 关节名 → 目标角（rad，来自快照）
  var current = {};             // 关节名 → 当前显示角（平滑插值）
  var haveMapping = false;      // 最近一帧是否拿到有效 q（缺 sign/m0 时为 false）
  var connectedNow = false;     // 最近一帧是否已连接（用于区分“未连接”与“缺映射”）
  var pendingConnected = false; // 未就绪时暂存的连接态
  var lastSyncAt = 0;           // 最近一次拿到有效关节角的时间
  var drag = null;

  // ==================================================================
  // URDF / STL 解析
  // ==================================================================
  function vec3(s, d) {
    if (!s) return [d, d, d];
    var a = s.trim().split(/\s+/).map(Number);
    return [a[0] || 0, a[1] || 0, a[2] || 0];
  }

  function rpyToQuat(r, p, y) {
    var q = new THREE.Quaternion();
    var qx = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), r);
    var qy = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), p);
    var qz = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), y);
    q.copy(qz).multiply(qy).multiply(qx);   // URDF rpy → R = Rz(y)·Ry(p)·Rx(r)
    return q;
  }

  function composeMatrix(xyz, rpy) {
    var q = rpyToQuat(rpy[0], rpy[1], rpy[2]);
    var p = new THREE.Vector3(xyz[0], xyz[1], xyz[2]);
    return new THREE.Matrix4().compose(p, q, new THREE.Vector3(1, 1, 1));
  }

  /** 解析 URDF（DOM 已是 XML），返回 links/joints 结构 */
  function parseURDF(text) {
    var doc = new DOMParser().parseFromString(text, "application/xml");
    if (doc.querySelector("parsererror")) throw new Error("URDF XML 解析失败");

    var links = {};   // name → { visuals: [{xyz,rpy,file,color}] }
    var joints = [];  // { name,type,parent,child,xyz,rpy,axis }

    var linkEls = doc.querySelectorAll("robot > link");
    for (var i = 0; i < linkEls.length; i++) {
      var le = linkEls[i];
      var name = le.getAttribute("name");
      var visuals = [];
      var visEls = le.querySelectorAll(":scope > visual");
      for (var v = 0; v < visEls.length; v++) {
        var ve = visEls[v];
        var geo = ve.querySelector(":scope > geometry > mesh");
        var box = ve.querySelector(":scope > geometry > box");
        var cyl = ve.querySelector(":scope > geometry > cylinder");
        if (!geo && !box && !cyl) continue;
        var o = ve.querySelector(":scope > origin");
        var c = ve.querySelector(":scope > material > color");
        visuals.push({
          xyz: vec3(o && o.getAttribute("xyz"), 0),
          rpy: vec3(o && o.getAttribute("rpy"), 0),
          file: geo && geo.getAttribute("filename"),
          size: box && vec3(box.getAttribute("size"), 0),
          cylinder: cyl && [Number(cyl.getAttribute("radius")), Number(cyl.getAttribute("length"))],
          color: c ? vec3(c.getAttribute("rgba"), 1) : null
        });
      }
      links[name] = { visuals: visuals };
    }

    var jointEls = doc.querySelectorAll("robot > joint");
    for (var j = 0; j < jointEls.length; j++) {
      var je = jointEls[j];
      var o2 = je.querySelector(":scope > origin");
      var ax = je.querySelector(":scope > axis");
      joints.push({
        name: je.getAttribute("name"),
        type: je.getAttribute("type") || "revolute",
        parent: je.querySelector(":scope > parent").getAttribute("link"),
        child: je.querySelector(":scope > child").getAttribute("link"),
        xyz: vec3(o2 && o2.getAttribute("xyz"), 0),
        rpy: vec3(o2 && o2.getAttribute("rpy"), 0),
        axis: ax ? vec3(ax.getAttribute("xyz"), 0) : [0, 0, 1]
      });
    }
    return { links: links, joints: joints };
  }

  /** 二进制 STL → THREE.BufferGeometry（米制，无需缩放）；非二进制时退回 ASCII 解析 */
  function parseSTL(buf) {
    var dv = new DataView(buf);
    var binary = false, n = 0;
    if (buf.byteLength >= 84) {
      n = dv.getUint32(80, true);
      if (84 + 50 * n === buf.byteLength) binary = true;
    }
    var pos, nor;
    if (binary) {
      pos = new Float32Array(n * 9);
      nor = new Float32Array(n * 9);
      var off = 84;
      for (var i = 0; i < n; i++) {
        var nx = dv.getFloat32(off, true), ny = dv.getFloat32(off + 4, true),
            nz = dv.getFloat32(off + 8, true);
        for (var v = 0; v < 3; v++) {
          var b = off + 12 + v * 12;
          var k = (i * 3 + v) * 3;
          pos[k] = dv.getFloat32(b, true);
          pos[k + 1] = dv.getFloat32(b + 4, true);
          pos[k + 2] = dv.getFloat32(b + 8, true);
          nor[k] = nx; nor[k + 1] = ny; nor[k + 2] = nz;
        }
        off += 50;
      }
    } else {
      // ASCII STL（本工程实测均为二进制，此分支仅作兜底）
      var txt = new TextDecoder().decode(new Uint8Array(buf));
      var verts = [], norms = [];
      var fre = /facet\s+normal\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)([\s\S]*?)endfacet/g;
      var m, re2 = /vertex\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)/g;
      while ((m = fre.exec(txt))) {
        var nv = [Number(m[1]), Number(m[2]), Number(m[3])];
        var vs = [], v2;
        re2.lastIndex = 0;
        while ((v2 = re2.exec(m[4]))) vs.push([Number(v2[1]), Number(v2[2]), Number(v2[3])]);
        for (var q = 0; q < vs.length; q++) {
          verts.push(vs[q][0], vs[q][1], vs[q][2]);
          norms.push(nv[0], nv[1], nv[2]);
        }
      }
      pos = new Float32Array(verts);
      nor = new Float32Array(norms);
    }
    var g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("normal", new THREE.BufferAttribute(nor, 3));
    return g;
  }

  function loadMesh(url) {
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status + " " + url);
      return r.arrayBuffer();
    }).then(function (buf) { return parseSTL(buf); });
  }

  // ==================================================================
  // 建模：URDF → three 对象树
  // ==================================================================
  function buildRobot(urdf, geoms) {
    robot = new THREE.Group();
    robot.rotation.x = -Math.PI / 2;   // URDF z-up → three y-up
    scene.add(robot);

    // base_link 根坐标系
    var baseNode = new THREE.Group();
    robot.add(baseNode);
    linkNodes["base_link"] = baseNode;

    // 关节：origin(固定) → 旋转节点(=子 link 坐标系)
    for (var i = 0; i < urdf.joints.length; i++) {
      var jt = urdf.joints[i];
      var jg = new THREE.Group();
      jg.matrixAutoUpdate = false;
      jg.matrix.copy(composeMatrix(jt.xyz, jt.rpy));
      var rg = new THREE.Group();
      rg.name = jt.child;
      jg.add(rg);
      var parent = linkNodes[jt.parent];
      if (!parent) continue;   // 拓扑异常：跳过
      parent.add(jg);
      linkNodes[jt.child] = rg;
      jointNodes[jt.name] = Object.assign({}, jt, {
        node: rg, axis: new THREE.Vector3(jt.axis[0], jt.axis[1], jt.axis[2]).normalize()
      });
      target[jt.name] = 0;
      current[jt.name] = 0;
    }

    // Each link may have any number of visual geometries.
    Object.keys(urdf.links).forEach(function (lname) {
      var linkNode = linkNodes[lname];
      if (!linkNode) return;
      urdf.links[lname].visuals.forEach(function (vis) {
        var geo = vis.size ? new THREE.BoxGeometry(...vis.size) : geoms[vis.file];
        if (vis.cylinder) {
          var [radius, length] = vis.cylinder;
          geo = new THREE.CylinderGeometry(radius, radius, length, 24).rotateX(Math.PI / 2);
        }
        if (!geo) return;
        var col = vis.color || [0.7, 0.7, 0.7, 1];
        var mat = new THREE.MeshStandardMaterial({
          color: new THREE.Color(col[0], col[1], col[2]),
          metalness: 0.35, roughness: 0.55, flatShading: true
        });
        var mesh = new THREE.Mesh(geo, mat);
        var holder = new THREE.Object3D();
        holder.matrixAutoUpdate = false;
        holder.matrix.copy(composeMatrix(vis.xyz, vis.rpy));
        holder.add(mesh);
        linkNode.add(holder);
      });
    });
  }

  // ==================================================================
  // 场景 / 相机 / 交互
  // ==================================================================
  function initScene() {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x0b0f14, 1);
    if ("outputEncoding" in renderer && THREE.sRGBEncoding !== undefined) {
      renderer.outputEncoding = THREE.sRGBEncoding;
    }
    boxEl.appendChild(renderer.domElement);

    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(45, 1, 0.01, 50);

    scene.add(new THREE.HemisphereLight(0xdfe9ff, 0x20262e, 1.05));
    var d1 = new THREE.DirectionalLight(0xffffff, 1.15); d1.position.set(0.8, 1.4, 1.0); scene.add(d1);
    var d2 = new THREE.DirectionalLight(0xffffff, 0.5); d2.position.set(-1.0, 0.6, -0.8); scene.add(d2);

    var grid = new THREE.GridHelper(1.2, 12, 0x2a3540, 0x1a222b);
    grid.position.y = 0;
    scene.add(grid);

    bindControls();
    resize();
    window.addEventListener("resize", resize);
    if (window.ResizeObserver) new ResizeObserver(resize).observe(boxEl);
    updateCamera();
  }

  function updateCamera() {
    var sp = Math.sin(orbit.phi), cp = Math.cos(orbit.phi);
    camera.position.set(
      TARGET.x + orbit.r * sp * Math.sin(orbit.theta),
      TARGET.y + orbit.r * cp,
      TARGET.z + orbit.r * sp * Math.cos(orbit.theta)
    );
    camera.lookAt(TARGET.x, TARGET.y, TARGET.z);
  }

  function bindControls() {
    var el = renderer.domElement;
    el.style.touchAction = "none";
    el.addEventListener("pointerdown", function (e) {
      drag = { x: e.clientX, y: e.clientY };
      el.setPointerCapture(e.pointerId);
    });
    el.addEventListener("pointermove", function (e) {
      if (!drag) return;
      var dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX; drag.y = e.clientY;
      orbit.theta -= dx * 0.008;
      orbit.phi = Math.max(0.15, Math.min(Math.PI - 0.15, orbit.phi - dy * 0.008));
      updateCamera();
    });
    el.addEventListener("pointerup", function (e) {
      drag = null;
      try { el.releasePointerCapture(e.pointerId); } catch (err) { /* ignore */ }
    });
    el.addEventListener("pointercancel", function () { drag = null; });
    el.addEventListener("wheel", function (e) {
      e.preventDefault();
      orbit.r = Math.max(0.25, Math.min(4.0, orbit.r * Math.exp(e.deltaY * 0.001)));
      updateCamera();
    }, { passive: false });
  }

  function resize() {
    if (!renderer || !boxEl) return;
    var w = boxEl.clientWidth || 1, h = boxEl.clientHeight || 1;
    renderer.setSize(w, h, false);
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }

  // ==================================================================
  // 每帧：平滑插值到目标角
  // ==================================================================
  function animate() {
    requestAnimationFrame(animate);
    if (!ready) return;
    var k = 0.25;
    Object.keys(jointNodes).forEach(function (name) {
      var t = target[name] || 0;
      current[name] += (t - current[name]) * k;
      var jn = jointNodes[name];
      if (jn.type === "prismatic") {
        jn.node.position.copy(jn.axis).multiplyScalar(current[name]);
      } else if (jn.type !== "fixed") {
        jn.node.quaternion.setFromAxisAngle(jn.axis, current[name]);
      }
    });
    renderer.render(scene, camera);
  }

  // ==================================================================
  // 状态同步（被 app.js 调用）
  // ==================================================================
  function update(joints, connected, gripper) {
    connectedNow = connected !== false ? !!connected : connectedNow;
    if (!ready) {
      pendingJoints = joints;
      pendingGripper = gripper;
      pendingConnected = connectedNow;
      return;
    }
    applyJoints(joints, gripper);
  }

  function applyJoints(joints, gripper) {
    var n = 0;
    for (var i = 0; i < joints.length; i++) {
      var j = joints[i];
      var name = ID2JOINT[j.id];
      if (!name || !jointNodes[name]) continue;
      if (typeof j.q === "number" && isFinite(j.q)) {
        target[name] = j.q;
        n++;
      }
    }
    Object.keys(jointNodes).forEach(function (name) {
      if (name !== "sim_gripper" && !name.startsWith("gripper_")) return;
      var value = gripper && gripper.model_joints && gripper.model_joints[name];
      if (!connectedNow) target[name] = 0;
      else if (Number.isFinite(value)) target[name] = value;
    });
    haveMapping = n > 0;
    if (n > 0) lastSyncAt = Date.now();
    updateBadge();
  }

  function updateBadge() {
    if (!badgeEl) return;
    if (!connectedNow) {
      badgeEl.textContent = "未连接";
      badgeEl.className = "badge badge-off";
    } else if (!haveMapping) {
      badgeEl.textContent = "无同步数据（缺 sign/m0 映射）";
      badgeEl.className = "badge badge-hw";
    } else {
      badgeEl.textContent = "同步中 · " + new Date().toLocaleTimeString();
      badgeEl.className = "badge badge-on";
    }
  }

  function resetView() {
    orbit.r = DEFAULT_ORBIT.r;
    orbit.theta = DEFAULT_ORBIT.theta;
    orbit.phi = DEFAULT_ORBIT.phi;
    updateCamera();
  }

  // ==================================================================
  // 初始化
  // ==================================================================
  function init() {
    boxEl = document.getElementById(BOX_ID);
    if (!boxEl) return;
    hintEl = document.getElementById("simViewHint");
    badgeEl = document.getElementById("simViewTag");

    try {
      initScene();
    } catch (e) {
      if (hintEl) hintEl.textContent = "WebGL 初始化失败：" + (e && e.message);
      return;
    }

    var rb = document.getElementById("btnSimReset");
    if (rb) rb.addEventListener("click", resetView);

    fetch(URDF_URL)
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status + " " + URDF_URL);
        return r.text();
      })
      .then(function (text) {
        var urdf = parseURDF(text);
        // 去重后并行加载所有 mesh
        var files = {};
        Object.keys(urdf.links).forEach(function (l) {
          urdf.links[l].visuals.forEach(function (v) { if (v.file) files[v.file] = true; });
        });
        return Promise.all(Object.keys(files).map(function (f) {
          return loadMesh("/urdf/" + f).then(function (g) { return [f, g]; })
            .catch(function (e) {
              console.warn("[SimView] mesh 加载失败 " + f + "：" + (e && e.message));
              return [f, null];
            });
        })).then(function (arr) {
          var geoms = {};
          arr.forEach(function (kv) { if (kv[1]) geoms[kv[0]] = kv[1]; });
          return { urdf: urdf, geoms: geoms };
        });
      })
      .then(function (d) {
        buildRobot(d.urdf, d.geoms);
        ready = true;
        if (hintEl) hintEl.hidden = true;
        connectedNow = pendingConnected;
        if (pendingJoints) {
          applyJoints(pendingJoints, pendingGripper);
          pendingJoints = null;
          pendingGripper = null;
        }
        else updateBadge();
        animate();
      })
      .catch(function (e) {
        console.error("[SimView] 初始化失败：", e);
        if (hintEl) hintEl.textContent = "模型加载失败：" + (e && e.message);
        if (badgeEl) { badgeEl.textContent = "加载失败"; badgeEl.className = "badge badge-off"; }
      });
  }

  // 对外接口（app.js 在状态帧里调用 update）
  window.SimView = { update: update, resetView: resetView };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
