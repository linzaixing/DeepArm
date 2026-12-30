"""Browser acceptance of the DeepArm console against the real MuJoCo backend."""

import argparse
import asyncio
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.async_api import async_playwright, expect


SERVER = """
import asyncio
import sys
from pathlib import Path
import uvicorn
from arm_web import app as web
web.TRAJ_DIR = Path(sys.argv[2]) / 'trajectories'
web.CART_BB_DIR = Path(sys.argv[2]) / 'logs'
original = web.manager._ik_entry_gates
async def delayed(*args):
    await asyncio.sleep(.6)
    return await original(*args)
web.manager._ik_entry_gates = delayed
uvicorn.run(web.app, host='127.0.0.1', port=int(sys.argv[1]), proxy_headers=False, log_level='warning')
"""

PAD = """
window.testPad = {
  id: 'Virtual standard PS4', mapping: 'standard', axes: [0,0,0,0],
  buttons: Array.from({length: 17}, () => ({pressed: false, value: 0})),
};
Object.defineProperty(navigator, 'getGamepads', {value: () => [window.testPad]});
window.sent = [];
const send = WebSocket.prototype.send;
WebSocket.prototype.send = function (payload) {
  window.sent.push(JSON.parse(payload));
  return send.call(this, payload);
};
window.latest = {};
const NativeSocket = WebSocket;
window.WebSocket = class extends NativeSocket {
  constructor(...args) {
    super(...args);
    this.addEventListener('message', e => {
      const m = JSON.parse(e.data);
      if (m.type === 'state') window.latest = m;
    });
  }
};
"""


async def wait(page, expression, timeout=6000):
    await page.wait_for_function(expression, timeout=timeout)


async def pad_button(page, index):
    await page.evaluate("i => testPad.buttons[i] = {pressed: true, value: 1}", index)
    await asyncio.sleep(.12)
    await page.evaluate("i => testPad.buttons[i] = {pressed: false, value: 0}", index)


async def connect(page, url):
    page.on("dialog", lambda d: d.accept())
    # Motion acceptance uses live feedback; avoid software GPU rendering and
    # the synthetic MJPEG loops competing with the browser's input scheduler.
    await page.route('**/static/sim_view.js', lambda route: route.abort())
    await page.route('**/video.mjpg*', lambda route: route.abort())
    await page.add_init_script(PAD)
    await page.goto(url, wait_until="domcontentloaded")
    await page.locator('input[name=connMode][value=sim]').check()
    await page.locator('#btnConnect').click()
    await expect(page.locator('#btnEnable')).to_be_enabled(timeout=12000)
    await page.locator('#btnEnable').click()
    await wait(page, 'latest.enabled && latest.joints.length === 5 && latest.gripper !== null')


async def gamepad(page):
    await page.evaluate('sent.length = 0; testPad.axes[0] = .7')
    await page.locator('#gpEnable').check()
    await expect(page.locator('#gpStatus')).to_have_text('已连接')
    await asyncio.sleep(1.0)
    await expect(page.get_by_text('校准完成', exact=False)).to_have_count(0)
    assert not await page.evaluate('sent.some(m => m.type === "jog" && m.id === 1)')
    await page.evaluate('testPad.axes[0] = 0')
    await expect(page.get_by_text('校准完成', exact=False)).to_be_visible(timeout=12000)
    await page.evaluate('testPad.axes[0] = .7')
    await pad_button(page, 2)
    await expect(page.locator('#gpMode')).to_contain_text('切换中')
    requests = await page.evaluate('sent.slice(sent.findIndex(m => m.type === "set_cart_mode"))')
    assert not any(m['type'] in ('cart_jog', 'jog') for m in requests), requests
    await wait(page, 'latest.cart_mode && !latest.cart_entering')
    await expect(page.locator('#gpMode')).to_have_text('笛卡尔（逆运动学）')
    await asyncio.sleep(.12)
    requests = await page.evaluate('sent.slice(sent.findIndex(m => m.type === "set_cart_mode"))')
    assert not any(m['type'] in ('cart_jog', 'jog') for m in requests), requests
    await page.evaluate('testPad.axes[0] = 0')
    await asyncio.sleep(.10)
    q0 = await page.evaluate('latest.joints[0].pos')
    await page.evaluate('testPad.axes[0] = .75')
    await page.wait_for_function('q => Math.abs(latest.joints[0].pos - q) > .018', arg=q0)
    await page.evaluate('testPad.axes[0] = 0')
    await pad_button(page, 2)
    await wait(page, '!latest.cart_mode && latest.motion === "idle"')
    await expect(page.locator('#gpMode')).to_have_text('关节（正运动学）')
    start = await page.evaluate('latest.joints[0].pos')
    await page.evaluate('testPad.axes[0] = .75')
    await page.wait_for_function('q => latest.joints[0].pos < q - .012', arg=start)
    await page.evaluate('testPad.axes[0] = 0')
    await page.locator('#btnRcmToggle').click()
    await wait(page, 'latest.rcm_mode && !latest.cart_mode && latest.rcm_pivot.length === 3')
    await page.locator('#btnRcmToggle').click()
    await wait(page, '!latest.rcm_mode && latest.motion === "idle"')
    await pad_button(page, 8)
    await wait(page, '!latest.enabled && !latest.running')
    await pad_button(page, 2)
    await wait(page, 'latest.errors.some(s => s.includes("拒绝进入笛卡尔模式：未使能"))')
    await expect(page.locator('#gpMode')).to_have_text('关节（正运动学）')
    print('PASS: Square waits for confirmation and neutral; Cartesian and joint feedback move; RCM, Share estop, disabled IK refusal')


async def recording(page, root):
    await page.locator('#chkCompliant').click()
    await wait(page, 'latest.compliant && latest.motion === "compliant"')
    await page.locator('#chkCompliant').click()
    await wait(page, '!latest.compliant && latest.motion === "idle"')
    await page.locator('#chkTeachEnabled').check()
    await page.locator('#btnRecStart').click()
    await wait(page, 'latest.teaching === "recording" && latest.rec.n >= 4')
    await page.locator('#btnGripClose').click()
    await wait(page, 'latest.gripper.pos > .12')
    await asyncio.sleep(.20)
    await page.locator('#btnGripOpen').click()
    await wait(page, 'latest.gripper.pos < .025')
    await page.locator('#markLabel').fill('browser checkpoint')
    await page.locator('#btnMark').click()
    await page.locator('#btnRecPause').click()
    await wait(page, 'latest.teaching === "paused"')
    count = await page.evaluate('latest.rec.n')
    await asyncio.sleep(.12)
    assert await page.evaluate('latest.rec.n') == count
    await page.locator('#btnRecResume').click()
    await page.wait_for_function('n => latest.rec.n > n && latest.teaching === "recording"', arg=count)
    await page.locator('#btnRecPause').click()
    await wait(page, 'latest.teaching === "paused"')
    await page.locator('#chkTeachEnabled').uncheck()
    await wait(page, 'latest.teaching === "idle" && latest.motion === "idle"')
    take_item = page.locator('#trajList .traj-item').filter(has_text='teach_')
    await expect(take_item).to_have_count(1)
    path, = (root / 'trajectories').glob('teach_*.json')
    take = json.loads(path.read_text())
    assert take['markers'][0]['label'] == 'browser checkpoint'
    assert take['ids'] == list(range(1, 7)) and len(take['samples']) > count
    assert max(row['q'][5] for row in take['samples']) > .12
    await take_item.locator('button').click()
    await wait(page, 'latest.replaying')
    await wait(page, 'latest.replaying && latest.gripper.pos > .06')
    await wait(page, '!latest.replaying && latest.motion === "idle"')
    print('PASS: compliant on/off; teach/mark/pause/resume; unchecking while paused saves six axes and stops; replay returns idle')


async def basic_controls(page):
    first = page.locator('#jointList .joint-row').first
    await wait(page, '!latest.camera.available')
    await page.locator('#btnGripClose').click()
    await wait(page, 'latest.gripper.pos > 1.55', timeout=12000)
    await page.locator('#btnGripOpen').click()
    await wait(page, 'Math.abs(latest.gripper.pos) < .04', timeout=12000)
    await page.locator('#btnPlanCapture').click()
    await wait(page, 'latest.plan.n === 1')
    await first.locator('[data-delta="0.05"]').click()
    await wait(page, 'latest.joints[0].pos > .045 && Math.abs(latest.joints[0].vel) < .025')
    await page.locator('#btnPlanCapture').click()
    await wait(page, 'latest.plan.n === 2')
    await page.locator('#btnPlanBuild').click()
    await expect(page.locator('#trajList .traj-name').filter(has_text='plan_')).to_have_count(1)
    await page.locator('#btnHome').click()
    await wait(page, 'Math.abs(latest.joints[0].pos) < .008 && Math.abs(latest.joints[0].vel) < .025')
    await page.locator('#btnPlanRun').click()
    await wait(page, 'latest.replaying')
    await wait(page, '!latest.replaying && latest.joints[0].pos > .035')
    await page.locator('#btnPlanClear').click()
    await wait(page, 'latest.plan.n === 0')
    await page.locator('#btnHome').click()
    await wait(page, 'Math.abs(latest.joints[0].pos) < .008 && Math.abs(latest.joints[0].vel) < .025')
    await page.locator('#btnDisable').click()
    await wait(page, '!latest.enabled && !latest.running')
    await page.locator('#btnEnable').click()
    await wait(page, 'latest.enabled && latest.running')
    print('PASS: camera unavailable without blocking; measured joint jog and home, empty gripper open/close, plan capture/build/run/clear, disable/enable')


async def run(case):
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock:
        root = Path(tmp)
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
        sock.close()
        url = f'http://127.0.0.1:{port}'
        proc = subprocess.Popen([sys.executable, '-c', SERVER, str(port), tmp])
        try:
            deadline = time.monotonic() + 15
            while True:
                try:
                    with urllib.request.urlopen(url, timeout=.5) as reply:
                        assert reply.status == 200
                    break
                except OSError:
                    assert proc.poll() is None and time.monotonic() < deadline
                    await asyncio.sleep(.1)
            async with async_playwright() as pw:
                browser = await pw.chromium.launch(args=['--no-sandbox', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
                page = await browser.new_page()
                errors = []
                page.on('pageerror', lambda exc: errors.append(str(exc)))
                try:
                    await connect(page, url)
                    if case == 'all':
                        await basic_controls(page)
                    if case in ('all', 'recording'):
                        await recording(page, root)
                    if case in ('all', 'gamepad'):
                        await gamepad(page)
                    await page.locator('#btnDisconnect').click()
                    await wait(page, '!latest.connected')
                    assert not errors, errors
                except Exception:
                    print('Browser errors:', errors, flush=True)
                    print('Recent server logs:', await page.evaluate('(latest.errors || []).slice(-12)'), flush=True)
                    print('Recent requests:', await page.evaluate('sent.slice(-10)'), flush=True)
                    raise
                finally:
                    await browser.close()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=['all', 'gamepad', 'recording'], default='all')
    asyncio.run(run(parser.parse_args().case))
