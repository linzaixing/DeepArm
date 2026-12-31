"""Headless 2D PushT failure visualization using OpenCV (no display needed)."""
from __future__ import annotations

import math
import numpy as np
import cv2


def _rot_ring(local_vertices, pose):
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    return [(x + c * vx - s * vy, y + s * vx + c * vy) for vx, vy in local_vertices]


def render_push_pair(result: dict, goal_local_vertices) -> bytes:
    trace = result.get("trace") or []
    last = trace[-1] if trace else {}
    before_pose = tuple(result["initial_pose"]) if not trace else tuple(last["pose_before"])
    after_pose = tuple(result["final_pose"])

    scale = 0.5
    panel_w = panel_h = 256
    img = np.full((panel_h + 26, panel_w * 2 + 8, 3), (245, 246, 248), dtype=np.uint8)

    goal_ring = _rot_ring(goal_local_vertices, tuple(result["goal"]))
    for panel_idx, pose, title in ((0, before_pose, "Before last push"), (1, after_pose, "After last push")):
        ox = panel_idx * (panel_w + 8)
        cv2.rectangle(img, (ox, 20), (ox + panel_w - 1, 20 + panel_h - 1), (255, 255, 255), -1)
        cv2.rectangle(img, (ox, 20), (ox + panel_w - 1, 20 + panel_h - 1), (180, 185, 195), 1)
        g_pts = np.array([[int(round(ox + px * scale)), int(round(20 + py * scale))] for px, py in goal_ring])
        cv2.polylines(img, [g_pts], True, (30, 170, 60), 2)
        b_pts = np.array([[int(round(ox + px * scale)), int(round(20 + py * scale))]
                          for px, py in _rot_ring(result["local_vertices"], pose)])
        cv2.fillPoly(img, [b_pts], (35, 145, 240))
        cv2.polylines(img, [b_pts], True, (10, 85, 160), 1)
        px, py = result["pusher"] if panel_idx == 1 else result["initial_pusher"]
        cv2.circle(img, (int(round(ox + px * scale)), int(round(20 + py * scale))), 7, (220, 100, 40), -1)
        if panel_idx == 0 and last.get("contact_point"):
            cx, cy = last["contact_point"]
            ex, ey = last.get("push_end", (cx, cy))
            cv2.circle(img, (int(round(ox + cx * scale)), int(round(20 + cy * scale))), 4, (20, 20, 210), -1)
            cv2.line(img, (int(round(ox + cx * scale)), int(round(20 + cy * scale))),
                     (int(round(ox + ex * scale)), int(round(20 + ey * scale))), (20, 20, 210), 2)
        cv2.putText(img, title, (ox + 6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1)

    info = f"cov={result['coverage']:.3f} pos={result['pos_err']:.1f}px ang={result['angle_err_deg']:.1f}deg"
    if last.get("push") and isinstance(last["push"], dict):
        p = last["push"]
        info += f" side={p.get('side')} a={p.get('angle_deg')} d={p.get('travel')}"
    cv2.putText(img, info[:75], (6, panel_h + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1)

    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()
