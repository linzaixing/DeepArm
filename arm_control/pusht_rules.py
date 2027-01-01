"""Image-based PushT rules. No simulator state, rollouts, or recorded actions."""

import math

import numpy as np
from shapely.affinity import rotate, translate
from shapely.geometry import LineString, Point, Polygon

# Measured nominal outline in the workpiece frame, in metres. This geometry
# and a calibrated image-to-table transform are portable task inputs.
OUTLINE = np.array([(-.056, -.013), (-.014, -.013), (-.014, -.077), (.014, -.077),
                    (.014, -.013), (.056, -.013), (.056, .013), (-.056, .013)])
SHAPE = Polygon(OUTLINE)
CENTER = np.array(SHAPE.centroid.coords[0])
TOOL_RADIUS = .009
NEXT = np.roll(OUTLINE, -1, axis=0)
SIDES = NEXT - OUTLINE
LENGTHS = np.linalg.norm(SIDES, axis=1)


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array(((c, -s), (s, c)))


def silhouette_overlap(pose, goal):
    def place(p):
        return translate(rotate(SHAPE, p[2], origin=(0, 0), use_radians=True), *p[:2])
    return float(place(pose).intersection(place(goal)).area / SHAPE.area)


def fit_tee(rgb, pixel_to_table):
    """Register the orange silhouette against the measured outline."""
    import cv2
    from scipy.optimize import least_squares

    hsv = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (2, 95, 100), (27, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours or cv2.contourArea(contour := max(contours, key=cv2.contourArea)) < 120:
        raise ValueError('missing visible T silhouette')
    x, y = contour.reshape(-1, 2)[::max(1, len(contour) // 140)].T
    points = pixel_to_table(x, y)
    center = points.mean(axis=0)

    def residual(pose):
        local = (points - pose[:2]) @ rotation(pose[2])
        delta = local[:, None, :] - OUTLINE
        t = np.clip(np.sum(delta * SIDES, axis=-1) / LENGTHS**2, 0, 1)
        return np.linalg.norm(delta - t[:, :, None] * SIDES, axis=-1).min(axis=1)

    guesses = []
    for yaw in np.linspace(-math.pi, math.pi, 48, endpoint=False):
        guess = np.r_[center - rotation(yaw) @ CENTER, yaw]
        guesses.append((np.mean(residual(guess)**2), guess))
    best = min((least_squares(residual, q, max_nfev=30, diff_step=1e-4)
                for _, q in sorted(guesses, key=lambda item: item[0])[:4]), key=lambda fit: fit.cost)
    if np.sqrt(2 * best.cost / len(points)) > .0025:
        raise ValueError('T silhouette is occluded or does not match the outline')
    return tuple(float(v) for v in best.x)


def choose_push(pose, goal, blocked=()):
    """Rank straight pushes by first-order translation and torque about the centroid.

    This geometric ranking is not a simulated trial. It is recomputed after
    every physical push and needs no scene-specific actions or friction fit.
    """
    r = rotation(pose[2])
    xy = np.asarray(pose[:2])
    goal_xy = np.asarray(goal[:2])
    center = xy + r @ CENTER
    theta = math.remainder(goal[2] - pose[2], math.tau)
    error = goal_xy + rotation(goal[2]) @ CENTER - center
    current = float(error @ error + (.046 * theta)**2)
    best = None
    for i, (p, edge, length) in enumerate(zip(OUTLINE, SIDES, LENGTHS, strict=True)):
        normal = np.array([edge[1], -edge[0]]) / length
        for f in (.14, .29, .5, .71, .86):
            contact = p + f * edge
            for skew in (0., -.28, .28):
                outside = rotation(skew) @ normal
                # Regions beside the concave stem may be blocked by the crossbar.
                # Use the closest point on this face as the first contact,
                # including for an oblique direction.
                touch = contact + normal * TOOL_RADIUS
                start = touch + outside * .018
                if (LineString((touch + outside * .0005, start)).distance(SHAPE) < TOOL_RADIUS - .0002
                        or Point(start).distance(SHAPE) < TOOL_RADIUS + .004):
                    continue
                direction = -r @ outside
                lever = float((contact[0] - CENTER[0]) * (-outside[1]) - (contact[1] - CENTER[1]) * (-outside[0]))
                gain = 1 / (1 + (lever / .038)**2)
                for travel in (.0006, .0012, .0022, .004, .007, .012, .020, .030, .044):
                    key = (i, f, skew, travel)
                    if key in blocked:
                        continue
                    follow = gain * travel
                    new_error = error - direction * follow
                    new_theta = theta - follow * lever / .038**2
                    score = float(new_error @ new_error + (.046 * new_theta)**2)
                    end = xy + r @ contact + direction * travel
                    if not (-.185 < end[0] < .185 and -.61 < end[1] < -.29):
                        continue
                    if best is None or score < best[0]:
                        best = score, key, tuple(touch - outside * TOOL_RADIUS), math.degrees(math.atan2(outside[1], outside[0])), travel
    return best[1:] if best and best[0] < current else None
