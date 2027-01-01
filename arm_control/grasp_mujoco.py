"""Drive a contact-only pick, carry and bin drop through local DeepArm MCP."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

from .mujoco_arm import GRIPPER_PAD_GEOMS
from .motion import CARRY_MOTION
from .protocol import ARM_MOTOR_LIMITS

BIN_XY = (.466, -.096)
BIN_RADIUS = .116
BIN_RIM_Z = .130

# Five-axis carry along a high arc, reposition over the mouth, then descend.
CARRY_ROUTE = (
    ("05-swing", (.72, .34, .55, .72, -.42), 235),
    ("06-over-bin", (1.55, -.34, .56, 1.20, -.72), 380),
    ("07-lower", (1.55, -.81, .43, .92, -.64), 280),
)


def _add_workpiece(world):
    # A horizontal side grasp at the native zero pose; the small pedestal stays
    # below the fingertips. The block is never attached to the robot.
    ET.SubElement(world, "geom", name="grasp_pedestal", type="box", pos="-.001 -.316414 .370",
                  size=".043 .044 .034", rgba=".58 .61 .66 1", group="2",
                  contype="2", conaffinity="5", friction=".7 .005 .0001")
    block = ET.SubElement(world, "body", name="grasp_block", pos="-.001 -.316414 .4205")
    ET.SubElement(block, "freejoint", name="grasp_block_free")
    ET.SubElement(block, "geom", name="grasp_block", type="box", size=".016 .014 .016", mass=".055",
                  rgba=".18 .62 .38 1", group="2", contype="4", conaffinity="3", friction=".65 .004 .0001")


def _add_bin_scene(world):
    _add_workpiece(world)
    # The workpiece overhangs this narrow stand so the moving fingers clear it.
    world.find("geom[@name='grasp_pedestal']").set("size", ".014 .036 .034")
    x, y = BIN_XY
    ET.SubElement(world, "geom", name="trash_base_visual", type="cylinder", pos=f"{x} {y} -.022",
                  size=".126 .008", rgba=".19 .38 .50 1", group="2", contype="0", conaffinity="0")
    # An inscribed flat landing surface gives multi-point box contact; the
    # cylinder/box approximation otherwise chatters at rest on a single point.
    ET.SubElement(world, "geom", name="trash_bottom", type="box", pos=f"{x} {y} -.022",
                  size=".088 .088 .008", rgba="0 0 0 0", contype="2", conaffinity="5", solref=".007 1")
    for index in range(12):
        theta = math.tau * index / 12
        px, py = x + .124 * math.cos(theta), y + .124 * math.sin(theta)
        for name, pz, size, color, mask in (
            ("wall", .058, ".008 .034 .072", ".19 .38 .50 .88", "2"),
            ("rim", .127, ".009 .034 .003", ".38 .62 .72 1", "0"),
        ):
            ET.SubElement(world, "geom", name=f"trash_{name}_{index}", type="box", pos=f"{px} {py} {pz}",
                          euler=f"0 0 {theta}", size=size, rgba=color, group="2", contype=mask,
                          conaffinity="5" if mask == "2" else "0")


def run_demo(snapshot=None, *, sort=False, frame=None):
    """Drive the grasp through the production MCP tool over a local session."""
    return asyncio.run(run_demo_async(snapshot, sort=sort, frame=frame))


async def run_demo_async(snapshot=None, *, sort=False, frame=None):
    from mcp.shared.memory import create_connected_server_and_client_session

    from .capabilities import build_simulation_capabilities
    from .mcp import create_server

    lo, hi = ARM_MOTOR_LIMITS[6]
    scene = _add_bin_scene if sort else _add_workpiece
    capabilities = build_simulation_capabilities(stepped=True, engine='mujoco', profile=CARRY_MOTION, scene_setup=scene)
    arm = capabilities.backend
    model, data = arm.model, arm.data
    pads = {model.geom(name).id: name for name in GRIPPER_PAD_GEOMS}
    block = model.geom("grasp_block").id
    pedestal = model.geom("grasp_pedestal").id
    tip = model.body("gripper_tip").id
    commands = []
    mins, maxs = [math.inf] * 5, [-math.inf] * 5
    arm_bin_contact_ticks = 0
    unintended_contact_ticks = 0
    missing_bilateral_ticks = 0
    bin_geoms = {i for i in range(model.ngeom) if model.geom(i).name.startswith("trash_")}
    arm_geoms = {i for i in range(model.ngeom) if model.geom_bodyid[i] and i != block}

    async def call(client, name, args):
        reply = await client.call_tool(name, args)
        if reply.isError or not isinstance(reply.structuredContent, dict):
            raise RuntimeError(f"{name} failed: {reply.content}")
        return reply.structuredContent

    async def command(client, *targets):
        receipt = await call(client, "joint_command", {"targets": [{"id": mid, "position_rad": goal}
                                                                    for mid, goal in targets]})
        if receipt.get("accepted") is not True:
            raise RuntimeError(f"Motion rejected: {receipt}")
        commands.extend([mid, goal] for mid, goal in targets)

    def advance(stage, ticks, on_tick=None, *, carrying=False, settle_axes=None):
        def observe():
            nonlocal arm_bin_contact_ticks, missing_bilateral_ticks, unintended_contact_ticks
            for i, mid in enumerate(range(1, 6)):
                pos = data.joint(capabilities.kinematics.joint_names[i]).qpos[0]
                mins[i], maxs[i] = min(mins[i], pos), max(maxs[i], pos)
            if carrying and not pads.keys() <= contacts_with_block():
                missing_bilateral_ticks += 1
            if any(c.dist <= 0 and ((c.geom1 in bin_geoms and c.geom2 != block)
                                   or (c.geom2 in bin_geoms and c.geom1 != block)) for c in data.contact):
                arm_bin_contact_ticks += 1
            if any(c.dist < -.0001 and block not in (c.geom1, c.geom2)
                   and (c.geom1 in arm_geoms or c.geom2 in arm_geoms) for c in data.contact):
                unintended_contact_ticks += 1
            if on_tick is not None:
                on_tick()
            if frame is not None:
                frame(stage, arm)

        if settle_axes is None:
            arm.advance(ticks, after_tick=observe)
            return
        status = capabilities.advance_until_settled(settle_axes, ticks, after_tick=observe)
        if status['stop_confirmed'] is not True:
            capabilities.cancel_motion()
            raise RuntimeError(f'{stage}: did not settle within the simulated motion budget: {status}')

    def contacts_with_block():
        contacts = set()
        for contact in data.contact:
            a, b = int(contact.geom1), int(contact.geom2)
            if contact.dist <= 0 and block in (a, b):
                contacts.add(b if a == block else a)
        return contacts

    def state(label):
        contacts = contacts_with_block()
        if snapshot is not None:
            snapshot(label, arm)
        return (float(data.body("grasp_block").xpos[2]),
                sorted(pads[i] for i in contacts if i in pads), pedestal in contacts)

    def in_bin():
        px, py, pz = map(float, data.geom_xpos[block])
        velocity = data.joint("grasp_block_free").qvel
        return (math.hypot(px - BIN_XY[0], py - BIN_XY[1]) < BIN_RADIUS - .025
                and -.020 < pz < BIN_RIM_Z - .025
                and model.geom("trash_bottom").id in contacts_with_block()
                and math.hypot(*velocity[:3]) < .02 and math.hypot(*velocity[3:]) < .1)

    try:
        async with create_connected_server_and_client_session(create_server(capabilities)) as client:
            await command(client, (6, lo))
            advance("01-open", 40)
            bottom_z, open_contacts, supported_start = state("01-open")

            await command(client, (6, hi))
            advance("02-grasp", 200)
            _, grasp_contacts, _ = state("02-grasp")
            status = await call(client, "joint_status", {"joint_ids": [6]})
            grip, = status["joints"]
            stalled_motor_rad = grip["position_rad"] if grip["feedback_valid"] else math.nan

            await command(client, (2, .26))
            lift_tip_z = []
            advance("03-lift", 420, lambda: lift_tip_z.append(float(data.xpos[tip, 2])), settle_axes=(1, 2, 3, 4, 5))
            raised_z, lift_contacts, supported_lift = state("03-lift")
            hold_ticks, hold_points = 0, []

            def observe_hold():
                nonlocal hold_ticks
                hold_points.append(tuple(map(float, data.xpos[tip])))
                contacts = contacts_with_block()
                if pads.keys() <= contacts and pedestal not in contacts:
                    hold_ticks += 1

            advance("04-hold", 80, observe_hold)
            hold_z, hold_contacts, supported_hold = state("04-hold")

            route_contacts = []
            release_z = hold_z
            pre_release_points = []
            if sort:
                for stage, goal, ticks in CARRY_ROUTE:
                    await command(client, *enumerate(goal, 1))
                    record_tip = (lambda: pre_release_points.append(tuple(map(float, data.xpos[tip])))) if stage == "07-lower" else None
                    advance(stage, ticks + 150, record_tip, carrying=True, settle_axes=(1, 2, 3, 4, 5))
                    release_z, contact_names, _ = state(stage)
                    route_contacts.append(contact_names)

            await command(client, (6, lo))
            release_stage = "08-release" if sort else "05-release"
            advance(release_stage, 200 if sort else 160)
            final_z, release_contacts, _ = state(release_stage)
            landed = in_bin() if sort else None
            if sort:
                await command(client, *enumerate(CARRY_ROUTE[1][1], 1))
                advance("09-retreat", 435, settle_axes=(1, 2, 3, 4, 5))
                state("09-retreat")
                landed = landed and in_bin()
    finally:
        arm.disable()

    both = sorted(GRIPPER_PAD_GEOMS)
    lift = min(raised_z, hold_z) - bottom_z
    drop = release_z - final_z
    hold_tip_span = max(math.dist(p, hold_points[0]) for p in hold_points)
    lift_overshoot = max(0., max(lift_tip_z) - hold_points[-1][2])
    spans = [math.degrees(hi - lo) for lo, hi in zip(mins, maxs, strict=True)]
    pre_release_span = (max(math.dist(p, pre_release_points[-1]) for p in pre_release_points[-25:])
                        if pre_release_points else None)
    sort_ok = (not sort or (landed and not arm_bin_contact_ticks and missing_bilateral_ticks <= 2
                            and not unintended_contact_ticks
                            and all(p == both for p in route_contacts) and min(spans) >= 25.
                            and pre_release_span < .004))
    return {"success": (sort_ok and supported_start and not open_contacts and lo < stalled_motor_rad < hi - .10
                        and grasp_contacts == lift_contacts == hold_contacts == both
                        and not supported_lift and not supported_hold and hold_ticks == 80 and lift > .045
                        and drop > .04 and not release_contacts and hold_tip_span < .001 and lift_overshoot < .008),
            "motion_commands_mcp": commands, "hold_tip_span_m": hold_tip_span, "lift_overshoot_m": lift_overshoot,
            "arm_joint_travel_deg": spans, "landed_in_bin": landed, "arm_bin_contact_ticks": arm_bin_contact_ticks,
            "unintended_arm_contact_ticks": unintended_contact_ticks,
            "pre_release_tip_span_m": pre_release_span,
            "carry_ticks_missing_bilateral_contact": missing_bilateral_ticks, "route_contacts": route_contacts,
            "grasp_contacts": grasp_contacts, "lift_contacts": lift_contacts,
            "hold_contacts": hold_contacts, "release_contacts": release_contacts,
            "stalled_motor_rad": stalled_motor_rad, "lift_m": lift, "release_drop_m": drop,
            "lift_hold_s": hold_ticks / arm.loop_hz, "block_mass_kg": .055}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, help="optionally save stage PNGs (requires Pillow and MuJoCo GL)")
    parser.add_argument("--pick-only", action="store_true", help="run the shorter straight lift/drop benchmark")
    args = parser.parse_args()
    snapshot = None
    if args.snapshots is not None:
        from PIL import Image

        args.snapshots.mkdir(parents=True, exist_ok=True)

        def snapshot(label, arm):
            camera, options = arm.camera_view()
            camera.lookat[:] = [.19, -.15, .33] if not args.pick_only else [-.001, -.27, .43]
            camera.distance, camera.azimuth, camera.elevation = (1.65 if not args.pick_only else .61), 148., -24.
            with arm._mj.Renderer(arm.model, height=480, width=640) as renderer:
                renderer.update_scene(arm.data, camera, options)
                Image.fromarray(renderer.render()).save(args.snapshots / f"{label}.png")

    result = run_demo(snapshot, sort=not args.pick_only)
    print(json.dumps(result, indent=2))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
