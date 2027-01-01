"""Expose DeepArm joint and kinematics capabilities on local MCP stdio."""

import argparse
from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field, FiniteFloat

from .capabilities import ArmCapabilities, simulation_capabilities

JointId = Annotated[int, Field(strict=True, ge=1, le=6)]
JointIds = Annotated[list[JointId], Field(min_length=1, max_length=6)]
ArmAngles = Annotated[list[FiniteFloat], Field(min_length=5, max_length=5)]
PoseRow = Annotated[list[FiniteFloat], Field(min_length=4, max_length=4)]
Pose = Annotated[list[PoseRow], Field(min_length=4, max_length=4)]


class JointTarget(BaseModel, extra="forbid"):
    id: JointId
    position_rad: FiniteFloat


def create_server(capabilities: ArmCapabilities):
    server = FastMCP("DeepArm joint simulation")
    readonly = ToolAnnotations(readOnlyHint=True, openWorldHint=False)

    @server.tool(annotations=readonly, structured_output=True)
    def joint_status(joint_ids: JointIds | None = None) -> dict[str, Any]:
        """Read selected joints or all joints, including feedback freshness and absolute position limits."""
        return capabilities.joint_status(joint_ids)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, openWorldHint=False), structured_output=True)
    def joint_command(targets: Annotated[list[JointTarget], Field(min_length=1, max_length=6)]) -> dict[str, Any]:
        """Submit an absolute position batch. Use URDF radians for IDs 1–5 and motor radians for gripper ID 6. An accepted goal is not measured arrival."""
        return capabilities.joint_command((target.id, target.position_rad) for target in targets)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, openWorldHint=False), structured_output=True)
    def cancel_motion() -> dict[str, Any]:
        """Withdraw the active target and hold measured position; check joint_status to verify rest."""
        return capabilities.cancel_motion()

    @server.tool(annotations=readonly, structured_output=True)
    def forward_kinematics(joint_angles_rad: ArmAngles) -> dict[str, Any]:
        """Compute base_link to tool_tcp pose from URDF radians ordered by IDs 1–5. Translation is in metres."""
        return capabilities.forward_kinematics(joint_angles_rad)

    @server.tool(annotations=readonly, structured_output=True)
    def inverse_kinematics(pose: Pose, seed_rad: ArmAngles, require_orientation: bool = False) -> dict[str, Any]:
        """Solve a base_link to tool_tcp pose (4×4, metres) from a five-angle URDF seed. A converged endpoint does not certify the path."""
        return capabilities.inverse_kinematics(pose, seed_rad, require_orientation)

    return server


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    with simulation_capabilities() as capabilities:
        create_server(capabilities).run(transport="stdio")


if __name__ == "__main__":
    main()
