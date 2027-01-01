"""Split the fused A3 jaw STL at the end of its guide, retaining source coordinates."""

from pathlib import Path

import numpy as np
import trimesh


def main():
    meshes = Path(__file__).resolve().parents[1] / 'arm_control' / 'urdf' / 'meshes'
    source = trimesh.load_mesh(meshes / 'jaw.stl')
    plane = (0., 0., .0536)
    guide = source.slice_plane(plane, (0, 0, -1), cap=True, engine='earcut')
    fingers = source.slice_plane(plane, (0, 0, 1), cap=True, engine='earcut')
    assert not np.any(np.ptp(np.sign(fingers.triangles[:, :, 0]), axis=1)), 'split crosses a finger'
    pieces = {'guide': guide}
    for side, sign in (('left', -1), ('right', 1)):
        faces = np.flatnonzero(sign * fingers.triangles_center[:, 0] > 0)
        pieces[side] = fingers.submesh([faces], append=True, repair=False)
        assert pieces[side].is_watertight
    for name, mesh in pieces.items():
        mesh.export(meshes / f'jaw_{name}.stl')
        print(f'{name}: {len(mesh.faces)} faces, bounds in mm {1000 * mesh.bounds}')


if __name__ == '__main__':
    main()
