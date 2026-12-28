"""Removable sitting places in the bays of an exported mudhif. Y up, metres."""
from io import BytesIO
from itertools import pairwise
from math import isfinite
from numbers import Real

import numpy as np
import trimesh

from .grammar import Bounds, TOL, paved_below
from .io import _linearize_glb, _pack_glb, _parse_glb
from .mudhif import DOOR, FLOOR
from .street import _append_parts
from .surfaces import _material, _paint


_DYES = np.array([(202, 152, 80), (237, 202, 133), (93, 52, 32), (167, 69, 39)])


def _layout(scene, width, length, inset):
    earth, obstacles = [], []
    feet = {'left': [], 'right': []}
    for mesh in scene.geometry.values():
        low, high = mesh.bounds
        box = Bounds(tuple(low), tuple(high))
        role = mesh.metadata.get('role')
        if role == 'floor':
            earth.append(box)
        elif role == 'sitting-pad':
            raise ValueError('Hall already furnished')
        elif low[1] < FLOOR+.02:
            obstacles.append(box)
            if role == 'bundle' and abs(low[1]-FLOOR) < TOL:
                feet['left' if high[0] < 0 else 'right'].append(box)
    if not earth or len(feet['left']) < 2 or len(feet['left']) != len(feet['right']):
        raise ValueError('Expected a mudhif floor and paired rib feet')
    for row in feet.values():
        row.sort(key=lambda b: b.low[2])
    for a, b in zip(*feet.values(), strict=True):
        if a.overlap(b, 2) <= TOL:
            raise ValueError('Unpaired rib feet')

    for side, row in feet.items():
        if side == 'left':
            x = min(b.low[0] for b in earth)+inset
            x0, x1 = x, x+width
        else:
            x = max(b.high[0] for b in earth)-inset
            x0, x1 = x-width, x
        if (side == 'left' and x1 > -DOOR/2) or (side == 'right' and x0 < DOOR/2):
            raise ValueError('Keep the full door-width aisle clear')
        for i, (front, rear) in enumerate(pairwise(row)):
            start, end = front.high[2], rear.low[2]
            if end-start < length:
                raise ValueError(f'Pad too long for {side} bay {i}')
            centre = (start+end)/2
            pad = Bounds((x0, FLOOR, centre-length/2), (x1, FLOOR+.02, centre+length/2))
            if not paved_below(pad, earth):
                raise ValueError(f'Missing floor under {side} bay {i}')
            if any(pad.intersects(b) for b in obstacles):
                raise ValueError(f'Obstructed {side} bay {i}')
            yield f'{side}.{i}', pad


def _woven_pad(box, material):
    """Closed slab with a two-over-two twill drawn in the top vertex colours.

    Share the same edge cuts between the face, binding and underside so the
    exported triangles meet even at the ends of the short rows.
    """
    x, y, z = box.low
    u, v, w = box.high
    nx, nz = (max(4, round(box.span(axis)/.025)) for axis in (0, 2))
    # Share a top vertex only where the dye agrees, keeping the edges crisp.
    i, j = np.indices((nx, nz))
    across = np.minimum(i, nx-1-i)
    edge = np.minimum(across, np.minimum(j, nz-1-j))
    warp = (across+j) % 4 < 2
    dye = np.where(edge == 0, 2, np.where(edge == 2, 3, warp))
    start = i*(nz+1)+j
    corners = start[..., None] + [0, 1, nz+2, 0, nz+2, nz+1]
    keys, ids = np.unique(corners*len(_DYES)+dye[..., None], return_inverse=True)
    indices, colors = np.divmod(keys, len(_DYES))
    top = np.empty((nx+1, nz+1, 3))
    top[..., 0] = np.linspace(x, u, nx+1)[:, None]
    top[..., 1] = v
    top[..., 2] = np.linspace(z, w, nz+1)
    rim = np.vstack((top[0, :-1], top[:-1, -1], top[-1, :0:-1], top[:0:-1, 0]))
    sole = rim.copy()
    sole[:, 1] = y
    end = np.roll(sole, -1, axis=0)
    centre = np.full_like(end, [(x+u)/2, y, (z+w)/2])
    binding = np.stack((rim, sole, end, rim, end, np.roll(rim, -1, axis=0),
                        end, sole, centre), axis=1).reshape(-1, 3)
    vertices = np.vstack((top.reshape(-1, 3)[indices], binding))
    faces = np.vstack((ids.reshape(-1, 3), np.arange(len(keys), len(vertices)).reshape(-1, 3)))
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    rgb = np.vstack((_DYES[colors], np.tile(_DYES[2], (len(binding), 1))))
    _paint(mesh, material, rgb, _DYES[1], 255)
    return mesh


def sitting_pads(hall: bytes, *, width=.65, length=1.50, inset=.25) -> bytes:
    """Fit one 20 mm pad per side per bay before optional ``bank_landing``.

    Design study, not a furnishing reconstruction. Measure each clear gap
    independently; inset is from the outer edge of the earthen floor. Assumes
    native box-shaped feet and floor, with no transforms. Retain the original
    hall bill (loose furnishings excluded) and one editable node per pad.
    """
    if any(isinstance(d, bool) or not isinstance(d, Real) or not isfinite(d) or d <= TOL
           for d in (width, length, inset)):
        raise ValueError('Expected positive finite pad dimensions and inset')
    out, blob = _parse_glb(hall)
    nodes = out['nodes']
    if (len(out['scenes']) != 1 or out['scenes'][0]['nodes'] != list(range(len(nodes)))
            or sorted(n.get('mesh', -1) for n in nodes) != list(range(len(out['meshes'])))
            or any(set(n)-{'mesh', 'name', 'extras'} for n in nodes)):
        raise ValueError('Expected a native flat hall before site assembly')
    scene = trimesh.load_scene(BytesIO(hall), file_type='glb')
    seats = trimesh.Scene()
    straw = _material({}, 'woven-reed', _DYES[1], .95, 0.)
    for name, pad in _layout(scene, width, length, inset):
        mesh = _woven_pad(pad, straw)
        mesh.metadata = dict(primitive_id=name, role='sitting-pad', substance='thatch')
        seats.add_geometry(mesh, geom_name=name, node_name=name, metadata=mesh.metadata)
    roots = dict(name='seat', children=out['scenes'][0]['nodes'])
    _append_parts(out, blob, roots, *_parse_glb(_linearize_glb(seats.export(file_type='glb'))))
    out['buffers'][0]['byteLength'] = len(blob)
    return _pack_glb(out, blob)
