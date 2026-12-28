"""Experimental open apron catches below lined splash plates. Y up, metres.

Design gauge: a rectangular 80 × 40 × 30 mm pocket and a straight 120 mm
cleaning lift. No claim about masonry strength, drainage or overflow.
"""
from dataclasses import dataclass

import numpy as np
import trimesh

from .collector import _nonnegative
from .grammar import Bounds
from .io import _append_float_colors, _pack_glb, _read_vec4
from .maintenance import _solid_box
from .shade import _street


_LENGTH, _WIDTH, _DEPTH = .080, .040, .030


@dataclass(frozen=True)
class CatchFit:
    front_web: float
    floor: float
    margin: float


def _pocket(mesh):
    """Prove one closed, orthogonal shell. Only the mouth may interrupt the top."""
    v, ids = np.unique(mesh.vertices, axis=0, return_inverse=True)
    solid = trimesh.Trimesh(v, ids[mesh.faces], process=False)
    lo, hi = solid.bounds
    x, y, z = (np.unique(col) for col in v.T)
    if (len(x), len(y), len(z)) != (4, 3, 4) or len(v) != 16 or not solid.is_volume:
        raise ValueError('Expected a single recessed catch stone')
    a = np.array([x[1], y[1], z[1]])
    b = np.array([x[2], y[2], z[2]])
    if not np.allclose(b-a, [_LENGTH, _DEPTH, _WIDTH], atol=5e-9, rtol=0):
        raise ValueError('Incorrect catch dimensions')
    # Each oriented triangle must belong to a boundary plane, in the
    # correct region. In particular, a cap above a hollow is not a rim.
    l, r = solid.triangles.min(1), solid.triangles.max(1)
    n = solid.face_normals
    outer = ((r == lo) & (n < 0)) | ((l == hi) & (n > 0))
    rim = (r[:, 0] <= a[0]) | (l[:, 0] >= b[0]) | (r[:, 2] <= a[2]) | (l[:, 2] >= b[2])
    outer[:, 1] &= (r[:, 1] == lo[1]) | rim
    inside = ((r == a) & (n > 0)) | ((l == b) & (n < 0))
    inside[:, 1] &= r[:, 1] == a[1]
    wall = inside.any(1) & (l >= a).all(1) & (r <= b).all(1)
    volume = np.prod(hi-lo)-np.prod(b-a)
    if (not (outer.any(1) | wall).all() or solid.euler_number != 2
            or not np.isclose(solid.volume, volume, rtol=1e-10, atol=0)):
        raise ValueError('Damaged catch floor, walls or rim')
    return Bounds(tuple(lo), tuple(hi)), Bounds(tuple(a), tuple(b))


def _entry(stone, hole, liner, west, rear, obstacles):
    x, _, f = liner.bounds[0]
    h = liner.vertices[liner.vertices[:, 0] == x, 1].max()
    a, floor, front = hole.low
    end, rim, back = hole.high
    # Vertical descent touches the east wall, directly below the lip.
    # Every other allowed ray lies to its west. Maximum travel occurs
    # at the floor, not at the mouth 30 mm higher.
    drop = h-floor
    margin = min(f-front, back-liner.bounds[1, 2]-rear*drop, x-a-west*drop)
    if end != x or margin <= 0:
        raise ValueError('Catch misses liner discharge')
    lows, highs = obstacles
    if np.any(np.all((highs > hole.low) & (lows < [end, rim+.120, back]), axis=1)):
        raise ValueError('Obstructed catch or cleaning lift')
    return CatchFit(front-stone.low[2], floor-stone.low[1], margin)


def _shell(lo, hi, a, b):
    def ring(l, r, y):
        return [(l[0], y, l[2]), (l[0], y, r[2]), (r[0], y, r[2]), (r[0], y, l[2])]

    v = ring(lo, hi, lo[1])+ring(lo, hi, hi[1])+ring(a, b, hi[1])+ring(a, b, a[1])
    quads = [(3, 2, 1, 0), (12, 13, 14, 15)]  # sole and pocket floor
    for base in (0, 4, 8):  # outside, rim, inside
        for i in range(4):
            s, t = base+i, base+(i+1) % 4
            quads.append((s, t, t+4, s+4))
    return np.asarray(v)[np.asarray(quads)[:, [0, 1, 2, 0, 2, 3]].ravel()]


def _recut(h, blob, parent, name, stone, lip, web):
    node, = [h['nodes'][i] for i in parent['children'] if h['nodes'][i]['name'] == name]
    if (set(node) != {'mesh', 'name', 'translation'} or 'matrix' in parent
            or 'rotation' in parent or 'scale' in parent
            or sum(n.get('mesh') == node['mesh'] for n in h['nodes']) != 1):
        raise ValueError('Expected an editable native apron stone')
    lo, hi = np.array(stone.low), np.array(stone.high)
    a = [lip-_LENGTH, hi[1]-_DEPTH, lo[2]+web]
    b = [lip, hi[1], a[2]+_WIDTH]
    if lo[1] != 0 or not np.all(lo < a) or lip >= hi[0] or b[2] >= hi[2]:
        raise ValueError('Catch breaks through apron stone')
    # Native plot-local float32 X can leave a hairline shelf across
    # the entire lip. Pack about the lip instead, fitting the two rounded
    # outer cuts back to the existing joints with a single affine scale.
    # Use half units so near-identity transform optimizations cannot
    # silently discard the joint correction when loading the GLB.
    l, r = np.float32([lo[0]-lip, hi[0]-lip]).astype(float)*2
    scale = (hi[0]-lo[0])/(r-l)
    px = parent['translation'][0]
    node['translation'][0] = lo[0]-l*scale-px
    node['scale'] = [scale, 1., 1.]
    origin = np.add(parent['translation'], node['translation'])
    xyz = np.float32((_shell(lo, hi, a, b)-origin)/node['scale'])
    mesh = h['meshes'][node['mesh']]
    mesh.pop('extras', None)  # no longer a box
    prim, = mesh['primitives']
    attrs = prim['attributes']
    tone = _read_vec4(h, [blob], attrs['COLOR_0'])
    if set(attrs) != {'POSITION', 'COLOR_0'} or not np.all(tone == tone[0]):
        raise ValueError('Expected uniform apron stone')
    # Accessors may be shared by other stones. Repoint only this mesh.
    attrs['COLOR_0'] = _append_float_colors(h, [blob], np.repeat(tone[:1], len(xyz), axis=0))
    for dst, key, data in ((attrs, 'POSITION', xyz), (prim, 'indices', np.arange(len(xyz), dtype='<u4')[:, None])):
        desc = h['accessors'][dst[key]]
        dst[key] = len(h['accessors'])
        h['accessors'].append(dict(desc, bufferView=len(h['bufferViews']), count=len(data), byteOffset=0,
                                   min=data.min(0).tolist(), max=data.max(0).tolist()))
        h['bufferViews'].append(dict(buffer=0, byteOffset=len(blob), byteLength=data.nbytes))
        blob.extend(data.tobytes())


def cut_apron_catches(street: bytes, *, front_web=.00139) -> bytes:
    """Recess each western bearing stone. Check entry separately with
    check_runoff_setting(require_catch=True) at the desired drift and reserve.
    """
    _nonnegative('front web', front_web)
    if not front_web:
        raise ValueError('Expected positive front web')
    h, blob, roots, members, seats = _street(street)
    cuts = {}
    for shade in seats:
        plot = shade.split('.', 1)[1]
        liner = members.get('splash.'+plot+'.liner')
        if liner is None:
            raise ValueError('Expected a lined splash plate')
        x = liner.bounds[0, 0]
        z = liner.bounds[0, 2]
        keys = [k for k, m in members.items() if k.startswith(plot+'.apron.')
                and m.bounds[0, 0] < x < m.bounds[1, 0] and m.bounds[0, 2] < z < m.bounds[1, 2]]
        if len(keys) != 1:
            raise ValueError('Expected one apron stone under liner lip')
        key, = keys
        stone = _solid_box(members[key])
        parent, = [h['nodes'][i] for i in roots if h['nodes'][i]['name'] == plot]
        _recut(h, blob, parent, key, stone, x, float(front_web))
        cuts[key] = stone, x
    h['buffers'][0]['byteLength'] = len(blob)
    result = _pack_glb(h, blob)
    packed = _street(result)[3]
    for k, (stone, x) in cuts.items():
        outer, hole = _pocket(packed[k])
        if outer != stone or hole.high[0] != x:
            raise ValueError('Packing changed a stone joint or catch edge')
    return result
