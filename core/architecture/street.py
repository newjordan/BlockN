"""Level building line with optional public crossfall and edge runnel (Y-up metres)."""
from itertools import pairwise
from math import ceil, isfinite

import numpy as np
import trimesh

from .historic import oriented_profile, slab_joints, slab_pieces
from .io import _linearize_glb, _pack_glb, _parse_glb


def _flag(scene, name, x0, x1, center_z, depth, level, tone, *, crossfall=0., fall_x=0.):
    stone = trimesh.creation.box(extents=(x1-x0, level, depth))
    stone.apply_translation(((x0+x1)/2, level/2, center_z))
    if crossfall or fall_x:
        # Cut the top to one plane across the whole bond. Rotating boxes
        # would lift their soles and tip their shared vertical joints.
        v = stone.vertices
        top = v[:, 1] > 0.
        v[top, 1] = level + crossfall*v[top, 2] - fall_x*v[top, 0]
        stone.metadata.clear()  # no longer a box
    stone.unmerge_vertices()
    stone.visual.vertex_colors = (tone, tone-6, tone-16, 255)
    scene.add_geometry(stone, node_name=name, geom_name=name)


_SEAT = .030
_REBATE = .010
_WEB = .012


def _edge_flag(scene, name, a, b, center_z, depth, level, tone, crossing_x, *, crossfall=0.):
    """Saw only the stones under the cover; cut the ledge into the stone itself."""
    # A centred cut may coincide with a bond joint (e.g. 5.9-.5 vs
    # 9*9.6/16). Compare seams at POSITION precision, not double precision.
    if (crossing_x is None or np.float32(b) <= np.float32(crossing_x-.5)
            or np.float32(a) >= np.float32(crossing_x+.5)):
        _flag(scene, name, a, b, center_z, depth, level, tone, crossfall=crossfall)
        return
    left, right = max(a, crossing_x-.5), min(b, crossing_x+.5)
    for x0, x1, side in ((a, left, 'left'), (left, right, 'seat'), (right, b, 'right')):
        if np.float32(x1) == np.float32(x0):
            continue
        if x1-x0 < _SEAT-1e-9:
            raise ValueError('Crossing would leave a cut narrower than 30 mm')
        if side != 'seat':
            _flag(scene, name+'.'+side, x0, x1, center_z, depth, level, tone, crossfall=crossfall)

    # Profile from the channel wall into the walk (+Z) or kerb (-Z).
    sign = 1 if crossfall else -1
    edge = center_z-sign*depth/2
    lip = level+crossfall*edge
    shoulder = lip-_REBATE
    profile = [(0., 0.), (depth, 0.), (depth, lip+crossfall*depth),
               (_SEAT, lip+crossfall*_SEAT), (_SEAT, shoulder), (0., shoulder)]
    stone = oriented_profile([(sign*z, y) for z, y in profile], right-left, 'z', edge, (left+right)/2)
    stone.unmerge_vertices()
    stone.visual.vertex_colors = (tone, tone-6, tone-16, 255)
    scene.add_geometry(stone, node_name=name+'.seat', geom_name=name+'.seat')


def _cover(scene, x, depth, lip, crossfall, fall):
    """One removable crossing. Preserve the camber right to the channel wall."""
    # The bed starts 12 mm below the lip. Keep 5 mm of air at the *high*
    # end of the crossing, not merely under its centreline.
    if .012 + fall*(x-.5) - _WEB < .005:
        raise ValueError('Crossing needs at least 5 mm clear above the bed')
    bottom, shoulder = lip-_WEB, lip-_REBATE
    profile = [(-.18-_SEAT, shoulder), (-.18, shoulder), (-.18, bottom),
               (0., bottom), (0., shoulder), (_SEAT, shoulder),
               (_SEAT, lip+crossfall*_SEAT), (0., lip), (-.18-_SEAT, lip)]
    plate = oriented_profile(profile, 1., 'z', -depth, x)
    plate.unmerge_vertices()
    plate.visual.vertex_colors = (88, 98, 99, 255)
    scene.add_geometry(plate, node_name='receiver.cover', geom_name='receiver.cover')


def _receiver(scene, width, depth, lip, fall, crossing_x, crossfall):
    """Use the walk edge as the inner cheek; leave the +X end open."""
    head = lip - .012
    if head - fall*width < .012:
        raise ValueError('Receiver must leave 12 mm of bed above the common sole')
    bays = ceil(width / .60)
    joints = np.linspace(0., width, bays+1)
    # Even the last joint must still descend after POSITION export.
    if not np.all(np.diff((head - fall*joints).astype(np.float32)) < 0):
        raise ValueError('Receiver fall too small for exported heights')
    for i, (a, b) in enumerate(pairwise(joints)):
        _flag(scene, f'receiver.bed.{i}', a, b, -depth-.09, .18, head,
              112 + 9*i % 13, fall_x=fall)
        _edge_flag(scene, f'receiver.kerb.{i}', a, b, -depth-.21, .06, lip,
                   138 + 5*i % 11, crossing_x)
    if crossing_x is not None:
        _cover(scene, crossing_x, depth, lip, crossfall, fall)


def _pavement(width, depth, level, crossfall, receiver_fall=0., crossing_x=None):
    """Study detail: one running bond across property lines, no sliver cuts."""
    scene = trimesh.Scene()
    rows, bays = ceil(depth / .80), ceil(width / 1.20)
    for row in range(rows):
        # Half flags at both ends of alternate courses. Fit whole modules
        # to the street, not to individual plots, even for unequal frontages.
        stagger = row % 2
        inside = [(i - .5*stagger)*width/bays for i in range(1, bays + stagger)]
        joints = [0., *inside, width]
        for i, (a, b) in enumerate(zip(joints, joints[1:])):
            tone = 150 + (7*i + 11*row) % 15
            _edge_flag(scene, f'walk.{row}.{i}', a, b, -(row+.5)*depth/rows, depth/rows,
                       level, tone, crossing_x if row == rows-1 else None, crossfall=crossfall)
    if receiver_fall:
        _receiver(scene, width, depth, level-crossfall*depth, receiver_fall, crossing_x, crossfall)
    return _stone_glb(scene, 'walk.stone')


def _apron(positions, width, depth, inset, level):
    """Cut around low box footprints *before* setting joints.

    This leaves an independent return in front of a recessed jamb pad. Fit
    whole flags (850 mm maximum by design) to each remaining run, rather
    than trimming a street-wide grid to slivers at the threshold.
    """
    front, back = -depth/2, -depth/2 + inset
    cuts = []
    tol = 1e-5  # ignore float32 seams, e.g. a threshold ending at `back`
    for p in positions:
        x0, y0, z0 = p['min']
        x1, y1, z1 = p['max']
        if z0 >= back-tol or z1 <= front+tol or y0 >= level-tol or y1 <= tol:
            continue
        if y0 > tol or y1 < level-tol:
            raise ValueError('Partial-height obstruction in private apron')
        cuts.append((x0, x1, z0, z1))

    scene = trimesh.Scene()
    for a, b, c, d in slab_pieces((-width/2, width/2, front, back), sorted(cuts)):
        if min(b-a, d-c) <= tol:
            continue
        for x0, x1 in pairwise(slab_joints(a, b, .85)):
            for z0, z1 in pairwise(slab_joints(c, d, .85)):
                i = len(scene.geometry)
                # Store shallow cuts from the street line. Rounding a 280 mm
                # stone at -8.5 m to float32 loses area across a long run.
                _flag(scene, f'apron.{i}', x0, x1, (z0+z1)/2-front, z1-z0, level, 118 + 7*i % 13)
    return scene


def _stone_glb(scene, material):
    header, data = _parse_glb(_linearize_glb(scene.export(file_type='glb')))
    # Explicit white factor so BlockN also decodes linear vertex colours
    # when the paving has no separate base tint.
    header['materials'] = [{'name': material, 'pbrMetallicRoughness': {
        'baseColorFactor': [1., 1., 1., 1.], 'roughnessFactor': .85, 'metallicFactor': 0.}}]
    for mesh in header['meshes']:
        mesh['primitives'][0]['material'] = 0
    return header, data


def _outfall(src, positions, width, depth, apron_depth, level):
    """Fit a bonded mortar shoe to a native four-board leader, not the plot origin."""
    boards = [src['accessors'][p['attributes']['POSITION']]
              for m in src['meshes'] if m.get('extras', {}).get('role') == 'leader'
              for p in m['primitives']]
    if len(boards) != 4:
        raise ValueError('Outfall needs one four-board street leader per plot')
    # Side boards run full depth; front and back fit between them.
    lo, front, rear, hi = sorted(boards, key=lambda p: (p['min'][0], p['min'][2]))
    a, b = lo['max'][0], hi['min'][0]
    c, d = lo['min'][2], lo['max'][2]
    joints = [[p['min'][0], p['max'][0]] for p in (front, rear)]
    joints.extend([[hi['min'][2], hi['max'][2]], [front['min'][2], rear['max'][2]]])
    if (not a < b or not front['max'][2] < rear['min'][2]
            or not np.allclose(joints, [[a, b], [a, b], [c, d], [c, d]], atol=1e-5, rtol=0)):
        raise ValueError('Expected an open rectangular leader')

    # Extend 10 mm past the boards. Feather the 1:10 wearing surface to
    # the public joint, leaving the level flag underneath uncut.
    x0, x1 = lo['min'][0]-.01, hi['max'][0]+.01
    reach = d + depth/2 + .01
    heel = level + .10*reach
    if not (-width/2 <= x0 < x1 <= width/2 and 0 < c+depth/2 < reach <= apron_depth):
        raise ValueError('Outfall must fit on the private apron')
    for p in positions:
        x, y, z = p['min']
        u, _, _ = p['max']
        if x < x1 and u > x0 and z+depth/2 < reach and y < heel:
            raise ValueError('Outfall needs a clear apron below the leader')

    shoe = oriented_profile([(0., level), (reach, level), (reach, heel)],
                            x1-x0, 'z', 0., (x0+x1)/2)
    shoe.unmerge_vertices()
    shoe.visual.vertex_colors = (172, 161, 140, 255)
    scene = trimesh.Scene()
    scene.add_geometry(shoe, node_name='outfall', geom_name='outfall')
    return scene


def _append_plot(out, data, source, prefix, left, width, depth, apron_depth, level, outfall_shoes, crossing_x):
    """Place an untransformed BlockN GLB under a single editable parent.

    Keep the original buffers: loading linear COLOR_0 back through the
    in-memory sRGB exporter would re-encode the building finishes.
    """
    src, blob = _parse_glb(source)
    nodes = src['nodes']
    if (set(src) - set(out) or len(src['scenes']) != 1 or not nodes
            or sorted(src['scenes'][0]['nodes']) != list(range(len(nodes)))
            or src['buffers'] != [{'byteLength': len(blob)}]
            or any(set(n) - {'name', 'extras', 'mesh'} for n in nodes)
            or sorted(n.get('mesh', -1) for n in nodes) != list(range(len(src['meshes'])))
            or any('targets' in p for m in src['meshes'] for p in m['primitives'])
            or any('sparse' in a for a in src['accessors'])):
        raise ValueError('Expected a flat, self-contained BlockN building GLB')

    # Plot boundaries are fixed by the brief, not expanded to fit a stray
    # eave. Require centered envelopes and street-facing fronts at -depth/2.
    positions = [src['accessors'][p['attributes']['POSITION']]
                 for mesh in src['meshes'] for p in mesh['primitives']]
    lo = np.min([p['min'] for p in positions], axis=0)
    hi = np.max([p['max'] for p in positions], axis=0)
    if not np.allclose([*lo, hi[0], hi[2]], [-width/2, 0., -depth/2, width/2, depth/2],
                       rtol=0, atol=1e-5):
        raise ValueError(f'{prefix} does not fit the specified ground plot')

    # Read local accessor indices before _append_parts rebases them.
    paving = []
    if apron_depth:
        paving.append((_apron(positions, width, depth, apron_depth, level), 'apron.stone'))
    if outfall_shoes:
        shoe = _outfall(src, positions, width, depth, apron_depth, level)
        if crossing_x is not None:
            a, b = shoe.bounds[:, 0] + left + width/2
            if a < crossing_x+.5 and b > crossing_x-.5:
                raise ValueError('Crossing would cover a discharge strip')
        paving.append((shoe, 'outfall.mortar'))

    parent = dict(name=prefix, translation=[left+width/2, 0., depth/2], children=[],
                  extras=src['scenes'][0].get('extras', {}))
    out['scenes'][0]['nodes'].append(len(out['nodes']))
    out['nodes'].append(parent)
    _append_parts(out, data, parent, src, blob)
    for piece, material in paving:
        if piece.geometry:
            stones, payload = _stone_glb(piece, material)
            for n in stones['nodes']:
                n['translation'] = [0., 0., -depth/2]
            _append_parts(out, data, parent, stones, payload)


def _append_parts(out, data, parent, src, blob):
    """Rebase members or whole plots, preserving their local frames."""
    # Centroids in extras are already in the source scene's world frame.
    if 'matrix' in parent:
        pose = np.asarray(parent['matrix']).reshape(4, 4).T
    for mesh in src['meshes']:
        for p in mesh['primitives']:
            attrs = p['attributes']
            for key in attrs:
                attrs[key] += len(out['accessors'])
            p['indices'] += len(out['accessors'])
            if 'material' in p:
                p['material'] += len(out['materials'])
    nodes = src['nodes']
    for item in (*nodes, *src['meshes']):
        item['name'] = parent['name'] + '.' + item['name']
        extras = item.get('extras', {})
        if 'primitive_id' in extras:
            extras['primitive_id'] = item['name']
        if 'centroid' in extras:
            centre = np.asarray(extras['centroid'])
            if 'matrix' in parent:
                centre = pose[:3, :3] @ centre + pose[:3, 3]
            else:
                centre = centre + parent['translation']
            extras['centroid'] = centre.tolist()
    first = len(out['nodes'])
    for n in nodes:
        if 'mesh' in n:
            n['mesh'] += len(out['meshes'])
        if 'children' in n:
            n['children'] = [first+i for i in n['children']]
    for a in src['accessors']:
        a['bufferView'] += len(out['bufferViews'])
    for view in src['bufferViews']:
        view['byteOffset'] = view.get('byteOffset', 0) + len(data)
    parent['children'].extend(first+i for i in src['scenes'][0]['nodes'])
    for key in ('nodes', 'meshes', 'accessors', 'bufferViews', 'materials'):
        out[key].extend(src.get(key, []))
    data.extend(blob)


def level_street(plots, *, walk_depth=3.20, level=.075, apron_depth=0., crossfall=0.,
                 outfall_shoes=False, receiver_fall=0., crossing_x=None) -> bytes:
    """Compose (width, depth, native GLB bytes) plots in order along +X.

    Public flags meet the level building line at Y=`level`, Z=0. Optional
    `crossfall` is the outward drop per metre towards negative Z, e.g. .01
    drops 32 mm over 3.2 m. Only the public tops slope; the bedding remains
    at Y=0. Opt in to a private level stone strip of `apron_depth`
    behind each frontage. Requires native axis-aligned ground boxes in that
    strip: their POSITION bounds reserve the existing pads and thresholds.
    `outfall_shoes=True` adds a separate sloping fillet beneath each native
    machiya street gutter, from a free apron to the graded walk.
    Positive `receiver_fall` (drop per metre towards +X, e.g. .0015) adds
    180 mm of open stone channel and a 60 mm outer kerb beyond the graded
    walk. Start 12 mm below the lip; keep at least 12 mm of bed at the exit.
    Optional `crossing_x` centres a 1 m flush cover along the receiver.
    Seat 30 mm on each cheek; reserve 5 mm under the 12 mm web, avoid
    narrow cuts and keep the strips from fitted outfall shoes open.
    This models surface fall, not hydraulic capacity or safe disposal.
    Dimensions are design choices, not street standards.
    Checks envelopes, not walkability: audit the exported transitions separately.
    """
    plots = list(plots)
    dimensions = [walk_depth, level] + [n for w, d, _ in plots for n in (w, d)]
    if not plots or not all(isfinite(x) and x > 0 for x in dimensions):
        raise ValueError('Expected plots and positive finite dimensions')
    if not isfinite(crossfall) or crossfall < 0 or (crossfall and level-crossfall*walk_depth <= 1e-5):
        raise ValueError('Crossfall must be outward and leave solid paving at the outer edge')
    if apron_depth != 0 and not 1e-5 < apron_depth <= min(d for _, d, _ in plots):
        raise ValueError('Private apron must fit inside every plot')
    if not isinstance(outfall_shoes, bool) or (outfall_shoes and not (crossfall and apron_depth)):
        raise ValueError('outfall_shoes must be boolean; shoes require an apron and outward crossfall')
    if not isfinite(receiver_fall) or receiver_fall < 0 or (receiver_fall and not crossfall):
        raise ValueError('Receiver needs nonnegative finite fall and a graded walk')
    total = sum(w for w, _, _ in plots)
    if crossing_x is not None and (not receiver_fall or not .5 <= crossing_x <= total-.5
                                   or walk_depth < 2*_SEAT):
        raise ValueError('Crossing needs a receiver, a full metre of width and a 60 mm walk')
    header, data = _pavement(total, walk_depth, level, crossfall, receiver_fall, crossing_x)
    left = 0.
    for i, (width, depth, source) in enumerate(plots):
        _append_plot(header, data, source, f'plot{i}', left, width, depth, apron_depth,
                     level, outfall_shoes, crossing_x)
        left += width
    header['buffers'][0]['byteLength'] = len(data)
    return _pack_glb(header, data)


_LINK_HALF = .60


def _paving_points(src, blob, node):
    if set(node) != {'name', 'mesh'}:
        raise ValueError('Expected untransformed street paving')
    prim, = src['meshes'][node['mesh']]['primitives']
    pos = src['accessors'][prim['attributes']['POSITION']]
    view = src['bufferViews'][pos['bufferView']]
    if pos['componentType'] != 5126 or pos['type'] != 'VEC3' or 'byteStride' in view:
        raise ValueError('Expected native street positions')
    start = view.get('byteOffset', 0) + pos.get('byteOffset', 0)
    return np.frombuffer(blob, '<f4', 3*pos['count'], start).reshape(-1, 3).astype(float)


def _crossing_frame(src, blob, link_offset):
    """Read the cover axis and the adjoining kerb arris of a native street."""
    if len(src['scenes']) != 1 or src['buffers'] != [{'byteLength': len(blob)}]:
        raise ValueError('Expected a self-contained level street')
    roots = [src['nodes'][i] for i in src['scenes'][0]['nodes']]
    covers = [n for n in roots if n['name'] == 'receiver.cover']
    kerbs = [n for n in roots if n['name'].startswith('receiver.kerb.')]
    if len(covers) != 1 or not kerbs or not any('children' in n for n in roots):
        raise ValueError('Expected a level street with a fitted crossing')

    axis = _paving_points(src, blob, covers[0])[:, 0]
    x = (axis.min()+axis.max())/2
    # Check the entire translated run at exported stone precision, not just
    # the metre over the cover. The far street's local X points backwards,
    # so the midpoint is the same signed offset on *both* local kerbs.
    centre = x + link_offset
    half = float(np.float32(_LINK_HALF))
    spans = []
    for kerb in kerbs:
        v = _paving_points(src, blob, kerb)
        edge = v[:, 2].min()
        line = v[v[:, 2] == edge]
        spans.append((line[:, 0].min(), line[:, 0].max(), edge, line[:, 1].max()))
    spans.sort()
    _, _, edge, lip = spans[0]
    if (spans[0][0] > centre-half or spans[-1][1] < centre+half
            or any(a[1] != b[0] or a[2:] != b[2:] for a, b in pairwise(spans))):
        raise ValueError('Link requires 1.20 m on a continuous level kerb')
    return x, edge, lip


def facing_streets(near: bytes, far: bytes, *, gap=2.40, stagger=0.) -> bytes:
    """Join two native ``level_street`` GLBs at their fitted crossings.

    Near buildings face -Z, far buildings +Z. Place the near cover at X=0,
    the far one at X=``stagger`` and centre the 1.20 m strip halfway across
    that offset. At most 200 mm separates the axes so both nominal 1 m
    lanes fit the strip. This does not guarantee room to change lanes:
    a short gap may force simultaneous contact with both covers.
    Design study in metres: allow 1–20 courses over the gap. Requires equal
    lip heights; does not assume that either crossing leads to a clear door.
    """
    if isinstance(gap, bool) or not .60 <= gap <= 12.:
        raise ValueError('Expected a kerb gap of 0.60–12 m')
    if isinstance(stagger, bool) or not -.20 <= stagger <= .20:
        raise ValueError('Expected a crossing stagger within ±0.20 m')
    midpoint = float(stagger)/2
    sources = [_parse_glb(street) for street in (near, far)]
    frames = [_crossing_frame(*s, midpoint) for s in sources]
    lip = frames[0][2]
    if lip != frames[1][2]:
        raise ValueError('A level link needs matching kerb heights')

    # Fit to exported seams, not nominal decimals. Round the street poses
    # first so the same contacts survive float32 scene transforms as well.
    roots, ends = [], []
    for name, sign, (x, edge, _) in zip(('near', 'far'), (1, -1), frames):
        z = float(np.float32(gap/2-edge))
        end = sign*(z+edge)
        if float(np.float32(end)) != end:
            raise ValueError('Kerb seam is not representable at link precision')
        ends.append(end)
        # Encode the Y half-turn exactly. Normalising a quaternion on
        # import can turn -1 into -1.0000000000000004 at the kerb joint.
        pose = np.diag([sign, 1., sign, 1.])
        pose[:3, 3] = [-sign*x + (0. if sign == 1 else stagger), 0., sign*z]
        roots.append(dict(name=name, matrix=pose.T.ravel().tolist(), children=[]))
    link = trimesh.Scene()
    joints = np.linspace(ends[1], ends[0], ceil(gap/.60)+1)
    for i, (a, b) in enumerate(pairwise(joints)):
        _flag(link, f'link.{i}', -_LINK_HALF, _LINK_HALF, (a+b)/2, b-a, lip, 138+7*i % 13)
    out, data = _stone_glb(link, 'link.stone')
    if midpoint:
        # Move the flags intact; recutting at shifted float32 X positions
        # can lose a lane edge at the limiting stagger.
        for i in out['scenes'][0]['nodes']:
            out['nodes'][i]['translation'] = [midpoint, 0., 0.]
    for parent, (src, blob) in zip(roots, sources):
        out['scenes'][0]['nodes'].append(len(out['nodes']))
        out['nodes'].append(parent)
        _append_parts(out, data, parent, src, blob)
    out['buffers'][0]['byteLength'] = len(data)
    return _pack_glb(out, data)
