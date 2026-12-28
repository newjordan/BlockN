"""Experimental removable entrance shades for a native level street (Y up, m)."""
from io import BytesIO
from numbers import Real

import numpy as np
import trimesh

from .io import _pack_glb, _parse_glb
from .maintenance import _solid_box
from .street import _append_parts, _flag, _stone_glb


_FRONTAL = (1/11.1, 1/11.1)


def _shade_units(pitch):
    if not isinstance(pitch, Real) or pitch not in (.05, .5):
        raise ValueError('Expected shade pitch 1:20 or 1:2')
    # The steep lip sits ~96 mm below the seat. In float32 metres two
    # ordinates there cannot differ by 12 mm to within 1 nm. Cut in local
    # millimetres instead; keep the legacy shallow mesh in metres.
    return 1000 if pitch == .5 else 1


def _street(data):
    header, blob = _parse_glb(data)
    roots = header['scenes'][header.get('scene', 0)]['nodes']
    world = trimesh.load_scene(BytesIO(data), file_type='glb', process=False).dump()
    members = {m.metadata['node']: m for m in world}
    if len(members) != len(world):
        raise ValueError('Expected unique native street members')
    plots = [header['nodes'][i]['name'] for i in roots if header['nodes'][i]['name'].startswith('plot')]
    if not plots or len(set(plots)) != len(plots):
        raise ValueError('Expected distinct street plots')
    seats = {}
    for plot in plots:
        prefix = plot+'.machiya.'
        apron = [m for k, m in members.items() if k.startswith(prefix+'earth.') and m.bounds[0, 2] == 0]
        if len(apron) != 1:
            raise ValueError('Expected one machiya entry at the building line')
        sill = _solid_box(apron[0])
        aligned = [m for k, m in members.items() if k.startswith(prefix+'lintel.')
                   and np.array_equal(m.bounds[:, 0], apron[0].bounds[:, 0])
                   and 0 < m.bounds[0, 2] < sill.high[2] <= m.bounds[1, 2]]
        if len(aligned) != 1 or sill.low[1] != 0 or sill.span(0) < .670 or sill.span(2) < .086:
            raise ValueError('Expected a grounded sill and one matching front lintel')
        seats['shade.'+plot] = sill, _solid_box(aligned[0])
    return header, blob, roots, members, seats


def _inspect(mesh, sill, beam, obstacles, *, pitch, lateral_limit=0., frontal_range=_FRONTAL,
             mount_allowance=0., front_reserve=0.):
    """Validate the packed plate and its full withdrawal; return top rain reserve."""
    v, ids = np.unique(mesh.vertices, axis=0, return_inverse=True)
    solid = trimesh.Trimesh(v, ids[mesh.faces], process=False)
    (a, low, front), (b, high, back) = solid.bounds
    if front < 0:
        raise ValueError('Lintel shade crosses the building line')
    if front < front_reserve:
        raise ValueError('Insufficient shade reserve inside the building line')
    if low < sill.high[1]+2:
        raise ValueError('Insufficient shade headroom')
    # Both end sections must be complete rectangles. Check the actual
    # grade and thickness after float32 packing in the joint frame.
    lip = max(v[v[:, 2] == front, 1])
    base = min(v[v[:, 2] == back, 1])
    corners = {(x, y, z) for x in (a, b) for z, pair in
               ((front, (low, lip)), (back, (base, high))) for y in pair}
    if (not solid.is_volume or not solid.is_convex or set(map(tuple, v)) != corners
            or abs(high-base-.012) > 1e-9 or abs(lip-low-.012) > 1e-9
            or abs(high-lip-pitch*(back-front)) > 1e-9):
        raise ValueError('Expected a solid street-falling shade at the specified pitch')
    # Union of possible placements for contact and removal. The as-built
    # board may already be off-centre: reserve either sign *from here*.
    if (back != beam.low[2] or base != beam.low[1] or high > beam.high[1]
            or a-mount_allowance < beam.low[0] or b+mount_allowance > beam.high[0]):
        raise ValueError('Incomplete shade contact with lintel')
    # Pull straight out until the rear face clears the building. Reserve
    # even the space below the sloping soffit within its moving box.
    lows, highs = obstacles
    if np.any(np.all((highs > [a-mount_allowance, low, front-back]) &
                     (lows < [b+mount_allowance, high, back]), axis=1)):
        raise ValueError('Obstructed shade or withdrawal')
    # Only the sloped top counts. Larger +Z drift pushes both shadow
    # edges back: strongest governs the lip, weakest the rear edge.
    weak, strong = frontal_range
    x = (sill.low[0]+sill.high[0])/2
    _, y, z = sill.high
    near = front+strong*(lip-y)
    far = back+weak*(high-y)
    # For target depth Z and drift d, rise to the plane is
    # (lip-y + pitch*(Z-front))/(1 + pitch*d). It increases with Z and
    # decreases with d. Thus the rear ray at *weakest* frontal drift
    # also needs the most side cover, irrespective of lateral sign.
    slope = (high-lip)/(back-front)
    rise = (lip-y + slope*(z-front))/(1 + slope*weak)
    side = min(x-.310-a, b-x-.310) - mount_allowance - lateral_limit*rise
    return min(side, z-.086-near, far-z)


def _obstacles(members, shades=(), allowance=0., *, depth_travel=None):
    bounds = np.array([m.bounds for m in members.values()])
    # Other shades can be displaced independently, even in opposition.
    if allowance:
        for i, key in enumerate(members):
            if key in shades:
                bounds[i, :, 0] += [-allowance, allowance]
    # Expand only assemblies still in service in this pose. A family
    # name can enlarge a keep-out, never exempt an obstacle.
    if depth_travel:
        for i, key in enumerate(members):
            travel = depth_travel.get(key.partition('.')[0], 0.)
            if travel:
                bounds[i, :, 2] += [-travel, travel]
    return bounds.transpose(1, 0, 2)


def fit_lintel_shades(street: bytes, *, projection=.1995, width=None, pitch=.05) -> bytes:
    """Add independent shade roots to a row of machiya with flush aprons.

    Centre a board of the specified width (metres), or leave 25 mm side
    reveals by default. Use 12 mm vertical thickness, 1:20 (pitch=.05) or
    1:2 (.5) fall to the street. Butt against the lintel front. Check fit
    and withdrawal, not weather performance or fastenings.
    """
    if isinstance(projection, bool) or not isinstance(projection, Real) or not 0 < projection <= 1:
        raise ValueError('Expected a positive shade projection up to 1 m')
    if width is not None and (isinstance(width, bool) or not isinstance(width, Real)
                              or not 0 < width < np.inf):
        raise ValueError('Expected a positive finite shade width')
    units = _shade_units(pitch)
    h, b, roots, members, seats = _street(street)
    if seats.keys() & members.keys():
        raise ValueError('Shade already installed')
    obstacles = _obstacles(members)
    # Cut the steep fall from the actual packed run, not a second rounding.
    run = float(projection)
    if units != 1:
        run = float(np.float32(run*units))
    for key, (sill, beam) in seats.items():
        prefix, name = key.split('.', 1)
        if width is not None and width > beam.span(0):
            raise ValueError('Shade width exceeds lintel span')
        half = beam.span(0)/2-.025 if width is None else float(width)/2
        half *= units
        scene = trimesh.Scene()
        _flag(scene, name, -half, half, -run/2, run, .012*units, 150)
        board = scene.geometry[name]
        board.vertices[:, 1] += float(pitch)*board.vertices[:, 2]
        board.metadata.clear()
        board.visual.vertex_colors = (144, 87, 51, 255)
        parts, payload = _stone_glb(scene, 'shade.cedar')
        node, = parts['nodes']
        if units != 1:
            node['scale'] = [1/units]*3
        node['translation'] = [(beam.low[0]+beam.high[0])/2, beam.low[1], beam.low[2]]
        packed = BytesIO(_pack_glb(parts, payload))
        mesh, = trimesh.load_scene(packed, file_type='glb', process=False).dump()
        _inspect(mesh, sill, beam, obstacles, pitch=pitch)
        _append_parts(h, b, dict(name=prefix, children=roots), parts, payload)
    h['buffers'][0]['byteLength'] = len(b)
    return _pack_glb(h, b)


def _installed(street, *, pitch, mount_allowance=0., depth_travel=None, **rain):
    units = _shade_units(pitch)
    h, b, roots, members, seats = _street(street)
    nodes = {h['nodes'][j]['name']: h['nodes'][j] for j in roots}
    margins = []
    for key, (sill, beam) in seats.items():
        node = nodes.get(key, {})
        fields = {'name', 'mesh', 'translation'}
        if units != 1:
            fields.add('scale')
            if node.get('scale') != [1/units]*3:
                raise ValueError('Expected millimetre units for the steep shade')
        if key not in members or set(node) != fields:
            raise ValueError('Expected an editable shade per plot')
        obs = _obstacles({k: m for k, m in members.items() if k != key}, seats, mount_allowance,
                         depth_travel=depth_travel)
        margins.append(_inspect(members[key], sill, beam, obs, pitch=pitch,
                                mount_allowance=mount_allowance, **rain))
    return h, b, nodes, seats, members, tuple(margins)


def check_lintel_shades(street: bytes, *, lateral_limit=0., frontal_range=_FRONTAL,
                        mount_allowance=0., pitch=.05, front_reserve=0.) -> tuple[float, ...]:
    """Return minimum top-only X/Z reserves (m) in plot order; reject exposure.

    Central 620 mm of the last 86 mm of each sill. Drifts per metre of
    fall: +Z between the inclusive (min, max) ratios in frontal_range,
    X from −lateral_limit to +lateral_limit. Allow each installed shade
    to shift independently up to mount_allowance metres either way in X,
    including during withdrawal. Specify the fitted pitch; front_reserve
    separately requires a setback (m) from the building line to the lip,
    not a clear or fitted collector. For example, frontal_range=(1/26, 1/11.1),
    lateral_limit=.1, mount_allowance=.002. Not runoff or structural proof.
    """
    def valid(v):
        return isinstance(v, Real) and not isinstance(v, bool) and 0 <= v < np.inf

    if not valid(lateral_limit):
        raise ValueError('Expected a nonnegative finite lateral drift limit')
    if not valid(mount_allowance):
        raise ValueError('Expected a nonnegative finite mounting allowance')
    if not valid(front_reserve):
        raise ValueError('Expected a nonnegative finite front reserve')
    if (not isinstance(frontal_range, (tuple, list)) or len(frontal_range) != 2
            or not all(map(valid, frontal_range)) or frontal_range[0] > frontal_range[1]):
        raise ValueError('Expected ordered nonnegative finite frontal drift limits')
    *_, margins = _installed(street, pitch=pitch, front_reserve=float(front_reserve),
                             lateral_limit=float(lateral_limit),
                             frontal_range=tuple(map(float, frontal_range)),
                             mount_allowance=float(mount_allowance))
    if min(margins) < 0:
        raise ValueError('Shade top leaves the sill band exposed to rain')
    return margins


def withdraw_lintel_shades(street: bytes, *, pitch=.05) -> bytes:
    """Release the specified cut over the walk along −Z. Reverse to refit."""
    h, b, nodes, seats, _, _ = _installed(street, pitch=pitch)
    for key, (_, beam) in seats.items():
        nodes[key]['translation'][2] -= beam.low[2]
    return _pack_glb(h, b)
