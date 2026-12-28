"""Experimental open downstands at machiya collector outlets (Y up, metres).

Start with a vertical 35 × 16 mm tube on the flush apron; deepen to the rear.
An optional shoe turns the drop west above the stone, not through it.
No flow, attachment or capacity model.
"""
from dataclasses import dataclass
from io import BytesIO

import numpy as np
import trimesh

from .collector import _ends, _nonnegative, check_lintel_collectors
from .io import _pack_glb
from .maintenance import _solid_box
from .shade import _obstacles, _street
from .street import _append_parts, _flag, _stone_glb


@dataclass(frozen=True)
class ShoeFit:
    extension: float
    joint_clearance: float
    throat: float


@dataclass(frozen=True)
class ReceiverFit:
    height: float
    line_margin: float
    discharge_margin: float
    shoe: ShoeFit | None = None


def _cuts(depth):
    # Local mm from the outlet in X and the front face in Z. Extend
    # the returns *between* the long walls, keeping both walls 1.5 mm.
    return (('front', -17.5, 17.5, 0., 1.5), ('rear', -17.5, 17.5, depth-1.5, depth),
            ('west', -17.5, -16., 1.5, depth-1.5), ('east', 16., 17.5, 1.5, depth-1.5))


def _tube(x, y, z, height, extension, growth):
    scene = trimesh.Scene()
    # Round the outermost cut first; the inside arris then shares its
    # float32 grid, even when the two faces straddle a power of two.
    depth = float(np.float32(16.+1000*growth))
    for name, a, b, f, r in _cuts(depth):
        _flag(scene, name, a, b, (f+r)/2, r-f, 1., 120)
    if extension:
        # Full bore between the two long walls. Use the packed west cut
        # for the grade; leave a flat sole and a 2 mm vertical toe.
        toe = float(np.float32(-17.5-1000*extension))
        _flag(scene, 'shoe', toe, 16., depth/2, depth-3., 2.-toe/20, 120, fall_x=-.05)
    for part in scene.geometry.values():
        part.metadata.clear()
        part.visual.vertex_colors = (68, 113, 107, 255)
    h, blob = _stone_glb(scene, 'downpipe.patina')
    # Use the same 0..1 cut on every root. Put the full rise on the node
    # rather than independently rounding the top or the seat to float32.
    for node in h['nodes']:
        lift = .015 if extension and node['name'] == 'west' else 0.
        rise = .001 if node['name'] == 'shoe' else height-lift
        node.update(translation=[x, y+lift, z], scale=[.001, rise, .001])
    return h, blob


def _measure_shoe(shoe, west, east, stone, travel, allowance, obstacles):
    try:
        sole, top = _ends(shoe)
    except ValueError as exc:
        raise ValueError('Expected a solid receiver shoe') from exc
    (toe, y, f), (heel, _, r) = shoe.bounds
    if (not np.all(sole == stone.high[1]) or heel != east.low[0] or toe >= west.low[0]
            or f != west.low[2] or r != west.high[2]):
        raise ValueError('Incomplete shoe landing or bore contact')
    clearance = toe-stone.low[0]
    if clearance < .010:
        raise ValueError('Insufficient shoe clearance from apron joint')
    rise = top[1]-top[0]
    if abs(top[0]-y-.002) > 1e-12 or abs(rise-(heel-toe)/20) > 1e-9:
        raise ValueError('Expected a 2 mm toe and 1:20 west-falling shoe')
    # Both end rectangles of the convex wedge span the entire bore.
    # The least open height is at the uphill face of the raised return.
    throat = west.low[1]-top[0]-rise*(west.high[0]-toe)/(heel-toe)
    if throat <= 0:
        raise ValueError('Closed shoe throat')
    # Continue the tube sweep below the opening, including space above
    # the sloping face. Travel equals the rear *wall* setback, not r.
    lows, highs = obstacles
    if np.any(np.all((highs > [toe, y, f-travel]) &
                     (lows < [west.low[0], west.low[1], r+allowance]), axis=1)):
        raise ValueError('Obstructed shoe or withdrawal')
    return ShoeFit(west.low[0]-toe, clearance, throat)


def _transfer(channel, bore, allowance, rear_drift, west_drift, obstacles, travel):
    bed, near, far = channel
    front, rear, west, east = bore
    x = bed.bounds[0, 0]
    # Sweep the source in world coordinates before clipping to the moving
    # bore. Only collector travel (not tube error) can hit a fixed blocker.
    f, r = near.bounds[1, 2]-travel, far.bounds[0, 2]+travel
    cap = front.high[1]
    _, invert = _ends(bed)
    drop = invert[0]-cap
    # The U prisms and their seams must also pass the detached check.
    # Just west of the invert, each horizontal slice of the falling
    # edge sweeps a rectangle. They nest, so check the largest at cap.
    margin = min(x-west.high[0], east.low[0]-x,
                 f-front.high[2]-allowance, rear.low[2]-r-allowance)
    if margin <= 0:
        raise ValueError('Receiver misses vertical discharge')
    margin = min(margin, x-west.high[0]-west_drift*drop,
                 rear.low[2]-r-allowance-rear_drift*drop)
    if margin <= 0:
        raise ValueError('Receiver misses drifting discharge')
    # A blocker alongside the bed can clear both the U and the empty
    # shaft below. Test its bounds at the deepest overlapping slice,
    # not against the final footprint at every height. Exclude X >= x.
    lows, highs = obstacles
    descent = np.maximum(0., invert[0]-np.maximum(cap, lows[:, 1]))
    if np.any((lows[:, 1] <= invert[0]) & (highs[:, 1] >= cap)
              & (lows[:, 0] < x) & (highs[:, 0] >= x-west_drift*descent)
              & (highs[:, 2] >= f) & (lows[:, 2] <= r+rear_drift*descent)):
        raise ValueError('Obstructed discharge transfer')
    return margin


def _measure(walls, channel, sill, stone, allowance, obstacles, shoe, rear_drift, west_drift, travel):
    bore = tuple(map(_solid_box, walls))
    front, rear, west, east = bore
    x, low, _ = channel[0].bounds[0]
    a, y, f = front.low
    b, cap, r = rear.high
    if f < allowance:
        raise ValueError('Receiver crosses the building line')
    if (y != sill.high[1] or stone.high[1] != y or stone.low[1] != 0
            or not stone.low[0] <= a < b <= stone.high[0]
            or not stone.low[2] <= f-allowance < r+allowance <= stone.high[2]):
        raise ValueError('Incomplete receiver landing')
    if abs(low-cap-.002) > 1e-12:
        raise ValueError('Expected a 2 mm gap below the collector')
    depth = (r-f)*1000
    if depth < 16.-1e-9:
        raise ValueError('Undersized receiver section')
    for wall, (_, left, right, start, end) in zip(bore, _cuts(depth)):
        foot = y+.015 if shoe is not None and wall is west else y
        if (wall.low[1] != foot or wall.high[1] != cap
                or abs(wall.low[0]-x-left*.001) > 1e-12
                or abs(wall.high[0]-x-right*.001) > 1e-12
                or abs(wall.low[2]-f-start*.001) > 1e-12 or abs(wall.high[2]-f-end*.001) > 1e-12):
            raise ValueError('Incorrect receiver section or seat')
    for side in west, east:
        if side.low[2] != front.high[2] or side.high[2] != rear.low[2]:
            raise ValueError('Open receiver seam')
    margin = _transfer(channel, bore, allowance, rear_drift, west_drift, obstacles, travel)
    # Reserve the hollow too, through the overhead gap and all the way
    # out until the back face clears the building line. The stone stays.
    lows, highs = obstacles
    if np.any(np.all((highs > [a, y, f-r]) & (lows < [b, low, r+allowance]), axis=1)):
        raise ValueError('Obstructed receiver or withdrawal')
    fit = None if shoe is None else _measure_shoe(shoe, west, east, stone, r, allowance, obstacles)
    return ReceiverFit(cap-y, f-allowance, margin, fit)


def _receivers(street, depth_allowance, mount_allowance, *, setback=None, extension=0.,
               growth=0., require_shoe=False, rear_drift=0., west_drift=0.,
               lip_lateral_drift=0., lip_rear_drift=0., collector_allowance=0.):
    _nonnegative('rear drift', rear_drift)
    _nonnegative('west drift', west_drift)
    _nonnegative('depth allowance', depth_allowance)
    _nonnegative('mounting allowance', mount_allowance)
    h, blob, roots, members, seats = _street(street)
    nodes = {h['nodes'][i]['name']: h['nodes'][i] for i in roots}
    fits, pulls = [], []
    for shade, (sill, _) in seats.items():
        plot = shade.split('.', 1)[1]
        u = ['collector.'+plot+'.'+k for k in ('bed', 'front', 'rear')]
        if not all(k in members for k in u):
            raise ValueError('Expected a fitted collector per shade')
        channel = [members[k] for k in u]
        x, low, _ = channel[0].bounds[0]
        stones = [m for k, m in members.items() if k.startswith(plot+'.apron.')
                  and m.bounds[1, 0] == sill.low[0] and m.bounds[0, 0] <= x < m.bounds[1, 0]]
        if len(stones) != 1:
            raise ValueError('Expected outlet above one adjacent apron stone')
        stone = _solid_box(stones[0])
        prefix = 'downpipe.'+plot
        shoe = prefix+'.shoe'
        keys = [prefix+'.'+k for k, *_ in _cuts(16.)]
        if setback is not None:
            if any(k in nodes or k in members for k in (*keys, shoe)):
                raise ValueError('Receiver already installed')
            if extension > stone.span(0):
                raise ValueError('Shoe extension exceeds apron stone width')
            if growth > stone.span(2):
                raise ValueError('Receiver growth exceeds apron stone depth')
            src, payload = _tube(x, sill.high[1], setback, low-.002-sill.high[1], extension, growth)
            packed = BytesIO(_pack_glb(src, payload))
            for wall in trimesh.load_scene(packed, file_type='glb', process=False).dump():
                members[prefix+'.'+wall.metadata['node']] = wall
            _append_parts(h, blob, dict(name=prefix, children=roots), src, payload)
            nodes.update({n['name']: n for n in src['nodes']})
        if require_shoe or extension or shoe in nodes or shoe in members:
            keys.append(shoe)
        for k in keys:
            node = nodes.get(k, {})
            if (set(node) != {'name', 'mesh', 'scale', 'translation'} or k not in members
                    or node['scale'][::2] != [.001, .001] or not node['scale'][1] > 0):
                raise ValueError('Expected editable receiver shoe or walls')
        walls = [members[k] for k in keys[:4]]
        obs = _obstacles({k: m for k, m in members.items() if k not in keys}, seats, mount_allowance,
                         depth_travel={'collector': collector_allowance, 'downpipe': depth_allowance})
        fits.append(_measure(walls, channel, sill, stone, depth_allowance, obs, members.get(shoe),
                             float(rear_drift), float(west_drift), collector_allowance))
        pulls.extend((nodes[k], walls[1].bounds[1, 2]) for k in keys)
    h['buffers'][0]['byteLength'] = len(blob)
    installed = _pack_glb(h, blob) if setback is not None else street
    for node, travel in pulls:
        node['translation'][2] -= travel
    detached = _pack_glb(h, blob)
    # Do not waive the empty-shaft rule or filter out receiver-like names.
    # The original outlet verifier must accept the actual next service pose.
    collectors = check_lintel_collectors(detached, mount_allowance=mount_allowance, outlet_reserve=.0175,
                                         collector_allowance=collector_allowance,
                                         lateral_drift=lip_lateral_drift, rear_drift=lip_rear_drift)
    return installed, detached, tuple(fits), collectors


def fit_outlet_receivers(street: bytes, *, setback=.0004, depth_allowance=0., mount_allowance=0.,
                         shoe_extension=0., rear_growth=0., rear_drift=0., west_drift=0.) -> bytes:
    """Seat receivers 2 mm below the beds. Setback from street in m.

    rear_growth (m) adds clear bore behind the outlet without shifting
    the front. See check_outlet_receivers for the optional drift gauge.
    Positive shoe_extension (m past the outer west wall) raises that
    return 15 mm and adds a removable 1:20 shoe. Zero keeps a closed foot.
    """
    _nonnegative('setback', setback)
    _nonnegative('rear growth', rear_growth)
    _nonnegative('shoe extension', shoe_extension)
    return _receivers(street, depth_allowance, mount_allowance, setback=float(setback),
                      extension=float(shoe_extension), growth=float(rear_growth),
                      rear_drift=rear_drift, west_drift=west_drift)[0]


def check_outlet_receivers(street: bytes, *, depth_allowance=0., mount_allowance=0.,
                           require_shoe=False, rear_drift=0., west_drift=0.) -> tuple[ReceiverFit, ...]:
    """Measure in plot order, allowing ±depth_allowance Z at each tube and
    ±mount_allowance X at each shade. Collectors stay fixed. From just
    west of the invert to the mouth test straight drifts from vertical
    through rear_drift (+Z) and west_drift (−X), independently, per unit
    drop. discharge_margin is the least edge clearance in m across that
    range. Set require_shoe to reject closed feet. No flow or disposal test.
    """
    return _receivers(street, depth_allowance, mount_allowance, require_shoe=require_shoe,
                      rear_drift=rear_drift, west_drift=west_drift)[2]


def withdraw_outlet_receivers(street: bytes) -> bytes:
    """Slide tubes and their shoes together to −Z before pulling collectors."""
    return _receivers(street, 0., 0.)[1]
