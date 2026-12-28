"""Experimental open-ended drip collectors for the steep machiya shades.

Y up, metres. The U section, gap and headroom are design gauges, not
construction standards. No supports, flow model or downstream receiver.
"""
from dataclasses import dataclass
from io import BytesIO
from numbers import Real

import numpy as np
import trimesh

from .io import _pack_glb
from .maintenance import _solid_box
from .shade import _installed, _obstacles
from .street import _append_parts, _flag, _stone_glb


@dataclass(frozen=True)
class CollectorFit:
    headroom: float
    drip_margin: float
    fall: float
    setback: float
    west_overhang: float  # signed from the sill edge; negative is over the sill


def _cut(length, fall, centre, extension):
    # Local mm. Share a single drop on a float32 grid with room for the
    # 12 mm section: keep mating ordinates identical even at the low end.
    half = float(np.float32(500*(length+extension)))
    # Shift by the change in *packed* half run. Keep the east end fixed,
    # including its 2 mm gap, rather than sharing the extension between ends.
    centre[0] -= .001*(half-float(np.float32(500*length)))
    drop = round(2*half*fall*2**18)/2**18
    scene = trimesh.Scene()
    for name, z, depth, height, base in (('bed', 0, 16, 2, -12),
                                         ('front', -7, 2, 10, -10),
                                         ('rear', 7, 2, 10, -10)):
        _flag(scene, name, -half, half, z, depth, height, 140)
        part = scene.geometry[name]
        v = part.vertices
        v[:, 1] += np.where(v[:, 0] < 0, base-drop, base)
        part.metadata.clear()
        part.visual.vertex_colors = (68, 113, 107, 255)
    h, b = _stone_glb(scene, 'collector.patina')
    for node in h['nodes']:
        node.update(scale=[.001]*3, translation=list(centre))
    return h, b


def _ends(part):
    """Require a filled prism with two vertical rectangular end sections."""
    v, index = np.unique(part.vertices, axis=0, return_inverse=True)
    solid = trimesh.Trimesh(v, index[part.faces], process=False)
    xs, zs = part.bounds[:, 0], part.bounds[:, 2]
    ends = np.array([[v[v[:, 0] == x, 1].min(), v[v[:, 0] == x, 1].max()] for x in xs])
    corners = {(x, y, z) for x, pair in zip(xs, ends) for y in pair for z in zs}
    if set(map(tuple, v)) != corners or not solid.is_volume or not solid.is_convex:
        raise ValueError('Expected solid collector prisms')
    return ends.T  # lower and upper edges, each ordered west to east


def _drip_margin(board, allowance, a, b, near, far, crest, lateral, rear):
    """Minimum plan clearance at the rim, not at the bed or fascia."""
    (left, y, z), (right, _, _) = board.bounds
    west, east = left-a-allowance, b-right-allowance
    margin = min(west, east, z-near, far-z)
    if margin <= 0:
        raise ValueError('Collector misses vertical drip')
    if not lateral and not rear:
        return margin

    # From (x,y,z) on the lower lip with signed lateral drift s, drop to
    # the sloped rim is t = (y-crest(x))/(1+s*grade). No intersection if
    # the westbound ray descends no faster than the rim. Otherwise x+s*t
    # increases in both x and s; t decreases in both. Thus the westmost
    # launch also governs rear clearance. The short east drop governs +X.
    grade = (crest[1]-crest[0])/(b-a)
    tilt = lateral*grade
    if tilt >= 1:
        raise ValueError('Lateral drift outruns the collector rim')
    longest = (y-crest[0]-grade*west)/(1-tilt)
    shortest = (y-crest[1]+grade*east)/(1+tilt)
    margin = min(west-lateral*longest, east-lateral*shortest, z-near, far-z-rear*longest)
    if margin <= 0:
        raise ValueError('Collector misses drifting drip')
    return margin


def _gauge(parts, board, sill, allowance, obstacles, lateral_drift, rear_drift, travel):
    bed, front, rear = parts
    (a, low, f), (b, _, r) = bed.bounds
    soffit = board.bounds[0, 1]
    bottom, invert = _ends(bed)
    if f < travel:
        raise ValueError('Collector crosses the building line')
    clear = low-sill.high[1]
    if clear < 2:
        raise ValueError('Insufficient collector headroom')
    if invert[0] >= invert[1] or np.max(abs(invert-bottom-.002)) > 1e-12:
        raise ValueError('Expected a 2 mm west-falling collector bed')
    for wall, start in ((front, f), (rear, r-.002)):
        seat, top = _ends(wall)
        # Matching end rectangles on convex prisms proves full-length
        # bearing, not merely overlapping bounds or a shared centreline.
        if not np.array_equal(wall.bounds[:, 0], [a, b]) or not np.array_equal(seat, invert):
            raise ValueError('Open collector seam')
        if (np.max(abs(wall.bounds[:, 2]-[start, start+.002])) > 1e-12
                or np.max(abs(top-seat-.010)) > 1e-12):
            raise ValueError('Expected 2 by 10 mm collector walls')
        if soffit-top[1] < .002-1e-12:
            raise ValueError('Insufficient collector gap to shade')
        if wall is front:
            crest = top
        elif not np.array_equal(top, crest):
            raise ValueError('Expected matching collector rims')
    if abs(r-f-.016) > 1e-12:
        raise ValueError('Expected 16 mm collector depth')
    # Z translation does not change the drop to the rim. All drips must
    # enter the intersection of the apertures, not their swept union.
    margin = _drip_margin(board, allowance, a, b, front.bounds[1, 2]+travel, rear.bounds[0, 2]-travel,
                          crest, lateral_drift, rear_drift)
    # Reserve the whole moving U, including the void and gap up to the
    # soffit, until its rear face reaches the street line. This box also
    # contains every straight segment from lip to accepted rim intercept.
    lows, highs = obstacles
    # Every pull finishes at the same Z: the rear wall ends at zero.
    if np.any(np.all((highs > [a, low, f-r]) & (lows < [b, soffit, r+travel]), axis=1)):
        raise ValueError('Obstructed collector or withdrawal')
    return clear, margin, (invert[1]-invert[0])/(b-a), f-travel


def _outlet(bed, sill, members, plot, obstacles, reserve, travel):
    (x, low, f), (_, _, r) = bed.bounds
    f, r = f-travel, r+travel
    west = sill.low[0]-x
    if not reserve and west <= 0:
        return west
    # Reserve a vertical rectangle on one flush apron stone, not merely a
    # ray at the mouth centre. Nothing below the bed may occupy the shaft.
    if west < reserve:
        raise ValueError('Insufficient outlet reserve west of sill')
    y = sill.high[1]
    stones = [m for k, m in members.items() if k.startswith(plot+'.apron.')
              and m.bounds[1, 0] == sill.low[0] and m.bounds[0, 0] <= x-reserve
              and m.bounds[0, 2] <= f and m.bounds[1, 2] >= r]
    if len(stones) != 1 or _solid_box(stones[0]).low[1] != 0 or stones[0].bounds[1, 1] != y:
        raise ValueError('Expected a flush grounded apron under the outlet')
    lows, highs = obstacles
    if np.any(np.all((highs > [x-reserve, y, f]) & (lows < [x+reserve, low, r]), axis=1)):
        raise ValueError('Found obstructed outlet above apron')
    return west


def _nonnegative(name, value):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value < np.inf:
        raise ValueError(f'Expected nonnegative finite {name}')


def _collectors(street, allowance, reserve=0., *, cut=None, release=False,
                lateral_drift=0., rear_drift=0., collector_allowance=0.):
    _nonnegative('mounting allowance', allowance)
    _nonnegative('collector allowance', collector_allowance)
    _nonnegative('outlet reserve', reserve)
    _nonnegative('lateral drift', lateral_drift)
    _nonnegative('rear drift', rear_drift)
    travel = float(collector_allowance)
    moving = {'collector': travel}
    h, b, nodes, seats, members, _ = _installed(street, pitch=.5, mount_allowance=allowance,
                                                depth_travel=moving)
    roots = h['scenes'][h.get('scene', 0)]['nodes']
    results = []
    for shade, (sill, beam) in seats.items():
        plot = shade.split('.', 1)[1]
        prefix = 'collector.'+plot
        keys = [prefix+'.'+part for part in ('bed', 'front', 'rear')]
        board = members[shade]
        if cut is not None:
            if any(k in nodes for k in keys):
                raise ValueError('Collector already fitted')
            length, fall, extension, offset = cut
            if length > beam.span(0):
                raise ValueError('Collector length exceeds lintel span')
            if extension > beam.span(0):
                raise ValueError('West extension exceeds lintel span')
            _, y, z = board.bounds[0]
            centre = [(beam.low[0]+beam.high[0])/2, y-.002, z+offset]
            src, payload = _cut(length, fall, centre, extension)
            packed = BytesIO(_pack_glb(src, payload))
            for part in trimesh.load_scene(packed, file_type='glb', process=False).dump():
                members[prefix+'.'+part.metadata['node']] = part
            _append_parts(h, b, dict(name=prefix, children=roots), src, payload)
        else:
            for k in keys:
                node = nodes.get(k, {})
                if (set(node) != {'name', 'mesh', 'scale', 'translation'}
                        or node['scale'] != [.001]*3 or k not in members):
                    raise ValueError('Expected three editable collector members per shade')
        parts = [members[k] for k in keys]
        obs = _obstacles({k: v for k, v in members.items() if k not in keys}, seats, allowance,
                         depth_travel=moving)
        measurements = _gauge(parts, board, sill, allowance, obs,
                              float(lateral_drift), float(rear_drift), travel)
        west = _outlet(parts[0], sill, members, plot, obs, reserve, travel)
        results.append(CollectorFit(*measurements, west))
        if release:
            for k in keys:
                nodes[k]['translation'][2] -= parts[0].bounds[1, 2]
    h['buffers'][0]['byteLength'] = len(b)
    return h, b, tuple(results)


def fit_lintel_collectors(street: bytes, *, length=1.064, fall=1/31, mount_allowance=0.,
                          west_extension=0., outlet_reserve=0., lateral_drift=0.,
                          rear_drift=0., rear_offset=0.) -> bytes:
    """Fit a west-falling 16 × 12 mm U on each lintel beneath its shade lip.

    Centre the horizontal length, then add west_extension at the low end
    only (metres). Move the whole U rear_offset metres in +Z from the
    lip, trading front rim room for receiver setback. Fall is drop/run.
    Leave 2 mm below the lowest soffit at the east end. See
    check_lintel_collectors for outlet_reserve and lip drift. For direct
    rain exposure at the sill use check_lintel_shades.
    """
    for name, v in (('length', length), ('fall', fall)):
        if isinstance(v, bool) or not isinstance(v, Real) or not 0 < v < np.inf:
            raise ValueError(f'Expected positive finite collector {name}')
    if fall > 1:
        raise ValueError('Collector fall must not exceed 1:1')
    _nonnegative('west extension', west_extension)
    _nonnegative('rear offset', rear_offset)
    if rear_offset >= .006:
        raise ValueError('Collector misses vertical drip at front rim')
    h, b, _ = _collectors(street, mount_allowance, outlet_reserve,
                           lateral_drift=lateral_drift, rear_drift=rear_drift,
                           cut=(float(length), float(fall), float(west_extension), float(rear_offset)))
    return _pack_glb(h, b)


def check_lintel_collectors(street: bytes, *, mount_allowance=0.,
                            outlet_reserve=0., lateral_drift=0.,
                            rear_drift=0., collector_allowance=0.) -> tuple[CollectorFit, ...]:
    """Check seams, clearance, drip entry and both pulls in plot order.

    Each shade may move by ±mount_allowance in X and each collector by
    ±collector_allowance in Z independently (m). Setback is the least
    remaining street gap. Launch just below the front soffit with drift
    per unit drop: ±lateral_drift in X and 0 through rear_drift in +Z
    (vertical by default). drip_margin is the least X/Z clearance in m
    inside the sloping rim. Not a test of bed impact, splash or flow.
    Beyond the sill require a clear vertical drop to the adjacent stone.
    Positive outlet_reserve requires this drop over the full bed depth and
    that many metres either side of the west end in X. No receiver implied.
    """
    return _collectors(street, mount_allowance, outlet_reserve,
                       lateral_drift=lateral_drift, rear_drift=rear_drift,
                       collector_allowance=collector_allowance)[2]


def withdraw_lintel_collectors(street: bytes) -> bytes:
    """Pull the fitted U sections independently of their shades along −Z."""
    h, b, _ = _collectors(street, 0., release=True)
    return _pack_glb(h, b)
