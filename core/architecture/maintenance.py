"""Experimental service operations on native machiya streets, metres, Y up."""
from dataclasses import dataclass, field
from io import BytesIO
from itertools import pairwise
from math import hypot, inf, isfinite, nextafter, ulp
from numbers import Real

import numpy as np
import trimesh

from .court import CourtApron, _apron_box
from .grammar import Bounds
from .io import _pack_glb, _parse_glb
from .passage import _windows, box_sweep
from .street import _append_parts, _flag, _stone_glb


def _editable_root(header, name):
    roots = [header['nodes'][i] for i in header['scenes'][header.get('scene', 0)]['nodes']]
    targets = [n for n in roots if n.get('name') == 'end.'+name]
    if len(targets) != 1 or set(targets[0]) != {'name', 'mesh', 'translation'}:
        raise ValueError(f'Expected a single editable {name} root')
    return targets[0]


def _motion_source(street, header, name):
    node = _editable_root(header, name)
    world = trimesh.load_scene(BytesIO(street), file_type='glb', process=False).dump()
    members = {m.metadata['node']: m for m in world}
    if len(members) != len(world):
        raise ValueError('Expected distinct native street members')
    return node, members


def _solid_box(mesh):
    # Do not use box metadata to infer a bearing surface. Check the packed
    # triangles: closed, all faces on the six planes, filling the envelope.
    v, indices = np.unique(mesh.vertices, axis=0, return_inverse=True)
    solid = trimesh.Trimesh(v, indices[mesh.faces], process=False)
    lo, hi = solid.bounds
    on_face = (solid.triangles == lo).all(axis=1) | (solid.triangles == hi).all(axis=1)
    if (not solid.is_volume or not on_face.any(axis=1).all()
            or not np.isclose(solid.volume, np.prod(hi-lo), rtol=1e-9, atol=0)):
        raise ValueError('Expected a solid rectangular crossing member')
    return Bounds(tuple(lo), tuple(hi))


def _full_width_contact(bank, stone):
    return (bank.low[1] == 0 and bank.high[1] == stone.low[1]
            and bank.low[0] <= stone.low[0] and stone.high[0] <= bank.high[0])


def _seated(deck, front_seat, back_seat):
    return (front_seat.low[2] == deck.low[2] and back_seat.high[2] == deck.high[2]
            and front_seat.high[2] < back_seat.low[2]
            and all(_full_width_contact(seat, deck) and seat.overlap(deck, 2) >= .030
                    for seat in (front_seat, back_seat)))


def _street_flag(mesh):
    """One solid crossfall wedge; report its two actual arris heights."""
    (a, y, z), (b, top, end) = mesh.bounds
    v = mesh.vertices
    low = v[v[:, 2] == z, 1].max()
    corners = {(x, h, w) for x in (a, b) for w, t in ((z, low), (0., top)) for h in (0., t)}
    if y != 0 or end != 0 or not 0 < low <= top or set(map(tuple, v)) != corners:
        raise ValueError('Expected a grounded public flag with uniform crossfall')
    flat = mesh.copy()
    flat.vertices[v[:, 1] > 0, 1] = top
    _solid_box(flat)
    return a, b, (z, low, top)


def _service_beds(members, frontage):
    west, end, profile = _street_flag(members.pop('end.corner'))
    if end != 0:
        raise ValueError('Corner must meet the public walk at X=0')

    def course(prefix):
        names = (k for k in members if k.startswith(prefix))
        return sorted(names, key=lambda k: int(k[len(prefix):]))

    for key in course('walk.0.'):
        a, b, section = _street_flag(members.pop(key))
        if a != end or section != profile:
            raise ValueError('Public flags must meet flush along the entire crossfall')
        end = b
    # Do not let a missing last flag silently move the starting point.
    if end != float(np.float32(frontage)):
        raise ValueError('Public flags must span the packed frontage')

    def take(key):
        return _solid_box(members.pop(key))

    deck = take('end.cover')
    front, rear = take('end.seat.front'), take('end.seat.back')
    if not _seated(deck, front, rear):
        raise ValueError('Expected a closed and seated service cover')
    links = course('end.link.')
    road = [*map(take, links), take('end.approach.front'), deck, take('end.approach.back')]
    if (road[0].low[2] != 0 or any(p.high[2] != q.low[2] for p, q in pairwise(road))
            or any(p.high[1] != profile[2] or (p is not deck and p.low[1] != 0) for p in road)):
        raise ValueError('Expected continuous level paving from the corner to the rear')
    left = max(west, max(p.low[0] for p in road))
    right = min(0., min(p.high[0] for p in road))
    return left, right, end, road[-1].high[2], profile


def service_route(street: bytes, *, frontage: float,
                  mat_clearance: float | None = None) -> tuple[tuple[float, float], ...]:
    """Return three (X,Z) centres for a 600 mm square, west then north.

    Inspect an exported native street with a corner and a seated cover.
    Start flush with the east end of the first public row (`frontage` in
    metres, packed as POSITION), finish flush with the rear bank. Reserve
    other members by their world boxes down to the lowest paving level
    on each leg. Keep 2 m above the *highest* point
    of each footprint, allowing contact. Prefer the easternmost return,
    then the smallest outward offset. With `mat_clearance` reserve the
    packed horizontal tool mat plus this much each side in X, centred
    on the square. Keep the full widened rectangle clear on both legs;
    its depth remains 600 mm (the mat is only 300 mm deep). Closed-route
    gauge only, not delivery, placement or handling clearance.
    """
    if (isinstance(frontage, bool) or not isinstance(frontage, Real)
            or not .600 <= frontage <= float(np.finfo('f4').max)):
        raise ValueError('Expected at least 600 mm finite frontage')
    half = .300
    if mat_clearance is not None:
        if (isinstance(mat_clearance, bool) or not isinstance(mat_clearance, Real)
                or not isfinite(mat_clearance) or mat_clearance < 0):
            raise ValueError('Expected finite nonnegative mat clearance')
        _, _, mat = _tool_mat()
        half = max(half, max(-mat.low[0], mat.high[0])+float(mat_clearance))
    _, members = _motion_source(street, _parse_glb(street)[0], 'cover')
    try:
        left, right, east, back, (south, low, top) = _service_beds(members, frontage)
    except KeyError as exc:
        raise ValueError('Missing active service paving') from exc
    if east < 2*half:
        raise ValueError('Loaded gauge exceeds public frontage')
    grade = (top-low)/(-south)
    head = top+2.
    blocks = []
    for m in members.values():
        (a, y, c), (b, h, d) = m.bounds
        floor = low if c < 0 else top
        if a < east and b > left and c < back and d > south and y < head and h > floor:
            blocks.append((a, b, c, d, y))

    # Slide any solution east until the northbound lane's right edge x
    # meets a stop or the support limit. This only shortens the west leg.
    stops = {a for a, *_ in blocks if a < right}
    for x in sorted(stops | {right}, reverse=True):
        if x-left < 2*half:
            break
        start = south+.600  # most southerly legal north edge of the square
        cuts = []
        for a, b, c, d, y in blocks:
            if b <= x-2*half:
                continue
            # Westbound at north edge z, the head is at head + grade*z.
            # Northbound, the last overlapping pose is at d + .600, with
            # the head rising only until the building line. Check both.
            limit = d+.600
            if a < x and y < head+grade*min(0., limit):
                start = max(start, limit)
            enter = max(c, (y-head)/grade) if grade else c
            if enter < limit:
                cuts.append((enter, limit))
        windows = _windows(start, 0., cuts)
        if windows:
            z = windows[-1][1]-.300
            return ((east-half, z), (x-half, z), (x-half, back-.300))
    if mat_clearance is not None:
        raise ValueError('No continuous loaded turn with 2 m headroom')
    raise ValueError('No continuous 600 mm turn with 2 m headroom')


def _tool_mat():
    # Keep the mat in its own small local frame. Check the actual packed
    # half-spans: even a nominal 300 mm deep mat can close a tight gap.
    scene = trimesh.Scene()
    _flag(scene, 'tool_mat', -.300, .300, 0., .300, .004, 128)
    scene.geometry['tool_mat'].visual.vertex_colors = (43, 131, 121, 255)
    parts, payload = _stone_glb(scene, 'end.mat')
    return parts, payload, Bounds(*_apron_box(parts, 'tool_mat'))


def _packed_up(value):
    rounded = np.float32(value)
    if float(rounded) < value:
        rounded = np.nextafter(rounded, np.float32(inf))
    return float(rounded)


def _check_stage(post, head, rear, x, z):
    if (post.low[1] != 0 or post.high[1] != head.low[1]
            or any(head.low[k] > post.low[k] or head.high[k] < post.high[k] for k in (0, 2))):
        raise ValueError('Stage frame needs ground and full post/head contact')
    if min(-head.high[0], post.low[0]-rear.high[0]) < .005:
        raise ValueError('Stage frame needs 5 mm to plot and rear bank')
    if head.low[1]-rear.high[1] < 2:
        raise ValueError('Stage frame needs 2 m headroom')
    if min(x-head.low[0], head.high[0]-x, z-head.low[2], head.high[2]-z) < .010:
        raise ValueError('Stage head misses 20 mm pickup square over mat centre')


def _pickup_plate(header, members):
    if 'end.stage.plate' not in members:
        return None, None
    node = _editable_root(header, 'stage.plate')
    plate = _solid_box(members['end.stage.plate'])
    x, y, z = node['translation']
    r = _packed_up(.010)
    if plate.low != (x-r, y, z-r) or plate.high != (x+r, y+_packed_up(.004), z+r):
        raise ValueError('Expected a packed 20 × 20 × 4 mm pickup plate with origin on sole')
    return node, plate


def _shoe_run(shoe, head, post, rear, target_x, plate=None):
    # Pure X translation under a rectangular soffit. The whole swept
    # box must seat against it, including the strip between stops.
    half = _packed_up(.010)
    if any(shoe.span(i) != 2*half for i in range(3)):
        raise ValueError('Expected a packed 20 mm pickup shoe')
    a, y, z = shoe.low
    b, top, end = shoe.high
    if plate is not None:
        if (plate.high != (b, y, end) or plate.low != (a, y-_packed_up(.004), z)):
            raise ValueError('Stowed plate needs full shoe contact')
        y = plate.low[1]
    run = Bounds((min(a, target_x-half), y, z), (max(b, target_x+half), top, end))
    if not (top == head.low[1] and all(
            head.low[i] <= run.low[i] and run.high[i] <= head.high[i] for i in (0, 2))):
        raise ValueError('Pickup shoe needs full head contact')
    if y-rear.high[1] < 2:
        raise ValueError('Pickup shoe and stowed plate need 2 m headroom' if plate is not None
                         else 'Pickup shoe needs 2 m headroom')
    if all(run.overlap(post, i) > 0 for i in range(3)):
        raise ValueError('Pickup shoe sweep hits post')
    return run


def _reserve_stage(parts, members):
    lows, highs = np.array([m.bounds for m in members.values()]).transpose(1, 0, 2)
    for part in parts:
        if np.any(np.all((highs > part.low) & (lows < part.high), axis=1)):
            raise ValueError('Obstructed stage frame or pickup sweep')


@dataclass(frozen=True)
class _StageSite:
    rear: Bounds
    swept: Bounds
    centre: tuple[float, float]
    stops: tuple[float, float]
    landed: Bounds  # envelope of all mat positions at paving level


def _stage_site(street, lot, cover_slide):
    if (isinstance(cover_slide, bool) or not isinstance(cover_slide, Real)
            or not isfinite(cover_slide) or cover_slide <= 0):
        raise ValueError('Expected positive finite cover slide')
    if not isinstance(lot, CourtApron) or lot.cover is None or lot.cover.approach_run is None:
        raise ValueError('Expected an end lot with service approaches')
    header, blob = _parse_glb(street)
    node, members = _motion_source(street, header, 'cover')
    try:
        rear = _solid_box(members['end.approach.back'])
        deck = _solid_box(members['end.cover'])
    except KeyError as exc:
        raise ValueError('Missing cover or rear approach') from exc
    if (rear.low[1] != 0 or rear.high[1] != deck.high[1] or rear.low[2] != deck.high[2]
            or rear.low[0] != deck.low[0] or rear.high[0] != deck.high[0]):
        raise ValueError('Fit frame before displacing the rear bank or cover')

    # Match the motion code: translate the root, then add packed positions.
    ox, _, oz = node['translation']
    travel = float(lot.cover.rear_travel)
    west = (ox-travel)+(rear.low[0]-ox)
    east = (ox+travel)+(rear.high[0]-ox)
    if west < lot.west or rear.low[2] < lot.front or rear.high[2] > lot.back:
        raise ValueError('Rear sweep exceeds end lot')
    dz = (oz+float(cover_slide))-oz
    parked = Bounds(tuple(np.add(deck.low, (0., 0., dz))), tuple(np.add(deck.high, (0., 0., dz))))
    _, _, mat = _tool_mat()
    cx, _, cz = _mat_centre(rear, parked, mat)
    swept = Bounds((west, *rear.low[1:]), (east, *rear.high[1:]))
    # Reproduce each displaced root before taking the midpoint.
    local = np.array([rear.low[0]-ox, rear.high[0]-ox])
    stops = tuple(float(((ox+d)+local).mean()) for d in (-travel, travel))
    landed = Bounds(tuple(np.add(mat.low, (stops[0], rear.high[1], cz))),
                    tuple(np.add(mat.high, (stops[1], rear.high[1], cz))))
    return header, blob, members, _StageSite(rear, swept, (cx, cz), stops, landed)


def fit_stage_frame(street: bytes, *, lot: CourtApron, cover_slide, post_width=.020,
                    pickup_rise=None, pickup_plate=False) -> bytes:
    """Fit a fixed transverse head to an undisplaced native crossing (metres).

    Use the same end lot and rear travel as for gravel_courts. Centre an
    east post between the swept rear bank and X=0. Keep 5 mm both sides
    and 2 m above paving. Centre the 30 mm deep head over the free run
    left by the specified slide, extending 25 mm past the westernmost
    pickup centre. With `pickup_rise`, raise the nominal post by up to
    one head thickness (40 mm) and seat a sliding 20 mm cube underneath
    at the west stop. `pickup_plate=True` stows a detachable 20 mm square,
    4 mm thick plate flush underneath; include its depth in the rise.
    Reserve its full travel over the specified rear displacement, keeping
    2 m below. Use index_stage_pickup after displacing the bank and before
    service. Reserve existing members by world boxes. Mat placement
    rechecks contact and alignment. Design geometry, not suspension or
    a load claim.
    """
    if not isinstance(pickup_plate, bool) or (pickup_plate and pickup_rise is None):
        raise ValueError('Expected boolean pickup plate and a pickup rise when fitted')
    if pickup_rise is not None and (isinstance(pickup_rise, bool)
                                    or not isinstance(pickup_rise, Real)
                                    or not 0 <= pickup_rise <= .040):
        raise ValueError('Expected 0–40 mm pickup rise')
    if (isinstance(post_width, bool) or not isinstance(post_width, Real)
            or not isfinite(post_width) or post_width <= 0):
        raise ValueError('Expected positive finite post width')
    header, blob, members, site = _stage_site(street, lot, cover_slide)
    rear, swept = site.rear, site.swept
    cx, cz = site.centre
    start, stop = site.stops
    if any(k.startswith('end.stage.') for k in members):
        raise ValueError('Stage frame already present')
    travel = float(lot.cover.rear_travel)
    east = swept.high[0]
    if -east < float(post_width)+.010:
        raise ValueError('Stage post needs 5 mm to plot and swept rear bank')
    origin = [east/2, 0., cz]

    # Round out in a small local frame. Do not thin the post to fit.
    half = _packed_up(float(post_width)/2)
    level = _packed_up(rear.high[1]+2.+float(pickup_rise or 0.))
    reach = _packed_up(origin[0]-(cx-travel)+.025)
    scene = trimesh.Scene()
    _flag(scene, 'stage.post', -half, half, 0., .030, level, 115)
    _flag(scene, 'stage.head', -reach, half, 0., .030, .040, 174)
    scene.geometry['stage.head'].apply_translation([0., level, 0.])
    origins = {}
    if pickup_rise is not None:
        origins['stage.shoe'] = [start, level, cz]
        r = _packed_up(.010)
        _flag(scene, 'stage.shoe', -r, r, 0., 2*r, 2*r, 90)
        scene.geometry['stage.shoe'].apply_translation([0., -2*r, 0.])
        if pickup_plate:
            thick = _packed_up(.004)
            origins['stage.plate'] = [start, level-2*r-thick, cz]
            _flag(scene, 'stage.plate', -r, r, 0., 2*r, thick, 185)
            scene.geometry['stage.plate'].visual.vertex_colors = (201, 105, 53, 255)
    parts, payload = _stone_glb(scene, 'end.stage')
    post, head = (Bounds(*map(tuple, np.add(_apron_box(parts, k), origin)))
                  for k in ('stage.post', 'stage.head'))
    if post.span(0) < float(post_width):
        raise ValueError('Post too narrow to pack')
    for x in (cx-travel, cx+travel):
        _check_stage(post, head, swept, x, cz)
    reserve = [post, head]
    for part in reserve:
        if part.low[0] < lot.west or part.low[2] < lot.front or part.high[2] > lot.back:
            raise ValueError('Stage frame exceeds end lot')
    if pickup_rise is not None:
        moving = {k: Bounds(*map(tuple, np.add(_apron_box(parts, k), xyz)))
                  for k, xyz in origins.items()}
        reserve.append(_shoe_run(moving['stage.shoe'], head, post, rear, stop,
                                 moving.get('stage.plate')))
    _reserve_stage(reserve, members)
    for n in parts['nodes']:
        n['translation'] = origins.get(n['name'], origin)
    roots = header['scenes'][header.get('scene', 0)]['nodes']
    _append_parts(header, blob, dict(name='end', children=roots), parts, payload)
    header['buffers'][0]['byteLength'] = len(blob)
    return _pack_glb(header, blob)


def _hood_site(street, lot, cover_slide, west_rain):
    if (isinstance(west_rain, bool) or not isinstance(west_rain, Real)
            or not isfinite(west_rain) or west_rain < 0):
        raise ValueError('Expected nonnegative finite west rain ratio')
    h, b, members, site = _stage_site(street, lot, cover_slide)
    try:
        head = _solid_box(members['end.stage.head'])
        post = _solid_box(members['end.stage.post'])
    except KeyError as exc:
        raise ValueError('Hood needs an installed stage frame') from exc
    for x in site.stops:
        _check_stage(post, head, site.swept, x, site.centre[1])
    return h, b, members, head, site


def _hood_margin(mesh, members, head, site, lot, west_rain):
    target = site.landed
    hood, lip = _west_prism(mesh, grounded=False)
    x, y, front = hood.low
    east, _, back = hood.high
    if (x < lot.west or east > -.005 or front < lot.front or back > lot.back):
        raise ValueError('Stage hood exceeds end lot or plot setback')
    if y != head.high[1] or any(hood.low[i] > head.low[i] or hood.high[i] < head.high[i]
                                 for i in (0, 2)):
        raise ValueError('Hood needs full head contact')
    if x >= site.swept.low[0]:
        raise ValueError('Hood drip must miss the swept rear bank')
    _reserve_stage([hood], members)
    # The top face projects to a rectangle. Rays from the west shift
    # both edges east: vertical controls the east edge, steepest drift
    # onto the lowest mat controls the west. Do not credit the fascia.
    margin = target.low[0]-x-(lip-target.high[1])*float(west_rain)
    if min(margin, east-target.high[0], target.low[2]-front, back-target.high[2]) < 0:
        raise ValueError('Hood leaves mat exposed to rain')
    return margin


def check_stage_hood(street: bytes, *, lot: CourtApron, cover_slide, west_rain=0.) -> float:
    """Recheck the closed, undisplaced installation; return west rain margin in m."""
    h, _, members, head, site = _hood_site(street, lot, cover_slide, west_rain)
    _editable_root(h, 'stage.hood')
    return _hood_margin(members.pop('end.stage.hood'), members, head, site, lot, west_rain)


def fit_stage_hood(street: bytes, *, lot: CourtApron, cover_slide, overhang=.016,
                   west_rain=0.) -> bytes:
    """Seat a 1:20 west-falling hood on an undisplaced fit_stage_frame.

    Use the same lot and slide. Extend `overhang` metres past the swept
    mat on the west, 16 mm at each end, flush east with the head. Require
    the vertical drip line outside the moving rear bank. Shield the mat
    top from staging to landing for lateral:vertical ratios from zero to
    `west_rain` from due west. Geometric exposure, not runoff or strength.
    """
    if (isinstance(overhang, bool) or not isinstance(overhang, Real)
            or not isfinite(overhang) or overhang <= 0):
        raise ValueError('Expected positive finite hood overhang')
    h, b, members, head, site = _hood_site(street, lot, cover_slide, west_rain)
    target = site.landed
    if 'end.stage.hood' in members:
        raise ValueError('Stage hood already present')
    if target.low[0]-float(overhang) < lot.west:
        raise ValueError('Stage hood exceeds end lot')
    reach = _packed_up(head.high[0]-target.low[0]+float(overhang))
    scene = trimesh.Scene()
    _flag(scene, 'stage.hood', -reach, 0., 0., target.span(2)+.032,
          .004+.05*reach, 120, fall_x=-.05)
    scene.geometry['stage.hood'].visual.vertex_colors = (57, 104, 101, 255)
    parts, payload = _stone_glb(scene, 'end.stage')
    node, = parts['nodes']
    node['translation'] = [head.high[0], head.high[1], (target.low[2]+target.high[2])/2]
    packed = BytesIO(_pack_glb(parts, payload))
    mesh, = trimesh.load_scene(packed, file_type='glb', process=False).dump()
    _hood_margin(mesh, members, head, site, lot, west_rain)
    roots = h['scenes'][h.get('scene', 0)]['nodes']
    _append_parts(h, b, dict(name='end', children=roots), parts, payload)
    h['buffers'][0]['byteLength'] = len(b)
    return _pack_glb(h, b)


def index_stage_pickup(street: bytes) -> bytes:
    """Slide the fitted shoe to the current rear bank centre before service.

    Interpolate shoe and optional stowed plate root translations together
    or retrace to reset. The service cycle separately checks the loaded
    approach and alignment over the mat for the actual cover slide.
    """
    header, blob = _parse_glb(street)
    node, members = _motion_source(street, header, 'stage.shoe')
    try:
        shoe = _solid_box(members.pop('end.stage.shoe'))
        post = _solid_box(members['end.stage.post'])
        head = _solid_box(members['end.stage.head'])
        rear = _solid_box(members['end.approach.back'])
    except KeyError as exc:
        raise ValueError('Incomplete stage frame or rear bank') from exc
    x = (rear.low[0]+rear.high[0])/2
    if node['translation'][0] != (shoe.low[0]+shoe.high[0])/2:
        raise ValueError('Expected pickup shoe centred on its X origin')
    _check_stage(post, head, rear, x, (shoe.low[2]+shoe.high[2])/2)
    foot, plate = _pickup_plate(header, members)
    run = _shoe_run(shoe, head, post, rear, x, plate)
    if foot is not None:
        members.pop('end.stage.plate')
        foot['translation'][0] = x
    _reserve_stage([run], members)
    node['translation'][0] = x
    return _pack_glb(header, blob)


def _mat_centre(rear, parked, mat):
    x = (rear.low[0]+rear.high[0])/2
    y = rear.high[1]
    z = (rear.low[2]+parked.low[2])/2
    if min(x+mat.low[0]-rear.low[0], rear.high[0]-(x+mat.high[0]),
           z+mat.low[2]-rear.low[2], parked.low[2]-(z+mat.high[2]),
           rear.high[2]-parked.high[2]) < .005:
        raise ValueError('Need 5 mm around the tool mat and beyond the parked cover')
    return x, y, z


def _prepare_mat(header, blob, rear, parked, solids, drop, members):
    parts, payload, mat = _tool_mat()
    x, y, z = _mat_centre(rear, parked, mat)
    foot, plate = _pickup_plate(header, members)
    if plate is not None and 'end.stage.shoe' not in members:
        raise ValueError('Pickup plate needs a shoe')
    if any(k.startswith('end.stage.') for k in members):
        try:
            post = _solid_box(members['end.stage.post'])
            head = _solid_box(members['end.stage.head'])
        except KeyError as exc:
            raise ValueError('Incomplete stage frame') from exc
        _check_stage(post, head, rear, x, z)
        if 'end.stage.shoe' in members:
            shoe = _solid_box(members['end.stage.shoe'])
            _shoe_run(shoe, head, post, rear, x, plate)
            if any((shoe.low[i]+shoe.high[i])/2 != c for i, c in ((0, x), (2, z))):
                raise ValueError('Pickup shoe must be over the mat centre')
    path = [[x, y+drop, z], [x, y, z]]
    if path[0][1] == y or box_sweep([*solids, parked], mat, path):
        raise ValueError('Need a clear vertical tool mat drop')

    roots = header['scenes'][header.get('scene', 0)]['nodes']
    node, = parts['nodes']
    _append_parts(header, blob, dict(name='end', children=roots), parts, payload)
    header['buffers'][0]['byteLength'] = len(blob)
    return node, mat, path, foot


def _set_tether(node, shoe, tip, foot=None):
    # Unit-height local mesh. Anchor the translation at the low end:
    # subtracting the full span from the high end can unseat the tip.
    if foot is not None:
        foot['translation'][1] = tip
        tip += _packed_up(.004)
    length = shoe.low[1]-tip
    if not 0 < length or tip+length != shoe.low[1]:
        raise ValueError('Cannot seat tether at requested height')
    node['translation'][1] = tip
    node['scale'] = [1., length, 1.]


def _rig_mat(header, blob, members, mat, descent, foot):
    if 'end.stage.shoe' not in members:
        raise ValueError('Tether needs a pickup shoe')
    if any(n.get('name') == 'end.stage.tether' for n in header['nodes']):
        raise ValueError('Stage tether already present')
    shoe = _solid_box(members['end.stage.shoe'])  # centred by _prepare_mat
    x, y, z = descent[1]
    scene = trimesh.Scene()
    r = _packed_up(.004)
    _flag(scene, 'stage.tether', -r, r, 0., 2*r, 1., 165)
    parts, payload = _stone_glb(scene, 'end.tether')
    node, = parts['nodes']
    node['translation'] = [x, y, z]
    _set_tether(node, shoe, descent[0][1]+mat.high[1], foot)
    # The plate sweeps the full shaft, not just the narrower line. The
    # moving lid was checked separately below the wider mat by _carry_mat.
    if foot is not None:
        r = _packed_up(.010)
        members.pop('end.stage.plate')
    run = Bounds((x-r, y+mat.high[1], z-r), (x+r, shoe.low[1], z+r))
    _reserve_stage([run], members)
    roots = header['scenes'][header.get('scene', 0)]['nodes']
    _append_parts(header, blob, dict(name='end', children=roots), parts, payload)
    header['buffers'][0]['byteLength'] = len(blob)
    return node, shoe


def _withdraw_tether(header, members, mat, withdrawal):
    # Re-read both contacts from the actual landed export. Only rescale
    # an editable unit-height root, not an arbitrary transformed member.
    roots = header['scenes'][header.get('scene', 0)]['nodes']
    match = [header['nodes'][i] for i in roots if header['nodes'][i].get('name') == 'end.stage.tether']
    if (len(match) != 1 or set(match[0]) != {'name', 'mesh', 'translation', 'scale'}
            or 'end.stage.shoe' not in members):
        raise ValueError('Expected one editable tether and pickup shoe')
    node, = match
    tether = _solid_box(members['end.stage.tether'])
    shoe = _solid_box(members['end.stage.shoe'])
    x, y, z = node['translation']
    r = _packed_up(.004)
    foot, plate = _pickup_plate(header, members)
    if plate is not None and (not _carries(mat, plate) or foot['translation'] != [x, mat.high[1], z]):
        raise ValueError('Expected centred plate contact at mat')
    if (not _carries(plate or mat, tether) or tether.low != (x-r, y, z-r)
            or tether.high != (x+r, shoe.low[1], z+r)
            or node['scale'] != [1., shoe.low[1]-y, 1.]
            or any(not (shoe.low[k] <= tether.low[k] < tether.high[k] <= shoe.high[k])
                   or (shoe.low[k]+shoe.high[k])/2 != c or (mat.low[k]+mat.high[k])/2 != c
                   for k, c in ((0, x), (2, z)))):
        raise ValueError('Expected full centred tether contact at pickup and shoe')
    tip = mat.high[1]+float(withdrawal)
    if tip-mat.high[1] < withdrawal:
        tip = nextafter(tip, inf)
    _set_tether(node, shoe, tip, foot)
    soles = {'end.stage.tether': node['translation'][1]}
    if plate is not None:
        # A standalone stone_cycle may have acquired a stop since delivery.
        soles['end.stage.plate'] = tip
        run = Bounds(plate.low, (plate.high[0], node['translation'][1], plate.high[2]))
        _reserve_stage([run], {k: m for k, m in members.items() if k not in soles})
    return soles


def _plan_reach(centre, box):
    x, z = centre
    return hypot(max(x-box.low[0], box.high[0]-x), max(z-box.low[2], box.high[2]-z))


def _trail_mat(route, mat, stage):
    start, (x, z), end = route
    _, y, stop = stage
    # Separate by the packed half-span plus 300 + 5 mm. Round outward
    # for both translated faces; nominal centre offsets lose the gap.
    lag = mat.high[0]+.305+2*ulp(max(1., start[0], -x))
    lead = .305-mat.low[2]+2*ulp(max(1., stop, -z))
    handoff = start[0]-lag
    if handoff+mat.low[0] < .005:
        raise ValueError('Need the whole mat handoff on the public row')
    if not (z+lead <= stop and z <= stop-lead <= end[1]):
        raise ValueError('Not enough room to trail the mat north')

    # Both traces stay on the checked loaded axes until the mat indexes.
    # Hold the square while the mat turns, then hold the mat while the
    # square catches up. X separates through pose 3, Z from pose 3 on.
    wait = (x+lag, z)
    follow = (x, stop-lead)
    ahead = [x, y, z+lead]
    path = [[handoff, y, z], [x, y, z], ahead, ahead, [x, y, stop], stage]
    centres = (start, wait, wait, (x, z), follow, follow)
    reach = 0.
    for k, (p, c) in enumerate(zip(path, centres, strict=True)):
        pad = Bounds(tuple(np.add(p, mat.low)), tuple(np.add(p, mat.high)))
        if ((k <= 2 and c[0]-.300-pad.high[0] < .005)
                or (k >= 2 and pad.low[2]-(c[1]+.300) < .005)):
            raise ValueError('Cannot resolve 5 mm trailing gap')
        # Relative edges are affine and corner distances convex on each
        # synchronised leg. Endpoints bound the whole leg and its reverse.
        reach = max(reach, _plan_reach(c, pad))
    return path, (centres, reach)


def _carry_mat(route, mat, stage, solids, deck, deck_path, trailing):
    # The packed mat is centred in X and Z. Stop on the loaded axis at
    # the landing Z, not at the far end of the walk. Both ends of the
    # lateral leg are above the same rectangular rear bank.
    escort = None
    if trailing:
        path, escort = _trail_mat(route, mat, stage)
    else:
        _, y, z = stage
        path = [[x, y, w] for x, w in route[:2]]
        path.extend(([route[1][0], y, z], stage))
    side = np.array([.005, 0., 0.])
    load = Bounds(tuple(mat.low-side), tuple(mat.high+side))
    if box_sweep([*solids, deck], load, path):
        raise ValueError('Mat delivery obstructed within 5 mm side clearance')

    # The lid can clear both ends yet pass too close, or even OVER the
    # mat. Each single-axis leg sweeps an exact box. Require the top
    # below the mat wherever their plan projections overlap.
    pad = Bounds(tuple(np.add(stage, mat.low)), tuple(np.add(stage, mat.high)))
    for a, b in pairwise(deck_path):
        sweep = Bounds(tuple(deck.low+np.minimum(a, b)), tuple(deck.high+np.maximum(a, b)))
        if (sweep.overlap(pad, 0) and sweep.overlap(pad, 2)
                and pad.low[1]-sweep.high[1] < .005):
            raise ValueError('Need 5 mm under staged mat throughout cover travel')
    return path, escort


def cover_cycle(street: bytes, *, lift, slide, shift=0., mat_drop=None) -> tuple[bytes, ...]:
    """Close the crossing for service and return reversible GLB key poses.

    From a seated `gravel_courts` cover with approaches, raise by `lift`,
    travel +Z by `slide`, optionally index in X by `shift`, then set down
    fully on the rear approach. Optionally, only after parking, introduce
    a 600 × 300 × 4 mm tool mat and lower it vertically by `mat_drop`.
    Centre on the actual free rear paving with 5 mm around the mat and
    beyond the cover (design choices). Retrace from the middle pose to
    remove the mat before returning the cover. Switch mat visibility at
    its upper pose; interpolate only translations of members present at
    both ends of a leg, linearly. Reserve all other active members by
    their world boxes; contact is allowed, penetration is not. As for the end
    lot, use packed positions plus JSON translations. No walking, handling
    clearance or load claim during the operation.
    """
    frames, _, _ = _open_cover(street, lift, slide, shift, mat_drop, None)
    return tuple(frames + frames[-2::-1])


def _open_cover(street, lift, slide, shift, mat_drop, delivery, trailing=False, tether=False):
    if (not all(isinstance(v, Real) and not isinstance(v, bool) and isfinite(v)
                for v in (lift, slide, shift)) or lift <= 0 or slide <= 0):
        raise ValueError('Expected positive lift and slide and a finite lateral shift')
    if mat_drop is not None and (isinstance(mat_drop, bool) or not isinstance(mat_drop, Real)
                                 or not isfinite(mat_drop) or mat_drop <= 0):
        raise ValueError('Expected a positive finite tool mat drop')
    header, blob = _parse_glb(street)
    if mat_drop is not None and any(n.get('name') == 'end.tool_mat' for n in header['nodes']):
        raise ValueError('Tool mat already present')
    node, members = _motion_source(street, header, 'cover')
    try:
        deck = _solid_box(members.pop('end.cover'))
        rear = _solid_box(members['end.approach.back'])
        front_seat = _solid_box(members['end.seat.front'])
        back_seat = _solid_box(members['end.seat.back'])
    except KeyError as exc:
        raise ValueError('Missing active cover, seat or rear approach') from exc
    if not _seated(deck, front_seat, back_seat):
        raise ValueError('Cover needs two grounded end seats for restoration')

    origin = np.array(node['translation'])
    up = origin+[0., float(lift), 0.]
    along = up+[0., 0., float(slide)]
    poses = [origin, up, along]
    if shift:
        poses.append(along+[float(shift), 0., 0.])
    # Derive the landing height from the two actual faces, not the
    # requested thickness. Use the translations that will go into the GLB.
    down = poses[-1].copy()
    down[1] = origin[1]+(rear.high[1]-deck.low[1])
    poses.append(down)
    path = np.array(poses)-origin
    solids = [Bounds(*map(tuple, m.bounds)) for m in members.values()]
    hits = box_sweep(solids, deck, path)
    if hits:
        hit = min(hits, key=lambda h: (h.leg, h.enter))
        raise ValueError(f'Cover sweep leg {hit.leg} obstructed by {list(members)[hit.solid]}')
    parked = Bounds(tuple(deck.low+path[-1]), tuple(deck.high+path[-1]))
    if not (rear.high[1] == deck.high[1] and deck.high[2] <= rear.low[2]
            and rear.low[2] <= parked.low[2] < parked.high[2] <= rear.high[2]
            and _full_width_contact(rear, parked)):
        raise ValueError('Full parking support required on rear approach')

    frames = [street]

    def move(part, positions):
        for position in positions:
            part['translation'] = list(position)
            frames.append(_pack_glb(header, blob))

    escort = None
    if delivery is None:
        move(node, poses[1:])
    if mat_drop is not None:
        pad, mat, descent, foot = _prepare_mat(header, blob, rear, parked, solids, float(mat_drop), members)
        if delivery is not None:
            carry, escort = _carry_mat(delivery, mat, descent[0], solids, deck, path, trailing)
            move(pad, carry)
            if tether:
                line, shoe = _rig_mat(header, blob, members, mat, descent, foot)
                frames.extend([_pack_glb(header, blob)] * 2)  # engage on retreat, hold on sidestep
            elif trailing:
                frames.extend([frames[-1]] * 2)  # retreat, then sidestep before lifting
            move(node, poses[1:])
            if tether:
                _set_tether(line, shoe, descent[1][1]+mat.high[1], foot)
            descent = descent[1:]
        move(pad, descent)
    sweep = Bounds(tuple(deck.low+path.min(axis=0)), tuple(deck.high+path.max(axis=0)))
    return frames, escort, sweep


def _west_prism(mesh, *, grounded=True):
    """Require a rectangular flat sole and one planar fall toward −X."""
    v, indices = np.unique(mesh.vertices, axis=0, return_inverse=True)
    solid = trimesh.Trimesh(v, indices[mesh.faces], process=False)
    (w, y, a), (e, top, b) = solid.bounds
    toe = v[v[:, 0] == w, 1].max()
    corners = {(x, h, z) for x, t in ((w, toe), (e, top)) for h in (y, t) for z in (a, b)}
    if ((grounded and y != 0) or not y < toe < top or set(map(tuple, v)) != corners
            or not solid.is_volume or not solid.is_convex):
        raise ValueError('Expected a grounded graded outer stone' if grounded else
                         'Expected a solid rectangular west-falling hood')
    return Bounds((w, y, a), (e, top, b)), toe


def _carries(base, load):
    return (base.high[1] == load.low[1] and all(
        base.low[i] <= load.low[i] < load.high[i] <= base.high[i] for i in (0, 2)))


def stone_cycle(work: bytes, *, lift, slide, tether_withdrawal=None) -> tuple[bytes, ...]:
    """Retrieve the graded outer course at the middle pose of a matted cover_cycle.

    Raise by `lift`, slide +Z by `slide` from the actual (possibly slipped)
    bed, lower onto the mat, then retrace. Linear translations only. Reserve
    other active members by their boxes, allowing contact. As with the cover,
    these are service poses, not a claim of handling or live drainage. Restore
    the starting bytes before withdrawing the mat and returning the cover.
    With a tethered service_cycle landing, specify `tether_withdrawal`
    to retract and re-engage the tip (including any plate) as in that cycle.
    """
    return _retrieve(work, lift, slide, tether_withdrawal=tether_withdrawal)[0]


def _check_withdrawal(value):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not isfinite(value) or value <= 0):
        raise ValueError('Expected positive finite tether withdrawal')


def _retrieve(work, lift, slide, front_rim=None, tether_withdrawal=None):
    if not all(isinstance(v, Real) and not isinstance(v, bool) and isfinite(v) and v > 0
               for v in (lift, slide if front_rim is None else front_rim)):
        raise ValueError('Expected positive finite stone lift and slide or front rim')
    header, blob = _parse_glb(work)
    node, members = _motion_source(work, header, 'apron.outer')
    try:
        stone, toe = _west_prism(members.pop('end.apron.outer'))
        mat = _solid_box(members['end.tool_mat'])
        rear = _solid_box(members['end.approach.back'])
    except KeyError as exc:
        raise ValueError('Missing outer stone, tool mat or rear approach') from exc
    if rear.low[1] != 0 or not _carries(rear, mat):
        raise ValueError('Need a fully supported tool mat')

    frames = [work]
    soles = {}
    if tether_withdrawal is not None:
        _check_withdrawal(tether_withdrawal)
        soles = _withdraw_tether(header, members, mat, tether_withdrawal)
        frames.append(_pack_glb(header, blob))

    origin = np.asarray(node['translation'], dtype=float)
    up = origin+[0., float(lift), 0.]
    if front_rim is None:
        across = up+[0., 0., float(slide)]
    else:
        # Index the near arris, not the centre of the opening. Round the
        # exported translation toward the mat interior if addition lost
        # a fraction of the requested rim. Still check the entire sweep.
        across = up.copy()
        across[2] += mat.low[2]+float(front_rim)-stone.low[2]
        if stone.low[2]+(across[2]-origin[2])-mat.low[2] < front_rim:
            across[2] = nextafter(across[2], inf)
    down = across.copy()
    down[1] = origin[1]+mat.high[1]
    poses = np.array([origin, up, across, down])
    path = poses-origin
    if not np.isfinite(path).all() or path[2, 2] <= 0:
        raise ValueError('Expected finite travel to the rear')

    # X never changes. On each pure Y or Z leg the swept section is
    # another wedge. Clip its rising face at the EAST end of the common
    # X interval: a tool above the low end may clear only that part.
    w, _, a = stone.low
    e, top, b = stone.high
    for name, mesh in members.items():
        (x, y, z), (r, h, t) = mesh.bounds
        if x >= e or r <= w:
            continue
        crest = np.interp(r, (w, e), (toe, top))
        for leg, (p, q) in enumerate(pairwise(path)):
            if a+min(p[2], q[2]) >= t or b+max(p[2], q[2]) <= z:
                continue
            peak = crest+max(p[1], q[1])
            if name in soles:
                if soles[name]-peak < .005:
                    raise ValueError(f'Stone sweep leg {leg} needs 5 mm below {name.split(".")[-1]}')
            elif min(p[1], q[1]) < h and peak > y:
                raise ValueError(f'Stone sweep leg {leg} obstructed by {name}')
    landed = Bounds(tuple(stone.low+path[-1]), tuple(stone.high+path[-1]))
    if front_rim is not None and landed.low[2]-mat.low[2] < front_rim:
        raise ValueError('Cannot resolve front rim at exported precision')
    if not _carries(mat, landed):
        raise ValueError('Full stone support required on tool mat')
    for position in poses[1:]:
        node['translation'] = position.tolist()
        frames.append(_pack_glb(header, blob))
    return tuple(frames + frames[-2::-1]), members, stone, landed, mat


@dataclass(frozen=True)
class ServiceCycle:
    arrival: tuple[tuple[float, float], ...]
    frames: tuple[bytes, ...] = field(repr=False)
    reach: float
    rim: float
    mat_reach: float | None = None
    cover_reach: float | None = None


def _station_window(members, lane, stone, end_setback, side_setback):
    # The closed route already checked the approach and its joint with
    # the cover. Keep the whole square on this one bank even when open.
    bank = _solid_box(members['end.approach.front'])
    edge = bank.high[2]
    z = edge-.300-end_setback
    if end_setback and edge-(z+.300) < end_setback:
        z = nextafter(z, -inf)
    if z-.300-bank.low[2] < end_setback or stone.low[2] < edge:
        raise ValueError('Need a full 600 mm front bank plus both end setbacks')
    # The lid starts at edge and only travels rearward, the mat drops
    # over the rear bank and the stone never moves toward the station.
    # Other members are static. Keep only the interval connected to entry.
    cuts = []
    for m in members.values():
        (a, y, c), (b, h, d) = m.bounds
        if c < z+.300 and d > z-.300 and y < bank.high[1]+2 and h > bank.high[1]:
            cuts.append((a-.300, b+.300))
    for lo, hi in _windows(bank.low[0]+.300, bank.high[0]-.300, cuts):
        if lo <= lane <= hi:
            # Only the parked pose needs side clearance. Entry can be
            # outside this inset on either side of the same free window.
            lo, hi = lo+side_setback, hi-side_setback
            if lo > hi:
                break
            return lo, hi, z
    raise ValueError('No connected front-bank station')


def _best_x(lo, hi, box):
    return min(hi, max(lo, (box.low[0]+box.high[0])/2))


def _reach_window(lo, hi, z, box, radius, name):
    # Corner distances at this depth are convex in X. Clip the connected
    # interval on both sides of their minimax point. Bisect with the same
    # hypot used for reporting: near tangency, subtracting squared lengths
    # and taking a square root can reject a feasible boundary point.
    def fits(x):
        return _plan_reach((x, z), box) <= radius

    best = _best_x(lo, hi, box)
    if not fits(best):
        raise ValueError(f'No station within {name} radius')

    def clip(edge):
        if fits(edge):
            return edge
        inside = best
        while True:
            mid = (inside+edge)/2
            if mid == inside or mid == edge:
                return inside
            if fits(mid):
                inside = mid
            else:
                edge = mid

    return clip(lo), clip(hi)


def service_cycle(street: bytes, *, frontage, cover_lift, cover_slide, mat_drop,
                  stone_lift, tool_radius, stone_slide=None, front_rim=None,
                  shift=0., mat_rim=.005, end_setback=0., side_setback=0.,
                  deliver_mat=False, mat_radius=None, cover_radius=None,
                  station_x=None, tether_withdrawal=None) -> ServiceCycle:
    """Approach a fixed work station, open, retrieve, restore and leave.

    Require a complete closed service_route, but stop on the front bank
    and sidestep there *before* lifting. Retrace `arrival` (X,Z centres)
    after closing. Park a 600 mm square under 2 m headroom
    `end_setback` from the opening, keeping at least that much at the
    other end of the bank. Keep `side_setback` to both sides of the free
    strip when parked. Contact allowed on approach. Use a fixed `stone_slide`
    OR index the stone to `front_rim` inside the actual near mat edge.
    All distances in metres. Apply `cover_cycle` interpolation
    to the combined frames. Require every point of the moving stone within
    `tool_radius` in plan from the station centre, and `mat_rim` on all
    sides at set-down. By default minimise stone reach. With `cover_radius`,
    instead minimise peak plan reach to the entire moving cover, subject
    to the stone and optional mat limits, and reject peaks above this new
    limit. Supply `station_x` to check an exact street X instead of
    optimising (e.g. the same mark across several displacements). Never
    clamp the mark to fit. Report `cover_reach` from the selected station.
    These are design gauges, not handling clearances or a tool path.

    With `deliver_mat=True` introduce the horizontal mat over the public
    start instead. Translate west, north, then sideways at `mat_drop`
    above the level bank, reserving 5 mm each side in X. Hold it there
    with at least 5 mm below during lid motion. Follow `arrival` separately
    on the same loaded axis **after** staging (frame 4), and leave after
    closing (frame -5), before the mat returns, unless `mat_radius` is set.

    With `mat_radius` and delivery, pair the square's `arrival` centres
    with frames 1..8, linearly in sync. Inset the public handoff, trail
    west, wait, catch up, trail north, wait for indexing, retreat off the
    closed cover, sidestep. Keep 5 mm plan separation and the entire mat
    within this separate radius from the square's centre (`mat_reach`).
    Hold the station until frame -9, then retrace together. The square
    is a plan gauge, not an exported body or a model of handling.

    With trailing delivery and an indexed pickup shoe, `tether_withdrawal`
    adds an 8 mm square retractable line. Pay out during retreat (6→7)
    from zero length at the shoe, hold contact through opening and mat
    descent, then retract by the specified height before lifting the stone.
    Keep 5 mm vertically above the local grade throughout transfer. Reverse
    in order. Interpolate tether translation and Y scale together, linearly;
    omit at zero length. If fitted, the stowed plate descends with the
    line and returns flush under the shoe. Interpolate its translation
    on the same legs. Measure withdrawal from the mat to its sole and
    clearance across its whole width. Geometric contact, not a load test.
    """
    if tether_withdrawal is not None:
        _check_withdrawal(tether_withdrawal)
        if mat_radius is None:
            raise ValueError('Tether requires trailing delivery')
    if station_x is not None and (isinstance(station_x, bool)
                                  or not isinstance(station_x, Real) or not isfinite(station_x)):
        raise ValueError('Expected finite station X')
    if cover_radius is not None and (isinstance(cover_radius, bool)
                                     or not isinstance(cover_radius, Real)
                                     or not isfinite(cover_radius) or cover_radius <= 0):
        raise ValueError('Expected positive finite cover radius')
    if not isinstance(deliver_mat, bool):
        raise ValueError('Expected boolean deliver_mat')
    if mat_radius is not None and (not deliver_mat or isinstance(mat_radius, bool)
                                   or not isinstance(mat_radius, Real)
                                   or not isfinite(mat_radius) or mat_radius <= 0):
        raise ValueError('Expected positive finite mat radius with deliver_mat')
    if not all(isinstance(v, Real) and not isinstance(v, bool) and isfinite(v) and v > 0
               for v in (tool_radius, mat_rim, mat_drop)):
        raise ValueError('Expected positive finite tool radius, mat rim and drop')
    if not all(isinstance(v, Real) and not isinstance(v, bool) and isfinite(v) and v >= 0
               for v in (end_setback, side_setback)):
        raise ValueError('Expected finite nonnegative station setbacks')
    if (front_rim is None) == (stone_slide is None):
        raise ValueError('Specify exactly one stone slide or front rim')
    if front_rim is not None and (isinstance(front_rim, bool) or not isinstance(front_rim, Real)
                                  or not isfinite(front_rim) or front_rim < mat_rim):
        raise ValueError('Expected a finite front rim at least as large as the mat rim')
    route = service_route(street, frontage=frontage, mat_clearance=.005 if deliver_mat else None)
    start, turn, _ = route
    cover, escort, sweep = _open_cover(street, cover_lift, cover_slide, shift, mat_drop,
                                       route if deliver_mat else None, mat_radius is not None,
                                       tether=tether_withdrawal is not None)
    transfer, members, stone, landed, mat = _retrieve(
        cover.pop(), stone_lift, stone_slide, front_rim, tether_withdrawal)
    rim = min(min(landed.low[k]-mat.low[k], mat.high[k]-landed.high[k]) for k in (0, 2))
    if rim < mat_rim:
        raise ValueError('Insufficient mat rim around landed stone')
    lo, hi, z = _station_window(members, turn[0], stone, float(end_setback), float(side_setback))
    if station_x is not None:
        x = float(station_x)
        if not lo <= x <= hi:
            raise ValueError('Marked station outside connected front-bank window')
    elif cover_radius is not None:
        lo, hi = _reach_window(lo, hi, z, landed, tool_radius, 'tool')
        if mat_radius is not None:
            lo, hi = _reach_window(lo, hi, z, mat, mat_radius, 'mat')
        x = _best_x(lo, hi, sweep)
    else:
        x = _best_x(lo, hi, landed)
    # The stone only moves rearward in plan. Both extreme X edges of
    # the lid occur at its farthest Z (before and after indexing). Thus
    # the far corners of these boxes are attained, not just bounds.
    station = (x, z)
    cover_reach = _plan_reach(station, sweep)
    if cover_radius is not None and cover_reach > cover_radius:
        raise ValueError('Cover sweep exceeds front-bank cover radius')
    reach = _plan_reach(station, landed)
    if reach > tool_radius:
        raise ValueError('Stone sweep exceeds front-bank tool radius')
    entry = (turn[0], station[1])
    arrival = (start, turn, entry, station)
    mat_reach = None
    if escort is not None:
        centres, peak = escort
        # Retrace on the still-closed axis. Moving back only increases
        # Z separation; the mat's plan is fixed from indexing to return.
        if entry[1] > centres[-1][1]:
            raise ValueError('Need room to retreat from the mat')
        arrival = (*centres, entry, station)
        mat_reach = max(peak, _plan_reach(entry, mat), _plan_reach(station, mat))
        if mat_reach > mat_radius:
            raise ValueError('Delivery exceeds mat radius')
    return ServiceCycle(arrival, (*cover, *transfer, *reversed(cover)), reach, rim, mat_reach, cover_reach)
