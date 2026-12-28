"""A dry bank extension at a raised earthen threshold (Y-up metres)."""
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil, isfinite
from numbers import Real

import numpy as np
import trimesh

from .grammar import Bounds, TOL, paved_below
from .io import _linearize_glb, _pack_glb, _parse_glb
from .mudhif import DOOR, END_INSET, FLOOR, PRODUCT, Mudhif, bay_count
from .schema import BuildRequest
from .street import _append_parts
from .substances import get_substance
from .surfaces import _material, _paint, tone_color, tone_index


@dataclass(frozen=True)
class BankFit:
    request: BuildRequest
    bays: int
    pitch: float
    reach: float
    unused_depth: float
    limited_by: str


@dataclass(frozen=True)
class BankApproach:
    """Extra ground outside the bank, rising from a path at Y=path_level.

    Optional shoulder widths (metres per side) split successive earth
    courses from the low end into three editable solids. The remaining
    courses stay whole. A positive terrace_run reserves level ground at
    half rise between initially equal ramps. A signed terrace_shift (m)
    moves the level turn towards the deck (+) or the path (-), trading
    upper for lower ramp run without moving either site boundary or
    changing the rise split. Set terrace_level (world Y) to retain an
    existing terrace elevation when the path changes.
    Both ramps must still climb at no more than 1:20 by design.
    Optional terrace_crest raises just the last edge of the lower ramp
    above the terrace, leaving a small downstep onto the full level turn.
    A positive terrace_return continues that crest height along both
    flanks for the specified length, starting at the downstep. Instead,
    upper_return continues the terrace height towards the deck from
    the foot of the upper ramp, protecting only the uphill seam. Reserve
    upper_return_lap of that total length back alongside the level turn
    for longitudinal placement error. This also shortens the uphill reach.
    Both options need 20 mm extra ground each side for these sections.
    Each of the three lengths gets its
    own courses (at most 200 mm), so both changes of grade are joints.
    A positive terrace_end_run reserves a separate last level course at
    the deck-side ramp. Only the remainder of the terrace is then divided
    equally, limiting how much level ground a settled end can take away.
    Set lower_start_run to hold the first joint a fixed distance from
    the path when the turn moves (e.g. at a settled shoulder). Divide
    the remaining lower run equally, keeping the same ramp profile.
    Independently, upper_start_run reserves the first course climbing
    from the terrace to the deck. A longer course spreads local edge
    settlement over more run but leaves less for the remaining courses.
    Alternatively, upper_edge_losses specifies a positive settlement
    allowance (metres) at each uphill course's receiving edge, starting
    at the terrace. Size the courses for isolated losses without actually
    lowering them. The 2.1 mm step and 1:20 grade are design limits for
    this study, not guarantees about other damage or the route.
    Shoulders still follow course boundaries, not fixed distances.
    """
    run: float
    path_level: float
    shoulder_widths: tuple[float, ...] = ()
    terrace_run: float = 0.
    terrace_end_run: float = 0.
    upper_start_run: float = 0.
    upper_edge_losses: tuple[float, ...] = ()
    terrace_level: float | None = None
    terrace_crest: float = 0.
    terrace_return: float = 0.
    upper_return: float = 0.
    upper_return_lap: float = 0.
    terrace_shift: float = 0.
    lower_start_run: float = 0.


def _check_reach(reach):
    if isinstance(reach, bool) or not .80 <= reach <= 3.:
        raise ValueError('Expected 0.80–3 m of landing reach')


def fit_bank(request: BuildRequest, *, bank_width: float, bank_length: float, reach=1.50) -> BankFit:
    """Reserve the approach and keep the longest admissible run of whole bays.

    Build/export ``fit.request`` normally, then call ``bank_landing`` with
    ``reach=fit.reach``. The hall stays centred at Z=0; measure the site
    from the outer board towards +Z, leaving spare ground behind the hall.
    Keeping the requested frame pitch (not just its upper bound) is a
    design choice for this study, not a historical spacing prescription.
    """
    _check_reach(reach)
    if not all(isfinite(x) and x > 0 for x in (bank_width, bank_length)):
        raise ValueError('Expected finite positive bank width and length')
    request = BuildRequest.from_dict(request.to_dict())
    if request.product != PRODUCT:
        raise ValueError('Expected a mudhif request')
    hall = Mudhif(request)  # resolve defaults and validate the original brief
    if bank_width < hall.w:
        raise ValueError(f'Bank width must be at least {hall.w:g} m for the requested hall')

    rules = hall.form.rules
    minimum = max(rules['depth'][0], hall.w*rules['depth/width'][0])
    requested = bay_count(hall.d)
    ends = 2*END_INSET
    pitch = (hall.d-ends)/requested
    # Compare the total, not floor((available - ends) / pitch): roundoff
    # at an exact fit must not cost a bay. Never round the pitch to stock.
    bays, depth = requested, hall.d
    while depth+reach > bank_length+1e-12:
        shorter = ends+(bays-1)*pitch
        if shorter < minimum-1e-12:
            raise ValueError(f'Bank length needs at least {depth+reach:g} m including {reach:g} m '
                             f'landing at {pitch:g} m pitch (minimum hall depth {minimum:g} m)')
        bays -= 1
        depth = max(shorter, minimum)
    if bay_count(depth) != bays:
        raise ValueError('Cannot reproduce the requested pitch at this depth')
    limit = 'bank_length' if bays < requested else 'requested_depth'
    return BankFit(replace(request, depth=depth), bays, pitch, reach,
                   max(0., bank_length-(depth+reach)), limit)


def _parts(pieces, *, profiles=None):
    scene = trimesh.Scene()
    finishes = {}
    for name, substance, low, high in pieces:
        a, b = np.array(low), np.array(high)
        mesh = trimesh.creation.box(extents=b-a)
        mesh.apply_translation((a+b)/2)
        if profiles is not None and name in profiles:
            # Evaluate each course separately: a joint may have two levels.
            top = mesh.vertices[:, 1] > (a[1]+b[1])/2
            near, far = profiles[name]
            mesh.vertices[top, 1] += np.where(mesh.vertices[top, 2] < (a[2]+b[2])/2, near, far)
        mesh.unmerge_vertices()
        stock = get_substance(substance)
        tone = tone_index(0, name)
        rgb = np.array(tone_color(stock, tone))
        material = _material(finishes, f'{substance}.{tone}', rgb, stock.roughness, stock.metallic)
        _paint(mesh, material, np.tile(rgb, (len(mesh.vertices), 1)), rgb, 255)
        mesh.metadata = dict(primitive_id=name, substance=substance, uv_scale_m=1.)
        scene.add_geometry(mesh, node_name=name, geom_name=name, metadata=mesh.metadata)
    return _parse_glb(_linearize_glb(scene.export(file_type='glb')))


def _half_width(width):
    # Width is a minimum. Round both outer edges out together: e.g. 0.90 m
    # rounds inward in a GLB POSITION, leaving thin strips for the full run.
    half = width/2
    if float(np.float32(half)) < half:
        half = float(np.nextafter(np.float32(half), np.float32(np.inf)))
    return half


def _deck(width, reach, *, toe_blocks=False, bearer_joints=None):
    """Transverse boards, three or more long bearers and a continuous earth sole.

    Design choices, not a reconstruction: fit whole boards to the available
    reach, with a bearer flush at each end and ≤650 mm clear between them.
    The last board ends at local Z=0; the bank extends towards negative Z.
    """
    half = _half_width(width)
    bed, underside = FLOOR-.10, FLOOR-.04
    yield 'fill', 'earth-fill', (-half, 0., -reach), (half, bed, 0.)
    intervals = ceil((width-.10)/.75)
    starts = np.linspace(-half, half-.10, intervals+1)
    joints = {} if bearer_joints is None else bearer_joints
    if not isinstance(joints, Mapping) or any(
        type(i) is not int or not 0 <= i < len(starts) or isinstance(z, bool)
        or not isinstance(z, Real) or not .15 <= z <= reach-.15+1e-12
        for i, z in joints.items()
    ):
        raise ValueError('Expected bearer_joints by zero-based index, at least 150 mm from both ends')
    for i, x in enumerate(starts):
        if i not in joints:
            yield f'bearer.{i}', 'palm-timber', (x, bed, -reach), (x+.10, underside, 0.)
            continue
        # Share the cut plane at export precision. The bearer sits on
        # continuous fill; neither piece cantilevers over a void.
        cut = float(joints[i])-reach
        yield f'bearer.{i}.front', 'palm-timber', (x, bed, -reach), (x+.10, underside, cut)
        yield f'bearer.{i}.rear', 'palm-timber', (x, bed, cut), (x+.10, underside, 0.)
    count = ceil(reach/.15)
    for i, (z0, z1) in enumerate(pairwise(np.linspace(-reach, 0., count+1))):
        yield f'board.{i}', 'palm-timber', (-half, underside, z0), (half, FLOOR, z1)
    if toe_blocks:
        # Use the very same faces, not a rounded stock length. The 80 mm
        # seat fits under the first board even at the shortest reach.
        for i, (a, b) in enumerate(pairwise(starts)):
            yield f'toe.{i}', 'palm-timber', (a+.10, bed, -reach), (b, underside, -reach+.08)


def _upper_joints(run, rise, losses):
    """End stations for the smallest possible worst isolated uphill grade."""
    if any(isinstance(d, bool) or not isinstance(d, Real) or not 0 < d <= .0021
           for d in losses):
        raise ValueError('Expected positive upper edge losses up to 2.1 mm')
    # Each course pays the common rise/run plus its own loss/length.
    # Equalise the latter ratios; if the longest needs more than 200 mm,
    # give it the cap and redistribute its excess among the remaining cuts.
    losses = np.asarray(losses, dtype=float)
    lengths = np.zeros_like(losses)
    free = lengths < .20
    while free.any():
        remaining = run - lengths[~free].sum()
        proposed = remaining * losses[free] / losses[free].sum()
        lengths[free] = np.minimum(proposed, .20)
        if proposed.max() <= .20:
            break
        free = lengths < .20
    if abs(run-lengths.sum()) > 1e-12 or lengths.min() <= TOL:
        raise ValueError('Cannot fit that many upper courses within the 200 mm limit')
    if np.max(losses / lengths) + rise/run > .05 + 1e-12:
        raise ValueError('Insufficient upper run for isolated losses at 1:20')

    # At the theoretical limit a float32 joint can already be too steep.
    # Repeat the edge edit on local GLB positions, before any shoulder edits.
    z = np.r_[-run, np.cumsum(lengths[:-1])-run, 0.]
    y = (FLOOR + np.interp(z, [-run, 0.], [-rise, 0.])).astype(np.float32)
    lowered = y[:-1] - losses.astype(np.float32)
    spans = np.diff(z.astype(np.float32).astype(float))
    if (np.any(y[1:].astype(float)-lowered > .05*spans) or
            np.any((y[:-1]-lowered).astype(float) > .0021)):
        raise ValueError('Upper edge allowance exceeded at GLB precision')
    return z[1:]


def _graded_earth(approach, lift):
    """Packed earth in editable transverse bands. Design limits, not a code rating."""
    run = approach.run
    if isinstance(run, bool) or not .80 <= run <= 3.:
        raise ValueError('Expected 0.80–3 m of separate approach run')
    flat = approach.terrace_run
    if (isinstance(flat, bool) or not isinstance(flat, Real) or
            not (flat == 0 or TOL < flat < run)):
        raise ValueError('Expected zero or a positive terrace shorter than the approach')
    last = approach.terrace_end_run
    if (isinstance(last, bool) or not isinstance(last, Real) or
            not (last == 0 or (TOL < last <= .20 and flat-last > TOL))):
        raise ValueError('Expected zero or a separate terrace end course up to 200 mm')
    half_run = (run-flat)/2
    shift = approach.terrace_shift
    if (isinstance(shift, bool) or not isinstance(shift, Real) or
            not (shift == 0 or (flat and abs(shift) < half_run-TOL))):
        raise ValueError('Expected a terrace shift leaving two positive ramps')
    lower_run, upper_run = half_run+shift, half_run-shift
    lower, first = approach.lower_start_run, approach.upper_start_run
    for side, start, span in (('lower', lower, lower_run), ('upper', first, upper_run)):
        if (isinstance(start, bool) or not isinstance(start, Real) or
                not (start == 0 or (flat and TOL < start <= .20 and span-start > TOL))):
            raise ValueError(f'Expected zero or a separate {side} ramp start course up to 200 mm')
    losses = approach.upper_edge_losses
    if not isinstance(losses, tuple) or (losses and (not flat or first)):
        raise ValueError('Expected upper edge losses as a tuple with terrace and no fixed start')
    # Validate the nominal brief, before the lift rounds to a GLB position.
    climb = FLOOR + lift - approach.path_level
    if not TOL < climb <= .05*(run-flat) + 1e-12:
        raise ValueError('Expected a rising approach no steeper than 1:20')
    upper_rise = climb/2
    level = approach.terrace_level
    if level is not None:
        if not flat or isinstance(level, bool) or not isinstance(level, Real):
            raise ValueError('Expected a terrace run and numeric terrace level')
        upper_rise = FLOOR + lift - level
    if (level is not None or shift) and not (
            TOL < climb-upper_rise <= .05*lower_run + 1e-12 and
            TOL < upper_rise <= .05*upper_run + 1e-12):
        raise ValueError('Expected rising ramps up to 1:20 on both sides of the terrace')
    crest = approach.terrace_crest
    if (isinstance(crest, bool) or not isinstance(crest, Real) or
            not 0 <= crest <= .0021 or (crest and not flat)):
        raise ValueError('Expected a terrace and a crest up to 2.1 mm')
    length = approach.terrace_return
    if (isinstance(length, bool) or not isinstance(length, Real) or
            not (length == 0 or (crest and TOL < length <= flat+upper_run))):
        raise ValueError('Expected a terrace return from the crest no farther than the deck')
    upper, lap = approach.upper_return, approach.upper_return_lap
    if (isinstance(lap, bool) or not isinstance(lap, Real) or
            not (lap == 0 or TOL < lap <= flat)):
        raise ValueError('Expected zero or a positive return lap within the terrace')
    if (isinstance(upper, bool) or not isinstance(upper, Real) or
            not ((upper == lap == 0) or (flat and not length and lap+TOL < upper <= upper_run+lap))):
        raise ValueError('Expected an upper return beyond its lap and no farther than the deck')
    half = _half_width(DOOR)
    if flat:
        breaks = (-run, -upper_run-flat, -upper_run, 0.)

        def profile(a, b):
            near, far = np.interp([a, b], breaks, (-climb, -upper_rise, -upper_rise, 0.))
            if crest and b == breaks[1]:
                # Keep the extra step and final slope within the study
                # limits on both the brief and packed local GLB positions.
                start, end, low, deck, high = np.array(
                    [a, b, FLOOR+near, FLOOR+far, FLOOR+(far+crest)], dtype=np.float32
                ).astype(float)
                if (far+crest-near > .05*(b-a)+1e-12 or high-low > .05*(end-start)
                        or not 0 < high-deck <= .0021):
                    raise ValueError('Terrace crest lost or too high at 1:20 or GLB precision')
                far += crest
            if shift or lower:
                # A translated joint changes both packed spans. A legal
                # average grade can still leave one face steeper than 1:20.
                start, end, low, high = np.array(
                    [a, b, FLOOR+near, FLOOR+far], dtype=np.float32
                ).astype(float)
                if end <= start or high-low > .05*(end-start):
                    raise ValueError('Terrace course lost or too steep at GLB precision')
            return near, far

        # Reserve either side of the break without changing the grade profile.
        divisions = [-run]
        if lower:
            divisions.append(-run+lower)
        divisions.append(-upper_run-flat)
        if last:
            divisions.append(-upper_run-last)
        divisions.append(-upper_run)
        if first:
            divisions.append(-upper_run+first)
        if not losses:
            divisions.append(0.)
        joints = [-run]
        for start, end in pairwise(divisions):
            # Do not add a course for roundoff at a multiple of 200 mm.
            count = ceil((end-start-1e-12)/.20)
            joints.extend(np.linspace(start, end, count+1)[1:])
        if losses:
            joints.extend(_upper_joints(upper_run, upper_rise, losses))
    else:
        joints = np.linspace(-run, 0., ceil(run/.20)+1)

        def profile(a, b):
            return (climb/run)*np.array([a, b])

    widths = approach.shoulder_widths
    if len(widths) >= len(joints) or any(not TOL < w < (DOOR-TOL)/2 for w in widths):
        raise ValueError('Expected shoulder widths leaving positive edge and centre strips per course')
    courses, profiles = [], {}
    for i, (a, b) in enumerate(pairwise(joints)):
        heights = profile(a, b)
        edges, suffixes = (-half, half), ('',)
        if i < len(widths):
            inner = DOOR/2-widths[i]
            edges, suffixes = (-half, -inner, inner, half), ('.left', '.centre', '.right')
        for (x0, x1), suffix in zip(pairwise(edges), suffixes, strict=True):
            name = f'course.{i}{suffix}'
            profiles[name] = heights
            courses.append((name, 'earth-fill', (x0, -lift, a), (x1, FLOOR, b)))
    if length or upper:
        # Same local frame as the courses: shared planes round to identical
        # POSITIONs. Keep even the lapped part outside the level turn.
        start = -(upper_run+lap) if upper else -(flat+upper_run)
        top = FLOOR + (-upper_rise if upper else -upper_rise+crest)
        end = start + (upper or length)
        for side, a, b in (('left', -half-.020, -half), ('right', half, half+.020)):
            courses.append(('return.'+side, 'earth-fill', (a, -lift, start), (b, top, end)))
    return _parts(courses, profiles=profiles)


def bank_landing(hall: bytes, *, reach=1.50, width=1.60, lift=0.,
                 approach: BankApproach | None = None, toe_blocks=False,
                 bearer_joints: Mapping[int, float] | None = None) -> bytes:
    """Add a separately editable landing to a native mudhif GLB, without re-encoding it.

    Requires a centred entry on the −Z end. Check for level floor under
    the whole interface, not just the building envelope. Native floors are
    axis-aligned boxes; this placement check is not a general mesh audit.
    The original bill of materials travels with the hall, not the site.

    Optional ``lift`` (metres) beds both footprints on additional earth at
    Y=0. One native floor thickness is the design limit here. The roof and
    landing rise too. Optional ``approach`` requires additional ground on
    the −Z side, door-width by ``run``; it does NOT consume unused depth
    behind the hall. Solid earth can close openings between bearers.
    ``toe_blocks`` seats the leading edge on transverse palm pieces in
    every bearer bay, including those beyond the approach. A geometric
    closure study, not a prescription for sealing or ventilating timber.
    ``bearer_joints`` maps selected bearers (0 at −X) to flush butt cuts
    in metres from the toe. Keep 150 mm at each end by design, so each
    editable length extends at least one board pitch.
    """
    _check_reach(reach)
    if not isinstance(toe_blocks, bool):
        raise ValueError('Expected boolean toe_blocks')
    if not DOOR <= width <= 2.40:
        raise ValueError('Expected a landing from door width to 2.40 m')
    if isinstance(lift, bool) or (lift != 0 and not TOL < lift <= FLOOR):
        raise ValueError('Expected zero lift or more than 10 µm up to 160 mm')
    out, data = _parse_glb(hall)
    nodes = out['nodes']
    if (len(out['scenes']) != 1 or not nodes or out['scenes'][0]['nodes'] != list(range(len(nodes)))
            or sorted(n.get('mesh', -1) for n in nodes) != list(range(len(out['meshes'])))
            or any(set(n) - {'name', 'extras', 'mesh'} for n in nodes)):
        raise ValueError('Expected a native flat hall GLB')
    positions = [out['accessors'][p['attributes']['POSITION']]
                 for m in out['meshes'] for p in m['primitives']]
    boxes = [Bounds(tuple(p['min']), tuple(p['max'])) for p in positions]
    edge = min(b.low[2] for b in boxes)
    joint = Bounds((-width/2, FLOOR, edge), (width/2, FLOOR, edge+.05))
    foundations = [b for b in boxes if abs(b.low[1]) < TOL]
    if not paved_below(joint, foundations):
        raise ValueError('Missing flush foundation across the front edge')

    original = out['scenes'][0]
    hall_root = dict(name='hall', children=original['nodes'], extras=original.get('extras', {}))
    landing = dict(name='landing', translation=[0., 0., edge], children=[])
    out['scenes'][0] = dict(nodes=[len(nodes), len(nodes)+1])
    nodes.extend([hall_root, landing])
    deck = _deck(width, reach, toe_blocks=toe_blocks, bearer_joints=bearer_joints)
    _append_parts(out, data, landing, *_parts(deck))
    rise = float(np.float32(lift))
    if lift:
        left, right = min(b.low[0] for b in boxes), max(b.high[0] for b in boxes)
        rear = max(b.high[2] for b in boxes)
        footprint = Bounds((left, FLOOR, edge), (right, FLOOR, rear))
        if not paved_below(footprint, foundations):
            raise ValueError('Expected a continuous rectangular hall foundation for lift')

        # Match the float32 top face exactly: even a sub-micron slit would
        # admit water under the original fill in a connectivity section.
        hall_root['translation'] = [0., rise, 0.]
        landing['translation'][1] = rise
        for item in (*nodes, *out['meshes']):
            centre = item.get('extras', {}).get('centroid')
            if centre is not None:
                centre[1] += rise

        bank = dict(name='bank', translation=[0., 0., edge], children=[])
        out['scenes'][0]['nodes'].append(len(nodes))
        nodes.append(bank)
        half = _half_width(width)
        _append_parts(out, data, bank, *_parts([
            ('approach', 'earth-fill', (-half, 0., -reach), (half, rise, 0.)),
            ('hall', 'earth-fill', (left, 0., 0.), (right, rise, rear-edge)),
        ]))
    if approach is not None:
        # Share the board's exported toe and local Y datum exactly, even
        # for lengths and lifts not representable as float32 positions.
        toe = edge - float(np.float32(reach))
        apron = dict(name='path', translation=[0., rise, toe], children=[])
        out['scenes'][0]['nodes'].append(len(nodes))
        nodes.append(apron)
        _append_parts(out, data, apron, *_graded_earth(approach, lift))
    out['buffers'][0]['byteLength'] = len(data)
    return _pack_glb(out, data)
