"""Experimental slide-out splash plates on flush machiya aprons (Y up, m).

An 80 mm plate spans one joint. A tapered liner can grade its channel.
Check geometric interception and service space, not spray or drainage.
"""
from dataclasses import dataclass

import numpy as np
import trimesh

from .collector import CollectorFit, _ends, _nonnegative
from .io import _pack_glb
from .maintenance import _solid_box
from .pocket import CatchFit, _entry, _pocket
from .receiver import ReceiverFit, _receivers
from .shade import _obstacles, _street
from .street import _append_parts, _flag, _stone_glb


_PLATE_SETBACK = .0005


@dataclass(frozen=True)
class SplashFit:
    west_bearing: float
    east_bearing: float
    margin: float
    fall: float
    toe_step: float


@dataclass(frozen=True)
class RunoffFit:
    collector: CollectorFit
    receiver: ReceiverFit
    plate: SplashFit
    catch: CatchFit | None = None

    @property
    def clearance(self) -> float:
        """Least line or receiving margin, including vertical toe step (m)."""
        return min(_PLATE_SETBACK, self.collector.setback, self.receiver.line_margin,
                   self.collector.drip_margin, self.receiver.discharge_margin, self.plate.margin,
                   self.plate.toe_step, self.catch.margin if self.catch else float('inf'))


def _plate(x, y, limit, liner_fall):
    scene = trimesh.Scene()
    # Millimetres from the shoe toe and the building line. Round the
    # outer cut once so bed and rear rail always share the packed arris.
    front = 1000*_PLATE_SETBACK
    back = float(np.float32(1000*limit+1))
    for name, f, r in (('bed', front, back), ('front', front, front+1), ('rear', back-1, back)):
        _flag(scene, name, -80., 0., (f+r)/2, r-f, 1. if name == 'bed' else 3., 120)
    if liner_fall is not None:
        # Use the rails' packed *inside* cuts. Keep the sole flat against
        # the bed, raising only the east end of the wearing surface.
        _flag(scene, 'liner', -80., 0., (front+back)/2, back-front-2,
              .5+80*liner_fall, 120, fall_x=-liner_fall)
    for name, mesh in scene.geometry.items():
        mesh.metadata.clear()
        mesh.visual.vertex_colors = (177, 119, 73, 255) if name == 'liner' else (85, 137, 125, 255)
    h, blob = _stone_glb(scene, 'splash.patina')
    for node in h['nodes']:
        lift = 0. if node['name'] == 'bed' else .001
        node.update(translation=[x, y+lift, 0.], scale=[.001]*3)
    return h, blob


def _bearing(members, plot, bed):
    a, y, f = bed.low
    b, _, r = bed.high
    keys = [k for k, m in members.items() if k.startswith(plot+'.apron.')
            and m.bounds[0, 0] < b and m.bounds[1, 0] > a
            and m.bounds[0, 2] < r and m.bounds[1, 2] > f]
    if len(keys) != 2:
        raise ValueError('Expected two splash bearing stones')
    left, right = sorted(keys, key=lambda k: members[k].bounds[0, 0])
    hole = None
    try:
        east = _solid_box(members[right])
        try:
            west = _solid_box(members[left])
        except ValueError:
            west, hole = _pocket(members[left])
            if hole.high[0] != a:  # keep every point of the original bearing
                raise ValueError('Catch edge displaced from bed')
    except ValueError as exc:
        raise ValueError('Damaged splash bearing') from exc
    if (not west.low[0] <= a < west.high[0] == east.low[0] < b <= east.high[0]
            or any(s.low[1] != 0 or s.high[1] != y or s.low[2] > f or s.high[2] < r for s in (west, east))):
        raise ValueError('Incomplete splash bearing across apron joint')
    return west.high[0]-a, b-east.low[0], left, west, hole


def _liner(mesh, bed, near, far):
    """One planar ramp, seated across the entire channel, not just the ends."""
    (a, level, front), (b, east, back) = mesh.bounds
    if ((a, level, front) != (bed.low[0], bed.high[1], near.high[2])
            or b != bed.high[0] or back != far.low[2]):
        raise ValueError('Incorrect liner seat or rail joint')
    west = mesh.vertices[mesh.vertices[:, 0] == a, 1].max()
    if abs(west-level-.0005) > 1e-12 or east <= west:
        raise ValueError('Expected a west-falling liner with a 0.5 mm low end')
    grade = (east-west)/(b-a)
    # Level only vertices on the slope, then require a full solid box
    # including coplanar subdivisions. An interior dent cannot be
    # hidden by intact end sections. Check direction before flattening.
    top = mesh.face_normals[:, 1] > 0
    if np.any(mesh.face_normals[top, 0] >= 0):
        raise ValueError('Level or reverse liner facet')
    flat = mesh.copy()
    v = flat.vertices
    roof = west+grade*(v[:, 0]-a)
    if np.any(v[:, 1] > roof+1e-12):
        raise ValueError('Raised liner facet')
    v[abs(v[:, 1]-roof) < 1e-12, 1] = east
    try:
        _solid_box(flat)
    except ValueError as exc:
        raise ValueError('Damaged liner face or bearing') from exc
    return grade, east


def _measure(parts, shoe, allowance, rear, west, obstacles):
    bed, near, far = map(_solid_box, parts[:3])
    (toe, y, f), (_, _, r) = shoe.bounds
    _, top = _ends(shoe)
    a, _, z = bed.low
    b, level, back = bed.high
    if (b != toe or bed.low[1] != y or abs(b-a-.080) > 1e-12 or abs(level-y-.001) > 1e-12
            or z != _PLATE_SETBACK or near.low[2] != z or far.high[2] != back or far.low[2] <= near.high[2]):
        raise ValueError('Incorrect splash plate or toe joint')
    for wall in near, far:
        if (wall.low[:2] != (a, level) or wall.high[0] != b
                or abs(wall.span(2)-.001) > 1e-12 or abs(wall.span(1)-.003) > 1e-12):
            raise ValueError('Incomplete splash rail or seam')
    grade, crest = _liner(parts[3], bed, near, far) if len(parts) == 4 else (0., level)
    step = top[0]-crest
    # After descent t at west drift w the surface is grade*w*t lower.
    # Both descent and west travel increase with w until rays run parallel.
    # The rear extreme therefore uses both maximum drifts together.
    if step <= 0 or top[0] >= near.high[1] or west*grade >= 1:
        raise ValueError('Splash plate misses shoe discharge')
    drop = step/(1-west*grade)
    margin = min(f-allowance-near.high[2], far.low[2]-r-allowance-rear*drop, b-a-west*drop)
    if margin <= 0:
        raise ValueError('Splash plate misses shoe discharge')
    # Reserve even the space between rails, through the full straight
    # pull until the back clears Z=0. Face contact with the toe is OK.
    lows, highs = obstacles
    if np.any(np.all((highs > [a, y, z-back]) & (lows < [b, near.high[1], back]), axis=1)):
        raise ValueError('Obstructed splash plate or withdrawal')
    return bed, margin, grade, step


def _plates(street, depth_allowance, mount_allowance, rear_drift, west_drift, *, limit=None,
            liner_fall=None, require_liner=False,
            lip_lateral_drift=0., lip_rear_drift=0., collector_allowance=0.):
    _nonnegative('depth allowance', depth_allowance)
    _nonnegative('mounting allowance', mount_allowance)
    _nonnegative('rear drift', rear_drift)
    _nonnegative('west drift', west_drift)
    h, blob, roots, members, seats = _street(street)
    plots = [k.split('.', 1)[1] for k in seats]
    if limit is not None:
        if any(n['name'].startswith('splash.') for n in h['nodes']):
            raise ValueError('Splash plate already installed')
        for plot in plots:
            shoe = members.get('downpipe.'+plot+'.shoe')
            if shoe is None:
                raise ValueError('Expected a receiver shoe per plot')
            if limit >= seats['shade.'+plot][0].span(2):
                raise ValueError('Plate rear limit exceeds sill depth')
            x, y, _ = shoe.bounds[0]
            src, payload = _plate(x, y, limit, liner_fall)
            _append_parts(h, blob, dict(name='splash.'+plot, children=roots), src, payload)
        h['buffers'][0]['byteLength'] = len(blob)
        street = _pack_glb(h, blob)
        h, blob, roots, members, seats = _street(street)

    nodes = {h['nodes'][i]['name']: h['nodes'][i] for i in roots}
    fits, catches = [], []
    parts = ('bed', 'front', 'rear')
    if require_liner or liner_fall is not None or any('splash.'+p+'.liner' in members for p in plots):
        parts += ('liner',)
    for plot in plots:
        keys = ['splash.'+plot+'.'+k for k in parts]
        shoe = members.get('downpipe.'+plot+'.shoe')
        if shoe is None:
            raise ValueError('Expected a receiver shoe per plot')
        for k in keys:
            node = nodes.get(k, {})
            if (k not in members or set(node) != {'name', 'mesh', 'translation', 'scale'}
                    or node['scale'] != [.001]*3):
                raise ValueError(f'Expected editable splash member: {k}')
        obs = _obstacles({k: m for k, m in members.items() if k not in keys}, seats, mount_allowance,
                         depth_travel={'collector': collector_allowance, 'downpipe': depth_allowance})
        bed, margin, grade, step = _measure([members[k] for k in keys], shoe, float(depth_allowance),
                                            float(rear_drift), float(west_drift), obs)
        w, e, key, stone, hole = _bearing(members, plot, bed)
        fits.append(SplashFit(w, e, margin, grade, step))
        if hole is None:
            catches.append(None)
        else:
            if not grade:
                raise ValueError('Expected lined plate at catch')
            obs = _obstacles({k: m for k, m in members.items() if k != key}, seats, mount_allowance,
                             depth_travel={'collector': collector_allowance, 'downpipe': depth_allowance})
            catches.append(_entry(stone, hole, members[keys[3]], west_drift, rear_drift, obs))
        for k in keys:
            nodes[k]['translation'][2] -= bed.high[2]
    detached = _pack_glb(h, blob)
    # Validate the actual next service pose, including the grounded shoe,
    # 2 mm toe, upstream transfer and tube withdrawal past the parked plate.
    _, _, tubes, collectors = _receivers(detached, depth_allowance, mount_allowance, require_shoe=True,
                                         collector_allowance=collector_allowance,
                                         rear_drift=rear_drift, west_drift=west_drift,
                                         lip_lateral_drift=lip_lateral_drift, lip_rear_drift=lip_rear_drift)
    return street, detached, tuple(RunoffFit(*row) for row in zip(collectors, tubes, fits, catches, strict=True))


def fit_splash_plates(street: bytes, *, rear_limit=.01555, depth_allowance=0., mount_allowance=0.,
                      rear_drift=0., west_drift=0., liner_fall=None) -> bytes:
    """Add 1 mm beds and 1 × 3 mm rails. rear_limit is inside Z in m.

    Optional liner_fall is positive drop per metre west. A 0.5 mm low
    end leaves <0.5 mm rise over the 80 mm run below the 2 mm shoe toe.
    Use check_runoff_setting to reserve a specific minimum step.
    """
    if liner_fall is not None:
        _nonnegative('liner fall', liner_fall)
        if not 0 < liner_fall < 1/160:
            raise ValueError('Expected positive liner fall below 1:160')
        liner_fall = float(liner_fall)
    _nonnegative('rear limit', rear_limit)
    if rear_limit <= _PLATE_SETBACK+.001:
        raise ValueError('Plate rear limit must leave an open channel')
    return _plates(street, depth_allowance, mount_allowance, rear_drift, west_drift,
                   limit=float(rear_limit), liner_fall=liner_fall)[0]


def check_splash_plates(street: bytes, *, depth_allowance=0., mount_allowance=0.,
                        rear_drift=0., west_drift=0.) -> tuple[SplashFit, ...]:
    """Bearing lengths and least toe margin in m, in plot order. Plates fixed.

    Use the receiver gauge (±tube Z, ±shade X in m; independent +Z and
    −X drift per unit drop from vertical) at both invert and shoe toe.
    """
    settings = _plates(street, depth_allowance, mount_allowance, rear_drift, west_drift)[2]
    return tuple(s.plate for s in settings)


def check_runoff_setting(street: bytes, *, depth_allowance=0., mount_allowance=0.,
                         lip_lateral_drift=0., lip_rear_drift=0., rear_drift=0., west_drift=0.,
                         min_clearance=0., collector_allowance=0.,
                         require_liner=False, require_catch=False) -> tuple[RunoffFit, ...]:
    """Check one installed setting through plate, tube and collector withdrawal.

    Allow ±mount_allowance X at the shade, ±collector_allowance Z at the
    collector and ±depth_allowance Z at the tube, independently (metres).
    Plates stay fixed. Lip drift spans ±X
    and 0 to +Z per unit drop, independently of the invert and toe gauge
    in check_splash_plates. Require min_clearance metres at all three
    receiving edges, the building line and the vertical step below the
    shoe (not the intentional butt contact). Liners are measured when
    present; require_liner rejects flat plates. require_catch demands a
    recess beneath every liner. For recessed stones also reserve the full
    cleaning lift and the same minimum margin through to the catch floor
    (except the flush east wall). Plot order. Not a flow test.
    """
    _nonnegative('minimum clearance', min_clearance)
    _nonnegative('collector allowance', collector_allowance)
    _nonnegative('lip lateral drift', lip_lateral_drift)
    _nonnegative('lip rear drift', lip_rear_drift)
    settings = _plates(street, depth_allowance, mount_allowance, rear_drift, west_drift,
                       collector_allowance=float(collector_allowance), require_liner=require_liner,
                       lip_lateral_drift=lip_lateral_drift, lip_rear_drift=lip_rear_drift)[2]
    for i, fit in enumerate(settings):
        if require_catch and fit.catch is None:
            raise ValueError(f'Missing recessed catch at plot {i}')
        if fit.clearance < min_clearance:
            raise ValueError(f'Insufficient runoff clearance at plot {i}: {fit.clearance:g} m')
    return settings


def withdraw_splash_plates(street: bytes) -> bytes:
    """Slide each plate, rails and fitted liner to −Z before tube removal."""
    return _plates(street, 0., 0., 0., 0.)[1]
