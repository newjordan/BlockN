"""Experimental ground works for an assembled machiya street (Y up, metres)."""
from dataclasses import dataclass
from itertools import pairwise
from math import ceil, isfinite
from numbers import Real
from typing import Literal

import numpy as np
import trimesh

from .io import _pack_glb, _parse_glb
from .street import _append_parts, _flag, _paving_points, _stone_glb


@dataclass(frozen=True)
class CourtScupper:
    """Cut the pocket through its -X side stone to a surveyed receiving lip.

    `plot` indexes the level_street plots from zero. `lip` is the
    highest external elevation at the boundary (metres above Y=0), not a
    cut into that site. `fall` is drop per metre (1% by design), or
    'balanced' to set the outer top halfway between the pocket outlet and
    the higher of the lip and minimum base. `edge_travel` reserves vertical
    movement in either direction at that top only, with the sole and
    pocket fixed. It does not move the exported stone. `strip_fall` can
    override the row grade for this plot's two approaches only. A positive
    `pocket_fall` grades the square toward -X, retaining the 2.4 mm entry
    step at its high edge and lowering the entire scupper head. Both are
    drops per metre, not percentages.
    """
    plot: int
    lip: float
    fall: float | Literal['balanced'] = .01
    edge_travel: float = 0.
    strip_fall: float | None = None
    pocket_fall: float = 0.

    def __post_init__(self):
        if type(self.plot) is not int or self.plot < 0:
            raise ValueError('Expected a nonnegative court plot index')
        if (isinstance(self.lip, bool) or not isinstance(self.lip, Real)
                or not isfinite(self.lip) or self.lip < 0):
            raise ValueError('Expected a nonnegative finite receiving lip level')
        if isinstance(self.fall, str):
            if self.fall != 'balanced':
                raise ValueError('Expected balanced or positive fractional scupper fall')
        elif (isinstance(self.fall, bool) or not isinstance(self.fall, Real)
              or not 0 < self.fall < 1):
            raise ValueError('Expected positive fractional scupper fall')
        if (isinstance(self.edge_travel, bool) or not isinstance(self.edge_travel, Real)
                or not isfinite(self.edge_travel) or self.edge_travel < 0):
            raise ValueError('Expected nonnegative finite scupper edge travel')
        if self.strip_fall is not None and (
                isinstance(self.strip_fall, bool) or not isinstance(self.strip_fall, Real)
                or not 0 < self.strip_fall < 1):
            raise ValueError('Expected positive fractional scupper strip fall')
        if (isinstance(self.pocket_fall, bool) or not isinstance(self.pocket_fall, Real)
                or not 0 <= self.pocket_fall < 1):
            raise ValueError('Expected nonnegative fractional pocket fall')


_TOE_RUN = .10


@dataclass(frozen=True)
class ToeGrade:
    """Continue down the last 100 mm toward a specified external stage.

    Metres above Y=0 for `stage`, metres of upward and downward travel
    for the exit top only (inlet and sole fixed). These are allowances,
    not edits. Use a positive drop per metre or balance the remaining
    vertical margins *after* the unequal movements. No receiving mesh
    or onward route is implied.
    """
    stage: float
    fall: float | Literal['balanced'] = 'balanced'
    heave: float = 0.
    settlement: float = 0.

    def __post_init__(self):
        if not all(isinstance(v, Real) and not isinstance(v, bool) and isfinite(v) and v >= 0
                   for v in (self.stage, self.heave, self.settlement)):
            raise ValueError('Expected finite nonnegative toe stage and travel')
        if isinstance(self.fall, str):
            if self.fall != 'balanced':
                raise ValueError('Expected balanced or positive fractional toe fall')
        elif (isinstance(self.fall, bool) or not isinstance(self.fall, Real)
              or not 0 < self.fall < 1):
            raise ValueError('Expected balanced or positive fractional toe fall')

    def fall_for(self, inlet):
        """Fit the grade, including damage repacked into GLB positions."""
        rise, loss, stage = map(float, (self.heave, self.settlement, self.stage))
        if self.fall == 'balanced':
            # The exit must fit between the settled lower limit and the
            # inlet less heave. Halving the undamaged drop is not enough.
            low = max(stage, .012)+loss
            high = inlet-rise
            if low >= high:
                raise ValueError('No toe grade fits the stage and travel')
            fall = (inlet-(low+high)/2)/_TOE_RUN
        else:
            fall = float(self.fall)
        edge = inlet-_TOE_RUN*fall
        packed = float(np.float32(edge))
        if edge+rise >= inlet or np.float32(packed+rise) >= np.float32(inlet):
            raise ValueError('Toe must descend after exit heave')
        if edge-loss < .012 or np.float32(packed-loss) < np.float32(.012):
            raise ValueError('Settled toe needs at least 12 mm of base')
        if edge-loss <= stage or np.float32(packed-loss) <= np.float32(stage):
            raise ValueError('Settled toe must finish above the receiving stage')
        return fall


@dataclass(frozen=True)
class ApronCover:
    """A separate service crossing, not a load rating.

    Metres. Across a nominal 232 mm clear span, `bearing` cuts both
    seats and the lid together (31 mm default, down to the 30 mm
    packed contact minimum). Keep the inner faces fixed; the approaches
    follow the outer faces. Keep the top at the street datum (+75 mm);
    `setback` is the distance west of X=0 to its inner edge.
    Stay over the 700 mm run.
    `width` widens lid, both seats and approaches together to the west
    from the 620 mm default. `rear_travel` reserves ground for the rear
    approach (hence also a fully supported parked lid) to shift this
    far either way in X. Check the route separately after displacement.
    The 19 mm minimum air gap is a design choice for this detail.
    Optional `approach_run` reserves at least this much level paving on
    *each* bank (minimum 600 mm). With approaches, `rear_run` can
    override the +Z length alone, e.g. for parking and tools. With
    `to_frontage`, fill the remaining private run to Z=0 with separate
    courses up to 800 mm long. This needs a grant to the building line
    and a plot half-depth exact in float32. Optional `corner_reach` adds
    a flag this far west from the first public flag on a further grant
    in front of Z=0. Continue its crossfall and slide a 600 mm square
    west along the building line, then north (+Z), without rotating.
    Keep one straight 600 mm strip clear to 2 m over the entire run.
    """
    thickness: float = .030
    setback: float = .050
    approach_run: float | None = None
    rear_run: float | None = None
    to_frontage: bool = False
    corner_reach: float | None = None
    width: float = .620
    rear_travel: float = 0.
    bearing: float = .031

    def __post_init__(self):
        if not all(isinstance(v, Real) and not isinstance(v, bool) and isfinite(v)
                   for v in (self.thickness, self.setback)):
            raise ValueError('Expected finite cover dimensions')
        if not 0 < self.thickness < .075 or not 0 < self.setback <= .080:
            raise ValueError('Expected a positive cover thickness below 75 mm and setback up to 80 mm')
        if (isinstance(self.width, bool) or not isinstance(self.width, Real)
                or not .620 <= self.width <= .700):
            raise ValueError('Expected a cover width of 620–700 mm')
        if (isinstance(self.bearing, bool) or not isinstance(self.bearing, Real)
                or not .030 <= self.bearing <= .031):
            raise ValueError('Expected a cover bearing of 30–31 mm')
        if (isinstance(self.rear_travel, bool) or not isinstance(self.rear_travel, Real)
                or not isfinite(self.rear_travel) or self.rear_travel < 0
                or (self.rear_travel and self.approach_run is None)):
            raise ValueError('Expected nonnegative rear travel with approaches')
        if self.rear_run is not None and self.approach_run is None:
            raise ValueError('Rear run requires approaches')
        if type(self.to_frontage) is not bool or (self.to_frontage and self.approach_run is None):
            raise ValueError('Expected a boolean frontage option with approaches')
        if self.corner_reach is not None and (
                not self.to_frontage or isinstance(self.corner_reach, bool)
                or not isinstance(self.corner_reach, Real) or not isfinite(self.corner_reach)
                or not .600 <= self.corner_reach <= .800):
            raise ValueError('Corner needs frontage and 600–800 mm reach')
        for run in (self.approach_run, self.rear_run):
            if run is not None and (isinstance(run, bool) or not isinstance(run, Real)
                                    or not isfinite(run) or run < .600):
                raise ValueError('Expected at least 600 mm of approach on each bank')


@dataclass(frozen=True)
class CourtApron:
    """Private receiving detail on an explicitly reserved outside rectangle.

    Bounds in street X/Z metres. The grant must end at X=0 and cover two
    300 mm stones and a 100 mm destination. `fall` is drop per metre
    on each stone. `joint_heave` reserves upward travel of just the second
    stone's inlet, not the destination. Optional `outer_width` widens only
    the second stone about the mouth centre. `lateral_travel` reserves
    rigid Z translation of that stone in either direction. Its swept Z
    extent must fit the grant and the common footprint must still span
    the cut. By default the fixed destination spans only the mouth.
    Specify `destination_width` to require a centred toe wide enough for
    the *entire* moving outlet at both extremes. This toe must fit the
    grant exactly, including its packed west edge (allow extra land beyond
    700 mm). Uses packed positions plus the JSON root translation, not
    world vertices rounded again to float32. Allow for further rounding.
    `destination` sets the toe inlet. It stays level unless `toe_grade`
    is supplied with a full-width receiver. A `cover` needs that full
    width check and extra land for its banks. Dimensions in metres.
    """
    west: float
    east: float
    front: float
    back: float
    fall: float = .008
    joint_drop: float = .0012
    destination: float = .020
    joint_heave: float = 0.
    outer_width: float | None = None
    lateral_travel: float = 0.
    destination_width: float | None = None
    toe_grade: ToeGrade | None = None
    cover: ApronCover | None = None

    def __post_init__(self):
        if not all(isinstance(v, Real) and not isinstance(v, bool) and isfinite(v)
                   for v in (self.west, self.east, self.front, self.back, self.fall,
                             self.joint_drop, self.destination, self.joint_heave,
                             self.lateral_travel)):
            raise ValueError('Expected finite apron dimensions')
        for name, width in [('outer stone', self.outer_width),
                            ('destination', self.destination_width)]:
            if width is not None and (isinstance(width, bool) or not isinstance(width, Real)
                                      or not isfinite(width) or width <= 0):
                raise ValueError(f'Expected positive finite {name} width')
        if self.lateral_travel < 0:
            raise ValueError('Expected nonnegative apron lateral travel')
        if self.west > -.70 or self.east != 0 or self.front >= self.back:
            raise ValueError('Reserve an end lot at least 700 mm wide up to X=0')
        if not 0 < self.fall < 1 or self.joint_drop <= 0 or self.joint_heave < 0:
            raise ValueError('Expected positive apron fall and joint drop, nonnegative heave')
        if self.destination < .012:
            raise ValueError('Apron destination needs at least 12 mm of base')
        if self.toe_grade is not None:
            if not isinstance(self.toe_grade, ToeGrade) or self.destination_width is None:
                raise ValueError('Expected a ToeGrade and explicit destination width')
        if self.cover is not None:
            if not isinstance(self.cover, ApronCover) or self.destination_width is None:
                raise ValueError('Expected an ApronCover and explicit destination width')


_POCKET_HALF = .09


def _ground(header, plot, ceiling=.075):
    """Reservations above ground in the native plot frame up to `ceiling`."""
    if set(plot) - {'name', 'translation', 'children', 'extras'}:
        raise ValueError('Expected a translated street plot')
    for index in plot['children']:
        node = header['nodes'][index]
        if 'mesh' not in node or set(node) - {'mesh', 'name', 'extras', 'translation'}:
            raise ValueError('Expected flat plot members')
        mesh = header['meshes'][node['mesh']]
        for part in mesh['primitives']:
            pos = header['accessors'][part['attributes']['POSITION']]
            low, high = np.array([pos['min'], pos['max']]) + node.get('translation', [0., 0., 0.])
            if low[1] < ceiling and high[1] > 0:
                yield mesh.get('extras', {}).get('role'), low, high


def _strip(gravel, inner, inlet, front, back, invert, fall, pocket_fall):
    mid = (front+back)/2
    if not fall:
        _flag(gravel, 'court.strip', inner, inlet, mid, back-front, invert, 90)
        return

    # Keep both outer ends 12 mm below the last bed. Spend additional
    # depth on the two approaches and a final step into a square pocket.
    half = _POCKET_HALF
    run = (back-front)/2-half
    low = invert-fall*run
    high = low-.0024
    floor = high-pocket_fall*(inlet-inner)
    if floor < .012:
        raise ValueError('Court strip fall must leave at least 12 mm under the pocket')
    if np.float32(low) >= np.float32(invert):
        raise ValueError('Court strip fall too small for exported heights')
    if pocket_fall and np.float32(floor) >= np.float32(high):
        raise ValueError('Court pocket fall too small for exported heights')
    for sign, end in [(-1, 'front'), (1, 'back')]:
        name = 'court.strip.'+end
        # Cut relative to the pocket lip so even a steep grade has a
        # positive origin height. Both soles remain flush at Y=0.
        _flag(gravel, name, inner, inlet, sign*run/2, run, low, 90, crossfall=sign*fall)
        gravel.geometry[name].apply_translation([0., 0., mid+sign*half])
    # Set the datum at the cut, not at the plot origin. Keep the sole flat.
    _flag(gravel, 'court.pocket', 0., inlet-inner, mid, 2*half, floor, 90, fall_x=-pocket_fall)
    gravel.geometry['court.pocket'].apply_translation([inner, 0., 0.])
    return floor


def _scupper(stone, left, inner, front, back, level, floor, spec):
    run = inner-left
    if spec.fall == 'balanced':
        if floor <= spec.lip:
            raise ValueError('Pocket must be above the receiving lip')
        fall = (floor-max(.012, float(spec.lip)))/(2*run)
        if not 0 < fall < 1:
            raise ValueError('Cannot fit balanced scupper fall')
    else:
        fall = float(spec.fall)
    edge = floor-fall*run
    travel = float(spec.edge_travel)
    # Damage edits an already exported POSITION, then packs it again.
    # The two extreme heights bound every intermediate movement.
    packed = float(np.float32(edge))
    if edge-travel < .012 or np.float32(packed-travel) < np.float32(.012):
        raise ValueError('Court fall must leave at least 12 mm under the scupper')
    if edge+travel >= floor or np.float32(packed+travel) >= np.float32(floor):
        raise ValueError('Court scupper fall too small for exported heights')
    if edge-travel <= spec.lip or np.float32(packed-travel) <= np.float32(spec.lip):
        raise ValueError('Scupper must finish above the receiving lip')

    mid = (front+back)/2
    for end, a, b in [('front', front, mid-_POCKET_HALF), ('back', mid+_POCKET_HALF, back)]:
        _flag(stone, 'court.left.'+end, left, inner, (a+b)/2, b-a, level, 121)
    # Start flush over the full pocket width. Change the surface, not the sole.
    _flag(stone, 'court.scupper', left-inner, 0., mid, 2*_POCKET_HALF, floor, 121, fall_x=-fall)
    stone.geometry['court.scupper'].apply_translation([inner, 0., 0.])


def _fit(ground, fall, joint_drop, return_fall, strip_fall, scupper, origin_x):
    # The inboard earth border runs unbroken between the two screen axes.
    # Use its actual ends rather than rerolling the court or using roof edges.
    borders = [(p, q) for role, p, q in ground if role == 'earth' and p[2] < 0 < q[2]]
    if not borders:
        raise ValueError('Missing court passage')
    p, q = min(borders, key=lambda pair: pair[0][0])
    lane, front, back, level = p[0], p[2], q[2], q[1]
    if p[1] != 0 or not np.isclose(level, .075) or back-front < 1.:
        raise ValueError('Expected the 75 mm court passage')

    def across(z):
        return sorted((a[0], b[0], a[2], b[2]) for role, a, b in ground
                      if role == 'sill' and a[1] == 0 and b[1] == level and a[2] < z < b[2])

    # Notch the high edge to fit the two granite pads independently of
    # the width of the plot. The crossfall plane continues to the pad toes.
    (toe, edge, _, start), = across(front)
    (other, end, stop, _), = across(back)
    if not (toe == other < edge == end == lane and front < start < stop < back):
        raise ValueError('Expected two flush court jamb pads')
    walls = sorted((a[0], b[0]) for role, a, b in ground
                   if role == 'sill' and b[2] == front and b[1] > level)
    (left, inner), (outer, right) = walls
    inlet = inner+.18
    if not left < inner < inlet < toe < lane < outer < right:
        raise ValueError('Expected room for the court strip and gravel beds')
    count = ceil((toe-inlet)/.80)
    # One drop onto each full bed, including the one below the narrow
    # return. The strip gets its own recess, not another joint drop.
    toe_level = level-return_fall*(lane-toe)
    invert = toe_level-fall*(toe-inlet)-count*joint_drop-.012
    if invert < .012:
        raise ValueError('Court fall must leave at least 12 mm under the recessed strip')

    gravel, stone = trimesh.Scene(), trimesh.Scene()
    if scupper is not None and scupper.strip_fall is not None:
        strip_fall = float(scupper.strip_fall)
    floor = _strip(gravel, inner, inlet, front, back, invert, strip_fall,
                   float(scupper.pocket_fall) if scupper else 0.)
    if scupper is None:
        _flag(stone, 'court.left', left, inner, (front+back)/2, back-front, level, 121)
    else:
        # Native level_street plots are contiguous from X=0. Reserve every
        # interior boundary, even if the next lot has a gap at ground level.
        if not abs(origin_x+left) <= 1e-6:
            raise ValueError('Cannot open a scupper onto a shared plot boundary')
        _scupper(stone, left, inner, front, back, level, floor, scupper)
    _flag(stone, 'court.right', outer, right, (front+back)/2, back-front, level, 121)
    joints = np.linspace(inlet, toe, count+1)
    previous = None
    for i, (a, b) in enumerate(pairwise(joints)):
        datum = toe_level-fall*toe-(count-i)*joint_drop
        low, high = np.float32([datum+fall*a, datum+fall*b])
        if low >= high:
            raise ValueError('Court fall too small for exported heights')
        if joint_drop and previous is not None and previous >= low:
            raise ValueError('Court joint drop too small for exported heights')
        previous = high
        _flag(gravel, f'court.bed.{i}', a, b, (front+back)/2, back-front,
              datum, 167+5*i % 9, fall_x=-fall)
    if np.float32(toe_level) >= np.float32(level):
        raise ValueError('Court return fall too small for exported heights')
    if joint_drop and previous >= np.float32(toe_level):
        raise ValueError('Court joint drop too small for exported heights')
    # Cut relative to the passage. Extrapolating a steep return to plot X=0
    # can give _flag a nonpositive box height even with ample base at the toe.
    _flag(gravel, 'court.return', toe-lane, 0., (start+stop)/2, stop-start,
          level, 170, fall_x=-return_fall)
    gravel.geometry['court.return'].apply_translation([lane, 0., 0.])
    for scene, material in [(gravel, 'court.gravel'), (stone, 'court.stone')]:
        for mesh in scene.geometry.values():
            lo, hi = mesh.bounds
            if any(np.all(np.minimum(hi, b)-np.maximum(lo, a) > 1e-6) for _, a, b in ground):
                raise ValueError('Obstructed court ground')
        yield _stone_glb(scene, material)


def _apron_box(parts, name):
    stone, = [m for m in parts['meshes'] if m['name'] == name]
    prim, = stone['primitives']
    bounds = parts['accessors'][prim['attributes']['POSITION']]
    return bounds['min'], bounds['max']


def _apron_footprints(parts, origin, front, back, lot):
    yield -.70, -1e-6, front, back
    if lot.outer_width is None and not lot.lateral_travel and lot.destination_width is None:
        return
    # Intersect the two extremes for contact. Their envelope, not that
    # intersection, consumes land. Use the same arithmetic as moving the
    # exported root: a packed half-width alone can lose the last edge.
    x, _, z = origin
    travel = float(lot.lateral_travel)
    near, far = z-travel, z+travel
    (west, _, low), (east, _, high) = _apron_box(parts, 'apron.outer')
    if far+low > front or near+high < back:
        raise ValueError('Outer stone loses mouth coverage during lateral travel')
    start, end = near+low, far+high
    if start < lot.front or end > lot.back:
        raise ValueError('Outer stone sweep exceeds end lot')
    yield x+west, x+east, start, end
    if lot.destination_width is not None:
        (west, _, low), (east, _, high) = _apron_box(parts, 'apron.destination')
        if x+west < lot.west or z+low < lot.front or z+high > lot.back:
            raise ValueError('Destination exceeds end lot')
        if z+low > start or z+high < end:
            raise ValueError('Destination must cover the entire outer stone sweep')
        yield x+west, x+east, z+low, z+high


def _service_cover(parts, origin, mid, lot, lip, first):
    spec = lot.cover
    x, _, z = origin
    east = -x-float(spec.setback)
    west = east-float(spec.width)
    bottom = .075-float(spec.thickness)
    half, seat = .116, float(spec.bearing)
    scene = trimesh.Scene()
    for side, sign in [('front', -1), ('back', 1)]:
        _flag(scene, 'seat.'+side, west, east, mid+sign*(half+seat/2), seat, bottom, 119)
    _flag(scene, 'cover', west, east, mid, 2*(half+seat), float(spec.thickness), 166)
    scene.geometry['cover'].apply_translation([0., bottom, 0.])
    bridge, blob = _stone_glb(scene, 'end.crossing')

    (w, y, a), (e, top, b) = _apron_box(bridge, 'cover')
    if x+w < lot.west or x+e > lot.east or z+a < lot.front or z+b > lot.back:
        raise ValueError('Reserve extra end lot for both cover seats')
    # The fixed destination contains the entire swept bond, which in turn
    # spans the mouth. Do not seat on any of them, even at maximum slip.
    (left, _, lo), (_, _, hi) = _apron_box(parts, 'apron.destination')
    (_, _, near), (_, _, front) = _apron_box(bridge, 'seat.front')
    (_, _, back), (_, _, far) = _apron_box(bridge, 'seat.back')
    if near != a or far != b or min(front-a, b-back) < .030:
        raise ValueError('Cover needs 30 mm packed bearing at both ends')
    if front >= lo or back <= hi:
        raise ValueError('Cover seats must stand clear of the apron')

    # The inner top is planar, constant across Z, and all subsequent
    # courses stay below its low edge even after the permitted heave.
    # Interpolate *packed* endpoints at the innermost covered X, not
    # the centre. Checking against the uncovered lip would be too strict.
    (low, _, _), (high, head, _) = _apron_box(parts, 'apron.inner')
    if not left <= w < low < e < high or y >= top:
        raise ValueError('Cover must fit over the exported apron run')
    tail = float(np.float32(first))
    peak = head-(head-tail)*(high-e)/(high-low)
    if y-peak < .019 or bottom-(lip-float(spec.setback)*float(lot.fall)) < .019:
        raise ValueError('Cover needs 19 mm clear above the entire apron')
    return bridge, blob, (x+w, x+e, z+a, z+b)


def _frontage_joints(z, edge, lot):
    # Stay in the cover's frame: adjacent faces must pack to *one*
    # coordinate. Never round the street end into a void or over the line.
    if lot.front > 0 or z+edge < 0:
        raise ValueError('Reserve end lot to Z=0 and keep the front approach behind it')
    if float(np.float32(z)) != z:
        raise ValueError('Frontage needs a plot half-depth exact at packed precision')
    count = ceil((z+edge)/.800)
    # Even equal nominal cuts can exceed the limit after packing. Add
    # a course and rebalance the whole run rather than leaving a sliver.
    for n in (count, count+1):
        joints = np.linspace(-z, edge, n+1, dtype=np.float32).astype(float)
        runs = np.diff(joints)
        if np.all((runs > 0) & (runs <= .800)):
            return joints
    raise ValueError('Cannot fit packed frontage courses')


def _service_approaches(bridge, origin, lot):
    # Match all four edges and the datum in the cover's packed frame.
    # Round only the two free ends outward, never the bearing joints.
    (w, _, a), (e, top, b) = _apron_box(bridge, 'cover')
    x, _, z = origin
    front_run = float(lot.cover.approach_run)
    rear_run = front_run if lot.cover.rear_run is None else float(lot.cover.rear_run)
    if front_run > z+a-lot.front or rear_run > lot.back-(z+b):
        raise ValueError('Reserve extra end lot for both approaches')
    scene = trimesh.Scene()
    courses = []
    for side, edge, sign, run in [('front', a, -1, front_run), ('back', b, 1, rear_run)]:
        end = np.float32(edge+sign*run)
        if sign*(float(end)-edge) < run:
            end = np.nextafter(end, np.float32(sign*np.inf))
        length = sign*(float(end)-edge)
        _flag(scene, 'approach.'+side, w, e, edge+sign*length/2, length, top, 144)
        if side == 'front' and lot.cover.to_frontage:
            for i, (lo, hi) in enumerate(pairwise(_frontage_joints(z, float(end), lot))):
                name = f'link.{i}'
                _flag(scene, name, w, e, (lo+hi)/2, hi-lo, top, 137+7*i % 13)
                courses.append(name)
    parts, blob = _stone_glb(scene, 'end.path')
    (_, _, front), (_, _, near) = _apron_box(parts, 'approach.front')
    (_, _, far), (_, _, back) = _apron_box(parts, 'approach.back')
    if near != a or far != b or z+front < lot.front or z+back > lot.back:
        raise ValueError('Packed approaches must meet the cover within the end lot')
    for name in reversed(courses):
        low, high = _apron_box(parts, name)
        if low[:2] != [w, 0.] or high != [e, top, front] or not 0 < front-low[2] <= .800:
            raise ValueError('Packed frontage courses must meet flush')
        front = low[2]
    if lot.cover.to_frontage and z+front != 0:
        raise ValueError('Packed frontage courses must reach Z=0')
    return parts, blob, (x+w, x+e, z+front, z+back, top)


def _service_corner(header, data, paving, lot, top):
    # Work in the public frame. Subtracting a deep plot's centre before
    # packing can move both the crossfall seam and the outside arris.
    flags = [i for i in paving['children'] if header['nodes'][i]['name'] == 'walk.0.0']
    if len(flags) != 1:
        raise ValueError('Corner needs the first public flag')
    v = _paving_points(header, data, header['nodes'][flags[0]])
    edge, right = v[:, 2].min(), v[:, 0].max()
    low = v[v[:, 2] == edge, 1].max()
    corners = {(x, y, z) for x in (0., right) for z, h in ((edge, low), (0., top)) for y in (0., h)}
    if edge > -.600 or right < .600 or not 0 < low <= top or set(map(tuple, v)) != corners:
        raise ValueError('Corner needs a flush public flag covering the full 600 mm square')
    scene = trimesh.Scene()
    _flag(scene, 'corner', -float(lot.cover.corner_reach), 0., edge/2, -edge, top, 154,
          crossfall=(low-top)/edge)
    parts, blob = _stone_glb(scene, 'end.corner')
    (west, _, front), high = _apron_box(parts, 'corner')
    if front < lot.front or west < lot.west:
        raise ValueError('Reserve extra end lot for the packed corner')
    if front != edge or high != [0., top, 0.]:
        raise ValueError('Packed corner must meet both joints')
    return parts, blob, (west, front), flags[0]


def _check_service_path(header, groups, path, corner=None):
    west, east, front, back, top = path
    blocked = []
    cursor = max(west, corner[0]) if corner else west
    for group in groups:
        x, _, z = group.get('translation', [0., 0., 0.])
        for _, lo, hi in _ground(header, group, top+2.):
            if corner and lo[2]+z < 0 and hi[2]+z > corner[1] and hi[0]+x > corner[0]:
                if lo[0]+x < 0 and lo[1] < top:
                    raise ValueError('Obstructed corner ground')
                if hi[2]+z > -.600 and lo[0]+x < .600:
                    # Sweep from [0,.6] to the northbound strip. Even a
                    # stop east of the strip must be passed on this leg.
                    cursor = max(cursor, hi[0]+x)
            if lo[2]+z >= back or hi[2]+z <= front or lo[0]+x >= east or hi[0]+x <= west:
                continue
            # The entire built width needs land. Overhead, project even
            # widely separated intrusions onto the same transverse axis.
            if lo[1] < top:
                raise ValueError('Obstructed service path ground')
            blocked.append((lo[0]+x, hi[0]+x))
    for left, right in sorted(blocked):
        if left-cursor >= .600:
            return
        cursor = max(cursor, right)
    if east-cursor < .600:
        raise ValueError('Service path needs a continuous 600 mm strip with 2 m headroom')


def _append_apron(header, data, plots, scupper, lot):
    plot = plots[scupper.plot]
    # Use the freshly exported cut's packed bounds, not nominal world X=0:
    # a translated float32 boundary can differ enough to break exact contact.
    cut, = [header['nodes'][i] for i in plot['children']
            if header['nodes'][i]['name'] == plot['name']+'.court.scupper']
    prim, = header['meshes'][cut['mesh']]['primitives']
    pos = header['accessors'][prim['attributes']['POSITION']]
    x, _, a = pos['min']
    b = pos['max'][2]
    origin = plot['translation']
    front, back = origin[2]+a, origin[2]+b
    if front < lot.front-1e-6 or back > lot.back+1e-6:
        raise ValueError('End lot must cover the entire scupper mouth')

    lip, fall = float(scupper.lip), float(lot.fall)
    joint, rise = float(lot.joint_drop), float(lot.joint_heave)
    first, second = lip-.30*fall, lip-joint-.30*fall
    toe = lip-joint-.60*fall
    # Raising the second inlet only steepens its bed. Check both packed
    # beds, the repacked damaged joint and the remaining final step.
    if toe <= lot.destination or np.float32(toe) <= np.float32(lot.destination):
        raise ValueError('Apron must finish above its destination')
    if np.float32(first) >= np.float32(lip) or np.float32(toe) >= np.float32(second):
        raise ValueError('Apron fall too small for exported heights')
    if joint <= rise or np.float32(first) <= np.float32(float(np.float32(second))+rise):
        raise ValueError('Apron joint must descend after heave')

    scene = trimesh.Scene()
    mid = (a+b)/2
    width = b-a if lot.outer_width is None else float(lot.outer_width)
    if lot.outer_width is not None and width > lot.back-lot.front+1e-6:
        raise ValueError('Outer stone exceeds end lot')
    span = b-a if lot.destination_width is None else float(lot.destination_width)
    if lot.destination_width is not None and span > lot.back-lot.front+1e-6:
        raise ValueError('Destination exceeds end lot')
    _flag(scene, 'apron.inner', -.30, 0., mid, b-a, lip, 137, fall_x=-fall)
    _flag(scene, 'apron.outer', -.60, -.30, mid, width, lip-joint, 143, fall_x=-fall)
    head = float(lot.destination)
    if lot.toe_grade is None:
        _flag(scene, 'apron.destination', -.70, -.60, mid, span, head, 91)
    else:
        # Cut from the fixed inlet datum. Keep the same sole and joints.
        grade = lot.toe_grade.fall_for(head)
        _flag(scene, 'apron.destination', -_TOE_RUN, 0., mid, span, head, 91, fall_x=-grade)
        scene.geometry['apron.destination'].apply_translation([-.60, 0., 0.])
    for stone in scene.geometry.values():
        stone.apply_translation([x, 0., 0.])
    parts, blob = _stone_glb(scene, 'end.stone')
    footprints = list(_apron_footprints(parts, origin, front, back, lot))
    groups = [(parts, blob)]
    path = None
    if lot.cover is not None:
        bridge, extra, footprint = _service_cover(parts, origin, mid, lot, lip, first)
        footprints.append(footprint)
        groups.append((bridge, extra))
        if lot.cover.approach_run is not None:
            approaches, paving_blob, path = _service_approaches(bridge, origin, lot)
            groups.append((approaches, paving_blob))
            if lot.cover.rear_travel:
                # Move the root first, then add packed vertices, just as
                # for the sliding outer stone. Reserve the rear only.
                travel = float(lot.cover.rear_travel)
                (w, _, lo), (e, _, hi) = _apron_box(approaches, 'approach.back')
                west, east = origin[0]-travel+w, origin[0]+travel+e
                if west < lot.west or east > lot.east:
                    raise ValueError('Rear approach sweep exceeds end lot')
                footprints.append((west, east, origin[2]+lo, origin[2]+hi))

    roots = header['scenes'][0]['nodes']
    paving = {'children': [i for i in roots if 'mesh' in header['nodes'][i]]}
    corner = None
    if path is not None and lot.cover.corner_reach is not None:
        turn, turn_blob, corner, start = _service_corner(header, data, paving, lot, path[-1])
        paving['children'].remove(start)  # the support itself is not a headroom obstruction
    if path is not None:
        _check_service_path(header, [paving, *plots], path, corner)
    for group in [paving, *plots]:
        offset = group.get('translation', [0., 0., 0.])
        for _, lo, hi in _ground(header, group):
            if any(lo[0]+offset[0] < right and hi[0]+offset[0] > left
                   and lo[2]+offset[2] < end and hi[2]+offset[2] > start
                   for left, right, start, end in footprints):
                raise ValueError('Obstructed end lot')
    # Independent scene roots, not additions to the house or its bill.
    for parts, blob in groups:
        for node in parts['nodes']:
            node['translation'] = origin
        _append_parts(header, data, dict(name='end', translation=origin, children=roots), parts, blob)
    if corner:
        _append_parts(header, data, dict(name='end', translation=[0., 0., 0.], children=roots),
                      turn, turn_blob)


def gravel_courts(street: bytes, *, fall=.01, joint_drop=0., return_fall=None,
                  strip_fall=0., scupper: CourtScupper | None = None,
                  apron: CourtApron | None = None) -> bytes:
    """Ground every native machiya plot in a `level_street` export.

    Add separately editable side stones and gravel lifts on Y=0. Grade the
    tops from the passage toward -X, ending at a 180 mm level strip recessed
    12 mm. Optional `joint_drop` in metres steps down onto each successive
    bed from the return, preserving the flush passage edge and strip recess.
    `return_fall` grades just the short run between the jamb pads, defaulting
    to `fall`. Both are positive drops per metre. A positive `strip_fall`
    grades the strip from each end toward a central 180 mm square pocket
    another 2.4 mm lower; zero leaves it level. Keep at least 12 mm of
    base throughout, including under the pocket. An optional `scupper`
    continues across the side stone on the exposed X=0 end of the row only.
    Its strip override and pocket crossfall leave other courts untouched.
    Stop at the plot line strictly above the given lip unless a `CourtApron`
    reserves separate land to continue from that lip to a level or graded toe.
    This is a geometric detail, not a claim of flow or
    infiltration. Dimensions and grade are design choices. Fit to native
    box reservations; preserve the source geometry, finishes and house bills.
    """
    if isinstance(fall, bool) or not isinstance(fall, Real) or not 0 < fall < 1:
        raise ValueError('Expected positive fractional court fall')
    if return_fall is None:
        return_fall = fall
    if (isinstance(return_fall, bool) or not isinstance(return_fall, Real)
            or not 0 < return_fall < 1):
        raise ValueError('Expected positive fractional court return fall')
    if isinstance(joint_drop, bool) or not isinstance(joint_drop, Real) or not 0 <= joint_drop < 1:
        raise ValueError('Expected nonnegative sub-metre court joint drop')
    if (isinstance(strip_fall, bool) or not isinstance(strip_fall, Real)
            or not 0 <= strip_fall < 1):
        raise ValueError('Expected nonnegative fractional court strip fall')
    if apron is not None:
        if not isinstance(apron, CourtApron):
            raise ValueError('Expected a CourtApron')
        if scupper is None:
            raise ValueError('An apron needs an exposed scupper')
    if scupper is not None:
        if not isinstance(scupper, CourtScupper):
            raise ValueError('Expected a CourtScupper')
        if not strip_fall and scupper.strip_fall is None:
            raise ValueError('A scupper needs a graded strip with a pocket')
    header, data = _parse_glb(street)
    scene, = header['scenes']
    plots = [header['nodes'][i] for i in scene['nodes'] if 'children' in header['nodes'][i]]
    if not plots:
        raise ValueError('Missing street plots')
    if scupper is not None and scupper.plot >= len(plots):
        raise ValueError('Missing scupper plot')
    for index, plot in enumerate(plots):
        spec = scupper if scupper is not None and scupper.plot == index else None
        for parts in _fit(list(_ground(header, plot)), float(fall), float(joint_drop),
                          float(return_fall), float(strip_fall), spec, plot.get('translation', [0.])[0]):
            _append_parts(header, data, plot, *parts)
    if apron is not None:
        _append_apron(header, data, plots, scupper, apron)
    header['buffers'][0]['byteLength'] = len(data)
    return _pack_glb(header, data)
