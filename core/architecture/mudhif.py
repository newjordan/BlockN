"""Iraqi marsh guest hall: bundled reed arches, lashings and woven mats."""
from collections import defaultdict
from functools import lru_cache
from itertools import pairwise
from math import ceil, cos, pi, sin
import sys

from .grammar import Bounds, TOL
from .historic import hull
from .prisms import closed_sides, convex_outline, prism_section, side_contact
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('mudhif', '1.2.0', 'Mesopotamian Reed Mudhif Architect')
PRODUCT = STYLE = 'mesopotamian-reed-mudhif'
PROFILES = ('round-arch', 'peaked-arch')
VARIANTS = ('golden-reed', 'weathered-reed')
KINDS = dict(floor='foundation', bundle='beam', binding='beam', purlin='beam',
             mat='roof', screen='wall')
SUBSTANCES = dict(floor='earth-fill', bundle='reed-bundle', binding='reed-bundle',
                  purlin='reed-bundle', mat='thatch', screen='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'Woven reed guest hall over repeated bundled arches.',
                       (7., 5.5, 16.), VARIANTS, KINDS,
                       size=dict(width=(5., 10.), height=(4.2, 8.), depth=(10., 28.)),
                       ratios={'height/width': (.65, 1.0), 'depth/width': (1.65, 3.2)},
                       lines={'arch-profile': PROFILES})}
random_controls = controls_for(sys.modules[__name__])
DOOR, HEAD, FLOOR = 1.24, 2.12, .16
END_INSET = .28  # end of floor to centre of first/last arch, metres
# Profile offsets, not perpendicular thicknesses or historical dimensions.
RIB, COLLAR, TIE, LIP = .125, .107, .180, .030
BAND = (.34, .54)  # strap limits along a profile segment
BORDER, SCREEN = .30, .13  # chosen inset of field weave, thickness of end panels
MIN_SEAT = .001  # m² of shared face on one rib or collar


def bay_count(depth):
    """Native layout: bound the distance between successive frame centres."""
    return ceil((depth-2*END_INSET)/2.15)


class Mudhif(Poem):
    module = sys.modules[__name__]
    SIZE = (4.2, 28.)

    def compose(self):
        weathered = self.variant == VARIANTS[1]
        reed = (159, 146, 117) if weathered else (199, 156, 88)
        self.PALETTE = dict(floor=(138, 110, 79, 255), bundle=(*reed, 255),
                            purlin=(*reed, 255), binding=(111, 84, 51, 255),
                            screen=(*(v-16 for v in reed), 255))
        a, b = self.w/2, self.d/2
        peaked = self.line('arch-profile') == PROFILES[1]
        # A small linear term makes the two bent halves meet at a visible peak.
        slope = .32 if peaked else 0.
        skirt = (.33 if peaked else .26)*self.h
        steps = 2*ceil((self.w+self.h)*1.35)
        gauge = .22*self.vary('bundle-gauge', .12)
        bays = bay_count(self.d)
        stations = [-b+END_INSET+(self.d-2*END_INSET)*j/bays for j in range(bays+1)]
        ts = [-pi/2+pi*i/steps for i in range(steps+1)]

        def point(t, inset, z):
            u = sin(t)
            v = (1-slope)*cos(t)+slope*(1-abs(u))
            return ((a-inset)*u, skirt+(self.h-skirt-inset)*v, z)

        @lru_cache(maxsize=None)
        def profile(inset):
            return [(-a+inset, FLOOR, 0.), *(point(t, inset, 0.) for t in ts), (a-inset, FLOOR, 0.)]

        def strip(role, corners, z0, z1, **params):
            self.mesh(role, hull([(x, y, z) for x, y, _ in corners for z in (z0, z1)]), **params)

        def relieved(outer, seat, lip):
            # Study detail, not a measured reed section. Each arched mat
            # starts or ends at one tie. Pare back just that end, retaining
            # the outer silhouette and a flat seat on the rib or its collar.
            near, far = seat
            # 45% still clips the crown tie on a 5.6 m square peaked
            # section. 48% clears it and leaves the collar through 54%.
            bevel = tuple(a+.48*(b-a) for a, b in zip(near, far))
            return [*outer, far, bevel, lip]

        def span(i, offset, ends):
            p, q = profile(offset)[i:i+2]
            return [(p[0]+(q[0]-p[0])*f, p[1]+(q[1]-p[1])*f, 0.) for f in ends]

        intrados = RIB+gauge
        strap = intrados+(RIB-COLLAR)
        collars = range(2, steps+1, 3)
        self.slab('floor', -a, a, -b, b, 0, FLOOR, module=1.35)
        for frame, z in enumerate(stations):
            for i in range(steps+2):
                corners = [p for inset in (RIB, RIB+gauge) for p in profile(inset)[i:i+2]]
                strip('bundle', corners, z-gauge/2, z+gauge/2, frame=frame, segment=i)
            for i in collars:
                # Collars are slim circumferential straps, not infill at the rib joints.
                corners = span(i, COLLAR, BAND)+span(i, strap, BAND)
                strip('binding', corners, z-gauge/2-.018, z+gauge/2+.018, frame=frame)

        joints = [-b, *stations[1:-1], b]
        for k in range(1, steps+2, 2):
            # Recess the square section across the outer rib joint. At
            # .095 the outer corners pierced the peaked hall's silhouette.
            x, y, _ = profile(TIE)[k]
            for z0,z1 in zip(joints, joints[1:]):
                self.member('purlin', x-.065,x+.065, y-.065,y+.065,z0,z1, course=k)
        # Split the side skirt vertically as well, so a taller hall never stretches a mat.
        for i in range(steps+2):
            cuts = [-b, *[(a+b)/2 for a,b in zip(joints,joints[1:])], b] if i%2 else joints
            if 1 <= i <= steps:
                tie, free = (i, i+1) if i%2 else (i+1, i)
                seat = profile(COLLAR if i in collars else RIB)
                corners = relieved(profile(0.)[i:i+2], (seat[tie], seat[free]), profile(LIP)[tie])
            for j,(z0,z1) in enumerate(zip(cuts,cuts[1:])):
                tint = self.pick(f'mat:{i}:{j}', (-9, -4, 0, 3, 7))
                self.PALETTE['mat'] = (*(v+tint for v in reed), 255)
                if i in (0, steps+1):
                    n = ceil((skirt-FLOOR)/.68)
                    side = -1 if i == 0 else 1
                    x0, x1 = sorted((side*a, side*(a-RIB)))
                    for k in range(n):
                        y0,y1 = [FLOOR+(skirt-FLOOR)*f/n for f in (k,k+1)]
                        if k == n-1:  # turn the same relief down the spring line
                            outer = [(side*a, y, 0.) for y in (y1, y0)]
                            seat = [(side*(a-RIB), y, 0.) for y in (y1, y0)]
                            top = relieved(outer, seat, (side*(a-LIP), y1, 0.))
                            strip('mat', top, z0, z1, course=k)
                        else:
                            self.member('mat', x0, x1, y0, y1, z0, z1, course=k)
                else:
                    strip('mat', corners, z0, z1, course=i)

        # Fit a narrow perimeter course to the rib. The three pieces at
        # a strap share its two radial cuts; only the middle stops short.
        # A single convex panel across those cuts would fill the notch.
        field = intrados+BORDER
        left = profile(field)[:steps//2+2]

        def radius(y):
            for (x0,y0,_),(x1,y1,_) in zip(left,left[1:]):
                if y <= y1:
                    return -(x0+(x1-x0)*(y-y0)/(y1-y0))
            return 0.

        def divisions(height):
            n = ceil(height/.49)
            return [i/n for i in range(n+1)]

        feet = divisions(skirt-FLOOR)
        head = FLOOR+HEAD
        rise = self.h-field-head
        levels = [FLOOR+HEAD*f for f in divisions(HEAD)[:-1]]+[head+rise*f for f in divisions(rise)]
        for face, z in (('front', stations[0]), ('rear', stations[-1])):
            def panel(corners):
                strip('screen', corners, z-SCREEN/2, z+SCREEN/2, face=face)

            for i in range(steps+2):
                if i in (0, steps+1):
                    cuts = feet
                else:
                    cuts = (0., *BAND, 1.) if i in collars else (0., 1.)
                for ends in pairwise(cuts):
                    seat = strap if ends == BAND else intrados
                    panel(span(i, seat, ends)+span(i, field, ends))

            # Straight shared seams between field pieces. Only the last
            # panel follows the curved border: convexifying a curved seam
            # on BOTH panels would put material on top of its neighbour.
            for y0, y1 in pairwise(levels):
                cut = DOOR/2 if face == 'front' and y0 < FLOOR+HEAD else 0.
                n = ceil((radius(y0)-cut)/.82)
                for side in (-1, 1):
                    for j in range(n):
                        corners = [(side*(cut+(radius(y)-cut)*f/n), y, 0.)
                                   for f in (j, j+1) for y in (y0, y1)]
                        if j == n-1:
                            corners.extend((-side*x, y, 0.) for x, y, _ in left if y0 < y < y1)
                        panel(corners)
        return self.document(dict(arch_profile=self.line('arch-profile'), frames=len(stations)))


def build_document(request):
    return Mudhif(request).compose()


def _rib_corners(pieces):
    """Actual XY corners of the extruded rib, not its bounding rectangle."""
    return {(p.position[0] + x*p.dimensions[0], p.position[1] + y*p.dimensions[1])
            for p in pieces for x, y, _ in p.parameters.get('vertices', ())}


def _purlin_runs(placements, frames, depth):
    """Recover straight runs by their transverse cut faces, ignoring course tags."""
    runs = {}
    for p in placements:
        if p.role != 'purlin':
            continue
        box = Bounds.of(p)
        face = box.low[:2] + box.high[:2]
        key = next((k for k in runs if all(abs(a-b) <= TOL for a, b in zip(k, face))), face)
        runs.setdefault(key, []).append((box.low[2], box.high[2], p))

    # The model uses butt joints on the inner ribs and overhangs the end ribs.
    stations = sorted(frames)
    cuts = [-depth/2, *stations[1:-1], depth/2]
    # The tie must straddle an exterior corner, not sit on the intrados.
    ribs = [convex_outline(_rib_corners(frames[z])) for z in stations]
    bad = []
    for (x0, y0, x1, y1), run in runs.items():
        run.sort(key=lambda item: item[0])
        aligned = (len(run) == len(stations)-1
                   and all(p.block_type == 'CUBE' and abs(lo-a) <= TOL and abs(hi-b) <= TOL
                           for (lo, hi, p), (a, b) in zip(run, pairwise(cuts)))
                   and all(abs(left[1]-right[0]) <= TOL for left, right in pairwise(run)))
        # A corner strictly inside the tie section witnesses a real crossing
        # even on a sloping shoulder. A continuous line floating clear fails.
        seated = all(-depth/2 < z < depth/2 and
                     any(x0 < x < x1 and y0 < y < y1 for x, y in corners)
                     for z, corners in zip(stations, ribs))
        if not aligned or not seated:
            bad.extend(p.id for _, _, p in run)
    return len(runs), bad


def _mat_defects(placements):
    """Require a real rib or collar face, never just a clash with a tie."""
    mats, supports, bad = [], [], []
    for p in placements:
        if p.role not in ('mat', 'binding', 'bundle', 'purlin'):
            continue
        section = prism_section(p)
        if not section:
            bad.append(p.id)
            continue
        pieces = mats if p.role == 'mat' else supports
        pieces.append((p, Bounds.of(p), section))
    for mat, box, section in mats:
        seated = False
        for bed, bounds, profile in supports:
            if (bounds.low[0] > box.high[0]+TOL or bounds.high[0] < box.low[0]-TOL or
                    bounds.low[1] > box.high[1]+TOL or bounds.high[1] < box.low[1]-TOL):
                continue
            depth, area = side_contact(section, profile, box.overlap(bounds, 2))
            if depth > TOL:
                bad.append(mat.id)
                break
            if bed.role != 'purlin' and area >= MIN_SEAT:
                seated = True
        else:
            if not seated:
                bad.append(mat.id)
    return len(mats), bad


def _screen_defects(placements, depth):
    """A closed weave on each end frame, except for the front doorway."""
    doorway = [(-DOOR/2, FLOOR), (DOOR/2, FLOOR),
               (DOOR/2, FLOOR+HEAD), (-DOOR/2, FLOOR+HEAD)]
    parts = [(p, Bounds.of(p), prism_section(p)) for p in placements if p.role != 'mat']
    ends, bad = set(), []
    for p, box, section in parts:
        if p.role != 'screen':
            continue
        z = p.position[2]
        ends.add(z < 0)
        if not section or abs(abs(z)-(depth/2-END_INSET)) > TOL or abs(box.span(2)-SCREEN) > TOL:
            bad.append(p.id)
            continue
        # Count the reveal as a boundary, not as an open seam. Do not
        # trust face tags; all the other contacts must be actual solids.
        neighbours = [(doorway, SCREEN)] if z < 0 else []
        for other, bounds, ring in parts:
            if (other is p or not ring or bounds.high[0] < box.low[0]-TOL or
                    bounds.low[0] > box.high[0]+TOL or bounds.high[1] < box.low[1]-TOL or
                    bounds.low[1] > box.high[1]+TOL):
                continue
            neighbours.append((ring, box.overlap(bounds, 2)))
        if not closed_sides(section, SCREEN, neighbours):
            bad.append(p.id)
    return len(ends) == 2 and not bad, bad


def rule_checks(document, _form):
    screen = [p for p in document.placements if p.role == 'screen']
    blocked = [p.id for p in screen if p.position[2] < 0
               and abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-6
               and p.position[1]-p.dimensions[1]/2 < FLOOR+HEAD-1e-6]
    yield ('clear_entry', bool(screen) and not blocked, 'The front reed screen leaves a clear entry.',
           'The front screen is absent or obstructs the entry.', blocked)
    frames = defaultdict(list)
    for p in document.placements:
        if p.role == 'bundle':
            frames[round(p.position[2], 6)].append(p)
    # Each frame must contain every profile segment, including both feet.
    envelope = Mudhif(document.request)
    steps = 2*ceil((envelope.w+envelope.h)*1.35)
    bad = [p.id for pieces in frames.values()
           if {p.parameters.get('segment') for p in pieces} != set(range(steps+2)) or len(pieces) != steps+2
           for p in pieces]
    expected = bay_count(envelope.d)+1
    yield ('complete_frames', len(frames) == expected and not bad, 'All bundled arches run from foot to foot.',
           'A bundled arch is missing or incomplete.', bad)
    count, bad = _purlin_runs(document.placements, frames, envelope.d)
    yield ('continuous_purlins', count == steps//2+1 and not bad,
           'Straight purlins meet over the ribs and span the hall.',
           'A purlin run is missing, interrupted or off its ribs.', bad)
    count, bad = _mat_defects(document.placements)
    skirt = (.33 if envelope.line('arch-profile') == PROFILES[1] else .26)*envelope.h
    pairs = steps//2 + ceil((skirt-FLOOR)/.68)
    yield ('mat_seats', count == pairs*(2*expected-1) and not bad,
           'Every mat seats on a rib or collar and clears the ties.',
           'A mat is missing, unsupported or cuts into its frame.', bad)
    fitted, bad = _screen_defects(document.placements, envelope.d)
    yield ('screen_fit', fitted, 'Both end screens close against their frames around the entry.',
           'Missing end weave, open seam or intersecting screen panel.', bad)
