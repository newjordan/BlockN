"""Kyoto-inspired machiya: a lattice shopfront, earthen passage and light court."""
import math
import sys
from collections import Counter
from dataclasses import replace
from itertools import pairwise

from .timberwright import through_bent
from .eaves import eave_channel
from .footing import first_footing_gap
from .grammar import Bounds, TOL, end_bearings, flush_frame_defects
from .historic import Composer, number, oriented_profile, slab_joints
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('machiya', '1.3.0', 'Kyoto Machiya Architect')
PRODUCT = STYLE = 'kyoto-courtyard-machiya'
SIZE = {'width': (4.8, 8), 'height': (4.4, 6), 'depth': (12, 23)}
VARIANTS = ('dark-cedar-and-white-plaster', 'silvered-cedar-and-earth')
KINDS = dict(sill='foundation', sleeper='foundation', earth='floor', boards='floor', post='beam', lintel='beam',
             plaster='wall', lath='wall', stepping='floor', lattice='beam', gable='wall', rafter='beam', tile='roof')
LOFT = dict(tread='floor', loft_board='floor', case='beam', back='beam', shelf='beam',
            standard='beam', header='beam', runner='beam', baluster='beam', rail='beam')
DEFAULT_SUBSTANCE = 'cedar'
PASSAGE_LEVEL = .075
DECK_BASE = .12
DECK_MODULE = .45
SUBSTANCES = dict(sill='granite', sleeper='granite', skirt='granite', stepping='granite', plaster='lime-plaster',
                  earth='earth-fill', tile='clay-roof-tile')
_FORM = form(PRODUCT, 'Kyoto townhouse with a timber lattice frontage and open light court.',
             (5.8, 5.2, 17), VARIANTS, KINDS, lines={}, size=SIZE)
# A brief can request these trial details; never roll them into a default house.
FORMS = {PRODUCT: replace(_FORM, parameters=('street_gutter', 'deck_skirt', 'court_head_lift', 'row', 'loft', 'shutters'))}
SHUTTERS = dict(shoe='foundation', mullion='beam', track='beam', guide='beam',
                shutter='wall', batten='beam')
KINDS.update(SHUTTERS)
SUBSTANCES['shoe'] = 'granite'
KINDS.update(LOFT)
KINDS.update(bridge='floor', bank='foundation', bed='foundation', nuki='beam', strut='beam', cheek='beam', invert='beam', leader='beam', hanger='beam', skirt='foundation')


SUBSTANCES.update(bridge='granite', bank='granite', bed='granite')


class Machiya(Composer):
    module = sys.modules[__name__]
    SIZE = (4.4, 23)
    PALETTE = dict(shutter=(172,103,56,255), shoe=(124,119,112,255), batten=(103,54,31,255),
                   tread=(206,147,80,255), loft_board=(174,119,65,255), case=(147,76,38,255),
                   shelf=(192,119,65,255), bridge=(174, 165, 146, 255), bank=(108, 102, 96, 255), bed=(62, 59, 57, 255),
                   nuki=(150, 83, 42, 255), strut=(116, 65, 39, 255), sill=(118, 114, 106, 255), sleeper=(118, 114, 106, 255), earth=(141, 111, 83, 255),
                   skirt=(104, 100, 92, 255), boards=(157, 112, 68, 255), plaster=(226, 218, 197, 255),
                   beam=(73, 48, 34, 255), gable=(87, 62, 46, 255), tile=(54, 58, 65, 255))

    def shutters(self, state):
        """Lift-out board shutters; extra head depth lets the foot clear its lip."""
        if state not in ('open', 'closed'):
            raise ValueError('shutters must be open or closed')
        start = -self.w/2 + .10
        span = self.w - 1.525
        bays = math.ceil(span / 1.18)
        z = -self.d/2 + .13
        for i in range(bays+1):
            x = start + span*i/bays
            self.member('shoe', x-.07, x+.07, 0, .32, z-.07, z+.07)
            self.member('mullion', x-.05, x+.05, .32, 2.42, z-.07, z+.07)
            if i == bays:
                break
            a, b = x+.05, start+span*(i+1)/bays-.05
            for low, high in ((.32,.46), (2.31,2.42)):
                self.member('track', a, b, low, high, z-.07, z+.07)
            for left, right in ((z-.07,z-.025), (z+.025,z+.07)):
                for low, high in ((.46,.49), (2.23,2.31)):
                    self.member('guide', a, b, low, high, left, right)
            if state == 'closed':
                for j in range(6):
                    self.member('shutter', a+j*(b-a)/6, a+(j+1)*(b-a)/6,
                                .46, 2.26, z-.02, z+.02)
                for y in (.64, 1.32, 2.00):
                    self.member('batten', a+.02, b-.02, y, y+.09, z-.06, z-.02)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        court = 2.7 * self.vary('court-depth', .13)
        front = -court / 2 + .28
        rear = court / 2 - .28
        return ((-self.d/2, front), (rear, self.d/2))

    def bent(self, x, z, eave, top):
        left, right, tie = through_bent(x, z, .23, eave-.16, eave-.47)
        yield 'post', left, dict(side=-1)
        yield 'post', right, dict(side=1)
        yield 'nuki', tie, {}
        # Each field rafter has its own saddle, scribed to the pitch.
        count = math.ceil((2*x-.2)/.72)
        for i in range(1, count):
            cx = -x+.10+(2*x-.2)*i/count
            profile = [(z-.065, eave-.25), (z+.065, eave-.25)]
            for station in (z+.065, z, z-.065):
                if station != z or top(z) > max(top(z+.065), top(z-.065)):
                    profile.append((station, top(station)-.21))
            yield 'strut', oriented_profile(profile, .09, 'z', 0, cx), dict(rafter=i)

    def infill(self, x0, x1, y0, y1, z0, z1, axis):
        # Timber backing with a thin rendered face on each side of the frame.
        if axis == 'z':
            x0, x1, z0, z1 = z0, z1, x0, x1
        count = math.ceil((x1-x0)/.24)
        for i in range(count):
            lo = x0+(x1-x0)*i/count
            hi = min(x1, lo+.065)
            self.member('lath', *((lo, hi, y0, y1, z0+.018, z1-.018) if axis == 'x'
                                  else (z0+.018, z1-.018, y0, y1, lo, hi)))
        profile = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for face in (z0+.009, z1-.009):
            self.mesh('plaster', oriented_profile(profile, .018, axis, 0, face))

    def sleepers(self, left, right, grid):
        """Study detail: 80 mm ground-set stones straddle each deck seam.

        Break the course every three modules, never mid-board. Turn the
        outer courses fully inboard, stepping past the two jamb pads.
        """
        starts = slab_joints(left, right, DECK_MODULE)[:-1:3]

        def course(a, b, limit):
            for x0, x1 in pairwise([*starts, limit]):
                self.member('sleeper', x0, x1, 0, DECK_BASE, a, b)

        # Count each bay seam once; the first and last ends are special.
        rows = [z for a, b in pairwise(grid) for z in slab_joints(a, b, DECK_MODULE)[:-1]]
        edge = [(z-.04, z+.04) for z in rows[1:]]
        for a, b in edge:
            course(a, b, right)
        for end, inward in ((grid[0], 1), (grid[-1], -1)):
            step = end + inward*.08
            course(*sorted((end, step)), right-.15)
            seat = tuple(sorted((step, step+inward*.08)))
            self.member('sleeper', right-.15, right, 0, DECK_BASE, *seat)
            edge.append(seat)
        return [(a, b) for (_, a), (b, _) in pairwise(sorted(edge))]

    def skirt(self, passage, gaps):
        """Study detail: close only between passage-side sleeper ends.

        Set the 60 mm stones back 20 mm for a shadow line. Return the
        passage earth to their faces: otherwise steep views look past the
        stone soles through the recess. Neither piece replaces an end seat.
        """
        face = passage-.020
        for a, b in gaps:
            self.member('skirt', face-.060, face, 0, DECK_BASE, a, b)
            self.member('earth', face, passage, 0, PASSAGE_LEVEL, a, b)

    def loft(self):
        """Shop loft: box stair against the party wall, storage open to the room."""
        a, b = self.layout()[0]
        pitch = (b-a-.56)/math.ceil((b-a-.56)/2.35)
        # Land between ties, never through one. Allow standing room even
        # beneath the low face of a nuki on the return gallery.
        if self.d < 17 or self.h-1.22*self.vary('roof-rise', .16)-.47 < 4.15:
            raise ValueError('loft needs depth >= 17 and tie soffit >= 4.15 m')
        head = a+.28+2*pitch+.77
        foot, end = head-2.60, head+1.04
        left = -self.w/2+.24
        trim, right = left+.96, left+2.90
        put = self.member
        for i in range(10):
            lo = foot+i*.26
            hi, y = lo+.26, .45+i*.20
            put('tread', left, trim, y-.05, y, lo, hi)
            # Two upright gables and a racking back per removable carcass.
            for z in (lo, hi-.032):
                put('case', left, trim, .25, y-.05, z, z+.032)
            put('back', left, left+.03, .25, y-.05, lo+.032, hi-.032)
            for j in range(i//2):
                h = .60+.40*j
                put('shelf', left+.03, trim, h, h+.028, lo+.032, hi-.032)

        # Crossheads carry longitudinal trimmers. The front crosshead
        # stops short of the well; the third runner starts at the landing.
        for z, x in ((foot, trim), (head, left), (end-.14, left)):
            for u in (x, right-.14):
                put('standard', u, u+.14, .25, 2.03, z, z+.14)
            put('header', x, right, 2.03, 2.19, z, z+.14)
        for x in (left, trim, trim+.9, right-.14):
            put('runner', x, x+.14, 2.19, 2.39, head if x == left else foot, end)
        for i in range(14):
            z = foot+.26*i
            put('loft_board', trim if i < 10 else left, right, 2.39, 2.45, z, z+.26)
        # Guard the open sides and the return edge of the stairwell.
        for x, start, stop in ((trim, foot, head), (right-.08, foot, end)):
            for i in range(4):
                z = start+(stop-start-.08)*i/3
                put('baluster', x, x+.08, 2.45, 3.30, z, z+.08)
            put('rail', x, x+.08, 3.30, 3.38, start, stop)
        put('rail', trim+.08, right-.08, 3.30, 3.38, foot, foot+.08)
        put('baluster', left, left+.08, 2.45, 3.30, end-.08, end)
        put('rail', left, right-.08, 3.30, 3.38, end-.08, end)

    def compose(self):
        wings = self.layout()
        gutter = self.request.parameters.get('street_gutter', False)
        if not isinstance(gutter, bool):
            raise ValueError('street_gutter must be a boolean')
        skirt = self.request.parameters.get('deck_skirt', False)
        if not isinstance(skirt, bool):
            raise ValueError('deck_skirt must be a boolean')
        # Trial 40: buy a steeper view from the work counter by spending
        # up to 100 mm of the infill, not by thinning the 140 mm timber.
        lift = number(self.request.parameters.get('court_head_lift', 0.), 'court_head_lift', 0., .10)
        if self.variant == VARIANTS[1]:
            self.PALETTE = {**self.PALETTE, 'beam': (112, 103, 94, 255),
                            'gable': (112, 103, 94, 255), 'plaster': (194, 161, 116, 255)}
        x = self.w / 2
        passage = x - 1.35
        gaps = []
        eave = self.h - 1.22 * self.vary('roof-rise', .16)
        for wing, (a, b) in enumerate(wings):
            center = (a+b)/2
            front, rear = a+.28, b-.28
            bays = math.ceil((rear-front)/2.35)
            grid = [front+(rear-front)*i/bays for i in range(bays+1)]
            # Study detail: each room-side jamb stands on its own flush granite
            # pad. Only half the post depth lies inside the raised deck.
            feet = [(passage-.15, passage, z-.08, z+.08) for z in (front, rear)]
            gaps.extend(self.sleepers(-x+.2, passage, grid))
            for z0, z1 in zip(grid, grid[1:]):
                self.member('sill', -x, -x+.2, 0, .23, z0, z1)
                self.member('sill', x-.2, x, 0, .23, z0, z1)
                self.member('earth', passage, x-.2, 0, PASSAGE_LEVEL, z0, z1)
                self.slab('boards', -x+.2, passage, z0, z1, DECK_BASE, .25, module=DECK_MODULE, cutouts=feet)
                for side in (-1, 1):
                    cx = side*(x-.10)
                    self.infill(cx-.065, cx+.065, .23, eave-.16, z0+.08, z1-.08, 'z')
            def top(z):
                return self.h - abs(z-center)*(self.h-eave)/((b-a)/2)

            for frame, z in enumerate(grid):
                if 0 < frame < bays:
                    for role, mesh, tags in self.bent(x, z, eave, top):
                        self.mesh(role, mesh, wing=wing, frame=frame, **tags)
                    continue
                for side in (-1, 1):
                    cx = side*(x-.10)
                    self.member('post', cx-.10, cx+.10, .23, eave+.025, z-.08, z+.08,
                                wing=wing, frame=frame, side=side)
                self.member('lintel', -x, x, eave-.16, eave-.02, z-.08, z+.08)
            for z, (left, right, z0, z1) in zip((front, rear), feet):
                self.member('sill', left, right, 0, PASSAGE_LEVEL, z0, z1)
                self.member('post', left, right, PASSAGE_LEVEL, eave-.02, z0, z1)
                self.member('lintel', passage, x-.2, 2.22, 2.36, z-.08, z+.08)
                self.infill(passage, x-.2, 2.36, eave-.16, z-.06, z+.06, 'x')
                # Room side of the shop's court frame only. Leave the door
                # alongside, both plot ends and the opposite wing unchanged.
                rise = lift if wing == 0 and z == rear else 0.
                soffit, crown = 2.22+rise, 2.36+rise
                self.infill(-x+.2, passage-.15, crown, eave-.16, z-.06, z+.06, 'x')
                self.member('lintel', -x+.2, passage-.15, .25, .56, z-.08, z+.08)
                self.member('lintel', -x+.2, passage-.15, soffit, crown, z-.08, z+.08)
                count = math.ceil((passage+x-.35)/.15)
                for i in range(count):
                    cx = -x+.2+(passage+x-.35)*(i+.5)/count
                    self.member('lattice', cx-.022, cx+.022, .56, soffit, z-.034, z+.034)
                self.member('lintel', -x+.2, passage-.15, 1.28, 1.33, z-.047, z+.047)

            for side in (-1, 1):
                for start, end in ((front, center), (center, rear)):
                    boards = math.ceil((end-start)/.26)
                    for i in range(boards):
                        lo = start+(end-start)*i/boards
                        hi = start+(end-start)*(i+1)/boards
                        self.mesh('gable', oriented_profile([(lo, eave-.16), (hi, eave-.16),
                                  (hi, top(hi)-.13), (lo, top(lo)-.13)],
                                  .13, 'z', 0, side*(x-.10)))
            rafter_count = math.ceil((self.w-.2)/.72)
            tile_count = math.ceil(self.w/.32)
            rafters = [-x+.10+(self.w-.2)*i/rafter_count for i in range(rafter_count+1)]
            lip = a+.060 if gutter and wing == 0 else a
            if lip > a:
                # Leave a 25 mm tile projection beyond the trimmed tails:
                # flush tails intercepted the trial 12 vertical drop.
                for role, solid in eave_channel(-x, x, lip, rafters, lambda z: top(z)-.21,
                                                exit_y=PASSAGE_LEVEL+.10):
                    self.mesh(role, solid)
            for a0, b0 in ((a, center), (center, b)):
                def slope(lo, hi, bottom, upper):
                    return [(lo, top(lo)-bottom), (hi, top(hi)-bottom),
                            (hi, top(hi)-upper), (lo, top(lo)-upper)]

                trim = lip > a and a0 == a
                start = lip+.025 if trim else a0
                for cx in rafters:
                    self.mesh('rafter', oriented_profile(slope(start, b0, .21, .075), .09, 'z', 0, cx))
                courses = math.ceil((b0-a0)/.46)
                for course in range(courses):
                    lo = a0+(b0-a0)*course/courses
                    hi = a0+(b0-a0)*(course+1)/courses
                    if trim and course == 0:
                        lo = lip  # leave ridge and all other tile joints alone
                    for tile in range(tile_count):
                        cx = -x+self.w*(tile+.5)/tile_count
                        self.mesh('tile', oriented_profile(slope(lo, hi, .075, 0),
                                  self.w/tile_count, 'z', 0, cx), wing=wing)
        # Design choice: a flush route to both plot lines, including the
        # 280 mm beneath each outer eave. Keep the granite pads independently
        # editable and pack earth beside and between them, not under their tops.
        for start, end in ((-self.d/2, -self.d/2+.28), (self.d/2-.28, self.d/2)):
            self.member('earth', passage, x-.2, 0, PASSAGE_LEVEL, start, end)
        a, b = wings[0][1]-.28, wings[1][0]+.28
        left, right = passage+.10, x-.30
        self.member('earth', passage, left, 0, PASSAGE_LEVEL, a, b)
        self.member('earth', right, x-.2, 0, PASSAGE_LEVEL, a, b)
        steps = math.ceil((b-a)/.48)
        cursor = a
        for i in range(steps):
            z = a+(b-a)*(i+.5)/steps
            self.member('earth', left, right, 0, PASSAGE_LEVEL, cursor, z-.16)
            self.member('stepping', left, right, 0, PASSAGE_LEVEL, z-.16, z+.16)
            cursor = z+.16
        self.member('earth', left, right, 0, PASSAGE_LEVEL, cursor, b)
        loft = self.request.parameters.get('loft', False)
        if not isinstance(loft, bool):
            raise ValueError('loft must be a boolean')
        if loft:
            self.loft()
        if 'shutters' in self.request.parameters:
            self.shutters(self.request.parameters['shutters'])
        if skirt:
            self.skirt(passage, gaps)
        return self.document({'court_depth': wings[1][0]-wings[0][1], 'passage_width': 1.15})


def build_document(request):
    row = request.parameters.get('row', False)
    if not isinstance(row, bool):
        raise ValueError('row must be a boolean')
    if not row:
        return Machiya(request).compose()
    street = Machiya(request)
    d = street.d/2
    for plot, dx, brief in plots(street):
        shop = Machiya(brief).compose()
        for p in shop.placements:
            x, y, z = p.position
            street.placements.append(replace(p, id=f'plot{plot}.{p.id}', position=(x+dx, y, z)))
        left, right = dx-street.w/2, dx+street.w/2
        street.member('earth', left, right, 0, PASSAGE_LEVEL, -d-3.6, -d-.6)
        street.member('earth', left, right, 0, PASSAGE_LEVEL, d, d+1.8)
        # Granite-lined street channel. Rebate both banks beneath three
        # liftable crossing flags, never extend a road slab under the span.
        a, b = right-1.35, right-.2
        for start, end in ((left, a), (b, right)):
            street.member("earth", start, end, 0, PASSAGE_LEVEL, -d, -d+.28)
            street.member("earth", start, end, 0, PASSAGE_LEVEL, d-.28, d)
        def course(role, x0, x1, h, z0, z1):
            n = math.ceil((x1-x0)/1.2)
            for j in range(n):
                street.member(role, x0+j*(x1-x0)/n, x0+(j+1)*(x1-x0)/n, 0, h, z0, z1)

        course('bed', left, right, .01, -d-.48, -d-.12)
        for z in (-d-.6, -d-.12):
            for x0, x1, h in ((left,a,PASSAGE_LEVEL), (a,b,.02), (b,right,PASSAGE_LEVEL)):
                course('bank', x0, x1, h, z, z+.12)
        for i in range(3):
            street.member('bridge', a+i*(b-a)/3, a+(i+1)*(b-a)/3, .02, PASSAGE_LEVEL, -d-.6, -d)
    return street.document({'plots': 3, 'passage_width': 1.15})


def plots(street):
    params = dict(street.request.parameters, row=False)
    for i in range(3):
        yield i, (i-1)*street.w, replace(street.request, parameters=params,
                                        seed=street.request.seed+i, variant=VARIANTS[i % 2] if
                                        street.request.variant == 'auto' else street.variant)


def street_defects(members, width, depth, tol=1e-6):
    """Continuous street and lane linked by all three full-width passages."""
    d, x = depth/2, 1.5*width
    boxes = [(p, Bounds.of(p)) for p in members]
    routes = [(-x,x,-d-3.6,-d-.6), (-x,x,d,d+1.8)]
    banks = [b for p,b in boxes if p.role == 'bank' and abs(b.low[1]) <= tol
             and abs(b.high[1]-.02) <= tol and p.block_type == 'CUBE']
    for right in (-width/2, width/2, x):
        a, b = right-1.35, right-.2
        routes.append((a,b,-d-.6,d))
        for z in (-d-.6, -d-.12):
            if not any(all(abs(u-v) <= tol for u,v in zip((*bank.low, *bank.high),
                       (a,0,z,b,.02,z+.12))) for bank in banks):
                yield f'missing bank at {a}, {z}'
    for p, box in boxes:
        if p.role == 'bridge' and (abs(box.low[1]-.02) > tol or abs(box.span(2)-.6) > tol):
            yield f'unseated {p.id}'
    for route in routes:
        gap = first_footing_gap(members, *route, PASSAGE_LEVEL, tol=tol)
        if gap:
            yield f'gap {gap}'
        a,b,c,e = route
        clearance = Bounds((a,PASSAGE_LEVEL,c), (b,2.22,e))
        for p, box in boxes:
            if all(box.overlap(clearance, axis) > tol for axis in (1,0,2)):
                yield f'blocked by {p.id}'


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def _seat_defect(members, foot):
    """Require one ground-to-base box and reserve the toe up to deck level.

    The frame check proves the upright itself. Here reject any other solid
    (or ambiguous mesh envelope) in its slot, including a fouling board.
    """
    pads = uprights = 0
    for member, box in members:
        if not foot.intersects(box):
            continue
        flush = all(abs(box.low[i]-foot.low[i]) <= TOL and abs(box.high[i]-foot.high[i]) <= TOL
                    for i in (0, 2))
        if member.block_type != 'CUBE' or not flush:
            return f'intrusion by {member.id}'
        if abs(box.low[1]-foot.low[1]) <= TOL and abs(box.high[1]-PASSAGE_LEVEL) <= TOL:
            pads += 1
        elif abs(box.low[1]-PASSAGE_LEVEL) <= TOL and box.high[1] >= foot.high[1]-TOL:
            uprights += 1
        else:
            return f'bad joint at {member.id}'
    if pads != 1:
        return f'expected one flush pad, found {pads}'
    if uprights > 1:
        return 'overlapping uprights'


def rule_checks(document, form):
    house = Machiya(document.request)
    if document.request.parameters.get('row'):
        for i, dx, brief in plots(house):
            prefix = f'plot{i}.'
            local = [replace(p, position=(p.position[0]-dx, *p.position[1:]))
                     for p in document.placements if p.id.startswith(prefix)]
            for code, *check in rule_checks(replace(document, request=brief, placements=local), form):
                yield (prefix+code, *check)
        issues = list(street_defects(document.placements, house.w, house.d))
        yield ('street_circuit', not issues, 'Three bridged passages connect both lanes.', '; '.join(issues), [])
        return
    wings = house.layout()
    expected = Counter((wing, frame, side) for wing, (a, b) in enumerate(wings)
                       for frame in range(math.ceil((b-a-.56)/2.35)+1) for side in (-1, 1))
    observed = Counter((p.parameters['wing'], p.parameters['frame'], p.parameters['side'])
                       for p in document.placements if p.role == 'post' and 'frame' in p.parameters)
    yield ('paired_frames', observed == expected, 'Each transverse frame has two side posts.',
           'Missing or duplicate frame post.', [])
    # Compare cut surfaces as well as placement: a filled-in mortise has
    # identical bounds to a pierced post. End frames retain solid jambs.
    from core.architectural_geometry import mesh_parameters

    def signature(role, position, dimensions, data):
        return (role, tuple(round(v, 10) for v in position), tuple(dimensions),
                tuple(map(tuple, data.get('vertices', ()))), tuple(map(tuple, data.get('faces', ()))))

    eave = house.h - 1.22 * house.vary('roof-rise', .16)
    required = Counter()
    for a, b in wings:
        bays = math.ceil((b-a-.56)/2.35)
        def top(z):
            return house.h - abs(z-(a+b)/2)*(house.h-eave)/((b-a)/2)
        for frame in range(1, bays):
            z = a+.28 + ((b-.28)-(a+.28))*frame/bays
            for role, mesh, _ in house.bent(house.w/2, z, eave, top):
                required[signature(role, *mesh_parameters(mesh))] += 1
    actual = Counter(signature(p.role, p.position, p.dimensions, p.parameters)
                     for p in document.placements if p.block_type == 'MESH'
                     and p.role in ('post', 'nuki', 'strut'))
    yield ('through_bents', actual == required, 'Interior ties seat in open mortises beneath scribed struts.',
           'Missing, displaced or miscut interior bent member.', [])
    if 'shutters' in document.request.parameters:
        house.shutters(document.request.parameters['shutters'])

        def frontage(parts):
            return Counter((p.role, p.block_type, tuple(round(v, 8) for v in p.position), p.dimensions)
                           for p in parts if p.role in SHUTTERS)

        yield ('shutter_frame', frontage(house.placements) == frontage(document.placements),
               'Granite feet carry both guides and shutter stock.', 'Missing or shifted shutter member.', [])
    if document.request.parameters.get('loft'):
        house.loft()
        def stock(parts):
            return Counter((p.role, p.block_type, tuple(round(x, 8) for x in p.position), p.dimensions)
                           for p in parts if p.role in LOFT)
        yield ('loft_stock', stock(house.placements) == stock(document.placements),
               'Complete box stair and trimmed loft.', 'Missing or shifted loft timber.', [])
        blocked = []
        for step in house.placements:
            if step.role != 'tread':
                continue
            x, y, z = step.position
            for p in document.placements:
                if all(abs(a-b) < (w+d)/2-TOL for a,b,w,d in zip(
                        (x,y+.875,z), p.position, (.80,1.70,.26), p.dimensions)):
                    blocked.append(p.id)
        yield ('loft_ascent', not blocked, 'Open stairwell.', 'Blocked box stair.', blocked)
    court_a, court_b = wings[0][1], wings[1][0]
    blocked = [p.id for p in document.placements if p.position[1]+p.dimensions[1]/2 > .23
               and p.position[2]+p.dimensions[2]/2 > court_a+1e-6
               and p.position[2]-p.dimensions[2]/2 < court_b-1e-6]
    yield ('open_light_court', not blocked, 'The court opens to the sky.',
           'A building member crosses the open court.', blocked)
    x = house.w/2
    obstructing = [p.id for p in document.placements
                   if p.position[1]+p.dimensions[1]/2 > PASSAGE_LEVEL+1e-6
                   and p.position[1]-p.dimensions[1]/2 < 2.22-1e-6
                   and p.position[0]+p.dimensions[0]/2 > x-1.35+1e-6
                   and p.position[0]-p.dimensions[0]/2 < x-.2-1e-6]
    yield ('clear_earthen_passage', not obstructing, 'The low passage connects the wings.',
           'A member obstructs the passage.', obstructing)
    # Design datums of this study: four wall planes inset from the eaves,
    # with the room-side post at earth level and the outer post on granite.
    defects = []
    seats = []
    low = [(p, Bounds.of(p)) for p in document.placements
           if p.role == 'boards' or p.position[1]-p.dimensions[1]/2 < .25-TOL]
    for a, b in wings:
        for z in (a+.28, b-.28):
            head = Bounds((x-1.35, 2.22, z-.08), (x-.2, 2.36, z+.08))
            bad = flush_frame_defects(document.placements, head, jamb_widths=(.15, .20),
                                      base_levels=(PASSAGE_LEVEL, .23))
            if bad:
                defects.append(f'Z={z:.5f} m: {", ".join(bad)}')
            problem = _seat_defect(low, Bounds((x-1.50, 0., z-.08), (x-1.35, .25, z+.08)))
            if problem:
                seats.append(f'Z={z:.5f} m: {problem}')
    yield ('passage_frames', not defects, 'All four passage heads meet both jambs flush.',
           'Missing, duplicate or misaligned frame members at ' + '; '.join(defects), [])
    yield ('jamb_seats', not seats, 'Flush pads under the inner jambs, clear of the raised deck.',
           'Defective jamb seats at ' + '; '.join(seats), [])
    beds = [b for p, b in low if p.block_type == 'CUBE' and abs(b.low[1]) <= TOL
            and abs(b.high[1]-DECK_BASE) <= TOL]
    boards = [(p, b) for p, b in low if p.role == 'boards' or
              (abs(b.low[1]-DECK_BASE) <= TOL and abs(b.high[1]-.25) <= TOL)]
    # Require at least 35 mm of each outer 40 mm strip, across the entire board.
    loose = [p.id for p, b in boards if p.block_type != 'CUBE' or b.span(2) < .08
             or not all(end_bearings(b, beds, zone=.04, seat=.035))]
    yield ('deck_bearing', bool(boards) and not loose, 'Raised boards seat on separate grounded end strips.',
           f'Missing deck or inadequate end bearing on {len(loose)} boards.', loose)
    gap = first_footing_gap(document.placements, x-1.35, x-.2, -house.d/2, house.d/2, PASSAGE_LEVEL)
    failure = ''
    if gap:
        left, right, front, back = gap
        failure = f'Missing level footing at X [{left:.5f}, {right:.5f}], Z [{front:.5f}, {back:.5f}] m.'
    yield ('continuous_footing', gap is None, 'Level footing spans the passage from plot line to plot line.',
           failure, [])
