"""Open timber shade courts with replaceable, spaced overhead louvers."""
import math
import sys

from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form

ARCHITECT = ArchitectInfo('latticecourt', '1.0.0', 'Timber Lattice Court Architect')
STYLE = 'timber-lattice-court'
PRODUCT = 'lattice-shade-court'
VARIANTS = ('open-court', 'double-walk')
KINDS = {'pad': 'foundation', 'post': 'column', 'header': 'beam',
         'joist': 'beam', 'louver': 'roof'}
LIMITS = {'width': (6, 15), 'height': (3, 5), 'depth': (4, 7)}
EPS = 1e-6
MAX_HEADER_SPAN = 3.
HEADER_WIDTH = .160
HEADER_DEPTH = .240
LOUVER_PITCHES = (.19, .22, .25)
LOUVER_END_SETBACK = .015
FORMS = {PRODUCT: form(PRODUCT, 'Open shade pavilion with individually replaceable louvers.',
                      (9, 4, 6), VARIANTS, KINDS, lines={}, size=LIMITS,
                      max_header_span=MAX_HEADER_SPAN, max_joist_length=3.5)}


def _louver_count(span, pitch):
    # Treat a span within geometric tolerance of a pitch multiple as on-module.
    return math.floor((span+EPS)/pitch)+1


class LatticeCourt(Composer):
    module = sys.modules[__name__]
    SIZE = (3., 15.)
    TIMBER_KINDS = frozenset({'column', 'beam', 'roof'})
    PALETTE = {'pad': (143, 143, 134, 255), 'post': (101, 59, 43, 255),
               'header': (120, 74, 47, 255), 'joist': (141, 91, 54, 255),
               'louver': (184, 132, 72, 255)}

    def substance(self, role, kind):
        return 'cast-concrete' if role == 'pad' else 'softwood'

    def compose(self):
        w, h, d = (number(v, k, *LIMITS[k]) for k, v in
                   zip(LIMITS, (self.w, self.h, self.d)))
        d = min(d, 4.) if self.variant == 'open-court' else d
        z = d/2-.35
        rows = (-z, z) if self.variant == 'open-court' else (-z, 0., z)
        run = w-.7
        bays = math.ceil((run-EPS)/MAX_HEADER_SPAN) + self.pick('extra_bay', (0, 1))
        xs = [-run/2 + run*i/bays for i in range(bays+1)]
        pitch = self.pick('louver_pitch', LOUVER_PITCHES)
        for x in xs:
            for r in rows:
                self.member('pad', x-.35, x+.35, 0, .25, r-.35, r+.35)
                self.member('post', x-.12, x+.12, .25, h-.475, r-.12, r+.12)
        for a, b in zip(xs, xs[1:]):
            mid = (a+b)/2
            for r in rows:
                self.member('header', a, b, h-.235-HEADER_DEPTH, h-.235,
                            r-HEADER_WIDTH/2, r+HEADER_WIDTH/2)
            # Each bay is an independent replaceable shade cassette. Joists
            # sit inside its ends, so neither depends on an adjacent bay.
            for x in (a+.08, mid, b-.08):
                for lo, hi in zip(rows, rows[1:]):
                    self.member('joist', x-.045, x+.045, h-.235, h-.055, lo-.07 if lo == rows[0] else lo,
                                hi+.07 if hi == rows[-1] else hi)
            count = _louver_count(rows[-1]-rows[0], pitch)
            for i in range(count):
                r = (i-(count-1)/2)*pitch
                self.member('louver', a+LOUVER_END_SETBACK, b-LOUVER_END_SETBACK,
                            h-.055, h, r-.05, r+.05)
        return self.document({'bays': bays, 'louver_pitch': pitch, 'support_rows': len(rows)})


def build_document(request):
    return LatticeCourt(request).compose()


def substances_for(form):
    return ('softwood', 'cast-concrete')


def random_controls(product, rng):
    return {k: rng.randint(lo, hi) for k, (lo, hi) in LIMITS.items()}


def rule_checks(document, form):
    roles = {role: [p for p in document.placements if p.role == role] for role in KINDS}

    def edge(p, axis, sign):
        return p.position[axis]+sign*p.dimensions[axis]/2

    def contacts(p, role, x, z):
        return [s for s in roles[role] if abs(edge(p, 1, -1)-edge(s, 1, 1)) < EPS
                and all(min(edge(p, i, 1), edge(s, i, 1))-max(edge(p, i, -1), edge(s, i, -1))
                        >= required-EPS for i, required in ((0, x), (2, z)))]

    def ends(p, seats, axis, reach):
        return any(a.id != b.id for a in seats for b in seats
                   if abs(edge(p, axis, -1)-a.position[axis]) <= reach+EPS
                   and abs(edge(p, axis, 1)-b.position[axis]) <= reach+EPS)

    # Require one pad to cover the actual post footprint, even for edited stock.
    bad = [p.id for p in roles['post']
           if not contacts(p, 'pad', p.dimensions[0], p.dimensions[2])]
    # Seat the full actual header width, not just the nominal stock width.
    bad += [p.id for p in roles['header']
            if not ends(p, contacts(p, 'post', .12, p.dimensions[2]), 0, .12)]
    joist_seats = {p.id: contacts(p, 'header', p.dimensions[0], .08) for p in roles['joist']}
    bad += [p.id for p in roles['joist'] if not ends(p, joist_seats[p.id], 2, .07)]
    for p in roles['louver']:
        seats = contacts(p, 'joist', .09, .05)
        if not ends(p, seats, 0, .065) or not any(abs(s.position[0]-p.position[0]) < EPS for s in seats):
            bad.append(p.id)
    yield ('lattice_bearings', not bad, 'Shade members have their intended seats.',
           'A shade member is missing a required seat.', bad)
    # Ends on opposite sides of the same post must meet. Individual
    # bearing can still pass when both ends extend slightly past its center.
    splice_errors = set()
    incoming, outgoing = {}, {}
    for p in roles['header']:
        for post in contacts(p, 'post', .12, p.dimensions[2]):
            for sign, index in ((1, incoming), (-1, outgoing)):
                if abs(edge(p, 0, sign)-post.position[0]) <= .12+EPS:
                    index.setdefault(post.id, []).append(p)
    for post_id, headers in incoming.items():
        for a in headers:
            for b in outgoing.get(post_id, ()):
                if a.id != b.id and abs(edge(a, 0, 1)-edge(b, 0, -1)) > EPS:
                    splice_errors.update((a.id, b.id))
    yield ('lattice_header_splices', not splice_errors,
           'Header ends meet over their shared post.',
           'Header ends leave a gap or overlap over their shared post.', sorted(splice_errors))
    # The two aisles share a center header. A butt joint over two separate
    # slivers is not equivalent to bearing on one continuous member.
    starts = {}
    for p in roles['joist']:
        starts.setdefault(round(edge(p, 2, -1)/EPS), []).append(p)
    bad = set()
    for p in roles['joist']:
        end = edge(p, 2, 1)
        key = round(end/EPS)
        for k in (key-1, key, key+1):
            for q in starts.get(k, ()):
                if abs(edge(q, 2, -1)-end) > EPS or any(
                    abs(edge(p, 0, sign)-edge(q, 0, sign)) > EPS for sign in (-1, 1)
                ):
                    continue
                if not any(s.id == t.id and abs(s.position[2]-end) < EPS
                           for s in joist_seats[p.id] for t in joist_seats[q.id]):
                    bad.update((p.id, q.id))
    yield ('lattice_shared_joist_seat', not bad, 'Abutting joists share a centered header.',
           'Abutting joists do not share a centered header.', sorted(bad))
    # Infer the cassette boundaries and roof center from the header layout.
    # All cassettes must fit one stock pitch, even when metadata is absent.
    bays = {}
    for p in roles['header']:
        key = tuple(round(edge(p, 0, sign)/EPS) for sign in (-1, 1))
        bays.setdefault(key, []).append(p)
    courses = {key: [] for key in bays}
    unassigned = []
    for p in roles['louver']:
        key = (round((edge(p, 0, -1)-LOUVER_END_SETBACK)/EPS),
               round((edge(p, 0, 1)+LOUVER_END_SETBACK)/EPS))
        if key in courses:
            courses[key].append(p)
        else:
            unassigned.append(p.id)

    def layout_errors(pitch):
        bad = list(unassigned)
        for key, headers in bays.items():
            lo = min(p.position[2] for p in headers)
            hi = max(p.position[2] for p in headers)
            count = _louver_count(hi-lo, pitch)
            course = sorted(courses[key], key=lambda p: p.position[2])
            if len(course) != count:
                bad.extend(p.id for p in headers)
                continue
            for i, p in enumerate(course):
                expected = (hi+lo)/2+(i-(count-1)/2)*pitch
                if abs(p.position[2]-expected) > EPS:
                    bad.append(p.id)
        return bad

    bad = min(map(layout_errors, LOUVER_PITCHES), key=len)
    yield ('lattice_louver_layout', bool(bays) and not bad,
           'Louver courses align across cassettes at a common stock pitch.',
           'A louver course is missing, misplaced, or does not fit the common pitch.', bad)
    bad = [p.id for p in roles['header'] if p.dimensions[0] > MAX_HEADER_SPAN+EPS
           or abs(p.dimensions[1]-HEADER_DEPTH) > EPS
           or abs(p.dimensions[2]-HEADER_WIDTH) > EPS]
    bad += [p.id for p in roles['joist'] if p.dimensions[2] > 3.5+EPS]
    bad += [p.id for p in roles['louver'] if p.dimensions[0] > MAX_HEADER_SPAN+EPS
            or abs(p.dimensions[1]-.055) > EPS or abs(p.dimensions[2]-.10) > EPS]
    yield ('lattice_stock', not bad, 'Shade members fit stock limits.',
           'A shade member is outside its stock limits.', bad)
