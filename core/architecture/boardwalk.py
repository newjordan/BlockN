"""Elevated timber marsh crossings assembled from replaceable stock."""
import math
import sys

from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form

ARCHITECT = ArchitectInfo('boardwalk', '1.0.0', 'Marsh Boardwalk Architect')
STYLE = 'marsh-boardwalk-timber'
PRODUCT = 'marsh-boardwalk'
VARIANTS = ('footpath', 'wide-deck')
KINDS = {'pad': 'foundation', 'post': 'column', 'cap': 'beam', 'stringer': 'beam', 'board': 'floor'}
DEFAULT_SUBSTANCE = 'softwood'
LIMITS = {'width': (6, 18), 'height': (1, 2.4), 'depth': (1.2, 3.6)}
MAX_BAY, MAX_BOARD, EPS = 2.4, .145, 1e-6
DECK_GAP = .006
BOARD_THICKNESS = .045
FORMS = {PRODUCT: form(PRODUCT, 'Raised timber crossing with transverse deck boards.',
                      (12, 1.6, 2.4), VARIANTS, KINDS, lines={}, size=LIMITS,
                      max_bay_span=MAX_BAY, max_board_width=MAX_BOARD)}


def _board_count(span):
    # Use the same length tolerance as the stock and spacing checks.
    return max(1, math.ceil((span-EPS)/(MAX_BOARD+DECK_GAP)))


class Boardwalk(Composer):
    module = sys.modules[__name__]
    SIZE = (1., 18.)
    TIMBER_KINDS = frozenset({'column', 'beam', 'floor'})
    PALETTE = {'pad': (119, 121, 109, 255), 'post': (104, 78, 57, 255),
               'cap': (132, 94, 61, 255), 'stringer': (151, 109, 73, 255),
               'board': (173, 131, 91, 255)}

    def substance(self, role, kind):
        return 'cast-concrete' if role == 'pad' else DEFAULT_SUBSTANCE

    def compose(self):
        w, h, d = (number(value, name, *LIMITS[name]) for name, value in
                   zip(LIMITS, (self.w, self.h, self.d)))
        d = min(d, 1.8) if self.variant == 'footpath' else max(d, 2.4)
        rows = (-d/2+.22, d/2-.22) if self.variant == 'footpath' else (-d/2+.22, 0., d/2-.22)
        run = w-.50
        bays = math.ceil(run/MAX_BAY)
        if run/(bays+1) >= 1.5:
            bays += self.pick('extra_bay', (0, 1))
        xs = [-run/2+run*i/bays for i in range(bays+1)]
        for x in xs:
            for z in rows:
                self.member('pad', x-.25, x+.25, 0, .25, z-.25, z+.25)
                self.member('post', x-.10, x+.10, .25, h-.47, z-.10, z+.10)
            self.member('cap', x-.15, x+.15, h-.47, h-.27, rows[0]-.10, rows[-1]+.10)
        for a, b in zip(xs, xs[1:]):
            for z in rows:
                self.member('stringer', a, b, h-.27, h-BOARD_THICKNESS, z-.05, z+.05)
            count = _board_count(b-a)
            pitch = (b-a)/count
            for i in range(count):
                left = a+i*pitch+DECK_GAP/2
                self.member('board', left, left+pitch-DECK_GAP, h-BOARD_THICKNESS, h, -d/2, d/2)
        return self.document({'bays': bays, 'bay_span': run/bays, 'stringer_rows': len(rows)})


def build_document(request):
    return Boardwalk(request).compose()


def substances_for(form):
    return (DEFAULT_SUBSTANCE, "cast-concrete")


def random_controls(product, rng):
    # The historic sampler publishes controls on a whole-metre grid.
    return {name: rng.randint(math.ceil(lo), math.floor(hi))
            for name, (lo, hi) in LIMITS.items()}


def rule_checks(document, form):
    roles = {role: [p for p in document.placements if p.role == role] for role in KINDS}

    def edge(p, axis, sign):
        return p.position[axis]+sign*p.dimensions[axis]/2

    def seats(p, role, x, z):
        return [s for s in roles[role] if abs(edge(p, 1, -1)-edge(s, 1, 1)) < EPS
                and all(min(edge(p, i, 1), edge(s, i, 1))-max(edge(p, i, -1), edge(s, i, -1))
                        >= depth-EPS for i, depth in ((0, x), (2, z)))]

    def both_ends(p, contacts, axis, reach):
        groups = [{s.id for s in contacts if abs(edge(p, axis, sign)-s.position[axis]) <= reach+EPS}
                  for sign in (-1, 1)]
        return all(groups) and len(groups[0] | groups[1]) >= 2

    bad = [p.id for p in roles['post'] if not seats(p, 'pad', p.dimensions[0], p.dimensions[2])]
    for p in roles['cap']:
        if not both_ends(p, seats(p, 'post', .20, .20), 2, .10):
            bad.append(p.id)
    for p in roles['stringer']:
        if not both_ends(p, seats(p, 'cap', .15, p.dimensions[2]), 0, .15):
            bad.append(p.id)
    for p in roles['board']:
        contacts = seats(p, 'stringer', p.dimensions[0], .10)
        # A wide deck additionally requires the intermediate stringer line.
        if (not both_ends(p, contacts, 2, .22) or
                (p.dimensions[2] > 1.8+EPS and not any(
                    abs(s.position[2]-p.position[2]) < EPS for s in contacts))):
            bad.append(p.id)
    yield ('boardwalk_bearings', not bad, 'Timber members have their intended bearings.',
           'A boardwalk member lacks its intended bearing.', bad)
    # The outer posts can seat the crosshead while leaving an intermediate
    # stringer row without a post directly beneath it.
    bad_caps = []
    for cap in roles['cap']:
        posts = seats(cap, 'post', .20, .20)
        if any(cap in seats(stringer, 'cap', .15, stringer.dimensions[2])
               and not any(edge(post, 2, -1) <= edge(stringer, 2, -1)+EPS
                           and edge(post, 2, 1) >= edge(stringer, 2, 1)-EPS
                           for post in posts)
               for stringer in roles['stringer']):
            bad_caps.append(cap.id)
    yield ('boardwalk_crosshead_rows', not bad_caps,
           'Each stringer row on a crosshead has a post directly beneath it.',
           'A crosshead lacks full post coverage beneath a stringer row.', bad_caps)
    # Index each end by its actual seat, not the bay count in build metadata.
    # At internal supports the opposing end must share that seat and meet it
    # in the same row; two independently supported ends do not make a splice.
    ends = []
    caps = roles['cap']
    terminals = (min((s.position[0] for s in caps), default=0.),
                 max((s.position[0] for s in caps), default=0.))
    for p in roles['stringer']:
        for sign in (-1, 1):
            x = edge(p, 0, sign)
            for s in seats(p, 'cap', .15, p.dimensions[2]):
                if abs(x-s.position[0]) <= .15+EPS:
                    ends.append((p, sign, x, s))
    bad = dict.fromkeys(p.id for p in roles['stringer'] if any(
        not any(q.id == p.id and side == sign for q, side, _, _ in ends)
        for sign in (-1, 1)))
    for p, sign, x, s in ends:
        terminal = terminals[0 if sign == -1 else 1]
        if abs(x-terminal) < EPS and abs(s.position[0]-terminal) < EPS:
            continue
        if not any(q.id != p.id and side == -sign and abs(x-other_x) < EPS
                   and s.id == other.id
                   and all(abs(edge(p, 2, k)-edge(q, 2, k)) < EPS for k in (-1, 1))
                   for q, side, other_x, other in ends):
            bad[p.id] = None
    yield ('boardwalk_splices', not bad, 'Stringer splices share a crosshead with bearing on both sides.',
           'A stringer end is missing a matching splice on its crosshead.', list(bad))
    boards = sorted(roles['board'], key=lambda p: edge(p, 0, -1))
    bad = {}
    for left, right in zip(boards, boards[1:]):
        gap = edge(right, 0, -1)-edge(left, 0, 1)
        if abs(gap-DECK_GAP) > EPS:
            bad[left.id] = bad[right.id] = None
    if boards and caps:
        for p, sign, terminal in zip((boards[0], boards[-1]), (-1, 1), terminals):
            if abs(-sign*(edge(p, 0, sign)-terminal)-DECK_GAP/2) > EPS:
                bad[p.id] = None
    yield ('boardwalk_deck_gaps', bool(boards and caps) and not bad,
           'Deck boards maintain 6 mm joints and 3 mm end setbacks.',
           'Deck boards or their end supports are missing, or deck spacing is incorrect.', list(bad))
    # Crosshead centerlines define the bay cuts independently of build metadata.
    stations = sorted({cap.position[0] for cap in caps})
    modules = [(a, b, (b-a)/_board_count(b-a)-DECK_GAP)
               for a, b in zip(stations, stations[1:])]
    off_module = [p.id for p in boards if not any(
        edge(p, 0, -1) >= a+DECK_GAP/2-EPS
        and edge(p, 0, 1) <= b-DECK_GAP/2+EPS
        and abs(p.dimensions[0]-width) <= EPS for a, b, width in modules)]
    yield ('boardwalk_board_module', not off_module,
           'Deck boards use equal-width cuts within each crosshead bay.',
           'A deck board does not match its bay cut module.', off_module)
    bad = [p.id for p in roles['stringer'] if p.dimensions[0] > MAX_BAY+EPS]
    bad += [p.id for p in roles['board']
            if (p.dimensions[0] > MAX_BOARD+EPS or p.dimensions[2] > 3.6+EPS
                or abs(p.dimensions[1]-BOARD_THICKNESS) > EPS)]
    yield ('boardwalk_stock', not bad, 'Deck stock fits its module limits.',
           'Deck stock does not match its module limits or 45 mm board thickness.', bad)
