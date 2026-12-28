"""Roman funerary chamber, shown as an open-front, roofless cutaway."""
import math
import sys
from collections import Counter

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('columbarium', '1.0.0', 'Roman Columbarium Architect')
PRODUCT = STYLE = 'roman-brick-columbarium'
SIZE = {'width': (4, 9), 'height': (2.6, 5.2), 'depth': (4, 12)}
VARIANTS = ('red-brick-and-limestone', 'buff-brick-and-plaster')
KINDS = dict(paving='floor', backing='wall', jamb='wall', sill='wall', lining='wall',
             voussoir='wall', infill='wall', coping='wall')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
FORMS = {PRODUCT: form(PRODUCT, 'Cutaway Roman funerary chamber with ranks of blind urn niches.',
                       (5.4, 3.4, 7.2), VARIANTS, KINDS, lines={}, size=SIZE)}
WALL = .62
RECESS = .34
BASE = .20
HALF = .24
RING = .09
SEGMENTS = 7
CAP = .18


class Columbarium(Composer):
    module = sys.modules[__name__]
    SIZE = (2.6, 12)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        x, z = self.w/2, self.d/2
        pitch = 1.08*self.vary('niche-spacing', .10)
        rows = math.floor((self.h-CAP-BASE)/self.vary('row-spacing', .07)/.96)
        rise = (self.h-CAP-BASE)/rows
        walls = [('x', -x+WALL, x-WALL, z-WALL, 1),
                 ('z', -z, z, -x+WALL, -1), ('z', -z, z, x-WALL, 1)]
        for axis, a, b, face, side in walls:
            bays = max(1, math.floor((b-a)/pitch))
            step = (b-a)/bays
            offset = step*(self.vary(f'bay-rhythm-{axis}-{side}', .08)-1)
            marks = [a] + [a+i*step + (-1)**i*offset for i in range(1, bays)] + [b]
            for lo, hi in zip(marks, marks[1:]):
                yield axis, lo, hi, face, side, rise, rows

    def substance(self, role, kind):
        if role == 'lining':
            return 'lime-plaster' if self.variant == VARIANTS[1] else 'limestone'
        return 'limestone' if role in ('sill', 'coping', 'paving') else DEFAULT_SUBSTANCE

    def compose(self):
        walls = list(self.layout())
        buff = self.variant == VARIANTS[1]
        brick = (188, 151, 106, 255) if buff else (157, 83, 61, 255)
        self.PALETTE = dict.fromkeys(KINDS, brick)
        self.PALETTE.update(paving=(163, 150, 128, 255), sill=(204, 187, 154, 255),
                            coping=(204, 187, 154, 255),
                            lining=(211, 190, 157, 255) if buff else (179, 161, 135, 255),
                            voussoir=(197, 160, 116, 255) if buff else (182, 104, 71, 255))
        self.slab('paving', -self.w/2, self.w/2, -self.d/2, self.d/2, 0, BASE, module=.72)
        for bay, (axis, a, b, face, side, rise, rows) in enumerate(walls):
            mid = (a+b)/2
            inner, outer = face+side*RECESS, face+side*WALL

            def box(role, l, r, y0, y1, c, d, **params):
                c, d = sorted((c, d))
                plan = (l, r, c, d) if axis == 'x' else (c, d, l, r)
                self.member(role, *plan[:2], y0, y1, *plan[2:], **params)

            def courses(role, l, r, y0, y1, c, d, **params):
                for j, (yl, yh) in enumerate(_bond(y0, y1, math.ceil((y1-y0)/.18), False)):
                    for u, v in _bond(l, r, math.ceil((r-l)/.38), j % 2):
                        box(role, u, v, yl, yh, c, d, construction='coursed-masonry', **params)

            for row in range(rows):
                key = dict(bay=bay, row=row)
                low = BASE+row*rise
                high = low+rise
                sill = low+.18
                spring = sill+.23
                radius = HALF+RING
                liner_back = inner+side*.018
                courses('backing', a, b, low, high, liner_back, outer)
                box('lining', mid-HALF, mid+HALF, sill, spring+HALF, inner, liner_back, **key)
                courses('infill', a, b, low, sill-.07, face, inner)
                for l, r in ((a, mid-HALF), (mid+HALF, b)):
                    courses('jamb', l, r, sill-.07, spring, face, inner)
                box('sill', mid-HALF, mid+HALF, sill-.07, sill, face, inner, **key)
                for l, r in ((a, mid-radius), (mid+radius, b)):
                    courses('infill', l, r, spring, high, face, inner)

                def profile(role, polygon, **params):
                    self.mesh(role, oriented_profile(polygon, RECESS, axis, mid, (face+inner)/2), **params)

                for j in range(SEGMENTS):
                    angles = [math.pi*(j+k/2)/SEGMENTS for k in range(3)]
                    rim = [(radius*math.cos(t), spring+radius*math.sin(t)) for t in angles]
                    intrados = [(HALF*math.cos(t), spring+HALF*math.sin(t)) for t in reversed(angles)]
                    profile('voussoir', rim+intrados, segment=j, keystone=j == SEGMENTS//2, **key)
                    # Level the crown with individual blocks cut to the same chords as the ring.
                    for (r, yr), (l, yl) in zip(rim, rim[1:]):
                        count = math.ceil((high-min(yl, yr))/.18)
                        for k in range(count):
                            ll, lh = (yl+(high-yl)*f/count for f in (k, k+1))
                            rl, rh = (yr+(high-yr)*f/count for f in (k, k+1))
                            profile('infill', [(l,ll), (r,rl), (r,rh), (l,lh)])
            box('coping', a, b, self.h-CAP, self.h, face, outer)
        return self.document({'niche_bays': len(walls), 'niche_rows': walls[0][-1],
                              'niches': sum(w[-1] for w in walls), 'cutaway': True})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, 'limestone', 'lime-plaster'}


def build_document(request):
    return Columbarium(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    c = Columbarium(document.request)
    walls = list(c.layout())
    expected = Counter((i, r, j) for i, w in enumerate(walls) for r in range(w[-1])
                       for j in range(SEGMENTS))
    arches = [p for p in document.placements if p.role == 'voussoir']
    actual = Counter(tuple(p.parameters.get(k) for k in ('bay', 'row', 'segment')) for p in arches)
    yield ('columbarium_arches', actual == expected, 'Each niche has a complete brick ring.',
           'A niche ring has missing or duplicate bricks.', [p.id for p in arches])

    liners = [p for p in document.placements if p.role == 'lining']
    backed = Counter((p.parameters.get('bay'), p.parameters.get('row')) for p in liners)
    yield ('columbarium_liners', backed == Counter((i, r) for i, w in enumerate(walls) for r in range(w[-1])),
           'Each niche has a back panel.', 'A niche back panel is missing or duplicated.', [p.id for p in liners])

    def intersects(p, lo, hi):
        return all(v+s/2 > a+1e-6 and v-s/2 < b-1e-6
                   for v, s, a, b in zip(p.position, p.dimensions, lo, hi))

    # Probe the rectangular throat below the arch, and the chamber aisle.
    blocked = {p.id for p in document.placements if intersects(
        p, (-c.w/2+WALL, BASE, -c.d/2), (c.w/2-WALL, c.h, c.d/2-WALL))}
    for axis, a, b, face, side, rise, rows in walls:
        mid = (a+b)/2
        near, far = sorted((face, face+side*RECESS))
        for r in range(rows):
            y = BASE+r*rise+.18
            lo = (mid-HALF, y, near) if axis == 'x' else (near, y, mid-HALF)
            hi = (mid+HALF, y+.23, far) if axis == 'x' else (far, y+.23, mid+HALF)
            blocked.update(p.id for p in document.placements if intersects(p, lo, hi))
    yield ('columbarium_clear_recesses', not blocked, 'Niche mouths and chamber remain open.',
           'A member blocks the chamber or a niche mouth.', sorted(blocked))
