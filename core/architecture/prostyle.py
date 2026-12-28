"""Roman frontal podium temple: axial stair, free portico and enclosed cella."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .masonry import MAX_COURSE
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('prostyle', '1.0.0', 'Roman Prostyle Temple Architect')
PRODUCT = STYLE = 'roman-prostyle-temple'
SIZE = dict(width=(6.4, 10.8), height=(5.6, 8.4), depth=(8, 14))
VARIANTS = ('travertine-and-clay', 'marble-and-clay')
FRONTS = ('tetrastyle', 'hexastyle')
KINDS = dict(podium='wall', stair='stair', cella='wall', lintel='beam', base='column',
             shaft='column', capital='column', architrave='beam', pediment='wall',
             plate='beam', rafter='beam', tile='roof', ridge='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Roman podium temple with a frontal column order, pediment and enclosed cella.',
                       (8, 6.8, 10), VARIANTS, KINDS, size=SIZE, lines={'front-order': FRONTS})}


class Prostyle(Composer):
    module = sys.modules[__name__]
    SIZE = (5.6, 14)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        half = self.w/2 - .32
        front, back = -self.d/2 + 1.58, self.d/2 - .26
        pitch = .32 * self.vary('roof-slope', .12)
        eave = self.h - .09 - pitch*half
        head = eave - .52
        count = 4 if verse(self.request)['front-order'] == FRONTS[0] else 6
        span = half - .67
        inner = max(1.04, span/3+.06)
        positive = [inner, span] if count == 4 else [inner, (inner+span)/2, span]
        columns = [-x for x in reversed(positive)] + positive
        return half, front, back, pitch, eave, head, columns

    def substance(self, role, kind):
        if role in ('tile', 'ridge'):
            return 'terracotta'
        if role in ('rafter', 'plate'):
            return 'oak'
        return 'marble' if self.variant == VARIANTS[1] and role not in ('podium', 'stair') else 'travertine'

    def compose(self):
        half, front, back, pitch, eave, head, columns = self.layout()
        self.PALETTE = dict.fromkeys(KINDS, (213, 195, 159, 255))
        if self.variant == VARIANTS[1]:
            self.PALETTE.update(dict.fromkeys(('cella', 'lintel', 'base', 'shaft', 'capital', 'architrave', 'pediment'),
                                              (235, 228, 217, 255)))
        self.PALETTE.update(plate=(104, 74, 50, 255), rafter=(104, 74, 50, 255), tile=(158, 77, 52, 255), ridge=(179, 88, 56, 255))
        deck = .90
        start, end = -self.d/2, self.d/2
        landing = front - .25
        self.ashlar('podium', (0, deck/2, (landing+end)/2), (self.w, deck, end-landing))
        stair_half = min(half-.46, 1.65)
        for i in range(5):
            z = start + i*(landing-start)/5
            self.ashlar('stair', (0, (i+.5)*deck/5, (z+landing)/2),
                        (2*stair_half, deck/5, landing-z), step=i)

        # The side and rear walls enclose a single room; the portico is front-only.
        cella_front = front + min(2.65, .36*(back-front))
        wall_half = half-.37
        wall_top = eave-.22
        self.shell('cella', -wall_half, wall_half, cella_front, back-.17, deck, wall_top, .34, faces='blr')
        door, door_top = .70, deck+2.04
        bearing, lintel_top = door+.20, door_top+.19

        def front_wall(a, b, y0, y1):
            self.ashlar('cella', ((a+b)/2, (y0+y1)/2, cella_front+.17),
                        (b-a, y1-y0, .34), axis='x', face='front')

        for side in (-1, 1):
            front_wall(*sorted((side*door, side*wall_half)), deck, door_top)
            front_wall(*sorted((side*bearing, side*wall_half)), door_top, lintel_top)
        self.member('lintel', -bearing, bearing, door_top, lintel_top, cella_front, cella_front+.34)
        front_wall(-wall_half, wall_half, lintel_top, wall_top)

        col_z = front+.28
        radius = .21 if len(columns) == 6 else .25
        for i, x in enumerate(columns):
            self.member('base', x-radius-.08, x+radius+.08, deck, deck+.17,
                        col_z-radius-.08, col_z+radius+.08, column=i)
            self.lathe('shaft', x, col_z, [(deck+.17, radius), (head-.20, .79*radius)],
                       sides=24, column=i)
            self.member('capital', x-radius-.04, x+radius+.04, head-.20, head,
                        col_z-radius-.04, col_z+radius+.04, column=i)
        # Beam joints sit over capitals, not over the open intercolumniation.
        marks = [-half+.12, *columns, half-.12]
        for a, b in zip(marks, marks[1:]):
            self.member('architrave', a, b, head, wall_top, col_z-.26, col_z+.26)

        def profile(role, points, a, b, **tags):
            self.mesh(role, oriented_profile(points, b-a, 'x', 0, (a+b)/2), **tags)

        # Gable faces are coursed stone panels, with fitted sloping end blocks.
        for face, z in (('front', col_z), ('back', back-.34)):
            # The rear cella wall supports its own gable; no free rear colonnade.
            span = half-.12 if face == 'front' else wall_half
            base = eave + pitch*(half-span) - .215
            for a, b in _bond(-span, span, ceil(2*span/.70), False):
                self.member('pediment', a, b, wall_top, base, z-.17, z+.17, face=face, course=-1)
            rise = pitch*span
            courses = ceil(rise/.23)
            for i in range(courses):
                y0, y1 = base+rise*i/courses, base+rise*(i+1)/courses
                outer, inner = span*(courses-i)/courses, span*(courses-i-1)/courses
                for side in (-1, 1):
                    edge = [(inner, y0), (outer, y0), (inner, y1)]
                    profile('pediment', [(side*x, y) for x, y in edge], z-.17, z+.17, face=face, course=i)
                if inner:
                    for a, b in _bond(-inner, inner, ceil(2*inner/.70), bool(i%2)):
                        self.member('pediment', a, b, y0, y1, z-.17, z+.17, face=face, course=i)

        def slope(role, l, r, a, b, drop, thick):
            u, v = (eave + pitch*(half-abs(x)) - drop for x in (l, r))
            profile(role, [(l, u-thick), (r, v-thick), (r, v), (l, u)], a, b)

        for side in (-1, 1):
            l, r = sorted((side*wall_half, side*(wall_half-.34)))
            y0, y1 = (eave + pitch*(half-abs(x)) - .215 for x in (l, r))
            profile('plate', [(l, wall_top), (r, wall_top), (r, y1), (l, y0)], col_z+.17, back-.51)

        frames = ceil((back-front-.56)/self.vary('frame-spacing', .12))
        strips = ceil(half/.30)
        for side in (-1, 1):
            l, r = sorted((0, side*half))
            for i in range(frames+1):
                z = col_z + (back-.28-col_z)*i/frames
                slope('rafter', l, r, z-.065, z+.065, .065, .15)
            for i in range(strips):
                l, r = sorted((side*half*i/strips, side*half*(i+1)/strips))
                for a, b in _bond(front, back, ceil((back-front)/.46), bool(i%2)):
                    slope('tile', l, r, a, b, 0, .065)
        crown = self.h-.09
        for a, b in _bond(front, back, ceil((back-front)/.46), False):
            profile('ridge', [(-.14, crown-.14*pitch), (0, crown+.09),
                              (.14, crown-.14*pitch), (0, crown)], a, b)
        return self.document(dict(columns=len(columns), roof_pitch=pitch, rafter_frames=frames+1))


def substances_for(form):
    return {'travertine', 'marble', 'oak', 'terracotta'}


def build_document(request):
    return Prostyle(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, front, back, _, _, head, columns = Prostyle(document.request).layout()
    courses = ceil((head-.20-1.07)/MAX_COURSE - 1e-9)
    shafts = [p for p in document.placements if p.role == 'shaft']
    actual = Counter((p.parameters.get('column'), p.parameters.get('course')) for p in shafts)
    expected = Counter((i, j) for i in range(len(columns)) for j in range(courses))
    yield ('prostyle_order', actual == expected, 'Every column has its fitted drum stack.',
           'A shaft course is missing or duplicated.', [p.id for p in shafts])
    cella_front = front + min(2.65, .36*(back-front))
    blockers = [p.id for p in document.placements if
                abs(p.position[0])-p.dimensions[0]/2 < .70-1e-7
                and p.position[1]-p.dimensions[1]/2 < 2.94-1e-7
                and p.position[1]+p.dimensions[1]/2 > .90+1e-7
                and p.position[2]+p.dimensions[2]/2 > front-1e-7
                and p.position[2]-p.dimensions[2]/2 < cella_front+.60]
    yield ('prostyle_axis', not blockers, 'The central approach and cella doorway are open.',
           'A member blocks the axial entry.', blockers)
