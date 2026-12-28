"""Medieval manorial dovecote with a masonry nesting lining and tiled roof."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('dovecote', '1.0.0', 'Medieval Manorial Dovecote Architect')
PRODUCT = STYLE = 'medieval-manorial-dovecote'
SIZE = dict(width=(4, 6), height=(5, 8), depth=(4, 7))
VARIANTS = ('limestone-and-clay', 'sandstone-and-slate')
RHYTHMS = ('aligned', 'staggered')
KINDS = dict(floor='wall', shell='wall', shelf='wall', divider='wall', landing='wall',
             gable='wall', plate='beam', rafter='beam', tile='roof', ridge='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Medieval gabled dovecote with recessed nesting tiers and high flight holes.',
                       (4.8, 6.2, 5), VARIANTS, KINDS, size=SIZE,
                       lines={'nest-rhythm': RHYTHMS})}
WALL = .34
NEST = .34
FLOOR = .18


class Dovecote(Composer):
    module = sys.modules[__name__]
    SIZE = (4, 8)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        x, z = self.w/2-.18, self.d/2-.18
        pitch = .61*self.vary('roof-pitch', .09)
        eave = self.h-.08-pitch*self.w/2
        wall_top = eave+pitch*.18-.20
        rows = int((wall_top-.58)/.43)
        return x, z, pitch, eave, wall_top, rows

    def nesting(self):
        x, z, _, _, _, rows = self.layout()
        stagger = verse(self.request)['nest-rhythm'] == RHYTHMS[1]
        for face, span in [('left', z-WALL), ('right', z-WALL), ('back', x-WALL-NEST)]:
            count = ceil(2*span/.49)
            for row in range(rows):
                yield face, row, _bond(-span, span, count, stagger and row%2 != 0)

    def substance(self, role, kind):
        if kind == 'beam':
            return 'oak'
        warm = self.variant == VARIANTS[1]
        if kind == 'roof':
            return 'slate' if warm else 'terracotta'
        return 'sandstone' if warm else 'limestone'

    def compose(self):
        x, z, pitch, eave, wall_top, rows = self.layout()
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (192, 152, 113, 255) if warm else (211, 203, 183, 255))
        roof = (65, 72, 82, 255) if warm else (160, 75, 48, 255)
        self.PALETTE.update(tile=roof, ridge=roof, plate=(95, 70, 45, 255), rafter=(95, 70, 45, 255))
        self.ashlar('floor', (0, FLOOR/2, 0), (2*x, FLOOR, 2*z))
        sill = wall_top-.66
        self.shell('shell', -x, x, -z, z, FLOOR, wall_top, WALL, faces='blr')

        def front(l, r, lo, hi):
            self.ashlar('shell', ((l+r)/2, (lo+hi)/2, -z+WALL/2),
                        (r-l, hi-lo, WALL), axis='x', face='front')

        door_head = FLOOR+1.78
        for side in (-1, 1):
            front(*sorted((side*.46, side*x)), FLOOR, door_head)
        # A single bearing stone bridges each group of openings: no unsupported joints.
        for lo, width, thickness in [(door_head, .65, .13), (sill+.22, .59, .14)]:
            for side in (-1, 1):
                front(*sorted((side*width, side*x)), lo, lo+thickness)
            self.member('shell', -width, width, lo, lo+thickness, -z, -z+WALL,
                        unit='lintel', face='front')
        front(-x, x, door_head+.13, sill)
        for l, r in [(-x, -.415), (-.225, -.095), (.095, .225), (.415, x)]:
            front(l, r, sill, sill+.22)
        front(-x, x, sill+.36, wall_top)
        self.member('landing', -.68, .68, sill-.09, sill, -z-.16, -z+WALL)

        for face, row, cells in self.nesting():
            y = .46+row*.43
            if face == 'back':
                a, b = z-WALL-NEST, z-WALL
            elif face == 'left':
                a, b = -x+WALL, -x+WALL+NEST
            else:
                a, b = x-WALL-NEST, x-WALL

            def lining(role, l, r, lo, hi, **tags):
                bounds = (l, r, lo, hi, a, b) if face == 'back' else (a, b, lo, hi, l, r)
                self.member(role, *bounds, face=face, tier=row, **tags)

            for i, (l, r) in enumerate(cells):
                lining('shelf', l, r, y, y+.09, cell=i)
                lining('divider', l, l+.085, FLOOR if row == 0 else y-.34, y, cell=i)
            lining('divider', cells[-1][1]-.085, cells[-1][1], FLOOR if row == 0 else y-.34, y,
                   cell=len(cells))
            if row == rows-1:
                # Cap the final row rather than leaving it open to the roof space.
                for i, (l, r) in enumerate(cells):
                    lining('divider', l, l+.085, y+.09, y+.43, cell=i, cap=True)
                    lining('shelf', l, r, y+.43, y+.52, cell=i, cap=True)
                lining('divider', cells[-1][1]-.085, cells[-1][1], y+.09, y+.43,
                       cell=len(cells), cap=True)

        def profile(role, points, a, b, **tags):
            self.mesh(role, oriented_profile(points, b-a, 'x', 0, (a+b)/2), **tags)

        def roof_y(u):
            return eave+pitch*(self.w/2-abs(u))

        courses = ceil(pitch*x/.25)
        for a, b in [(-z, -z+WALL), (z-WALL, z)]:
            for i in range(courses):
                outer, inner = x*(1-i/courses), x*(1-(i+1)/courses)
                lo, hi = roof_y(outer)-.20, roof_y(inner)-.20
                for side in (-1, 1):
                    profile('gable', [(side*inner, lo), (side*outer, lo), (side*inner, hi)], a, b)
                if inner > 0:
                    for l, r in _bond(-inner, inner, ceil(2*inner/.62), bool(i%2)):
                        self.member('gable', l, r, lo, hi, a, b)

        half = self.w/2
        frames = ceil(2*z/self.vary('frame-spacing', .08))
        strips = ceil(half/.31)
        for side in (-1, 1):
            l, r = sorted((side*x, side*(x-WALL)))
            profile('plate', [(l, wall_top), (r, wall_top), (r, roof_y(r)-.13), (l, roof_y(l)-.13)],
                    -z+WALL, z-WALL)
            l, r = sorted((0, side*half))
            for i in range(frames+1):
                t = -z+.08+(2*z-.16)*i/frames
                profile('rafter', [(l, roof_y(l)-.20), (r, roof_y(r)-.20),
                                   (r, roof_y(r)-.05), (l, roof_y(l)-.05)], t-.06, t+.06)
            for i in range(strips):
                l, r = sorted((side*half*i/strips, side*half*(i+1)/strips))
                for a, b in _bond(-self.d/2, self.d/2, ceil(self.d/.40), bool(i%2)):
                    profile('tile', [(l, roof_y(l)-.05), (r, roof_y(r)-.05),
                                     (r, roof_y(r)), (l, roof_y(l))], a, b)
        for a, b in _bond(-self.d/2, self.d/2, ceil(self.d/.45), False):
            profile('ridge', [(-.13, roof_y(.13)), (0, self.h), (.13, roof_y(.13)), (0, self.h-.08)], a, b)
        return self.document(dict(nesting_tiers=rows, flight_holes=3, roof_pitch=pitch))


def build_document(request):
    return Dovecote(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'sandstone', 'terracotta', 'slate', 'oak'}


def rule_checks(document, form):
    model = Dovecote(document.request)
    _, z, _, _, top, rows = model.layout()
    expected = Counter()
    for face, row, cells in model.nesting():
        for cap in ([False, True] if row == rows-1 else [False]):
            for role, count in [('shelf', len(cells)), ('divider', len(cells)+1)]:
                expected.update((role, face, row, i, cap) for i in range(count))
    lining = [p for p in document.placements if p.role in ('shelf', 'divider')]
    actual = Counter((p.role, p.parameters.get('face'), p.parameters.get('tier'),
                      p.parameters.get('cell'), p.parameters.get('cap', False)) for p in lining)
    yield ('dovecote_lining', actual == expected, 'Each nesting tier has its ledges and partitions.',
           'A lining member is missing or duplicated.', [p.id for p in lining])
    openings = [(0, .46, FLOOR, FLOOR+1.78)] + [(a, .095, top-.66, top-.44) for a in (-.32, 0, .32)]
    blocked = []
    for p in document.placements:
        (x, y, t), (w, h, d) = p.position, p.dimensions
        if t+d/2 <= -z+2e-6 or t-d/2 >= -z+WALL-2e-6:
            continue
        if any(abs(x-a)<w/2+r-2e-6 and y+h/2>lo+2e-6 and y-h/2<hi-2e-6 for a,r,lo,hi in openings):
            blocked.append(p.id)
    yield ('dovecote_access', not blocked, 'Keeper door and flight holes are clear.',
           'A member blocks a door or flight hole.', blocked)
