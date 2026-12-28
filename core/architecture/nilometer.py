"""Open section of a Nile flood gauge with a stepped approach and inlet sill."""
from collections import Counter
import math
import sys

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('nilometer', '1.0.0', 'Egyptian Stepped Nilometer Architect')
PRODUCT = STYLE = 'egyptian-stepped-nilometer'
SIZE = {'width': (4.5, 8), 'height': (3, 5.5), 'depth': (13, 23)}
VARIANTS = ('limestone-and-red-granite', 'sandstone-and-grey-granite')
KINDS = dict(paving='floor', retaining='wall', tread='floor', backing='wall',
             lintel='beam', gauge='wall', graduation='wall')
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = dict(gauge='granite', graduation='basalt')
FORMS = {PRODUCT: form(PRODUCT, 'Stepped Nile flood gauge with an open basin and low river inlets.',
                       (6, 4, 16), VARIANTS, KINDS, lines={}, size=SIZE)}
DATUM = .22
WALL = .48
INLET_HEIGHT = .68


class Nilometer(Composer):
    module = sys.modules[__name__]
    SIZE = (3, 23)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        # Uniform human-scale risers; extra length becomes landings, not larger steps.
        count = math.ceil((self.h - DATUM) / (.173 * self.vary('riser-target', .06)))
        rise = (self.h - DATUM) / count
        run = .28 * self.vary('going', .05)
        return count, rise, run, -self.d / 2 + .95

    def substance(self, role, kind):
        if role not in SUBSTANCES and self.variant == VARIANTS[1]:
            return 'sandstone'
        return super().substance(role, kind)

    def compose(self):
        count, rise, run, start = self.layout()
        x, z = self.w / 2, self.d / 2
        inside = x - WALL
        warm = self.variant == VARIANTS[1]
        stone = (186, 147, 103, 255) if warm else (197, 188, 158, 255)
        self.PALETTE = dict(wall=stone, floor=stone, beam=stone,
                            backing=(148, 130, 107, 255),
                            gauge=(123, 121, 118, 255) if warm else (154, 105, 96, 255),
                            graduation=(53, 48, 45, 255))

        def masonry(role, a, b, bottom, top, c, d, *, along_x=False):
            length = b-a if along_x else d-c
            for row, (lo, hi) in enumerate(_bond(bottom, top, math.ceil((top-bottom)/.33), False)):
                for left, right in _bond(a if along_x else c, b if along_x else d,
                                         math.ceil(length/.84), row % 2):
                    bounds = (left, right, lo, hi, c, d) if along_x else (a, b, lo, hi, left, right)
                    self.member(role, *bounds, construction='ashlar')

        for a, b in _bond(-x, x, math.ceil(self.w/.86), False):
            for c, d in _bond(-z, z, math.ceil(self.d/.88), False):
                self.member('paving', a, b, 0, DATUM, c, d, construction='ashlar')
        for a, b in ((-x, -inside), (inside, x)):
            masonry('retaining', a, b, DATUM, self.h, -z, z)

        for i in range(count):
            y = self.h-i*rise
            a, b = (start+(i-1)*run if i else -z), start+i*run
            masonry('backing', -inside, inside, DATUM, y-.10, a, b, along_x=True)
            for j, (l, r) in enumerate(_bond(-inside, inside, math.ceil(2*inside/.95), i%2)):
                self.member('tread', l, r, y-.10, y, a, b, step=i, stone=j, construction='ashlar')

        sill_top = DATUM + INLET_HEIGHT
        cursor = -inside
        for lane, center in enumerate(self.inlets()):
            left, right = center-.24, center+.24
            masonry('retaining', cursor, left, DATUM, sill_top+.20, z-WALL, z, along_x=True)
            self.member('lintel', left, right, sill_top, sill_top+.20, z-WALL, z, lane=lane)
            cursor = right
        masonry('retaining', cursor, inside, DATUM, sill_top+.20, z-WALL, z, along_x=True)
        masonry('retaining', -inside, inside, sill_top+.20, self.h, z-WALL, z, along_x=True)

        # The staff faces the stair, on a plinth clear of all inlet lanes.
        gauge_z = z-1.40
        self.member('gauge', -.35, .35, DATUM, DATUM+.18, gauge_z-.35, gauge_z+.35)
        staff_top = self.h-.15
        for a, b in _bond(DATUM+.18, staff_top, math.ceil((staff_top-DATUM-.18)/.33), False):
            self.member('gauge', -.19, .19, a, b, gauge_z-.19, gauge_z+.19, construction='ashlar')
        for mark in range(1, int((self.h-.15-DATUM)/.25)+1):
            y = DATUM+.25*mark
            self.member('graduation', -.156, .156 if mark%4 == 0 else .015,
                        y-.009, y, gauge_z-.197, gauge_z-.19, mark=mark)
        return self.document({'steps': count-1, 'riser_height': rise, 'tread_going': run,
                              'inlet_count': len(self.inlets()), 'gauge_datum': DATUM})

    def inlets(self):
        return (-self.w*.23, self.w*.23)


def substances_for(form):
    return {DEFAULT_SUBSTANCE, 'sandstone', *SUBSTANCES.values()}


def build_document(request):
    return Nilometer(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    well = Nilometer(document.request)
    count, rise, run, start = well.layout()
    inside = well.w/2-WALL
    treads = [p for p in document.placements if p.role == 'tread']
    expected = Counter((i,j) for i in range(count) for j in range(math.ceil(2*inside/.95)+i%2))
    actual = Counter((p.parameters.get('step'), p.parameters.get('stone')) for p in treads)
    yield ('nilometer_stair', actual == expected, 'All stair courses are complete.',
           'A stair stone is missing or duplicated.', [p.id for p in treads])

    def intrusions(lo, hi):
        return [p.id for p in document.placements if all(
            c+s/2 > a+1e-6 and c-s/2 < b-1e-6
            for c,s,a,b in zip(p.position, p.dimensions, lo, hi))]

    z = well.d/2
    blocked = [p for center in well.inlets() for p in intrusions(
        (center-.24,DATUM,z-WALL-.32), (center+.24,DATUM+INLET_HEIGHT,z))]
    yield ('nilometer_inlets', not blocked, 'Both low water inlets are open.',
           'A member blocks a water inlet.', blocked)

    blocked = []
    for i in range(count):
        y = well.h-i*rise
        a, b = (start+(i-1)*run if i else -z), start+i*run
        blocked.extend(intrusions((-.58,y,a), (.58,y+1.85,b)))
    blocked.extend(intrusions((-.58,DATUM,start+(count-1)*run), (.58,DATUM+1.85,z-1.85)))
    yield ('nilometer_approach', not blocked, 'The stair and basin approach are clear.',
           'A member blocks the stair or basin approach.', blocked)
