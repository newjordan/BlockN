"""Gallarus-inspired Irish dry-stone oratory with a corbelled boat profile."""
from math import ceil
import sys

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('oratory', '1.0.0', 'Irish Dry-Stone Oratory Architect')
PRODUCT = STYLE = 'irish-corbelled-oratory'
SIZE = dict(width=(3.6, 5.8), height=(3.6, 5.8), depth=(5., 9.))
PROFILES = ('straight-batter', 'boat-batter')
VARIANTS = ('grey-sandstone', 'warm-sandstone')
KINDS = dict(paving='floor', sidewall='wall', gable='wall', lintel='wall', corbel='roof', ridge='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Irish dry-stone oratory with opposed corbel beds and a small east light.',
                       (4.5, 4.4, 6.5), VARIANTS, KINDS, size=SIZE,
                       lines={'roof-profile': PROFILES})}
FLOOR, DOOR_HEAD, SPRING, CAP = .12, 1.88, 2.12, .16
WALL, END, RIDGE = .49, .54, .26
LIGHT_SILL, LIGHT_HEAD = 1.30, 1.62


class Oratory(Composer):
    module = sys.modules[__name__]
    SIZE = (3.6, 9.)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        span = self.w/2-RIDGE
        rise = self.h-CAP-SPRING
        curved = verse(self.request)['roof-profile'] == PROFILES[1]
        count = ceil(max(span/.14*(1.35 if curved else 1), rise/.21))
        beds = [(RIDGE+span*(1-i/count+(.35 if curved else 0)*(i/count)*(1-i/count)),
                 SPRING+rise*i/count) for i in range(count+1)]
        return beds, .46*self.vary('door-width', .11)

    def substance(self, role, kind):
        return 'sandstone'

    def lengths(self, a, b, row):
        return _bond(a, b, ceil((b-a)/.72), row % 2)

    def compose(self):
        beds, door = self.layout()
        x, z = self.w/2, self.d/2
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (159, 133, 106, 255) if warm else (124, 133, 131, 255))
        self.PALETTE.update(lintel=(190, 163, 131, 255) if warm else (167, 174, 169, 255))
        self.slab('paving', -x, x, -z, z, 0, FLOOR, module=.79)

        def ashlar(role, a, b, lo, hi, c, d, axis):
            self.ashlar(role, ((a+b)/2, (lo+hi)/2, (c+d)/2), (b-a, hi-lo, d-c), axis=axis)

        for a, b in ((-x, -x+WALL), (x-WALL, x)):
            ashlar('sidewall', a, b, FLOOR, SPRING, -z, z, 'z')
        for front, gap, sill, head in ((True, door, FLOOR, DOOR_HEAD),
                                       (False, .14, LIGHT_SILL, LIGHT_HEAD)):
            a, b = (-z, -z+END) if front else (z-END, z)
            bearing = gap+.15
            for c, d in ((-x+WALL, -bearing), (bearing, x-WALL)):
                ashlar('gable', c, d, FLOOR, SPRING, a, b, 'x')
            if sill > FLOOR:
                ashlar('gable', -bearing, bearing, FLOOR, sill, a, b, 'x')
            for c, d in ((-bearing, -gap), (gap, bearing)):
                ashlar('gable', c, d, sill, head, a, b, 'x')
            self.member('lintel', -bearing, bearing, head, head+.17, a, b)
            if head+.17 < SPRING:
                ashlar('gable', -bearing, bearing, head+.17, SPRING, a, b, 'x')

        for row, ((outer, lo), (_, hi)) in enumerate(zip(beds, beds[1:])):
            inner = max(.06, outer-WALL)
            for side in (-1, 1):
                a, b = sorted((side*outer, side*inner))
                for index, (c, d) in enumerate(self.lengths(-z, z, row)):
                    self.member('corbel', a, b, lo, hi, c, d, side=side, bed=row, piece=index)
            for c, d in ((-z, -z+END), (z-END, z)):
                for a, b in self.lengths(-inner, inner, row):
                    self.member('gable', a, b, lo, hi, c, d)
        for piece, (a, b) in enumerate(self.lengths(-z, z, len(beds)-1)):
            self.member('ridge', -RIDGE, RIDGE, self.h-CAP, self.h, a, b,
                        side=0, bed=len(beds)-1, piece=piece)
        return self.document(dict(corbel_beds=len(beds)-1, doorway_width=2*door))


def build_document(request):
    return Oratory(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'sandstone'}


def rule_checks(document, form):
    model = Oratory(document.request)
    beds, door = model.layout()
    z = model.d/2
    expected = {}
    for row, ((outer, lo), (_, hi)) in enumerate(zip(beds, beds[1:])):
        inner = max(.06, outer-WALL)
        for piece, (a, b) in enumerate(model.lengths(-z, z, row)):
            for side in (-1, 1):
                expected[side, row, piece] = ((side*(inner+outer)/2, (lo+hi)/2, (a+b)/2),
                                               (outer-inner, hi-lo, b-a))
    for piece, (a, b) in enumerate(model.lengths(-z, z, len(beds)-1)):
        expected[0, len(beds)-1, piece] = ((0, model.h-CAP/2, (a+b)/2), (2*RIDGE, CAP, b-a))
    blocks = [p for p in document.placements if p.role in ('corbel', 'ridge')]
    seen, misplaced = set(), []
    for p in blocks:
        key = tuple(p.parameters.get(k) for k in ('side', 'bed', 'piece'))
        target = expected.get(key)
        if key in seen or target is None or any(abs(a-b) > 1e-5 for a, b in zip(
                (*p.position, *p.dimensions), (*target[0], *target[1]))):
            misplaced.append(p.id)
        seen.add(key)
    yield ('complete_corbel_bond', seen == set(expected) and not misplaced,
           'Both corbel slopes and the ridge are complete.', 'A roof stone is missing, repeated or displaced.',
           misplaced)
    for name, lo, hi in (
        ('west_door', (-door, FLOOR, -z), (door, DOOR_HEAD, -z+END)),
        ('east_light', (-.14, LIGHT_SILL, z-END), (.14, LIGHT_HEAD, z)),
    ):
        blocked = [p.id for p in document.placements if all(
            c+s/2 > a+1e-6 and c-s/2 < b-1e-6
            for c,s,a,b in zip(p.position, p.dimensions, lo, hi))]
        yield (name, not blocked, 'The opening is clear.', 'A member obstructs the opening.', blocked)
