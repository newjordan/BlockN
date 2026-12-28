"""Roman bath pool with a full-width masonry stair and an open swimming basin."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('natatio', '1.0.0', 'Roman Stepped Bath Pool Architect')
PRODUCT = STYLE = 'roman-stepped-bath-pool'
SIZE = {'width': (4.5, 8), 'height': (1.2, 2.1), 'depth': (7, 16)}
VARIANTS = ('brick-and-marble', 'limestone-and-terracotta')
KINDS = dict(foundation='floor', retaining_wall='wall', coping='wall', lining='floor',
             stair_core='wall', tread='floor')
FORMS = {PRODUCT: form(PRODUCT, 'Open Roman bath pool with a full-width stepped entry.',
                       (5.5, 1.6, 10), VARIANTS, KINDS, size=SIZE,
                       lines={'entry-profile': ('long-tread', 'short-tread')})}
BASE, FINISH, WALL, CAP = .24, .06, .42, .12


class Natatio(Composer):
    module = sys.modules[__name__]
    SIZE = (1.2, 16)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        pitch = (.36 if verse(self.request)['entry-profile'] == 'long-tread' else .28)
        pitch *= self.vary('tread-going', .06)
        drop = self.h-BASE-FINISH
        steps = ceil(drop / .18)
        return [(i, -self.d/2+i*pitch, -self.d/2+(i+1)*pitch,
                 self.h-i*drop/steps) for i in range(steps)]

    def substance(self, role, kind):
        if self.variant == VARIANTS[0]:
            return 'marble' if role in ('coping', 'lining', 'tread') else 'fired-clay-brick'
        return 'fired-clay-brick' if role in ('lining', 'tread') else 'limestone'

    def slabs(self, a, b, c, d, pitch):
        nx, nz = ceil((b-a)/pitch), ceil((d-c)/pitch)
        for j in range(nz):
            for i in range(nx):
                yield i, j, (a+i*(b-a)/nx, a+(i+1)*(b-a)/nx,
                             c+j*(d-c)/nz, c+(j+1)*(d-c)/nz)

    def treads(self, flight):
        x = self.w/2-WALL
        for step, c, d, y in flight:
            for i, _, (a, b, z0, z1) in self.slabs(-x, x, c, d, .72):
                yield step, i, (a, b, y-FINISH, y, z0, z1)

    def compose(self):
        flight = self.layout()
        x, z = self.w/2, self.d/2
        stone, lining, trim = ((154, 93, 75, 255), (216, 211, 195, 255), (235, 229, 211, 255))
        if self.variant == VARIANTS[1]:
            stone, lining, trim = ((170, 157, 130, 255), (182, 106, 77, 255), (202, 186, 150, 255))
        self.PALETTE = dict(foundation=stone, retaining_wall=stone, stair_core=stone,
                            coping=trim, tread=lining, lining=lining)
        self.ashlar('foundation', (0, BASE/2, 0), (self.w, BASE, self.d))
        for a, b, c, d, axis in ((-x, -x+WALL, -z, z, 'z'), (x-WALL, x, -z, z, 'z'),
                                 (-x+WALL, x-WALL, z-WALL, z, 'x')):
            self.ashlar('retaining_wall', ((a+b)/2, (BASE+self.h-CAP)/2, (c+d)/2),
                        (b-a, self.h-CAP-BASE, d-c), axis=axis)
            for _, _, (u, v, s, t) in self.slabs(a, b, c, d, .8):
                self.member('coping', u, v, self.h-CAP, self.h, s, t)
        for step, c, d, y in flight:
            self.ashlar('stair_core', (0, (BASE+y-FINISH)/2, (c+d)/2),
                        (self.w-2*WALL, y-FINISH-BASE, d-c), axis='x', step=step)
        for step, i, bounds in self.treads(flight):
            self.member('tread', *bounds, step=step, slab=i)
        for _, _, (a, b, c, d) in self.slabs(-x+WALL, x-WALL, flight[-1][2], z-WALL, .64):
            self.member('lining', a, b, BASE, BASE+FINISH, c, d)
        return self.document({'steps': len(flight), 'riser': (self.h-BASE-FINISH)/len(flight),
                              'going': flight[0][2]-flight[0][1], 'wall_thickness': WALL})


def substances_for(form):
    return {'fired-clay-brick', 'limestone', 'marble'}


def build_document(request):
    return Natatio(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    pool = Natatio(document.request)
    flight = pool.layout()
    expected = {(step, slab): bounds for step, slab, bounds in pool.treads(flight)}
    treads = [p for p in document.placements if p.role == 'tread']
    actual = Counter((p.parameters.get('step'), p.parameters.get('slab')) for p in treads)
    eps = 1e-6

    def bounds(p):
        return tuple(v + sign*e/2 for v, e in zip(p.position, p.dimensions) for sign in (-1, 1))

    fitted = actual == Counter(expected.keys()) and all(
        all(abs(a-b) < eps for a, b in zip(bounds(p), expected[p.parameters['step'], p.parameters['slab']]))
        for p in treads)
    yield ('natatio_treads', fitted, 'The full-width treads follow the descending stair profile.',
           'A tread slab is missing, repeated or displaced.', [p.id for p in treads])
    x = pool.w/2-WALL
    zones = [(c, d, top) for _, c, d, top in flight]
    zones.append((flight[-1][2], pool.d/2-WALL, BASE+FINISH))
    blocked = []
    for p in document.placements:
        a, b, _, top, c, d = bounds(p)
        if a < x-eps and b > -x+eps and any(
            c < z1-eps and d > z0+eps and top > surface+eps for z0, z1, surface in zones
        ):
            blocked.append(p.id)
    yield ('natatio_open_basin', not blocked, 'The entry and basin are open above their surfaces.',
           'A member intrudes into the free volume over the entry or basin.', blocked)
