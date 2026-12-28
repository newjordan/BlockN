"""Open Roman fish-processing vats with shared masonry and coved mortar lining."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('cetaria', '1.0.0', 'Roman Fish-Salting Works Architect')
PRODUCT = STYLE = 'roman-fish-salting-vats'
SIZE = {'width': (4.4, 8), 'height': (1.05, 1.85), 'depth': (4.4, 13.5)}
VARIANTS = ('limestone-and-red-mortar', 'tuff-and-pale-mortar')
KINDS = dict(foundation='floor', masonry='wall', lining_floor='floor', lining_wall='wall', cove='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Roman coastal fish-processing vats with coved mortar lining.',
                       (5.6, 1.4, 8.4), VARIANTS, KINDS, size=SIZE,
                       lines={'vat-rhythm': ('compact', 'broad')})}
WALL, BASE, LINING, COVE = .36, .25, .06, .15


class Cetaria(Composer):
    module = sys.modules[__name__]
    SIZE = (1.05, 13.5)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        target = (2.45 if verse(self.request)['vat-rhythm'] == 'compact' else 3.25)
        target *= self.vary('vat-pitch', .09)
        return ceil((self.w-WALL)/target), ceil((self.d-WALL)/target)

    def wells(self):
        nx, nz = self.layout()
        dx, dz = (self.w-WALL)/nx, (self.d-WALL)/nz
        x, z = -self.w/2, -self.d/2
        for i in range(nx):
            for j in range(nz):
                yield i, j, (x+i*dx+WALL, x+(i+1)*dx, z+j*dz+WALL, z+(j+1)*dz)

    def substance(self, role, kind):
        if role in ('lining_floor', 'lining_wall', 'cove'):
            return 'lime-mortar'  # Physical proxy for crushed-ceramic hydraulic mortar.
        return 'limestone' if self.variant == VARIANTS[0] else 'tuff'

    def compose(self):
        nx, nz = self.layout()
        x, z = self.w/2, self.d/2
        warm = self.variant == VARIANTS[0]
        stone = (178, 162, 130, 255) if warm else (139, 128, 109, 255)
        mortar = (171, 104, 82, 255) if warm else (202, 168, 141, 255)
        self.PALETTE = dict(foundation=stone, masonry=stone, lining_floor=mortar,
                            lining_wall=mortar, cove=mortar)
        self.ashlar('foundation', (0, BASE/2, 0), (self.w, BASE, self.d))

        def wall(a, b, c, d, axis):
            self.ashlar('masonry', ((a+b)/2, (BASE+self.h)/2, (c+d)/2),
                        (b-a, self.h-BASE, d-c), axis=axis)

        dx, dz = (self.w-WALL)/nx, (self.d-WALL)/nz
        for i in range(nx+1):
            a = -x+i*dx
            wall(a, a+WALL, -z, z, 'z')
        for i in range(nx):
            a = -x+i*dx
            for j in range(nz+1):
                c = -z+j*dz
                wall(a+WALL, a+dx, c, c+WALL, 'x')

        for i, j, (a, b, c, d) in self.wells():
            vat = dict(column=i, row=j)
            floor = BASE+LINING
            self.member('lining_floor', a, b, BASE, floor, c, d, **vat)

            def ring_section(role, side, sections, **params):
                # The four lining runs meet on diagonals, without doubled corners.
                def edge(inset, y):
                    plan = [(a+inset, c+inset), (b-inset, c+inset),
                            (b-inset, d-inset), (a+inset, d-inset)]
                    return [(u, y, v) for u, v in (plan[side], plan[(side+1)%4])]
                self.mesh(role, hull([p for inset, y in sections for p in edge(inset, y)]),
                          side=side, **vat, **params)

            for side in range(4):
                ring_section('lining_wall', side, [(k, y) for k in (0, LINING)
                                                   for y in (floor, self.h)])
                # Beveled quarter-round: two slopes turn the floor into the wall.
                knee = LINING+.044
                ring_section('cove', side, [(LINING, floor), (knee, floor),
                                            (knee, floor+.044), (LINING, floor+COVE)], segment=0)
                ring_section('cove', side, [(knee, floor), (LINING+COVE, floor),
                                            (knee, floor+.044)], segment=1)
        return self.document({'vat_grid': [nx, nz], 'wall_thickness': WALL, 'cove_run': COVE})


def substances_for(form):
    return {'limestone', 'tuff', 'lime-mortar'}


def build_document(request):
    return Cetaria(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    wells = list(Cetaria(document.request).wells())
    expected = Counter((role, i, j, side, segment) for i, j, _ in wells
                       for role, sides, segments in [('lining_floor', (None,), (None,)),
                           ('lining_wall', range(4), (None,)), ('cove', range(4), range(2))]
                       for side in sides for segment in segments)
    lined = [p for p in document.placements if p.role in ('lining_floor', 'lining_wall', 'cove')]
    keys = ('column', 'row', 'side', 'segment')
    actual = Counter((p.role, *(p.parameters.get(k) for k in keys)) for p in lined)
    yield ('vat_lining', actual == expected, 'Every vat has a floor, side liners and coves.',
           'A lining member is missing, repeated or out of sequence.', [p.id for p in lined])
    blocked = []
    inset, eps = LINING+COVE, 1e-6
    for p in document.placements:
        x, y, z = p.position
        dx, dy, dz = (value/2 for value in p.dimensions)
        if y+dy > BASE+LINING+eps and any(
            x+dx > a+inset+eps and x-dx < b-inset-eps and
            z+dz > c+inset+eps and z-dz < d-inset-eps for _, _, (a, b, c, d) in wells
        ):
            blocked.append(p.id)
    yield ('vat_open_wells', not blocked, 'Vat cores are open above their floors.',
           'A member obstructs a vat core.', blocked)
