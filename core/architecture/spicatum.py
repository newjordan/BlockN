"""Roman opus spicatum paving, assembled from individual edge-cut bricks."""
from collections import Counter
from math import ceil, cos, pi, sin, hypot
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, verse

ARCHITECT = ArchitectInfo('spicatum', '1.0.0', 'Roman Herringbone Paving Architect')
PRODUCT = STYLE = 'roman-opus-spicatum-pavement'
SIZE = {'width': (2, 5), 'height': (.12, .32), 'depth': (2, 7)}
VARIANTS = ('red-brick-and-limestone', 'buff-brick-and-tuff')
KINDS = dict(bedding='floor', edging='floor', paving_brick='floor')
FORMS = {PRODUCT: form(PRODUCT, 'A Roman herringbone brick pavement framed with cut stone flags.',
                       (3, .2, 4), VARIANTS, KINDS, size=SIZE,
                       lines={'brick-lay': ('diagonal', 'square')}, reroll_precision={'height': 2})}
BORDER = .22


def clip(poly, axis, bound, sign):
    """Clip a convex plan against one inside half-plane."""
    result = []
    for a, b in zip(poly[-1:] + poly[:-1], poly):
        da, db = sign*(a[axis]-bound), sign*(b[axis]-bound)
        if da*db < 0:
            t = da/(da-db)
            result.append(tuple(x+t*(y-x) for x, y in zip(a, b)))
        if db >= 0:
            result.append(b)
    return result


def area(poly):
    return abs(sum(x*v-z*u for (x, z), (u, v) in zip(poly, poly[1:]+poly[:1])))/2


class Spicatum(Composer):
    module = sys.modules[__name__]
    SIZE = (.12, 7)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        lay = verse(self.request)['brick-lay']
        return lay, .128*self.vary('brick-width', .08)

    def bricks(self, lay, unit):
        angle = pi/4 if lay == 'diagonal' else 0
        c, s = cos(angle), sin(angle)
        x, z = self.w/2-BORDER, self.d/2-BORDER
        limit = ceil(hypot(x, z)/unit)+3
        # The two perpendicular bricks cover disjoint residue classes of i-j mod 4.
        for j in range(-limit, limit+1):
            for i in range(-limit+((j+limit) % 4), limit+1, 4):
                for hand, (a, b, d, e) in enumerate(((i, i+2, j, j+1), (i+2, i+3, j-1, j+1))):
                    poly = [(unit*(c*u-s*v), unit*(s*u+c*v))
                            for u, v in ((a, d), (b, d), (b, e), (a, e))]
                    for axis, bound, sign in ((0, -x, 1), (0, x, -1), (1, -z, 1), (1, z, -1)):
                        poly = clip(poly, axis, bound, sign)
                    if area(poly) > 1e-8:
                        yield (i, j, hand), poly

    def substance(self, role, kind):
        if role == 'paving_brick':
            return 'fired-clay-brick'
        return 'tuff' if self.variant == VARIANTS[1] and role == 'edging' else 'limestone'

    def compose(self):
        lay, unit = self.layout()
        x, z = self.w/2, self.d/2
        inner_x, inner_z = x-BORDER, z-BORDER
        top = self.h-.055
        buff = self.variant == VARIANTS[1]
        self.PALETTE = dict(bedding=(143, 130, 106, 255),
                            edging=(151, 128, 102, 255) if buff else (208, 193, 164, 255))
        for a, b in _bond(-z, z, ceil(self.d/.58), False):
            for c, d in _bond(-x, x, ceil(self.w/.58), False):
                self.member('bedding', c, d, 0, top, a, b)
        for sign in (-1, 1):
            a, b = sorted((sign*inner_z, sign*z))
            for c, d in _bond(-x, x, ceil(self.w/.46), False):
                self.member('edging', c, d, top, self.h, a, b)
            c, d = sorted((sign*inner_x, sign*x))
            for a, b in _bond(-inner_z, inner_z, ceil(2*inner_z/.46), False):
                self.member('edging', c, d, top, self.h, a, b)
        for (i, j, hand), poly in self.bricks(lay, unit):
            shade = (i*11+j*17+hand*5) % 23
            color = (185, 137, 87) if buff else (147, 72, 49)
            self.PALETTE['paving_brick'] = tuple(v+shade for v in color)+(255,)
            self.mesh('paving_brick', hull([(x, y, z) for x, z in poly for y in (top, self.h)]),
                      lattice_i=i, lattice_j=j, hand=hand)
        return self.document({'brick_lay': lay, 'nominal_brick_width': unit, 'edging_width': BORDER})


def substances_for(form):
    return {'fired-clay-brick', 'limestone', 'tuff'}


def build_document(request):
    return Spicatum(request).compose()


def random_controls(product, rng):
    return {key: rng.uniform(*span) for key, span in SIZE.items()}


def rule_checks(document, form):
    arch = Spicatum(document.request)
    expected = Counter(key for key, _ in arch.bricks(*arch.layout()))
    bricks = [p for p in document.placements if p.role == 'paving_brick']
    actual = Counter(tuple(p.parameters.get(key) for key in ('lattice_i', 'lattice_j', 'hand'))
                     for p in bricks)
    yield ('complete_herringbone', actual == expected, 'Every herringbone brick is present once.',
           'A field brick is missing or duplicated.', [p.id for p in bricks])
