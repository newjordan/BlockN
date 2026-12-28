"""Gothic chapter-house entrance: ordered jambs carry recessed pointed arches."""
from math import acos, ceil, cos, sin, sqrt
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, verse

ARCHITECT = ArchitectInfo('archivolt', '1.0.0', 'Gothic Stepped Portal Architect')
PRODUCT = STYLE = 'gothic-stepped-portal'
SIZE = dict(width=(3.6, 8.0), height=(3.8, 6.0), depth=(1.15, 3.2))
VARIANTS = ('pale-limestone', 'red-sandstone')
PROFILES = ('two-orders', 'three-orders')
KINDS = dict(flags='floor', jamb='wall', voussoir='wall', wall='wall',
             spandrel='wall', cap='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Open Gothic doorway framed by recessed orders of cut stone.',
                       (4.8, 4.3, 1.8), VARIANTS, KINDS, size=SIZE,
                       lines={'arch-orders': PROFILES}, reroll_precision=dict.fromkeys(SIZE, 2))}
FLOOR, SPRING, ORDER, STEP, THROAT = .16, 1.93, .16, .105, .30


class Archivolt(Composer):
    module = sys.modules[__name__]
    SIZE = (1.15, 8.0)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        orders = 2 + (verse(self.request)['arch-orders'] == 'three-orders')
        half = .66 * self.vary('clear-span', .08)
        offset = half*.6
        return orders, half, offset

    def substance(self, role, kind):
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        orders, half, offset = self.layout()
        edge, front, back, top = self.w/2, -self.d/2, self.d/2, self.h-.14
        # The deepest face begins at the throat; the largest order projects
        # furthest. The paving, not the cut stones, takes extra plan depth.
        rear = front+THROAT+orders*STEP
        radius = half+offset
        outer = radius+orders*ORDER
        count = ceil(outer*acos(offset/outer)/.23)
        head_course = SPRING+sqrt(outer**2-offset**2)+.10
        red = self.variant == VARIANTS[1]
        body = (158, 103, 82, 255) if red else (184, 174, 151, 255)
        trim = (192, 126, 100, 255) if red else (221, 209, 181, 255)
        self.PALETTE = dict.fromkeys(KINDS, body)
        self.PALETTE.update(dict.fromkeys(('jamb', 'voussoir', 'cap'), trim))
        self.slab('flags', -edge, edge, front, back, 0, FLOOR, module=.62)

        def bond(role, a, b, y0, y1, start, **tags):
            self.ashlar(role, ((a+b)/2, (y0+y1)/2, (start+rear)/2),
                        (b-a, y1-y0, rear-start), axis='x', **tags)

        def cut(role, points, start, **tags):
            self.mesh(role, oriented_profile(points, rear-start, 'x', 0, (start+rear)/2), **tags)

        for side in (-1, 1):
            def arc(r, index):
                angle = acos(offset/r)*index/count
                x = 0 if index == count else r*cos(angle)-offset
                return side*x, SPRING+r*sin(angle)

            for order in range(orders):
                lo = radius+order*ORDER
                hi = lo+ORDER
                start = front+(orders-1-order)*STEP
                bond('jamb', *sorted((side*(lo-offset), side*(hi-offset))),
                     FLOOR, SPRING, start, order=order, side=side)
                for j in range(count):
                    outer_face = [arc(hi, k) for k in (j, j+.5, j+1)]
                    inner_face = [arc(lo, k) for k in (j+1, j+.5, j)]
                    cut('voussoir', outer_face+inner_face, start, order=order,
                        side=side, stone=j, unit='voussoir')

            bond('wall', *sorted((side*(outer-offset), side*edge)), FLOOR, head_course, front)
            # Fit the spandrel to the outside of the largest order using
            # the same sampled boundary, then resume level masonry above.
            for j in range(count):
                bed = [arc(outer, k) for k in (j, j+.5, j+1)]
                a, b = sorted((bed[0][0], bed[-1][0]))
                crown = bed[-1][1]+.10
                cut('spandrel', bed+[(bed[-1][0], crown), (bed[0][0], crown)], front)
                if head_course-crown > 1e-8:
                    bond('spandrel', a, b, crown, head_course, front)

        bond('wall', -edge, edge, head_course, top, front)
        bond('cap', -edge, edge, top, self.h, front)
        return self.document(dict(orders=orders, clear_span=2*half,
                                  clear_head=SPRING+sqrt(radius**2-offset**2)-FLOOR,
                                  reveal_step=STEP, spring_height=SPRING))


def build_document(request):
    return Archivolt(request).compose()


def random_controls(product, rng):
    return {key: rng.uniform(*span) for key, span in SIZE.items()}


def substances_for(form):
    return {'limestone', 'sandstone'}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('archivolt_fitted_members', not bad and len(actual) == len(document.placements),
           'The fitted jambs, arches and open entry are intact.',
           'A portal member is missing, duplicated or altered.', bad)
