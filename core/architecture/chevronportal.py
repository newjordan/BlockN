"""Norman round-headed portal with joint-aligned carved chevrons."""
from math import ceil, cos, pi, sin
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, verse

ARCHITECT = ArchitectInfo('chevronportal', '1.0.0', 'Norman Chevron Portal Architect')
PRODUCT = STYLE = 'norman-chevron-portal'
SIZE = dict(width=(3.8, 7.4), height=(3.65, 6.2), depth=(1.15, 2.8))
VARIANTS = ('honey-limestone', 'red-sandstone')
PROFILES = ('single-chevron', 'double-chevron')
KINDS = dict(flags='floor', jamb='wall', voussoir='wall', chevron='wall',
             spandrel='wall', wall='wall', impost='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Norman round-headed doorway with carved radial zigzags.',
                       (4.8, 4.15, 1.65), VARIANTS, KINDS, size=SIZE,
                       lines={'carving': PROFILES}, reroll_precision=dict.fromkeys(SIZE, 2))}
FLOOR, SPRING, RING = .15, 2.02, .38


class ChevronPortal(Composer):
    module = sys.modules[__name__]
    SIZE = (1.15, 7.4)

    def substance(self, role, kind):
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        red = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (147, 94, 73, 255) if red else (183, 159, 119, 255))
        trim = (173, 112, 86, 255) if red else (208, 183, 139, 255)
        self.PALETTE.update(dict.fromkeys(('jamb', 'impost', 'voussoir'), trim))
        self.PALETTE['chevron'] = (188, 126, 101, 255) if red else (223, 198, 153, 255)
        radius = .79*self.vary('door-radius', .10)
        outer = radius+RING
        count = 2*ceil(pi*outer/.55/2)+1  # central keystone, no joint at the crown
        rows = 1 + (verse(self.request)['carving'] == PROFILES[1])
        edge, front, back = self.w/2, -self.d/2, self.d/2
        face = front+.05
        rear = face+.43
        head = SPRING+outer+.105
        self.slab('flags', -edge, edge, front, back, 0, FLOOR, module=.58)

        def bond(role, a, b, y0, y1, z0, **tags):
            self.ashlar(role, ((a+b)/2, (y0+y1)/2, (z0+rear)/2),
                        (b-a, y1-y0, rear-z0), axis='x', **tags)

        def cut(role, points, z0, z1, **tags):
            self.mesh(role, oriented_profile(points, z1-z0, 'x', 0, (z1+z0)/2), **tags)

        def polar(r, j):
            angle = pi*j/count
            return r*cos(angle), SPRING+(r*sin(angle) if 0 < j < count else 0.)

        for side in (-1, 1):
            a, b = sorted((side*radius, side*outer))
            bond('jamb', a, b, FLOOR, SPRING-.15, face, side=side)
            bond('impost', a, b, SPRING-.15, SPRING, front, side=side)
            bond('wall', *sorted((side*outer, side*edge)), FLOOR, head, face+.09)

        for j in range(count):
            stations = (j, j+.25, j+.5, j+.75, j+1)
            bed = [polar(outer, k) for k in stations]
            cut('voussoir', bed+[polar(radius, k) for k in reversed(stations)],
                face, rear, stone=j, unit='voussoir', keystone=j == count//2)
            for row, center in enumerate((.19,) if rows == 1 else (.108, .272)):
                def ridge(i, delta):
                    return polar(radius+center+(.065 if i == 2 else .0325 if i in (1, 3) else 0)+delta,
                                 stations[i])

                # Relief meshes penetrate the stone face slightly. The radial
                # ends land at the same radius on either side of every joint.
                band = [ridge(i, .021) for i in range(5)] + [ridge(i, -.021) for i in range(4, -1, -1)]
                cut('chevron', band, front, face+.008, stone=j, row=row)

            a, b = bed[-1][0], bed[0][0]
            crown = max(y for _, y in bed)+.10
            if head-crown < .04:
                crown = head  # merge narrow closures into the fitted stone
            cut('spandrel', bed+[(a, crown), (b, crown)], face+.09, rear,
                stone=j, unit='profile_course')
            if crown < head:
                bond('spandrel', a, b, crown, head, face+.09)

        bond('wall', -edge, edge, head, self.h, face+.09)
        return self.document(dict(clear_span=2*radius, spring_height=SPRING,
                                  voussoirs=count, chevron_rows=rows))


def build_document(request):
    return ChevronPortal(request).compose()


def random_controls(product, rng):
    return {key: rng.uniform(*span) for key, span in SIZE.items()}


def substances_for(form):
    return {'limestone', 'sandstone'}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('norman_radial_carving', not bad and len(actual) == len(document.placements),
           'Round arch, aligned carvings and open throat are intact.',
           'A portal member is missing, duplicated or altered.', bad)
