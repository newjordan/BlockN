"""Three stepped sanctuary seats beneath a pointed masonry arcade."""
from collections import Counter
from math import acos, ceil, cos, sin, sqrt
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('sedilia', '1.0.0', 'Gothic Sanctuary Sedilia Architect')
PRODUCT = STYLE = 'gothic-stepped-sedilia'
SIZE = {'width': (3.1, 4.5), 'height': (2.65, 3.8), 'depth': (.8, 1.15)}
VARIANTS = ('pale-limestone', 'red-sandstone')
KINDS = dict.fromkeys(('plinth', 'backing', 'seat_base', 'seat', 'pier', 'impost',
                       'voussoir', 'spandrel', 'coping'), 'wall')
FORMS = {PRODUCT: form(PRODUCT, 'Three stone sanctuary seats beneath pointed arches.',
                       (3.6, 3, .95), VARIANTS, KINDS, size=SIZE,
                       lines={'seat-order': ('high-left', 'high-right')})}
RING, BACK, SLAB = .14, .24, .10


class Sedilia(Composer):
    module = sys.modules[__name__]
    SIZE = (.8, 4.5)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        pitch = self.w/3
        half = min(.51, pitch/2-.23)*self.vary('seat-width', .05)
        offset = .65*half
        radius = half+offset
        spring = self.h-.27-sqrt((radius+RING)**2-offset**2)
        joints = ceil((radius+RING)*acos(offset/(radius+RING))/.18)
        levels = (.42, .51, .60)
        if verse(self.request)['seat-order'] == 'high-left':
            levels = levels[::-1]
        return half, offset, spring, joints, tuple(zip((-pitch, 0, pitch), levels))

    def substance(self, role, kind):
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        half, offset, spring, joints, bays = self.layout()
        radius = half+offset
        x, z = self.w/2, self.d/2
        front, rear = -z+.09, z-BACK
        top = self.h-.12
        red = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (155, 101, 81, 255) if red else (185, 179, 158, 255))
        self.PALETTE.update(dict.fromkeys(('seat', 'impost', 'voussoir', 'coping'),
                                         (192, 128, 101, 255) if red else (222, 212, 185, 255)))

        def masonry(role, a, b, lo, hi, c, d):
            self.ashlar(role, ((a+b)/2, (lo+hi)/2, (c+d)/2), (b-a, hi-lo, d-c), axis='x')

        def cut(role, polygon, **tags):
            self.mesh(role, oriented_profile(polygon, rear-front, 'x', 0, (front+rear)/2), **tags)

        masonry('plinth', -x, x, 0, .16, -z, z)
        masonry('backing', -x, x, .16, top, rear, z)
        masonry('coping', -x, x, top, self.h, -z, z)
        for bay, (mid, seat) in enumerate(bays):
            a, b = mid-half, mid+half
            masonry('seat_base', a, b, .16, seat-SLAB, front, rear)
            self.member('seat', a, b, seat-SLAB, seat, front-.04, rear, bay=bay)
        for role, reach, lo, hi, c in (
            ('pier', half, .16, spring-.10, front),
            ('impost', half, spring-.10, spring, front-.045),
            ('spandrel', half+RING, spring, top, front),
        ):
            edges = [-x, *(m+s*reach for m, _ in bays for s in (-1, 1)), x]
            for a, b in zip(edges[::2], edges[1::2]):
                masonry(role, a, b, lo, hi, c, rear)
        for bay, (mid, _) in enumerate(bays):
            for side in (-1, 1):
                def arc(r, j):
                    angle = acos(offset/r)*j/joints
                    reach = 0 if j == joints else r*cos(angle)-offset
                    return mid+side*reach, spring+r*sin(angle)

                for j in range(joints):
                    outer = [arc(radius+RING, k) for k in (j, j+1)]
                    cut('voussoir', outer+[arc(radius, k) for k in (j+1, j)],
                        unit='voussoir', bay=bay, side=side, joint=j)
                    (a, ya), (b, yb) = outer
                    split = max(ya, yb)+.07
                    cut('spandrel', outer+[(b, split), (a, split)])
                    masonry('spandrel', min(a, b), max(a, b), split, top, front, rear)
        return self.document({'seat_heights': [height for _, height in bays], 'spring_height': spring})


def substances_for(form):
    return {'limestone', 'sandstone'}


def build_document(request):
    return Sedilia(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    arch = Sedilia(document.request)
    half, _, spring, joints, bays = arch.layout()
    ring = [p for p in document.placements if p.role == 'voussoir']
    actual = Counter(tuple(p.parameters.get(k) for k in ('bay', 'side', 'joint')) for p in ring)
    expected = Counter((i, s, j) for i in range(len(bays)) for s in (-1, 1) for j in range(joints))
    yield ('sedilia_arch_rings', actual == expected, 'All three arches have their full set of stones.',
           'An arch stone is missing or duplicated.', [p.id for p in ring])
    seats = [p for p in document.placements if p.role == 'seat']
    rear = arch.d/2-BACK
    front = -arch.d/2+.05
    expected_seats = [(mid, height-SLAB/2, (front+rear)/2, 2*half, SLAB, rear-front)
                      for mid, height in bays]
    fitted = len(seats) == len(bays) and all(
        p.parameters.get('bay') == i and all(abs(a-b) < 1e-6 for a, b in zip(
            (*p.position, *p.dimensions), expected_seats[i]))
        for i, p in enumerate(sorted(seats, key=lambda p: p.position[0])))
    yield ('sedilia_seat_fit', fitted, 'Three slabs fit their stepped seat bases.',
           'A seat slab is missing, duplicated or displaced.', [p.id for p in seats])
    blocked = []
    for p in document.placements:
        (x, y, z), (w, h, d) = p.position, p.dimensions
        if z-d/2 < rear-1e-6 and y-h/2 < spring-.1-1e-6 and any(
            abs(x-mid) < w/2+half-1e-6 and y+h/2 > level+1e-6 for mid, level in bays
        ):
            blocked.append(p.id)
    yield ('sedilia_clear_recesses', not blocked, 'The seating recesses are clear up to the imposts.',
           'A member obstructs a seating recess.', blocked)
