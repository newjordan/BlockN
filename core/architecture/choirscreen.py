"""Open Gothic choir enclosure: a stone dado supporting a lancet arcade."""
from collections import Counter
from math import acos, ceil, cos, floor, sin, sqrt
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse
from .wheelwindow import _occludes

ARCHITECT = ArchitectInfo('choirscreen', '1.0.0', 'Gothic Stone Choir Screen Architect')
PRODUCT = STYLE = 'gothic-stone-choir-screen'
SIZE = {'width': (3.6, 12), 'height': (2.8, 5), 'depth': (.5, .82)}
VARIANTS = ('pale-limestone', 'honey-sandstone')
KINDS = dict.fromkeys(('plinth', 'dado', 'sill', 'jamb', 'impost', 'voussoir',
                       'spandrel', 'frieze', 'coping'), 'wall')
FORMS = {PRODUCT: form(PRODUCT, 'Coursed Gothic enclosure with an open lancet arcade above a solid dado.',
                       (7.8, 3.6, .62), VARIANTS, KINDS, size=SIZE,
                       lines={'arch-profile': ('drop', 'lancet')})}
RING = .14


class ChoirScreen(Composer):
    module = sys.modules[__name__]
    SIZE = (.5, 12)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        count = floor(self.w/(1.48*self.vary('bay-pitch', .09)))
        pitch = self.w/count
        half = min(.57, pitch*.31)
        offset = half*(.83 if verse(self.request)['arch-profile'] == 'lancet' else .32)
        radius = half+offset
        spring = self.h-.43-sqrt((radius+RING)**2-offset**2)
        joints = ceil((radius+RING)*acos(offset/(radius+RING))/.20)
        sill = min(.95, self.h*.30)
        return pitch, count, half, offset, spring, joints, sill

    def substance(self, role, kind):
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        pitch, count, half, offset, spring, joints, sill = self.layout()
        edge = self.w/2
        radius = half+offset
        skin = self.d-.16
        cornice_base = self.h-.24
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (177, 136, 91, 255) if warm else (193, 184, 161, 255))
        self.PALETTE.update(dict.fromkeys(('sill', 'impost', 'voussoir', 'coping'),
                                         (216, 173, 119, 255) if warm else (231, 221, 192, 255)))

        def masonry(role, a, b, lo, hi, depth=skin):
            self.ashlar(role, ((a+b)/2, (lo+hi)/2, 0), (b-a, hi-lo, depth), axis='x')

        def cut(role, points, **tags):
            self.mesh(role, oriented_profile(points, skin, 'x', 0, 0), **tags)

        for role, lo, hi, depth in (
            ('plinth', 0, .18, self.d), ('dado', .18, sill-.11, skin),
            ('sill', sill-.11, sill, self.d-.05),
            ('frieze', cornice_base, self.h-.10, self.d-.08),
            ('coping', self.h-.10, self.h, self.d),
        ):
            masonry(role, -edge, edge, lo, hi, depth)
        mids = bay_centers(self.w, pitch, count)
        for role, reach, lo, hi, depth in (
            ('jamb', half, sill, spring-.11, skin),
            ('impost', half, spring-.11, spring, self.d-.07),
            ('spandrel', half+RING, spring, cornice_base, skin),
        ):
            edges = [-edge, *(mid+s*reach for mid in mids for s in (-1, 1)), edge]
            for a, b in zip(edges[::2], edges[1::2]):
                masonry(role, a, b, lo, hi, depth)
        for bay, mid in enumerate(mids):
            for side in (-1, 1):
                def arc(r, j):
                    theta = acos(offset/r)*j/joints
                    x = 0 if j == joints else r*cos(theta)-offset
                    return mid+side*x, spring+r*sin(theta)

                for j in range(joints):
                    outer = [arc(radius+RING, k) for k in (j, j+1)]
                    inner = [arc(radius, k) for k in (j+1, j)]
                    cut('voussoir', outer+inner, unit='voussoir', bay=bay, side=side, joint=j)
                    (a, ya), (b, yb) = outer
                    top = max(ya, yb)+.09
                    cut('spandrel', outer+[(b, top), (a, top)])
                    masonry('spandrel', min(a, b), max(a, b), top, cornice_base)
        return self.document({'lancet_bays': count, 'bay_pitch': pitch, 'spring_height': spring,
                              'arch_profile': verse(self.request)['arch-profile']})


def bay_centers(width, pitch, count):
    return [(i+.5)*pitch-width/2 for i in range(count)]


def substances_for(form):
    return {'limestone', 'sandstone'}


def build_document(request):
    return ChoirScreen(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    arch = ChoirScreen(document.request)
    pitch, count, half, offset, spring, joints, sill = arch.layout()
    ring = [p for p in document.placements if p.role == 'voussoir']
    actual = Counter(tuple(p.parameters.get(k) for k in ('bay', 'side', 'joint')) for p in ring)
    expected = Counter((i, s, j) for i in range(count) for s in (-1, 1) for j in range(joints))
    yield ('complete_arch_rings', actual == expected, 'Each lancet has a full set of arch stones.',
           'A lancet stone is missing or duplicated.', [p.id for p in ring])
    rise = sqrt((half+offset)**2-offset**2)
    rays = [(x+u*half, y) for x in bay_centers(arch.w, pitch, count)
            for u, y in ((-.65, (spring+sill)/2), (0, (spring+sill)/2),
                         (.65, (spring+sill)/2), (0, spring+.76*rise))]
    blocked = [p.id for p in document.placements if any(_occludes(p, x, y) for x, y in rays)]
    yield ('clear_lancets', not blocked, 'The lancets have open sightlines through the screen.',
           'A member blocks a lancet sightline.', blocked)
