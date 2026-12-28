"""Balinese candi bentar: twin receding masonry wings, never bridged."""
from collections import Counter
from math import ceil
import sys

from .historic import _bond
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('bentar', '1.0.0', 'Balinese Split-Gate Architect')
PRODUCT = STYLE = 'balinese-candi-bentar'
SIZE = dict(width=(5, 10), height=(4, 9), depth=(1.6, 3.6))
VARIANTS = ('red-brick-and-volcanic-stone', 'grey-volcanic-stone')
PROFILES = ('five-terrace', 'seven-terrace')
KINDS = dict(plinth='foundation', pedestal='wall', belt='wall', pier='wall',
             terrace='wall', cornice='wall', finial='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Twin terraced masonry wings around an unroofed passage.',
                       (7.2, 6, 2.4), VARIANTS, KINDS, size=SIZE,
                       lines={'silhouette': PROFILES})}
HALF_PASSAGE = .9
STONE_TRIM = {'plinth', 'belt', 'cornice', 'finial'}


class Bentar(Poem):
    module = sys.modules[__name__]
    SIZE = (1.6, 10)

    def substance(self, role, kind):
        return ('basalt' if role in STONE_TRIM or self.variant == VARIANTS[1]
                else 'fired-clay-brick')

    def layout(self):
        """Each level has a fixed passage face and retreats on its other three sides."""
        n = 5 if self.line('silhouette') == PROFILES[0] else 7
        h, d = self.h, self.d
        wing = self.w/2-HALF_PASSAGE
        spring = h*.42*self.vary('spring', .10)
        rise = (h*.95-spring)/n
        yield 'plinth', 0, .06*h, wing, d/2
        yield 'pedestal', .06*h, .17*h, .94*wing, .46*d
        yield 'belt', .17*h, .20*h, .98*wing, .48*d
        yield 'pier', .20*h, spring, .89*wing, .42*d
        for i in range(n):
            t = i/(n-1)
            span = wing*(.83-.63*t**1.16)
            depth = d*(.38-.25*t)
            y = spring+i*rise
            yield 'terrace', y, y+.72*rise, span*.92, depth*.90
            yield 'cornice', y+.72*rise, y+rise, span, depth
        yield 'finial', h*.95, h, wing*.14, d*.085

    def compose(self):
        course = 0
        for level, (role, low, high, span, depth) in enumerate(self.layout()):
            brick = self.substance(role, KINDS[role]) == 'fired-clay-brick'
            tone = (153, 76, 52) if brick else ((84, 84, 79) if role in STONE_TRIM else (111, 109, 102))
            ny = ceil((high-low)/(.16 if brick else .29))
            nx = ceil(span/(.38 if brick else .59))
            nz = ceil(2*depth/(.52 if brick else .74))
            for ya, yb in _bond(low, high, ny, False):
                for i, (a,b) in enumerate(_bond(HALF_PASSAGE, HALF_PASSAGE+span, nx, course%2)):
                    for j, (za,zb) in enumerate(_bond(-depth, depth, nz, (course+i)%2)):
                        shade = self.pick(f'masonry:{course}:{i}:{j}', (-4, -8, 0, 5, 9))
                        self.PALETTE[role] = tuple(c+shade for c in tone)+(255,)
                        for side in (-1, 1):
                            x0,x1 = sorted((side*a, side*b))
                            self.member(role, x0,x1,ya,yb,za,zb, side=side, level=level,
                                        course=course, unit='ashlar', construction='coursed masonry')
                course += 1
        return self.document({'clear_passage_width': 2*HALF_PASSAGE, 'terraces':
                              5 if self.line('silhouette') == PROFILES[0] else 7})


def build_document(request):
    return Bentar(request).compose()


random_controls = controls_for(sys.modules[__name__])


def rule_checks(document, form):
    wings = Counter()
    blocked = []
    for p in document.placements:
        x, y, z = p.position
        if abs(x)-p.dimensions[0]/2 < HALF_PASSAGE-1e-6:
            blocked.append(p.id)
        wings[p.role, p.parameters.get('level'), (abs(x), y, z), p.dimensions, x > 0] += 1
    yield ('bentar_open_passage', not blocked, 'The passage is open to the sky.',
           'Masonry intrudes into the clear passage.', blocked)
    yield ('bentar_mirrored_wings', bool(wings) and all(
        wings[role, level, center, dim, not right] == n
        for (role, level, center, dim, right), n in wings.items()),
        'Every masonry unit has a mirrored counterpart.', 'The paired wings do not mirror.', [])
    expected = {(i, side) for i, (role, *_) in enumerate(Bentar(document.request).layout())
                if role == 'cornice' for side in (-1, 1)}
    actual = {(p.parameters.get('level'), p.parameters.get('side'))
              for p in document.placements if p.role == 'cornice'}
    yield ('bentar_complete_terraces', actual == expected, 'Both wings have all terrace cornices.',
           'The prescribed cornice sequence is incomplete.', [])
