"""Single-bay Roman commemorative arch with a true through barrel."""
from collections import Counter
import math
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('triumphal', '1.0.0', 'Roman Commemorative Arch Architect')
PRODUCT = STYLE = 'roman-single-bay-triumphal-arch'
SIZE = {'width': (7, 13), 'height': (8, 15), 'depth': (3, 7)}
VARIANTS = ('limestone-and-marble', 'tuff-and-limestone')
KINDS = dict(pier='wall', plinth='foundation', impost='wall', voussoir='wall',
             spandrel='wall', cornice='wall', attic='wall', tablet='wall')
DEFAULT_SUBSTANCE = 'limestone'
FORMS = {PRODUCT: form(PRODUCT, 'Roman single-bay arch with a through passage and an inscription attic.',
                       (9, 11, 4.5), VARIANTS, KINDS, lines={}, size=SIZE)}


class TriumphalArch(Composer):
    module = sys.modules[__name__]
    SIZE = (3, 15)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        radius = min(self.w * .237, self.h * .239) * self.vary('clear-span', .07)
        spring = self.h * .43
        ring = .54
        count = math.ceil(math.pi * (radius + ring) / .46) | 1
        wythes = math.ceil((self.d - .56) / .82)
        return radius, spring, ring, count, wythes

    def substance(self, role, kind):
        trim = role in ('plinth', 'impost', 'cornice', 'tablet')
        return ('marble' if trim else 'limestone') if self.variant == VARIANTS[0] else (
            'limestone' if trim else 'tuff')

    def compose(self):
        r, spring, ring, count, wythes = self.layout()
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (155, 121, 96, 255) if warm else (208, 190, 160, 255))
        for role in ('plinth', 'impost', 'cornice', 'tablet'):
            self.PALETTE[role] = (211, 185, 150, 255) if warm else (239, 228, 207, 255)
        x, z = self.w/2-.23, self.d/2-.28
        attic = self.h * .80

        def masonry(role, a, b, lo, hi, depth):
            self.ashlar(role, ((a+b)/2, (lo+hi)/2, 0), (b-a, hi-lo, depth))

        for side in (-1, 1):
            def pier(role, outer, lo, hi, depth):
                masonry(role, *sorted((side*r, side*outer)), lo, hi, depth)
            pier('plinth', x+.17, 0, .45, 2*z+.32)
            pier('pier', x, .45, spring-.24, 2*z)
            pier('impost', x+.11, spring-.24, spring, 2*z+.21)
            masonry('spandrel', *sorted((side*(r+ring), side*x)), spring, attic, 2*z)

        for i in range(count):
            angles = [math.pi*j/count for j in (i, i+.5, i+1)]
            def arc(radius):
                return [(radius*math.cos(t), spring+radius*math.sin(t)) for t in angles]
            rim = arc(r+ring)
            left, right = rim[-1][0], rim[0][0]
            cap = max(y for _, y in rim) + .18
            for layer, (a,b) in enumerate(_bond(-z, z, wythes, False)):
                self.mesh('voussoir', oriented_profile(rim+arc(r)[::-1], b-a, 'x', 0, (a+b)/2),
                          stone=i, layer=layer)
                self.mesh('spandrel', oriented_profile(rim+[(left, cap), (right, cap)],
                                                        b-a, 'x', 0, (a+b)/2))
                for lo,hi in _bond(cap, attic, math.ceil((attic-cap)/.34), False):
                    self.member('spandrel', left, right, lo, hi, a, b)

        masonry('cornice', -x-.13, x+.13, attic, attic+.24, 2*z+.32)
        masonry('attic', -x, x, attic+.24, self.h-.29, 2*z)
        masonry('cornice', -self.w/2, self.w/2, self.h-.29, self.h, self.d)
        for side in (-1, 1):
            a,b = sorted((side*z, side*(z+.07)))
            rows = math.ceil((self.h-.48-attic-.43)/.39)
            for lo,hi in _bond(attic+.43, self.h-.48, rows, False):
                for u,v in _bond(-.56*x, .56*x, math.ceil(1.12*x/.65), False):
                    self.member('tablet', u, v, lo, hi, a, b)
        return self.document({'clear_span': 2*r, 'spring_height': spring,
                              'barrel_layers': wythes, 'stones_per_ring': count})


def substances_for(form):
    return {'limestone', 'marble', 'tuff'}


def build_document(request):
    return TriumphalArch(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    r, spring, _, count, layers = TriumphalArch(document.request).layout()
    stones = [p for p in document.placements if p.role == 'voussoir']
    actual = Counter((p.parameters.get('stone'), p.parameters.get('layer')) for p in stones)
    complete = actual == Counter((i, j) for i in range(count) for j in range(layers))
    yield ('triumphal_barrel', complete, 'Every barrel ring has its full set of voussoirs.',
           'A barrel stone is missing or duplicated.', [p.id for p in stones])
    blocked = [p.id for p in document.placements
               if abs(p.position[0]) < r + p.dimensions[0]/2 - 1e-6
               and p.position[1] - p.dimensions[1]/2 < spring - 1e-6]
    yield ('triumphal_passage', not blocked, 'The passage stays open below the spring line.',
           'A member obstructs the passage.', blocked)
