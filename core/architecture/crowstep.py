"""Low Countries brick street gable with stone-capped shoulders."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('crowstep', '1.0.0', 'Flemish Crow-Stepped Gable Architect')
PRODUCT = STYLE = 'flemish-crow-stepped-gable'
SIZE = {'width': (4.8, 12), 'height': (6, 11), 'depth': (.45, 1)}
VARIANTS = ('red-brick-and-limestone', 'buff-brick-and-sandstone')
KINDS = dict(brickwork='wall', lintel='wall', sill='wall', coping='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Coursed Flemish street facade with an open attic light and crow steps.',
                       (7.2, 8.4, .68), VARIANTS, KINDS, size=SIZE,
                       lines={'step-rhythm': ('broad', 'fine')})}
CAP = .13


class Crowstep(Composer):
    module = sys.modules[__name__]
    SIZE = (.45, 12)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        rhythm = verse(self.request)['step-rhythm']
        count = max(3, ceil((self.w-1.44) / (1.20 if rhythm == 'broad' else .84)))
        eaves = self.h*.65
        count = min(count, int((self.h-eaves)/.23)-1)
        bays = max(2, int(self.w/(2.15*self.vary('window-spacing', .12))))
        lights = [(self.w*((i+.5)/bays-.5), .88) for i in range(bays)]
        return count, eaves, lights

    def substance(self, role, kind):
        if role == 'brickwork':
            return 'fired-clay-brick'
        return 'limestone' if self.variant == VARIANTS[0] else 'sandstone'

    def compose(self):
        count, eaves, lights = self.layout()
        red = self.variant == VARIANTS[0]
        self.PALETTE = dict.fromkeys(('lintel', 'sill', 'coping'),
                                     (208, 196, 169, 255) if red else (156, 123, 91, 255))
        self.PALETTE['brickwork'] = (147, 73, 55, 255) if red else (182, 143, 97, 255)
        skin = self.d-.10

        def slab(role, left, right, bottom, top, depth, **tags):
            self.member(role, left, right, bottom, top, -depth/2, depth/2, **tags)

        def brick(left, right, bottom, top):
            self.ashlar('brickwork', ((left+right)/2, (bottom+top)/2, 0),
                        (right-left, top-bottom, skin), axis='x')

        def wall(half, bottom, top, windows, sill, head):
            brick(-half, half, bottom, sill-.12)
            brick(-half, half, head+.16, top)
            for lo, hi, bearing in ((sill-.12, sill, .10), (sill, head, 0), (head, head+.16, .16)):
                edge = -half
                for center, span in windows:
                    left, right = center-span/2-bearing, center+span/2+bearing
                    brick(edge, left, lo, hi)
                    if bearing:
                        slab('sill' if lo < sill else 'lintel', left, right, lo, hi,
                             self.d if lo < sill else skin, unit='dressed stone')
                    edge = right
                brick(edge, half, lo, hi)

        wall(self.w/2, 0, eaves-.80, lights, eaves-2.50, eaves-1.10)
        wall(self.w/2, eaves-.80, eaves, [(0, .52)], eaves-.62, eaves-.26)
        rise = (self.h-eaves)/(count+1)
        tread = (self.w/2-.72)/count
        for tier in range(count+1):
            half = self.w/2-tier*tread
            bottom = eaves+tier*rise
            top = self.h if tier == count else bottom+rise
            brick(-half, half, bottom, top-CAP)
            if tier == count:
                slab('coping', -half, half, top-CAP, top, self.d, tier=tier, side=0)
            else:
                # Only the exposed shoulders are capped. The next tier bonds onto a brick bed.
                inner = half-tread
                brick(-inner, inner, top-CAP, top)
                for side, a, b in ((-1, -half, -inner), (1, inner, half)):
                    slab('coping', a, b, top-CAP, top, self.d, tier=tier, side=side)
        return self.document({'steps_per_side': count, 'window_bays': len(lights), 'eaves': eaves})


def substances_for(form):
    return {'fired-clay-brick', 'limestone', 'sandstone'}


def build_document(request):
    return Crowstep(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    arch = Crowstep(document.request)
    count, eaves, lights = arch.layout()
    caps = [p for p in document.placements if p.role == 'coping']
    expected = Counter([(i, side) for i in range(count) for side in (-1, 1)] + [(count, 0)])
    actual = Counter((p.parameters.get('tier'), p.parameters.get('side')) for p in caps)
    yield ('crowstep_caps', actual == expected, 'Each shoulder and the crown have a coping.',
           'A coping is missing or duplicated.', [p.id for p in caps])
    windows = [(x, span, eaves-2.50, eaves-1.10) for x, span in lights]
    windows.append((0, .52, eaves-.62, eaves-.26))
    blocked = []
    for p in document.placements:
        (x, y, _), (w, h, _) = p.position, p.dimensions
        if any(min(x+w/2, cx+span/2)-max(x-w/2, cx-span/2) > 1e-6
               and min(y+h/2, top)-max(y-h/2, bottom) > 1e-6
               for cx, span, bottom, top in windows):
            blocked.append(p.id)
    yield ('clear_gable_lights', not blocked, 'Street and loft lights are open through the wall.',
           'A member fills a window.', blocked)
