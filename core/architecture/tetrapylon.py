"""Roman four-way honorific arch, with an open central court."""
from collections import Counter
import math
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('tetrapylon', '1.0.0', 'Roman Tetrapylon Architect')
PRODUCT = STYLE = 'roman-open-court-tetrapylon'
SIZE = dict(width=(7, 12), height=(6, 11), depth=(7, 12))
VARIANTS = ('limestone-and-marble', 'tuff-and-limestone')
PROFILES = ('single-fascia', 'stepped-cornice')
KINDS = dict(paving='foundation', plinth='foundation', pier='wall', impost='wall',
             voussoir='wall', spandrel='wall', attic='wall', cornice='wall')
DEFAULT_SUBSTANCE = 'limestone'
TRIM = {'plinth', 'impost', 'voussoir', 'cornice'}
FORMS = {PRODUCT: form(PRODUCT, 'Four Roman ashlar arches meeting at an open court.',
                       (9, 8, 9), VARIANTS, KINDS, size=SIZE,
                       lines={'crown-profile': PROFILES})}


class Tetrapylon(Composer):
    module = sys.modules[__name__]

    def substance(self, role, kind):
        return (('marble' if role in TRIM else 'limestone') if self.variant == VARIANTS[0]
                else ('limestone' if role in TRIM else 'tuff'))

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        half = min(self.w, self.d)/2-.46
        r = min(half*.62, self.h*.285)*self.vary('arch-radius', .06)
        return half, r, self.h*.34, math.ceil(math.pi*(r+.37)/.43) | 1

    def compose(self):
        half, r, spring, count = self.layout()
        warm = self.variant == VARIANTS[1]
        self.PALETTE = {role: ((210, 190, 157, 255) if role in TRIM else (154, 116, 89, 255))
                              if warm else ((237, 224, 202, 255) if role in TRIM else (193, 180, 157, 255))
                        for role in KINDS}
        floor = .13
        attic = self.h-.77
        for j, (z0, z1) in enumerate(_bond(-self.d/2, self.d/2, math.ceil(self.d/.72), False)):
            for x0, x1 in _bond(-self.w/2, self.w/2, math.ceil(self.w/.86), j % 2):
                self.member('paving', x0, x1, 0, floor, z0, z1)

        for sx in (-1, 1):
            for sz in (-1, 1):
                for role, edge, y0, y1 in (
                    ('plinth', half+.09, floor, floor+.27),
                    ('pier', half, floor+.27, spring-.18),
                    ('impost', half+.05, spring-.18, spring),
                    ('spandrel', half, spring, attic),
                ):
                    self.ashlar(role, (sx*(edge+r)/2, (y0+y1)/2, sz*(edge+r)/2),
                                (edge-r, y1-y0, edge-r))

        for axis in ('x', 'z'):
            for side in (-1, 1):
                cross = side*(half+r)/2
                band = half-r
                for i in range(count):
                    def arc(radius, clamp=False):
                        points = []
                        for j in (i, i+.5, i+1):
                            t = math.pi*j/count
                            x = radius*math.cos(t)
                            if clamp:
                                x = max(-r, min(r, x))
                            points.append((x, spring+radius*(math.sin(t) if 0 < j < count else 0)))
                        return points

                    # Fit the outer ring within the clear span at the springing:
                    # the piers already occupy the corner quadrants above it.
                    rim = arc(r+.37, clamp=True)
                    inner = arc(r)
                    def profile(role, points, **tags):
                        clean = list(dict.fromkeys(points))
                        for layer, (a, b) in enumerate(_bond(cross-band/2, cross+band/2,
                                                            math.ceil(band/.8), False)):
                            self.mesh(role, oriented_profile(clean, b-a, axis, 0, (a+b)/2),
                                      axis=axis, side=side, layer=layer, **tags)
                    profile('voussoir', rim+inner[::-1], unit='voussoir', stone=i)
                    left, right = rim[-1][0], rim[0][0]
                    if right-left > 1e-8:
                        lip = max(y for _, y in rim)+.08
                        soffit = [(x, max(y for u, y in rim if u == x))
                                  for x in dict.fromkeys(x for x, _ in rim)]
                        profile('spandrel', soffit+[(left, lip), (right, lip)])
                        for y0, y1 in _bond(lip, attic, math.ceil((attic-lip)/.37), False):
                            profile('spandrel', [(left,y0), (right,y0), (right,y1), (left,y1)])

        def ring(role, outer, inner, y0, y1):
            for side in (-1, 1):
                cross = side*(outer+inner)/2
                self.ashlar(role, (0, (y0+y1)/2, cross), (2*outer, y1-y0, outer-inner))
                self.ashlar(role, (cross, (y0+y1)/2, 0), (outer-inner, y1-y0, 2*inner))

        stepped = verse(self.request)['crown-profile'] == PROFILES[1]
        ring('attic', half, r, attic, self.h-.25)
        if stepped:
            ring('cornice', half+.13, r-.05, self.h-.25, self.h-.12)
            ring('cornice', half+.26, r-.10, self.h-.12, self.h)
        else:
            ring('cornice', half+.18, r-.07, self.h-.25, self.h)
        return self.document(dict(clear_span=2*r, spring_height=spring,
                                  voussoirs_per_face=count, paving_height=floor))


def build_document(request):
    return Tetrapylon(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'marble', 'tuff'}


def rule_checks(document, form):
    half, r, spring, count = Tetrapylon(document.request).layout()
    actual = Counter((p.parameters.get('axis'), p.parameters.get('side'),
                      p.parameters.get('stone'), p.parameters.get('layer'))
                     for p in document.placements if p.role == 'voussoir')
    expected = Counter((axis, side, i, layer) for axis in ('x', 'z') for side in (-1, 1)
                       for i in range(count) for layer in range(math.ceil((half-r)/.8)))
    yield ('tetrapylon_arches', actual == expected, 'All four arches have complete rings.',
           'A ring has missing or duplicated voussoirs.', [])
    blocked = [p.id for p in document.placements if p.role != 'paving'
               and p.position[1]-p.dimensions[1]/2 < spring-1e-6
               and any(abs(p.position[i])-p.dimensions[i]/2 < r-1e-6 for i in (0, 2))]
    yield ('tetrapylon_crossing', not blocked, 'Both crossing paths are open below the springing.',
           'A member blocks one of the crossing paths.', blocked)
