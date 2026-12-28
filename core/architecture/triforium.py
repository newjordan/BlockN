"""Gothic passage triforium: a small arcade in front of a walkable gallery."""
from collections import Counter
from math import acos, ceil, cos, sin, sqrt
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('triforium', '1.0.0', 'Gothic Passage Triforium Architect')
PRODUCT = STYLE = 'gothic-passage-triforium'
SIZE = dict(width=(5.8, 14), height=(3.3, 5), depth=(1.8, 3.1))
VARIANTS = ('pale-limestone', 'red-sandstone')
PROFILES = ('drop-arch', 'lancet')
KINDS = dict(flags='floor', pier='wall', voussoir='wall', spandrel='wall',
             rear_wall='wall', cornice='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Pointed stone subarcade screening an open-ended cathedral gallery.',
                       (8.4, 3.8, 2.2), VARIANTS, KINDS, size=SIZE,
                       lines={'arch-profile': PROFILES})}
FLOOR, SPRING, RING, SCREEN, BACK = .22, 1.90, .17, .40, .31


class Triforium(Composer):
    module = sys.modules[__name__]
    SIZE = (1.8, 14)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        bays = ceil(self.w / 2.05)
        pitch = self.w / bays
        half = pitch * .31 * self.vary('opening-span', .05)
        offset = half * (.82 if verse(self.request)['arch-profile'] == 'lancet' else .28)
        return tuple(-self.w/2+(j+.5)*pitch for j in range(bays)), half, offset

    def substance(self, role, kind):
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        bays, half, offset = self.layout()
        front, rear = -self.d/2, self.d/2
        edge, top = self.w/2, self.h-.13
        radius = half+offset
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (165, 111, 88, 255) if warm else (195, 182, 154, 255))
        self.PALETTE.update(dict.fromkeys(('voussoir', 'cornice'),
                                         (192, 132, 104, 255) if warm else (225, 214, 187, 255)))
        self.slab('flags', -edge, edge, front, rear, 0, FLOOR, module=.63)

        def bond(role, a, b, low, high, z=front, depth=SCREEN):
            self.ashlar(role, ((a+b)/2, (low+high)/2, z+depth/2),
                        (b-a, high-low, depth), axis='x')

        for role, reach, low, high in (('pier', half, FLOOR, SPRING),
                                       ('spandrel', half+RING, SPRING, top)):
            breaks = [-edge, *(mid+s*reach for mid in bays for s in (-1, 1)), edge]
            for a, b in zip(breaks[::2], breaks[1::2]):
                bond(role, a, b, low, high)

        def cut(role, profile, **tags):
            self.mesh(role, oriented_profile(profile, SCREEN, 'x', 0, front+SCREEN/2), **tags)

        # Each half has its own centre. Radial joints use common angular fractions
        # of the inner and outer arcs, closing both rings at the pointed apex.
        count = ceil((radius+RING)*acos(offset/(radius+RING))/.24)
        for bay, mid in enumerate(bays):
            for side in (-1, 1):
                def arc(r, j):
                    t = acos(offset/r)*j/count
                    return (mid+side*(0 if j == count else r*cos(t)-offset), SPRING+r*sin(t))

                for j in range(count):
                    outer = [arc(radius+RING, k) for k in (j, j+.5, j+1)]
                    inner = [arc(radius, k) for k in (j+1, j+.5, j)]
                    cut('voussoir', outer+inner, bay=bay, side=side, stone=j, unit='voussoir')
                    cap = min(top, outer[-1][1]+.13)
                    cut('spandrel', outer+[(outer[-1][0], cap), (outer[0][0], cap)])
                    if top-cap > 1e-8:
                        bond('spandrel', *sorted((outer[0][0], outer[-1][0])), cap, top)

        bond('rear_wall', -edge, edge, FLOOR, self.h, rear-BACK, BACK)
        bond('cornice', -edge, edge, top, self.h, front, SCREEN+.05)
        return self.document(dict(arcade_bays=len(bays), opening_width=2*half,
                                  opening_rise=sqrt(radius**2-offset**2),
                                  clear_gallery_depth=self.d-SCREEN-BACK))


def build_document(request):
    return Triforium(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'sandstone'}


def rule_checks(document, form):
    gallery = Triforium(document.request)
    bays, half, _ = gallery.layout()
    front, rear = -gallery.d/2, gallery.d/2
    roles = KINDS

    def key(p):
        return (p.role, p.position, p.dimensions,
                tuple(tuple(v) for v in p.parameters.get('vertices', ())),
                tuple(tuple(f) for f in p.parameters.get('faces', ())))

    observed = [p for p in document.placements if p.role in roles]
    expected = gallery.compose().placements
    intact = Counter(map(key, observed)) == Counter(map(key, expected))
    yield ('triforium_complete_bond', intact, 'The arcade and gallery masonry are complete.',
           'Masonry members are missing, altered or displaced.', [p.id for p in observed] if not intact else [])
    # Test clear rectangular volumes strictly below the pointed heads.
    openings = [((mid-half+.02, FLOOR+.02, front), (mid+half-.02, SPRING-.02, front+SCREEN))
                for mid in bays]
    openings.append(((-gallery.w/2, FLOOR+.02, front+SCREEN+.02),
                     (gallery.w/2, SPRING-.02, rear-BACK-.02)))
    blocked = [p.id for p in document.placements if any(
        all(c+s/2 > lo+1e-6 and c-s/2 < hi-1e-6 for c, s, lo, hi in
            zip(p.position, p.dimensions, low, high)) for low, high in openings)]
    yield ('triforium_open_gallery', not blocked, 'All arcade openings and the gallery passage are clear.',
           'A member intrudes into the gallery or an arcade opening.', blocked)
