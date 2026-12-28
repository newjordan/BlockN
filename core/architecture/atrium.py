"""Roman atrium cutaway: a rain opening aligned with a recessed catch basin."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('atrium', '1.0.0', 'Roman Compluvium Atrium Architect')
PRODUCT = STYLE = 'roman-compluvium-atrium'
SIZE = {'width': (6, 10), 'height': (4, 7), 'depth': (7, 13)}
VARIANTS = ('lime-plaster-and-marble', 'red-brick-and-limestone')
KINDS = dict(wall='wall', lintel='beam', paving='floor', basin='floor',
             rim='wall', header='beam', rafter='rafter', tile='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Inward-sloping Roman atrium with a roof opening over a recessed rain basin.',
                       (8, 5, 10), VARIANTS, KINDS, size=SIZE,
                       lines={'rain-opening': ('compact', 'broad')})}


class Atrium(Composer):
    module = sys.modules[__name__]
    SIZE = (4, 13)
    TIMBER_KINDS = frozenset(('beam', 'rafter'))

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        broad = verse(self.request)['rain-opening'] == 'broad'
        return ((1.26, 1.62) if broad else (.95, 1.24))

    def substance(self, role, kind):
        if kind in self.TIMBER_KINDS:
            return 'oak'
        if role == 'tile':
            return 'terracotta'
        if role == 'wall':
            return 'fired-clay-brick'
        return 'limestone' if self.variant == VARIANTS[1] else 'marble'

    def compose(self):
        a, b = self.layout()
        x, z = self.w/2, self.d/2
        drop = .83*self.vary('roof-fall', .12)
        base = .32
        # Wall heads meet the soffit where the outermost rafters seat.
        head = self.h-.22
        self.PALETTE = dict(wall=(168, 99, 77, 255) if self.variant == VARIANTS[1]
                            else (227, 212, 183, 255), paving=(161, 151, 133, 255),
                            basin=(121, 133, 131, 255), rim=(221, 215, 201, 255),
                            tile=(168, 77, 51, 255))

        def wall(x0, x1, y0, y1, z0, z1, axis):
            self.ashlar('wall', ((x0+x1)/2, (y0+y1)/2, (z0+z1)/2),
                        (x1-x0, y1-y0, z1-z0), axis=axis)

        wall(-x, x, base, head, z-.32, z, 'x')
        for lo, hi in ((-x, -x+.32), (x-.32, x)):
            wall(lo, hi, base, head, -z+.32, z-.32, 'z')
        for lo, hi in ((-x, -.8), (.8, x)):
            wall(lo, hi, base, head, -z, -z+.32, 'x')
        self.member('lintel', -1, 1, 2.52, 2.73, -z, -z+.32)
        wall(-.8, .8, 2.73, head, -z, -z+.32, 'x')

        # The pool extends beyond the drip line on all sides. Its bottom is
        # paved separately and sits below the surrounding walking surface.
        p, q = a+.32, b+.32
        for x0, x1, z0, z1 in ((-x, -p, -z, z), (p, x, -z, z),
                                (-p, p, -z, -q), (-p, p, q, z)):
            self.slab('paving', x0, x1, z0, z1, 0, base, module=.61)
        self.slab('basin', -p, p, -q, q, 0, .085, module=.52)
        for x0, x1, z0, z1 in ((-p, -p+.16, -q, q), (p-.16, p, -q, q),
                                (-p+.16, p-.16, -q, -q+.16), (-p+.16, p-.16, q-.16, q)):
            self.slab('rim', x0, x1, z0, z1, .085, .40, module=.65)

        for side in range(4):
            along_outer, along_inner, run_outer, run_inner = ((x, a, z, b) if side < 2 else (z, b, x, a))
            sign = (-1, 1)[side % 2]

            def place(role, u, v, s, t, bottom, top, **tags):
                points = []
                for r in (s, t):
                    half = along_outer+(along_inner-along_outer)*r
                    cross = sign*(run_outer+(run_inner-run_outer)*r)
                    for k in (u, v):
                        for dy in (bottom, top):
                            along, y = half*k, self.h-drop*r+dy
                            points.append((along, y, cross) if side < 2 else (cross, y, along))
                self.mesh(role, hull(points), side=side, **tags)

            # Tapered courses keep the mitred valley seams aligned. Wider
            # courses get more tiles, not larger ones.
            rows = ceil((run_outer-run_inner)/.43)
            for row in range(rows):
                s, t = row/rows, (row+1)/rows
                count = ceil(2*(along_outer+(along_inner-along_outer)*s)/.38)
                for i in range(count):
                    place('tile', 2*i/count-1, 2*(i+1)/count-1, s, t, -.055, 0,
                          row=row, tile=i)
            frames = ceil(2*along_outer/.72)
            for i in range(frames):
                u = 2*(i+.5)/frames-1
                # Follow the taper from the exterior wall to the roof opening.
                place('rafter', u-.058/along_outer, u+.058/along_outer, 0, 1, -.24, -.055,
                      frame=i)
            thickness = .19/(run_outer-run_inner)
            count = ceil(2*along_inner/1.1)
            for i in range(count):
                place('header', 2*i/count-1, 2*(i+1)/count-1, 1-thickness, 1,
                      -.36, -.19, joint=i)
        return self.document({'compluvium': [2*a, 2*b], 'impluvium': [2*p, 2*q], 'roof_fall': drop})


def build_document(request):
    return Atrium(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'fired-clay-brick', 'marble', 'limestone', 'oak', 'terracotta'}


def rule_checks(document, form):
    architect = Atrium(document.request)
    a, b = architect.layout()
    # Test interiors, not mere boundary contact at the basin or eaves.
    probes = [(-a, a, .085, architect.h, -b, b),
              (-.8, .8, .32, 2.52, -architect.d/2, -architect.d/2+.32)]
    for name, probe in zip(('open_rain_path', 'open_entry'), probes):
        blockers = [p.id for p in document.placements
                    if all(min(c+s/2, hi)-max(c-s/2, lo) > 1e-6
                           for c, s, lo, hi in zip(p.position, p.dimensions, probe[::2], probe[1::2]))]
        yield name, not blockers, 'The passage is clear.', 'A member blocks the passage.', blockers
    # Each roof side needs the complete set of tapering rafters.
    rafters = [p for p in document.placements if p.role == 'rafter']
    actual = Counter((p.parameters.get('side'), p.parameters.get('frame')) for p in rafters)
    expected = Counter((side, i) for side in range(4)
                       for i in range(ceil((architect.w if side < 2 else architect.d)/.72)))
    yield ('complete_rafters', actual == expected, 'All four roof fields are framed.',
           'A rafter is missing or duplicated.', [p.id for p in rafters])
