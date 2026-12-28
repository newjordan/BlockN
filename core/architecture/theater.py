"""Roman theater cutaway: radial seating and stairs facing a raised stage."""
from collections import Counter
from math import ceil, pi
import sys

from .historic import Composer, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('theater', '1.0.0', 'Roman Theater Architect')
PRODUCT = STYLE = 'roman-semicircular-theater'
SIZE = {'width': (24, 36), 'height': (3.4, 5.6), 'depth': (23, 32)}
VARIANTS = ('limestone-and-marble', 'brick-and-limestone')
KINDS = dict(core='foundation', bench='floor', stair='stair', orchestra='floor',
             stage='floor', screen='wall', pilaster='column', entablature='wall')
DEFAULT_SUBSTANCE = 'limestone'
FORMS = {PRODUCT: form(PRODUCT, 'Roman theater with semicircular seating, radial stairs, and a raised stage.',
                       (30, 4.6, 27), VARIANTS, KINDS, size=SIZE,
                       lines={'cavea-rhythm': ('three-aisles', 'five-aisles')})}


class Theater(Composer):
    module = sys.modules[__name__]
    SIZE = (3.4, 36)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        radius = self.w / 2
        rows = ceil(self.h / .46)
        # Reserve a usable orchestra even at the narrowest, tallest envelope.
        tread = min(.79 * self.vary('seat-tread', .045), (radius - 3.25) / rows)
        inner = radius - rows * tread
        aisles = 3 if verse(self.request)['cavea-rhythm'] == 'three-aisles' else 5
        return radius, self.d/2-radius, rows, tread, inner, aisles

    def bays(self, inner, aisles, radius):
        half = .47 / inner
        cuts = [0.]
        for i in range(1, aisles+1):
            center = pi*i/(aisles+1)
            cuts.extend((center-half, center+half))
        cuts.append(pi)
        for bay, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
            if bay % 2:
                # Split on the aisle centerline; the middle joint includes the exact apex.
                yield bay, True, (lo, (lo+hi)/2, hi)
            else:
                n = 2*ceil(radius*(hi-lo)/3.6)
                yield bay, False, tuple(lo+(hi-lo)*i/n for i in range(n+1))

    def substance(self, role, kind):
        if role == 'core':
            return 'roman-concrete'
        if role in ('screen', 'pilaster'):
            return 'fired-clay-brick' if self.variant == VARIANTS[1] else 'limestone'
        if role in ('bench', 'orchestra', 'entablature') and self.variant == VARIANTS[0]:
            return 'marble'
        return 'limestone'

    def compose(self):
        radius, center, rows, tread, inner, aisles = self.layout()
        rise = self.h/rows
        self.PALETTE = dict.fromkeys(KINDS, (217, 199, 170, 255))
        self.PALETTE.update(core=(157, 139, 118, 255), stage=(185, 158, 125, 255),
                            orchestra=(176, 161, 147, 255),
                            screen=(159, 89, 63, 255) if self.variant == VARIANTS[1] else (199, 181, 151, 255))
        self.PALETTE['pilaster'] = self.PALETTE['screen']

        def stone(role, a, b, low, high, start, stop, **params):
            return self.mesh(role, sector_mesh(0, center, a, b, start, stop, low, high), **params)

        # Each radial strip is founded on grade, with shallow core lifts beneath its cap.
        for bay, stair, angles in self.bays(inner, aisles, radius):
            for block, (lo, hi) in enumerate(zip(angles, angles[1:])):
                for row in range(rows):
                    r = inner + row*tread
                    for step in range(2 if stair else 1):
                        a, b = (r + tread*step/2, r + tread*(step+1)/2) if stair else (r, r+tread)
                        top = rise*(row+((step+1)/2 if stair else 1))
                        cap = top-.12
                        lifts = ceil(cap/.65)
                        for lift in range(lifts):
                            stone('core', a, b, cap*lift/lifts, cap*(lift+1)/lifts, lo, hi,
                                  bay=bay, row=row, block=block, step=step, lift=lift, unit='core')
                        stone('stair' if stair else 'bench', a, b, cap, top, lo, hi,
                              bay=bay, row=row, block=block, step=step)

        # An orchestra border frames the open central floor, represented at grade.
        n = 2*ceil(pi*inner/3.6)
        for i in range(n):
            stone('orchestra', inner-.82, inner, 0, .065, pi*i/n, pi*(i+1)/n, block=i)

        front = -self.d/2
        half = radius*.80
        stage_edge = center-.42
        self.slab('stage', -half, half, front, stage_edge, 0, .64, module=1.45)
        # The abbreviated scaenae frons is a continuous back wall with a pilaster rhythm.
        screen_h = min(self.h-.20, 3.65)
        self.ashlar('screen', (0, (.64+screen_h)/2, front+.27),
                    (half*2, screen_h-.64, .54), axis='x')
        stations = ceil(2*half/3.2)
        for i in range(stations+1):
            x = (2*i/stations-1)*(half-.34)
            self.ashlar('pilaster', (x, (.64+screen_h)/2, front+.68),
                        (.48, screen_h-.64, .28), axis='x', station=i)
        self.slab('entablature', -half, half, front, front+.9, screen_h, screen_h+.20, module=1.45)
        return self.document({'seating_rows': rows, 'radial_stairs': aisles, 'cavea_sectors': aisles+1})


def substances_for(form):
    return {'limestone', 'marble', 'fired-clay-brick', 'roman-concrete'}


def build_document(request):
    return Theater(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    theater = Theater(document.request)
    radius, center, rows, _, inner, aisles = theater.layout()
    expected = Counter((('stair' if stair else 'bench'), bay, row, block, step)
                       for bay, stair, angles in theater.bays(inner, aisles, radius)
                       for row in range(rows) for block in range(len(angles)-1)
                       for step in range(2 if stair else 1))
    pieces = [p for p in document.placements if p.role in ('bench', 'stair')]
    actual = Counter((p.role, *(p.parameters.get(k) for k in ('bay', 'row', 'block', 'step'))) for p in pieces)
    yield ('cavea_modules', actual == expected, 'All seating blocks and radial stair treads are present.',
           'A seating block or stair tread is missing or duplicated.', [p.id for p in pieces])
    # A conservative rectangular clearance zone inside the orchestra's semicircular border.
    margin = (inner-.82)*.45
    blocked = [p.id for p in document.placements
               if abs(p.position[0])-p.dimensions[0]/2 < margin
               and p.position[2]+p.dimensions[2]/2 > center+.05
               and p.position[2]-p.dimensions[2]/2 < center+margin
               and p.position[1]-p.dimensions[1]/2 < 2]
    yield ('open_orchestra', not blocked, 'The central orchestra is open.',
           'A member obstructs the central orchestra.', blocked)
