"""São Paulo bandeirista house: thick earth walls shelter a recessed alpendre."""
from math import ceil
import sys

from .masonry import MAX_STRETCHER
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('bandeirista', '1.0.0', 'Paulista Bandeirista House Architect')
PRODUCT = STYLE = 'paulista-bandeirista-house'
PORCHES = ('open-alpendre', 'railed-alpendre')
VARIANTS = ('limewashed-earth-and-red-tile', 'ochre-earth-and-weathered-tile')
KINDS = dict(plinth='foundation', paving='floor', earth='wall', post='column',
             lintel='beam', rail='beam', baluster='column', shutter='window',
             rafter='beam', tile='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(plinth='granite', paving='terracotta', earth='earth-fill', tile='terracotta')
FORMS = {PRODUCT: form(PRODUCT, 'Rammed-earth house with a recessed central porch and four roof slopes.',
                       (12, 5.4, 8), VARIANTS, KINDS.keys()-{'rail', 'baluster'},
                       lines={'porch': PORCHES}, size=dict(width=(10, 18), height=(5, 7), depth=(6, 9)))}
random_controls = controls_for(sys.modules[__name__])
FLOOR, PORCH, ENTRY, HEAD, WALL = .28, 3.6, 1.20, 2.08, .48


class Bandeirista(Poem):
    module = sys.modules[__name__]
    SIZE = (5, 18)

    def compose(self):
        ochre = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (82, 61, 43, 255)) | dict(
            earth=(194, 151, 106, 255) if ochre else (228, 215, 186, 255),
            tile=(124, 78, 63, 255) if ochre else (167, 80, 52, 255),
            plinth=(119, 113, 104, 255), paving=(142, 102, 75, 255),
            shutter=(84, 100, 89, 255) if ochre else (63, 91, 102, 255))
        a, b = self.w/2, self.d/2
        x, z = a-.45, b-.45
        recess = -z+1.85
        rise = min(self.h-3.28, .47*b*self.vary('roof-pitch', .12))
        eave = self.h-rise
        wall_top = eave-.105
        self.slab('plinth', -x-.31, x+.31, -z-.31, z+.31, 0, .20, module=1.15)
        self.slab('paving', -x-.28, x+.28, -z-.28, z+.28, .20, FLOOR, module=.42)

        def member(role, axis, l, r, low, high, cross, thickness, **tags):
            if axis == 'x':
                self.member(role, l, r, low, high, cross-thickness/2, cross+thickness/2, **tags)
            else:
                self.member(role, cross-thickness/2, cross+thickness/2, low, high, l, r, **tags)

        def wall(axis, cross, l, r, openings=(), face=None):
            levels = sorted({FLOOR, wall_top, *(v for _, _, s, h in openings for v in (s, h))})
            for bottom, top in zip(levels, levels[1:]):
                gaps = [(p, q) for p, q, s, h in openings if bottom >= s and top <= h]
                edges = [l, *(v for p, q in sorted(gaps) for v in (p, q)), r]
                n = ceil((top-bottom)/.54)
                for p, q in zip(edges[::2], edges[1::2]):
                    for j in range(n):
                        # Successive shuttering lengths in a single compacted lift.
                        panels = ceil((q-p)/MAX_STRETCHER)
                        for k in range(panels):
                            member('earth', axis, p+(q-p)*k/panels, p+(q-p)*(k+1)/panels,
                                   bottom+(top-bottom)*j/n, bottom+(top-bottom)*(j+1)/n,
                                   cross, WALL, face=face, construction='rammed earth lift')
            for p, q, s, h in openings:
                member('lintel', axis, p-.16, q+.16, h, h+.12, cross, WALL+.026)
                if s > FLOOR:
                    member('lintel', axis, p-.08, q+.08, s-.07, s, cross, WALL+.045)
                    for y in (s, h-.065):
                        member('lintel', axis, p-.015, q+.015, y, y+.065, cross, .082)
                    for j in range(6):
                        u = p+(q-p)*j/6+.009
                        member('shutter', axis, u, p+(q-p)*(j+1)/6-.009,
                               s+.022, h-.022, cross, .047)

        def windows(l, r):
            count = ceil((r-l)/3.7)
            for i in range(count):
                mid = l+(r-l)*(i+.5)/count
                yield mid-.43, mid+.43, FLOOR+.96, FLOOR+1.95

        for side in (-1, 1):
            wall('z', side*x, -z, z, tuple(windows(-z, z)), 'end')
            l, r = (-x, -PORCH/2) if side < 0 else (PORCH/2, x)
            wall('x', -z, l, r, tuple(windows(l, r)), 'wing')
            wall('z', side*(PORCH/2+WALL/2), -z+WALL/2, recess-WALL/2, face='porch-return')
        wall('x', z, -x, x, tuple(windows(-x, x)), 'rear')
        wall('x', recess, -PORCH/2-WALL, PORCH/2+WALL,
             ((-ENTRY/2, ENTRY/2, FLOOR, FLOOR+HEAD),), 'porch-back')
        member('lintel', 'x', -PORCH/2-.16, PORCH/2+.16, wall_top-.24, wall_top, -z, .29)
        for side in (-1, 1):
            u = side*.91
            member('post', 'x', u-.09, u+.09, FLOOR, wall_top-.24, -z, .18)
        if self.line('porch') == PORCHES[1]:
            for l, r in ((-PORCH/2, -1.), (1., PORCH/2)):
                for y in (FLOOR+.13, FLOOR+.77):
                    member('rail', 'x', l, r, y, y+.075, -z, .08)
                for i in range(1, 5):
                    u = l+(r-l)*i/5
                    member('baluster', 'x', u-.025, u+.025, FLOOR+.19, FLOOR+.79, -z, .05)

        ridge = a-b*.91
        left, right = (-ridge, self.h, 0), (ridge, self.h, 0)
        fl, fr, rl, rr = (-a, eave, -b), (a, eave, -b), (-a, eave, b), (a, eave, b)
        for face, corners in enumerate(((fl, fr, right, left), (rr, rl, left, right),
                                        (rl, fl, left), (fr, rr, right))):
            self.roof_plane('tile', corners, thickness=.07, course=.36, piece=.28,
                            rafter='rafter', spacing=.65, section=(.085, .15), slope=face)
        return self.document(dict(porch_width=PORCH, entrance=[ENTRY, HEAD], roof_rise=rise))


def build_document(request):
    return Bandeirista(request).compose()


def rule_checks(document, _form):
    parts = document.placements
    blockers = [p.id for p in parts if (p.parameters.get('face') == 'porch-back' or
                p.role in {'post', 'rail', 'baluster'}) and
                abs(p.position[0])-p.dimensions[0]/2 < ENTRY/2-1e-7 and
                p.position[1]-p.dimensions[1]/2 < FLOOR+HEAD-1e-7]
    yield ('porch_access', not blockers, 'Central approach and recessed entry are clear.',
           'Members block the central approach or recessed entry.', blockers)
    slopes = {p.parameters.get('slope') for p in parts if p.role == 'tile'}
    yield ('four_slopes', slopes == set(range(4)), 'All four roof slopes are tiled.',
           'The tiled hip is incomplete.', [])
