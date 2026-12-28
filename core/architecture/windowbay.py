"""Medieval castle chamber window: deep splayed reveals and opposed stone seats."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('windowbay', '1.0.0', 'Medieval Castle Window Bay Architect')
PRODUCT = STYLE = 'medieval-castle-window-bay'
SIZE = dict(width=(3.4, 6.2), height=(2.9, 4.8), depth=(1.35, 2.65))
VARIANTS = ('pale-limestone', 'red-sandstone')
PROFILES = ('close-splay', 'wide-splay')
KINDS = dict(flags='floor', jamb='wall', sill_wall='wall', sill='wall',
             bench_base='wall', bench='wall', lintel='wall', chamber_lintel='beam', headwall='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Deep castle chamber window with paired seats and a splayed reveal.',
                       (4.2, 3.4, 1.85), VARIANTS, KINDS, size=SIZE,
                       lines={'reveal-profile': PROFILES})}
FLOOR, SEAT, SILL, HEAD = .18, .64, 1.11, 2.43
FACE = .29


class WindowBay(Composer):
    module = sys.modules[__name__]
    SIZE = (1.35, 6.2)
    TIMBER_KINDS = frozenset({'beam'})


    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        light = .42 * self.vary('light-width', .08)
        room = 1.29 if verse(self.request)['reveal-profile'] == 'wide-splay' else 1.12
        return light, room

    def substance(self, role, kind):
        if role == "chamber_lintel":
            return "oak"
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        light, room = self.layout()
        edge, outside, inside = self.w/2, -self.d/2, self.d/2
        shoulder = outside+FACE
        red = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (163, 111, 85, 255) if red else (186, 177, 153, 255))
        self.PALETTE.update(dict.fromkeys(('bench', 'sill', 'lintel'),
                                         (195, 135, 107, 255) if red else (222, 211, 184, 255)))

        self.PALETTE['chamber_lintel'] = (106, 76, 49, 255)

        def masonry(role, a, b, low, high, c, d, warp=None):
            self.ashlar(role, ((a+b)/2, (low+high)/2, (c+d)/2),
                        (b-a, high-low, d-c), warp=warp,
                        grade="presentation" if warp is not None else None)

        def fit(a, b, c, d, near_a, near_b):
            # Map the end section of each member to the splayed cross-section.
            def warp(v):
                v = v.copy()
                x = (v[:, 0]-a)/(b-a)
                z = (v[:, 2]-c)/(d-c)
                v[:, 0] += (1-z)*((1-x)*(near_a-a)+x*(near_b-b))
                return v
            return warp

        self.slab('flags', -edge, edge, outside, inside, 0, FLOOR, module=.65)
        masonry('sill_wall', -light, light, FLOOR, SILL-.12, outside, shoulder)
        self.member('sill', -light, light, SILL-.12, SILL, outside, shoulder)
        for side in (-1, 1):
            span = lambda a, b: sorted((side*a, side*b))
            masonry('jamb', *span(light, edge), FLOOR, HEAD, outside, shoulder)
            # Course from the widest masonry section, then contract toward
            # the chamber so the warp cannot expand a whole row of stretchers.
            a, b = span(light, edge)
            masonry('jamb', a, b, FLOOR, HEAD, shoulder, inside,
                    fit(a, b, inside, shoulder, *span(room, edge)))

            # Seats stop short of the light, where the reveal becomes too narrow.
            start = shoulder+.43*(inside-shoulder)
            wall = light+.43*(room-light)
            a, b = span(room-.36, room)
            warp = fit(a, b, start, inside, *span(wall-.27, wall))
            masonry('bench_base', a, b, FLOOR, SEAT-.12, start, inside, warp)
            self.slab('bench', a, b, start, inside, SEAT-.12, SEAT, module=.75, warp=warp)

        # A short dressed window head outside; separate oak lintels
        # span the wider recess on the chamber side.
        sections = ceil((inside-shoulder)/.36)
        cuts = [shoulder+(inside-shoulder)*i/sections for i in range(sections+1)]
        for c, d in [(outside, shoulder), *zip(cuts, cuts[1:])]:
            span = light + (room-light)*max(0, (d-shoulder)/(inside-shoulder)) + .19
            role = 'lintel' if c == outside else 'chamber_lintel'
            self.member(role, -span, span, HEAD, HEAD+.19, c, d)
            for a, b in ((-edge, -span), (span, edge)):
                masonry('headwall', a, b, HEAD, HEAD+.19, c, d)
        masonry('headwall', -edge, edge, HEAD+.19, self.h, outside, inside)
        return self.document(dict(exterior_light=2*light, chamber_reveal=2*room,
                                  seat_height=SEAT, sill_height=SILL))


def build_document(request):
    return WindowBay(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'sandstone', 'oak'}


def rule_checks(document, form):
    bay = WindowBay(document.request)
    light, _ = bay.layout()

    def key(p):
        return (p.role, p.position, p.dimensions,
                tuple(map(tuple, p.parameters.get('vertices', ()))),
                tuple(map(tuple, p.parameters.get('faces', ()))))

    expected = bay.compose().placements
    observed = [p for p in document.placements if p.role in KINDS]
    intact = Counter(map(key, expected)) == Counter(map(key, observed))
    yield ('windowbay_fitted_members', intact, 'The fitted reveals and paired seats are complete.',
           'Window members are missing, duplicated or altered.', [p.id for p in observed] if not intact else [])
    outside = -bay.d/2
    openings = [((-light+.02, SILL+.02, outside), (light-.02, HEAD-.02, bay.d/2)),
                ((-.30, FLOOR+.02, outside+FACE+.02), (.30, SILL, bay.d/2))]
    blocked = [p.id for p in document.placements if any(
        all(c+s/2 > lo+1e-6 and c-s/2 < hi-1e-6 for c, s, lo, hi in
            zip(p.position, p.dimensions, low, high)) for low, high in openings)]
    yield ('windowbay_open_light', not blocked, 'The daylight opening and seat approach are clear.',
           'A member blocks the window or the seat approach.', blocked)
