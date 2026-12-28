"""Midwestern double corn crib: two ventilated bins flank a wagon passage."""
from math import ceil
import sys

from .historic import _bond, oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('corncrib', '1.0.0', 'Midwestern Double Corn Crib Architect')
PRODUCT = STYLE = 'midwestern-double-corn-crib'
VARIANTS = ('barn-red-and-charcoal', 'weathered-oak-and-silver')
SCREENS = ('horizontal-slats', 'vertical-slats')
KINDS = dict(pier='foundation', post='column', sill='beam', deck='floor',
             rail='beam', slat='wall', tie='beam', rafter='beam', purlin='beam', sheet='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(pier='limestone', sheet='wrought-iron')
FORMS = {PRODUCT: form(PRODUCT, 'Paired raised bins beneath a drive-through gable.',
                       (8., 6., 10.), VARIANTS, KINDS, lines={'screen': SCREENS},
                       size=dict(width=(6.8, 10.), height=(5.6, 7.2), depth=(6., 16.)))}
random_controls = controls_for(sys.modules[__name__])
ALLEY, CLEAR, FLOOR = 3.2, 3.25, .55


def units(a, b, maximum):
    return _bond(a, b, ceil((b-a)/maximum), False)


class CornCrib(Poem):
    module = sys.modules[__name__]
    SIZE = (5.6, 16.)

    def compose(self):
        red = self.variant == VARIANTS[0]
        self.PALETTE = dict.fromkeys(KINDS, (107, 78, 55, 255))
        self.PALETTE.update(slat=(141, 57, 44, 255) if red else (149, 135, 113, 255),
                            pier=(158, 148, 123, 255),
                            sheet=(59, 65, 72, 255) if red else (153, 159, 155, 255))
        a, b = self.w/2, self.d/2
        x, z = a-.30, b-.30
        rise = min(min(1.95, a*.40) * self.vary('pitch', .10), self.h-CLEAR-.36)
        eave = self.h-rise
        top = eave-.22
        gap = .034
        horizontal = self.line('screen') == SCREENS[0]

        def height(u):
            return self.h-(self.h-eave)*abs(u)/a

        def slope(role, l, r, s, t, drop, thickness, **tags):
            yl, yr = height(l)-drop, height(r)-drop
            self.mesh(role, oriented_profile([(l, yl-thickness), (r, yr-thickness),
                                               (r, yr), (l, yl)], t-s, 'x', 0, (s+t)/2), **tags)

        bays = list(units(-z, z, 2.1))
        stations = [bays[0][0], *(t for _, t in bays)]
        roof_bays = [-b, *stations, b]
        for side, (l, r) in enumerate(((-x, -ALLEY/2-.14), (ALLEY/2+.14, x))):
            for i, t in enumerate(stations):
                for u in (l, r):
                    inset = .07 if u == l else -.07
                    p = u+inset
                    self.member('pier', p-.14, p+.14, 0, .30, t-.17, t+.17, bin=side)
                    self.member('post', p-.07, p+.07, .42, top, t-.07, t+.07, bin=side)
                self.member('sill', l, r, .30, FLOOR-.045, t-.085, t+.085, bin=side)
            for i, (s, t) in enumerate(bays):
                for j, (p, q) in enumerate(units(l, r, .23)):
                    self.member('deck', p, q, FLOOR-.045, FLOOR, s, t, bin=side, bay=i, board=j)

            def screen(start, stop, normal, along_x):
                centre = 0 if along_x else (l+r)/2
                inward = .056 if normal < centre else -.056

                def bar(role, p, q, low, high):
                    normal_at = normal + inward if role == 'rail' else normal
                    if along_x:
                        self.member(role, p, q, low, high, normal_at-.028, normal_at+.028, bin=side)
                    else:
                        self.member(role, normal_at-.028, normal_at+.028, low, high, p, q, bin=side)

                for y in (FLOOR, (top+FLOOR)/2, top-.08):
                    bar('rail', start, stop, y, y+.08)
                if horizontal:
                    for p, q in units(FLOOR, top, .171):
                        bar('slat', start, stop, p+gap/2, q-gap/2)
                else:
                    for p, q in units(start, stop, .171):
                        bar('slat', p+gap/2, q-gap/2, FLOOR, top)

            for s, t in bays:
                for u in (l+.042, r-.042):
                    screen(s, t, u, False)
            for t in (-z, z):
                screen(l, r, t, True)

        for i, t in enumerate(stations):
            self.member('tie', -x, x, top-.12, top+.04, t-.064, t+.064, frame=i)
            for l, r in ((-a, 0), (0, a)):
                slope('rafter', l, r, t-.045, t+.045, .085, .24, frame=i)
        for l, r in ((-a, 0), (0, a)):
            runs = list(units(l, r, .64))
            for p, q in runs:
                for s, t in zip(roof_bays, roof_bays[1:]):
                    slope('purlin', (p+q)/2-.045, (p+q)/2+.045, s, t, .015, .075)
            for p, q in units(l, r, 2.):
                for s, t in units(-b, b, .78):
                    slope('sheet', p, q, s, t, 0, .016)
        return self.document(dict(wagon_alley=[ALLEY, CLEAR], slat_gap=gap, frames=len(stations)))


def build_document(request):
    return CornCrib(request).compose()


def rule_checks(document, _form):
    blocked = [p.id for p in document.placements
               if abs(p.position[0])-p.dimensions[0]/2 < ALLEY/2-1e-7
               and p.position[1]-p.dimensions[1]/2 < CLEAR-1e-7]
    yield ('clear_wagon_alley', not blocked, 'The wagon alley runs unobstructed through both ends.',
           'A member intrudes into the wagon alley.', blocked)
