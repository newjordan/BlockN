"""Faroese hjallur: wind passes through spaced battens around a covered drying room."""
from math import ceil
import sys

from .historic import _bond, oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('hjallur', '1.0.0', 'Faroese Hjallur Architect')
PRODUCT = STYLE = 'faroese-hjallur-drying-shed'
VARIANTS = ('tarred-pine-and-grey-stone', 'silver-pine-and-brown-stone')
SCREENS = ('open-battens', 'close-battens')
KINDS = dict(pier='foundation', sill='beam', deck='floor', post='column',
             rail='beam', batten='wall', rafter='beam', board='roof', rack='beam')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(pier='basalt')
FORMS = {PRODUCT: form(PRODUCT, 'Batten-screened timber drying shed on stone pads.',
                       (3.8, 3.6, 6.), VARIANTS, KINDS, lines={'screen': SCREENS},
                       size=dict(width=(2.8, 5.), height=(3.3, 4.4), depth=(4., 10.)))}
random_controls = controls_for(sys.modules[__name__])
DOOR, HEAD, FLOOR = .94, 2.02, .36


class Hjallur(Poem):
    module = sys.modules[__name__]
    SIZE = (2.8, 10.)

    def compose(self):
        silver = self.variant == VARIANTS[1]
        wood = (145, 138, 123, 255) if silver else (91, 67, 52, 255)
        self.PALETTE = dict.fromkeys(KINDS, wood)
        self.PALETTE.update(pier=(117, 101, 88, 255) if silver else (89, 94, 97, 255),
                            board=(99, 104, 104, 255) if silver else (56, 57, 54, 255),
                            rack=(174, 151, 117, 255), deck=(135, 115, 90, 255))
        x, z = self.w/2-.24, self.d/2-.24
        rise = self.w*.145*self.vary('gable-rise', .12)

        def roof(u):
            return self.h-rise*abs(u)/(self.w/2)

        eave = roof(x)-.22
        bays = ceil(2*z/1.65)
        stations = [-z+2*z*i/bays for i in range(bays+1)]
        pitch = .22*self.vary('screen-pitch', .08)
        gap = .055 if self.line('screen') == SCREENS[0] else .025

        def slope(role, a, b, c, d, drop, thickness, **tags):
            ya, yb = roof(a)-drop, roof(b)-drop
            self.mesh(role, oriented_profile([(a, ya-thickness), (b, yb-thickness),
                                               (b, yb), (a, ya)], d-c, 'x', 0, (c+d)/2), **tags)

        for i, t in enumerate(stations):
            for u in (-x, x):
                self.member('pier', u-.18, u+.18, 0, .21, t-.18, t+.18, frame=i)
                self.member('post', u-.07, u+.07, FLOOR, eave+.07, t-.07, t+.07, frame=i)
            self.member('sill', -x-.08, x+.08, .21, FLOOR-.05, t-.07, t+.07, frame=i)
            self.member('rail', -x-.065, x+.065, eave-.29, eave-.236,
                        t-.056, t+.056, frame=i)
            for a, b in ((-self.w/2, 0), (0, self.w/2)):
                slope('rafter', a, b, t-.045, t+.045, .042, .14, frame=i)
        for a, b in _bond(-z-.07, z+.07, ceil((2*z+.14)/.19), False):
            self.member('deck', -x-.07, x+.07, FLOOR-.05, FLOOR, a, b)
        for side in (-1, 1):
            u = side*x
            for a, b in zip(stations, stations[1:]):
                for y in (FLOOR+.18, eave-.08):
                    self.member('rail', u-.068, u+.068, y-.033, y+.033, a+.07, b-.07)
                for c, d in _bond(a+.07, b-.07, ceil((b-a-.14)/pitch), False):
                    self.member('batten', u-.018, u+.018, FLOOR+.04, eave,
                                c+gap/2, d-gap/2, face='side')
        for t in (-z, z):
            front = t < 0
            spans = ((-x+.07, -DOOR/2), (DOOR/2, x-.07)) if front else ((-x+.07, x-.07),)
            for a, b in spans:
                self.member('rail', a, b, FLOOR+.13, FLOOR+.20, t-.045, t+.045)
                for c, d in _bond(a, b, ceil((b-a)/pitch), False):
                    l, r = c+gap/2, d-gap/2
                    self.member('batten', l, r, FLOOR+.04, min(roof(l), roof(r))-.18,
                                t-.019, t+.019, face='front' if front else 'rear')
            base = FLOOR+HEAD if front else eave
            self.member('rail', -x+.07, x-.07, base, base+.09, t-.05, t+.05)
            if front:
                for l, r in ((-DOOR/2-.075, -DOOR/2), (DOOR/2, DOOR/2+.075)):
                    self.member('post', l, r, FLOOR, base, t-.06, t+.06, face='front')
                for c, d in _bond(-DOOR/2, DOOR/2, ceil(DOOR/pitch), False):
                    l, r = c+gap/2, d-gap/2
                    self.member('batten', l, r, base+.09, min(roof(l), roof(r))-.18,
                                t-.019, t+.019, face='front')
        for a, b in zip(stations, stations[1:]):
            for u in (-.65*x, -.44*x, .44*x, .65*x):
                self.member('rack', u-.024, u+.024, eave-.27, eave-.222, a, b)
        for start, stop in ((-self.w/2, 0), (0, self.w/2)):
            for a, b in _bond(start, stop, ceil((stop-start)/.23), False):
                slope('board', a, b, -self.d/2, self.d/2, 0, .042)
        return self.document(dict(frames=len(stations), screen_gap=gap, doorway=[DOOR, HEAD]))


def build_document(request):
    return Hjallur(request).compose()


def rule_checks(document, _form):
    blocked = [p.id for p in document.placements if p.parameters.get('face') == 'front'
               and abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-7
               and p.position[1]-p.dimensions[1]/2 < FLOOR+HEAD-1e-7]
    yield ('clear_drying_room_entry', not blocked, 'Fixed-width entry is clear.',
           'A member obstructs the drying room entry.', blocked)
