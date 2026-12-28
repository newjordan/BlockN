"""An Appalachian stone springhouse with a dry walk beside flow-through troughs."""
from math import ceil, hypot
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('springhouse', '1.0.0', 'Appalachian Stone Springhouse Architect')
PRODUCT = STYLE = 'appalachian-stone-springhouse'
CHANNELS = ('single-side', 'twin-flanking')
VARIANTS = ('grey-limestone-and-slate', 'buff-sandstone-and-shakes')
KINDS = dict(flags='floor', wall='wall', lintel='beam', curb='wall',
             rafter='beam', batten='beam', covering='roof')
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = dict(rafter='softwood', batten='softwood', covering='slate')
FORMS = {PRODUCT: form(PRODUCT, 'Coursed springhouse with through-flow cooling troughs.',
                       (4.6, 3.9, 6.8), VARIANTS, KINDS,
                       lines={'channels': CHANNELS},
                       size=dict(width=(3.8, 6), height=(3.5, 4.8), depth=(4.4, 10)))}
random_controls = controls_for(sys.modules[__name__])
FLAG, THICK, OVERHANG = .14, .40, .20
DOOR_W, DOOR_H, CHANNEL_W, CHANNEL_H = .96, 1.90, .46, .22


class Springhouse(Poem):
    module = sys.modules[__name__]
    SIZE = (3.5, 10.)

    def substance(self, role, kind):
        if self.variant == VARIANTS[1]:
            if role == 'covering':
                return 'cedar'
            if KINDS[role] != 'beam' or role == 'lintel':
                return 'sandstone'
        return super().substance(role, kind)

    def plan(self):
        x, z = self.w/2-OVERHANG, self.d/2-OVERHANG
        c = x-THICK-.40
        channels = (-c, c) if self.line('channels') == CHANNELS[1] else (-c,)
        return x, z, channels

    def openings(self, front):
        channels = [(c-CHANNEL_W/2, c+CHANNEL_W/2, FLAG+CHANNEL_H)
                    for c in self.plan()[2]]
        return sorted(channels + ([(-DOOR_W/2, DOOR_W/2, FLAG+DOOR_H)] if front else []))

    def compose(self):
        buff = self.variant == VARIANTS[1]
        self.PALETTE = dict(wall=(166, 135, 98, 255) if buff else (124, 128, 119, 255),
                            flags=(108, 100, 84, 255), curb=(120, 117, 99, 255),
                            lintel=(151, 141, 120, 255), rafter=(100, 75, 52, 255),
                            batten=(105, 81, 58, 255),
                            covering=(125, 94, 65, 255) if buff else (59, 67, 75, 255))
        x, z, channels = self.plan()
        a, b = self.w/2, self.d/2
        eave = self.h-(self.h-2.48)*self.vary('roof-rise', .09)
        pitch = (self.h-eave)/a

        def roof(u):
            return self.h-pitch*abs(u)

        plate = roof(x)-.17
        self.slab('flags', -x, x, -z, z, 0, FLAG, module=.68)
        # Two rows of curb stones define the wet lane, leaving a dry central approach.
        for c in channels:
            for edge, direction in ((c-CHANNEL_W/2, -1), (c+CHANNEL_W/2, 1)):
                l, r = sorted((edge, edge+direction*.11))
                self.slab('curb', l, r, -z+THICK, z-THICK, FLAG, FLAG+CHANNEL_H,
                          module=.65)

        for face in ('front', 'rear', 'left', 'right'):
            end = face in ('front', 'rear')
            cross = (-1 if face in ('front', 'left') else 1)*((z if end else x)-THICK/2)
            span = x if end else z-THICK
            openings = self.openings(face == 'front') if end else []

            def point(u, y, v):
                return (u, y, cross+v) if end else (cross+v, y, u)

            def block(role, l, r, lo, hi, **tags):
                p, q = point(l, lo, -THICK/2), point(r, hi, THICK/2)
                self.member(role, p[0], q[0], lo, hi, p[2], q[2], face=face, **tags)

            bands = sorted({FLAG, plate, *(FLAG+.24*i for i in range(1, ceil((plate-FLAG)/.24))),
                            *(y for _, _, hi in openings for y in (hi, hi+.14))})
            for row, (lo, hi) in enumerate(zip(bands, bands[1:])):
                start = -span
                cuts = []
                for l, r, head in openings:
                    if lo < head+.14:
                        bearing = .09 if lo >= head else 0
                        cuts.append((start, l-bearing))
                        start = r+bearing
                cuts.append((start, span))
                for l, r in cuts:
                    for left, right in _bond(l, r, ceil((r-l)/.56), row%2):
                        block('wall', left, right, lo, hi, course=row)
            for l, r, head in openings:
                block('lintel', l-.09, r+.09, head, head+.14)
            if end:
                # Each triangular gable is cut into horizontal courses with raked ends.
                peak = self.h-.17
                count = ceil((peak-plate)/.24)
                for row in range(count):
                    lo, hi = (plate+(peak-plate)*k/count for k in (row, row+1))
                    reach = (peak-lo)/pitch
                    for side in (-1, 1):
                        for l, r in _bond(0, reach, ceil(reach/.56), row%2):
                            section = [(l, lo), (r, lo), (r, min(hi, peak-pitch*r))]
                            knee = (peak-hi)/pitch
                            if l < knee < r:
                                section.append((knee, hi))
                            section.append((l, min(hi, peak-pitch*l)))
                            self.mesh('wall', hull([point(side*u, y, v) for u, y in section
                                                   for v in (-THICK/2, THICK/2)]),
                                      face=face, gable=True, course=row)

        for side in (-1, 1):
            def strip(role, l, r, near, far, top, bottom, head_drop=0, **tags):
                self.mesh(role, hull([(side*u, roof(u)-drop, v)
                                      for u, inset in ((near, head_drop), (far, 0))
                                      for v in (l, r) for drop in (top+inset, bottom)]),
                          slope=side, **tags)

            frames = ceil(2*z/.67)
            for k in range(frames+1):
                v = -z+.05+(2*z-.10)*k/frames
                strip('rafter', v-.045, v+.045, .015, a-.035, .105, .275)
            courses = ceil(hypot(a, self.h-eave)/.29)
            step = a/courses
            for k in range(courses):
                near = k*step
                far = min(a, (k+1.15)*step)
                for l, r in _bond(-b, b, ceil(2*b/.36), k%2):
                    strip('covering', l, r, near, far, 0, .048,
                          head_drop=.025 if k else 0, course=k)
                for l, r in _bond(-z, z, ceil(2*z/2.0), k%2):
                    strip('batten', l, r, near+.2*step, near+.5*step, .045, .12, course=k)
        return self.document(dict(clear_door=[DOOR_W, DOOR_H], channel_width=CHANNEL_W))


def build_document(request):
    return Springhouse(request).compose()


def rule_checks(document, _form):
    springhouse = Springhouse(document.request)
    _, z, channels = springhouse.plan()
    solids = [p for p in document.placements if p.role in ('wall', 'lintel', 'curb')]

    def blockers(left, right, low, high, start, stop):
        box = ((left, right), (low, high), (start, stop))
        return [p.id for p in solids if all(
            center+size/2 > lo+1e-7 and center-size/2 < hi-1e-7
            for center, size, (lo, hi) in zip(p.position, p.dimensions, box))]

    blocked = blockers(-DOOR_W/2, DOOR_W/2, FLAG, FLAG+DOOR_H, -z, -z+THICK)
    yield ('clear_entry', not blocked, 'The central threshold is clear.',
           'The entry is obstructed.', blocked)
    blocked = [pid for c in channels for pid in blockers(
        c-CHANNEL_W/2, c+CHANNEL_W/2, FLAG, FLAG+CHANNEL_H, -z, z)]
    yield ('through_channels', not blocked, 'Cooling lanes run clear between both end walls.',
           'A cooling lane is blocked.', blocked)
