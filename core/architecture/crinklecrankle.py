"""Suffolk-inspired single-brick serpentine garden wall and open gateway."""
from collections import Counter
from math import ceil, pi, sin
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, form, roll

ARCHITECT = ArchitectInfo('crinklecrankle', '1.0.0', 'Suffolk Crinkle-Crankle Architect')
PRODUCT = STYLE = 'suffolk-crinkle-crankle-wall'
VARIANTS = ('suffolk-red', 'weathered-buff')
COPINGS = ('stone-saddleback', 'brick-on-edge')
GATE = 1.5
PIER = .46
SIZE = dict(width=(12., 40.), height=(1.8, 3.), depth=(1., 2.))
KINDS = dict(stretcher='wall', pier='wall', coping='cap', pier_cap='cap')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
SUBSTANCES = {'pier_cap': 'limestone'}
FORMS = {PRODUCT: form(PRODUCT, 'Single-brick serpentine garden wall with a fixed clear gateway.',
                       (24., 2.35, 1.6), VARIANTS, KINDS, size=SIZE, lines={'coping': COPINGS})}


class CrinkleCrankle(Poem):
    module = sys.modules[__name__]
    SIZE = (1., 40.)

    def layout(self):
        start, end = GATE/2 + PIER, self.w/2 - PIER
        return start, end, max(1, ceil((end-start)/6))

    def substance(self, role, kind):
        if role == 'coping' and self.line('coping') == COPINGS[0]:
            return 'limestone'
        return super().substance(role, kind)

    def compose(self):
        a, b, waves = self.layout()
        stone = self.line('coping') == COPINGS[0]
        red = self.variant == VARIANTS[0]
        brick = (147, 75, 53) if red else (179, 147, 105)
        cap = (172, 158, 132, 255) if red else (148, 137, 119, 255)
        self.PALETTE = dict(pier=brick+(255,), pier_cap=cap,
                            coping=cap if stone else brick+(255,))
        top = self.h-.21
        courses = ceil(top/.076)
        n = ceil((b-a)/.215)
        coping_half = .104 if stone else .082
        amp = self.d/2-coping_half
        # The two runs turn independently away from the opening, then meet square-ended piers.
        for side in (-1, 1):
            shift = .48*self.vary(f'wave-bias:{side}', .12)
            pitch = (b-a)/waves

            def center(x):
                u = (x-a)/pitch
                i = int(u)
                f = u-i
                phase = .5*f/shift if f < shift else .5+.5*(f-shift)/(1-shift)
                return side*amp*sin(2*pi*phase)

            extrema = [a+pitch*(i+f) for i in range(waves) for f in (shift/2, (1+shift)/2)]

            def piece(role, l, r, y0, y1, half, cuts=(), ridge=0., **tags):
                pts = [(side*x, y, center(x)+dz) for x in (l, *cuts, r)
                       for y in (y0, y1) for dz in (-half, half)]
                if ridge:
                    pts.extend((side*x, y1+ridge, center(x)) for x in (l, *cuts, r))
                self.mesh(role, hull(pts), side=side, **tags)

            for j in range(courses):
                y0, y1 = top*j/courses, top*(j+1)/courses
                for k, (l, r) in enumerate(_bond(a, b, n, j % 2)):
                    # Recessed head joints leave the alternating stretcher bond visible.
                    tone = self.pick(f'clay:{side}:{j}:{k}', (-12, -6, 0, 4, 9))
                    self.PALETTE['stretcher'] = tuple(v+tone for v in brick)+(255,)
                    piece('stretcher', l if l == a else l+.002, r if r == b else r-.002,
                          y0, y1, .054, course=j, brick=k)
                for k, (l, r) in enumerate(((GATE/2, a), (b, self.w/2))):
                    # Alternate orientation of the stretchers and closers in each square pier.
                    def pier_unit(x0, x1, z0, z1):
                        self.member('pier', min(side*x0, side*x1), max(side*x0, side*x1),
                                    y0, y1, z0, z1, course=j, side=side, pier=k)

                    for row in range(4):
                        s, t = row*PIER/4, (row+1)*PIER/4
                        # Alternate the joint in each row, then turn the bond next course.
                        offsets = (0., .115, .345, PIER) if row % 2 else (0., .23, PIER)
                        for u, v in zip(offsets, offsets[1:]):
                            if (j+k) % 2:
                                pier_unit(l+s, l+t, u-PIER/2, v-PIER/2)
                            else:
                                pier_unit(l+u, l+v, s-PIER/2, t-PIER/2)
            for k, (l, r) in enumerate(_bond(a, b, ceil((b-a)/(.46 if stone else .108)), False)):
                piece('coping', l, r, top, top+(.076 if stone else .125), coping_half,
                      cuts=[x for x in extrema if l < x < r], ridge=.064 if stone else 0., unit=k)
            for k, (l, r) in enumerate(((GATE/2, a), (b, self.w/2))):
                self.member('pier_cap', min(side*l, side*r), max(side*l, side*r),
                            top, self.h, -.23, .23, side=side, pier=k)
        return self.document({'coping': self.line('coping'), 'gate_clear_width': GATE,
                              'waves_per_run': waves, 'brick_courses': courses})


def build_document(request):
    return CrinkleCrankle(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    intrusions = [p.id for p in document.placements
                  if abs(p.position[0])-p.dimensions[0]/2 < GATE/2-1e-7]
    yield ('clear_gateway', not intrusions, 'The gateway stays clear.',
           'A member intrudes into the gateway.', intrusions)
    piers = Counter((p.parameters['side'], p.parameters['pier'])
                    for p in document.placements if p.role == 'pier_cap')
    yield ('terminated_runs', piers == Counter((s, k) for s in (-1, 1) for k in range(2)),
           'Both wall runs end in capped piers.', 'A pier cap is missing or duplicated.', [])
