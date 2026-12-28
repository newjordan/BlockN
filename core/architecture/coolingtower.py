"""Natural-draft cooling tower: an open hyperbolic shell on concrete rakers."""
from collections import Counter
from math import ceil, cos, hypot, sin, tau
import sys

from .historic import hull, sector_mesh
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('coolingtower', '1.0.0', 'Hyperbolic Cooling Tower Architect')
PRODUCT = STYLE = 'hyperbolic-natural-draft-cooling-tower'
VARIANTS = ('pale-cast-concrete', 'weathered-grey-concrete')
SUPPORTS = ('paired-v-rakers', 'single-rakers')
SIZE = dict(width=(24., 64.), height=(32., 90.), depth=(24., 64.))
KINDS = dict(footing='foundation', raker='column', inlet_ring='beam', shell_lift='wall', rim='beam')
DEFAULT_SUBSTANCE = 'cast-concrete'
FORMS = {PRODUCT: form(PRODUCT, 'Open-throated hyperbolic concrete shell above a continuous air intake.',
                       (34., 48., 34.), VARIANTS, KINDS, size=SIZE,
                       ratios={'height/width': (1.1, 1.65), 'depth/width': (.96, 1.04)},
                       lines={'support': SUPPORTS})}
random_controls = controls_for(sys.modules[__name__])


class CoolingTower(Poem):
    module = sys.modules[__name__]
    SIZE = (24., 90.)

    def compose(self):
        paired = self.line('support') == SUPPORTS[0]
        base = (185, 179, 165) if self.variant == VARIANTS[0] else (134, 139, 137)
        self.PALETTE = dict.fromkeys(KINDS, (*base, 255))
        r, stretch = self.w/2, self.d/self.w
        inlet = self.h*.13
        shell_base, shell_top = inlet+.76, self.h-.44
        throat = shell_base+(shell_top-shell_base)*.74*self.vary('throat-height', .055)
        waist = r*.58*self.vary('throat-radius', .09)
        slope = ((r-.24)**2-waist**2)**.5/(throat-inlet)

        def radius(y):
            return hypot(waist, slope*(y-throat))

        # A shared angular grid lets adjoining pours meet without cracks, including at the rings.
        bays = max(12, 4*ceil(tau*r/24))
        sectors = 2*bays
        below = ceil((throat-shell_base)/2.4)
        above = ceil((shell_top-throat)/2.4)
        levels = [shell_base+(throat-shell_base)*i/below for i in range(below)]
        levels += [throat+(shell_top-throat)*i/above for i in range(above)] + [shell_top]

        def ring(role, y0, y1, r0, r1, t0, t1, **tags):
            for i in range(sectors):
                delta = self.pick(f'{role}:{tags.get("lift", 0)}:{i}', (-3, -1, 0, 1, 2))
                self.PALETTE[role] = (*(c+delta for c in base), 255)
                mesh = sector_mesh(0., 0., r0-t0, r0, tau*i/sectors, tau*(i+1)/sectors,
                                   y0, y1, r1-t1, r1, segments=4)
                mesh.apply_scale((1., 1., stretch))
                self.mesh(role, mesh, sector=i, **tags)

        ring('inlet_ring', inlet, shell_base, r, radius(shell_base), 1.2, 1.08)

        def thickness(y):
            return .24+.34*((y-throat)/(shell_base-throat))**2

        for lift, (a, b) in enumerate(zip(levels, levels[1:])):
            ring('shell_lift', a, b, radius(a), radius(b), thickness(a), thickness(b), lift=lift)
        ring('rim', shell_top, self.h, radius(shell_top), radius(shell_top)+.20, .64, .75)

        def prism(role, ends, **tags):
            points = [(x*cos(angle)-z*sin(angle), y, stretch*(x*sin(angle)+z*cos(angle)))
                      for angle, radial, y, half in ends
                      for x in (radial-half, radial+half) for z in (-half, half)]
            self.mesh(role, hull(points), **tags)

        for bay in range(bays):
            angle = tau*bay/bays
            for leg in ((-1, 1) if paired else (0,)):
                foot = angle+leg*.29*tau/bays
                prism('footing', [(foot, r-.91, y, .61) for y in (0., .45)], bay=bay, leg=leg)
                prism('raker', [(foot, r-.91, .45, .29),
                                 (angle+leg*.072*tau/bays, r-.60, inlet, .36)], bay=bay, leg=leg)
        return self.document(dict(support_bays=bays, legs_per_bay=2 if paired else 1,
                                  sectors=sectors, levels=levels, inlet=inlet, throat=throat))


def build_document(request):
    return CoolingTower(request).compose()


def rule_checks(document, form):
    rules = document.metadata['coolingtower_rules']
    roles = {kind: [p for p in document.placements if p.role == kind] for kind in KINDS}
    sectors = range(rules['sectors'])
    lifts = range(len(rules['levels'])-1)
    completed = Counter((p.parameters['lift'], p.parameters['sector']) for p in roles['shell_lift'])
    shell_ok = completed == Counter((lift, i) for lift in lifts for i in sectors)
    shell_ok &= all(Counter(p.parameters['sector'] for p in roles[ring]) == Counter(sectors)
                    for ring in ('rim', 'inlet_ring'))
    yield ('complete_annular_pours', shell_ok, 'The open shell has all lift sectors and both edge rings.',
           'A lift sector or edge ring segment is missing or duplicated.', [])
    legs = (-1, 1) if rules['legs_per_bay'] == 2 else (0,)
    expected = Counter((bay, leg) for bay in range(rules['support_bays']) for leg in legs)
    support_ok = all(Counter((p.parameters['bay'], p.parameters['leg']) for p in roles[role]) == expected
                     for role in ('raker', 'footing'))
    yield ('intake_supports', support_ok, 'Each intake bay has the selected rakers and matched footings.',
           'An intake bay has missing or duplicate supports.', [])
