"""Inuit-inspired snow house: a hollow spiral shell and a low entry passage."""
from collections import Counter
from math import asin, ceil, cos, pi, sin, tau
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('iglu', '1.0.0', 'Inuit Spiral Snow House Architect')
PRODUCT = STYLE = 'inuit-spiral-snow-house'
VARIANTS = ('wind-packed-white', 'blue-shadow-snow')
HANDS = ('clockwise', 'counterclockwise')
HALF, SPRING, RISE = .38, .63, .30
HEAD, THICK = SPRING + RISE, .23
SIZE = dict(width=(3.8, 8.), height=(2., 4.5), depth=(5., 10.))
KINDS = dict(spiral_block='wall', crown_key='roof', entry_jamb='wall', entry_voussoir='roof')
DEFAULT_SUBSTANCE = 'wind-packed-snow'
FORMS = {PRODUCT: form(PRODUCT, 'Snow-block spiral with a keyed crown and low crawl entrance.',
                       (5., 3., 6.5), VARIANTS, KINDS, size=SIZE,
                       ratios={'height/width': (.43, .66), 'depth/width': (1.10, 1.48)},
                       lines={'spiral': HANDS})}
random_controls = controls_for(sys.modules[__name__])


class Iglu(Poem):
    module = sys.modules[__name__]
    SIZE = (2., 10.)

    def compose(self):
        hand = 1 if self.line('spiral') == HANDS[0] else -1
        rx, rz, cz = self.w/2, (self.d-1.25)/2, -.625
        top = self.h-.16
        turns = ceil(top/(.36*self.vary('block-rise', .12)))
        pitch = top/turns
        exponent = .58*self.vary('shoulder', .10)
        base = (230, 238, 242) if self.variant == VARIANTS[0] else (190, 211, 226)
        self.PALETTE = {"entry_jamb": base+(255,)}

        def block(role, points, **tags):
            tone = self.pick(f'{role}:{self.counts[role]}', (0, -7, 4, -3, 7))
            self.PALETTE[role] = tuple(v+tone for v in base)+(255,)
            self.mesh(role, hull(points), **tags)

        def radii(y, inset):
            s = (1-(y/self.h)**1.75)**exponent
            return max(.025, s*rx-inset), max(.025, s*rz-inset)

        def shell_point(u, y, inset, aperture):
            x, z = radii(y, inset)
            gap = asin(HALF/x) if aperture else 0.
            angle = hand*(gap + u*(tau-2*gap))
            return x*sin(angle), y, cz+z*cos(angle)

        # The lower edge of each turn is the upper edge of its predecessor.
        # Cutting the initial turn against grade produces the characteristic starter ramp.
        for turn in range(turns+1):
            mid = min(top, pitch*turn)
            x, z = radii(mid, 0.)
            count = max(8, ceil(pi*(x+z)/(.55*self.vary('block-length', .10))))
            for i, (a, b) in enumerate(_bond(0., 1., count, bool(turn % 2))):
                # Split only blocks crossing the opening head; above it the spiral closes at the seam.
                cuts = [a, b]
                for crossing in (HEAD/pitch-turn, HEAD/pitch-turn+1):
                    if a+1e-8 < crossing < b-1e-8:
                        cuts.append(crossing)
                cuts.sort()
                for low, high, aperture in ((0., HEAD, True), (HEAD, top, False)):
                    if pitch*(turn+b) <= low or pitch*(turn+a-1) >= high:
                        continue
                    points = []
                    for u in cuts:
                        y0 = max(low, min(high, pitch*(turn+u-1)))
                        y1 = max(low, min(high, pitch*(turn+u)))
                        points.extend(shell_point(u, y, t, aperture)
                                      for y in (y0, y1) for t in (0., THICK))
                    # Preserve the pointed ends of wedges, without emitting collapsed solids.
                    block('spiral_block', points, turn=turn, unit=i, below_head=aperture)

        key = [shell_point(i/24, top, 0., False) for i in range(24)]
        key += [(x*.56, self.h, cz+(z-cz)*.56) for x, _, z in key]
        block('crown_key', key)

        # Put the inner bay inside the dome's springing line, not against its outer skin.
        z0, end = cz+radii(HEAD, THICK)[1]-.12, self.d/2
        bays = ceil((end-z0)/.49)
        for bay in range(bays):
            a, b = (z0+(end-z0)*i/bays for i in (bay, bay+1))
            for side in (-1, 1):
                lo, hi = sorted((side*HALF, side*(HALF+THICK)))
                self.member('entry_jamb', lo, hi, 0., SPRING, a, b, bay=bay, side=side)
            for i in range(9):
                points = [(rx0*cos(angle), SPRING+ry0*sin(angle), z)
                          for angle in (pi*i/9, pi*(i+1)/9) for z in (a, b)
                          for rx0, ry0 in ((HALF, RISE), (HALF+THICK, RISE+THICK))]
                block('entry_voussoir', points, bay=bay, unit=i)
        return self.document({'spiral_turns': turns, 'entry_width_at_spring': 2*HALF,
                              'nominal_entry_crown': HEAD, 'entry_bays': bays})


def build_document(request):
    return Iglu(request).compose()


def rule_checks(document, form):
    rules = document.metadata['iglu_rules']
    keys = [p for p in document.placements if p.role == 'crown_key']
    blocks = [p for p in document.placements if p.role == 'spiral_block']
    turns = {p.parameters['turn'] for p in blocks}
    closed = len(keys) == 1 and turns == set(range(rules['spiral_turns']+1))
    if closed:
        seat = keys[0].position[1]-keys[0].dimensions[1]/2
        closed = abs(max(p.position[1]+p.dimensions[1]/2 for p in blocks)-seat) < 1e-6
    yield ('keyed_spiral', closed, 'All spiral turns reach a single crown key.',
           'The spiral turns or crown key are incomplete.', [])
    arch = Counter(p.parameters['bay'] for p in document.placements if p.role == 'entry_voussoir')
    jambs = Counter((p.parameters['bay'], p.parameters['side'])
                    for p in document.placements if p.role == 'entry_jamb')
    bays = range(rules['entry_bays'])
    clear = arch == {i: 9 for i in bays} and jambs == Counter((i, s) for i in bays for s in (-1, 1))
    yield ('crawl_passage', clear, 'Each entry bay has paired jambs and nine arch blocks.',
           'A crawl-passage bay is incomplete.', [])
