"""Isfahan-inspired adobe pigeon tower, with inward-facing nests and a flight crown."""
from collections import Counter
from math import asin, ceil, pi, tau
import sys

from .historic import _bond, sector_mesh
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('pigeontower', '1.0.0', 'Isfahan Pigeon Tower Architect')
PRODUCT = STYLE = 'isfahan-adobe-pigeon-tower'
VARIANTS = ('ochre-adobe', 'pale-clay')
CROWNS = ('single-flight-ring', 'double-flight-ring')
SIZE = dict(width=(5., 8.), height=(6., 11.), depth=(5., 8.))
KINDS = dict(plinth='foundation', shell='wall', lintel='beam', nest_shelf='floor',
             nest_web='wall', cornice='trim', flight_pier='column', coping='trim')
DEFAULT_SUBSTANCE = 'mud-brick'
SUBSTANCES = dict(plinth='limestone', lintel='sandstone')
FORMS = {PRODUCT: form(PRODUCT, 'Battered adobe shell lined with radial nesting cells.',
                       (6., 8., 6.), VARIANTS, KINDS, size=SIZE,
                       ratios={'depth/width': (.94, 1.06)}, lines={'crown': CROWNS})}
random_controls = controls_for(sys.modules[__name__])
BASE, DOOR, HEAD = .24, .96, 1.94
FRONT = -pi/2


class PigeonTower(Poem):
    module = sys.modules[__name__]
    SIZE = (5., 11.)

    def layout(self):
        radius = self.w/2
        crown = self.h-(.65 if self.line('crown') == CROWNS[0] else 1.10)
        taper = .12*radius*self.vary('batter', .14)
        door = asin(DOOR/(2*(radius-.69)))
        cells = ceil(tau*(radius-.92)/.34)
        tiers = int((crown-BASE-.18)/.36)
        return radius, crown, taper, door, cells, tiers

    def compose(self):
        r, crown, taper, door, cells, tiers = self.layout()
        pale = self.variant == VARIANTS[1]
        clay = (199, 174, 140, 255) if pale else (167, 111, 69, 255)
        accent = (225, 207, 176, 255) if pale else (205, 152, 98, 255)
        self.PALETTE = dict.fromkeys(KINDS, clay)
        self.PALETTE.update(plinth=(146, 130, 106, 255), lintel=accent, cornice=accent,
                            coping=accent, nest_shelf=accent)
        body = r-.12
        stretch = self.d/self.w

        def radius(y):
            # Keep a straight reveal up through the lintel, then batter the upper wall.
            return body-taper*max(0., (y-BASE-HEAD-.18)/(crown-BASE-HEAD-.18))

        def brick(role, y0, y1, inner0, outer0, inner1, outer1, a, b, **tags):
            mesh = sector_mesh(0., 0., inner0, outer0, a, b, y0, y1, inner1, outer1)
            mesh.vertices[:, 2] *= stretch
            self.mesh(role, mesh, construction='coursed-masonry', **tags)

        def ring(role, y0, y1, r0, r1, thickness, a, b, course):
            for lo, hi in _bond(a, b, ceil((b-a)*max(r0, r1)/.43), course % 2):
                brick(role, y0, y1, r0-thickness, r0, r1-thickness, r1, lo, hi, course=course)

        for i in range(4):
            a = FRONT+i*pi/2
            ring('plinth', 0, BASE, r, r, .85, a, a+pi/2, 0)
        # The inner edge of the nest lining defines the fixed-width entry.
        head = BASE+HEAD
        course = 0
        for low, high, cut in ((BASE, head, door), (head, head+.18, door+.055),
                               (head+.18, crown, 0.)):
            for y0, y1 in _bond(low, high, ceil((high-low)/.20), False):
                ring('shell', y0, y1, radius(y0), radius(y1), .39,
                     FRONT+cut, FRONT+tau-cut, course)
                if low == head:
                    brick('lintel', y0, y1, body-.40, body, body-.40, body,
                          FRONT-cut, FRONT+cut)
                course += 1

        pitch = tau/cells
        for tier in range(tiers):
            y0 = BASE+tier*.36
            for cell in range(cells):
                a = FRONT+cell*pitch
                if y0 < head+.18 and (a < FRONT+door or a+pitch > FRONT+tau-door):
                    continue
                def nest(role, lo, hi, b):
                    outer0, outer1 = radius(lo)-.385, radius(hi)-.385
                    brick(role, lo, hi, outer0-.185, outer0, outer1-.185, outer1,
                          a, b, cell=cell, tier=tier)
                nest('nest_shelf', y0, y0+.075, a+pitch)
                nest('nest_web', y0+.075, y0+.36, a+.23*pitch)
        top = radius(crown)
        flights = 1 if self.line('crown') == CROWNS[0] else 2
        band = (self.h-crown-.14)/flights
        slots = 2*ceil(pi*top/.62)
        for row in range(flights):
            y = crown+row*band
            ring('cornice', y, y+.14, top+.10, top+.10, .58, FRONT, FRONT+tau, row)
            for slot in range(slots):
                a = FRONT+slot*tau/slots
                brick('flight_pier', y+.14, y+band, top-.39, top, top-.39, top,
                      a, a+.54*tau/slots, row=row, slot=slot)
        ring('coping', self.h-.14, self.h, top+.10, top+.10, .58, FRONT, FRONT+tau, 0)
        return self.document(dict(nest_tiers=tiers, cells_per_full_tier=cells,
                                  flight_rings=flights, slots_per_ring=slots,
                                  entrance=[DOOR, HEAD]))


def build_document(request):
    return PigeonTower(request).compose()


def rule_checks(document, _form):
    tower = PigeonTower(document.request)
    r, crown, taper, door, cells, tiers = tower.layout()
    flights = CROWNS.index(tower.line('crown'))+1
    slots = 2*ceil(pi*(r-.12-taper)/.62)
    occupied = Counter((p.parameters['row'], p.parameters['slot'])
                       for p in document.placements if p.role == 'flight_pier')
    yield ('flight_rhythm', occupied == {(j, i): 1 for j in range(flights) for i in range(slots)},
           'Each band alternates piers and flight openings.', 'Flight band pier rhythm is incomplete.', [])
    pitch = tau/cells
    expected = {(j, i): 1 for j in range(tiers) for i in range(cells)
                if j*.36 >= HEAD+.18 or (i*pitch >= door and (i+1)*pitch <= tau-door)}
    for role in ('nest_shelf', 'nest_web'):
        actual = Counter((p.parameters['tier'], p.parameters['cell'])
                         for p in document.placements if p.role == role)
        yield (role+'_bond', actual == expected, 'Nest cells respect the entrance break.',
               'Nest members are missing, duplicated or intrude into the entrance.', [])
