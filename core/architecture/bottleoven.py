"""Staffordshire pottery bottle oven: the hollow brick hovel, not the kiln inside."""
from math import asin, ceil, pi
import sys

from .historic import _bond, sector_mesh
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('bottleoven', '1.0.0', 'Staffordshire Bottle Oven Architect')
PRODUCT = STYLE = 'staffordshire-bottle-oven'
VARIANTS = ('red-stock-brick', 'smoke-darkened-brick')
PROFILES = ('round-shoulder', 'drawn-shoulder')
SIZE = dict(width=(5., 10.), height=(8., 17.), depth=(5., 10.))
KINDS = dict(plinth='foundation', hovel='wall', lintel='beam', rim='trim')
SUBSTANCES = dict(plinth='limestone', lintel='sandstone')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
FORMS = {PRODUCT: form(PRODUCT, 'Circular pottery hovel with an open chimney throat.',
                       (7., 12., 7.), VARIANTS, KINDS, size=SIZE,
                       ratios={'depth/width': (.93, 1.08), 'height/width': (1.35, 1.95)},
                       lines={'profile': PROFILES})}
random_controls = controls_for(sys.modules[__name__])
BASE, DOOR_WIDTH, DOOR_HEIGHT = .22, 1.14, 1.98


class BottleOven(Poem):
    module = sys.modules[__name__]
    SIZE = (5., 17.)

    def compose(self):
        profile = self.line('profile')
        dark = self.variant == VARIANTS[1]
        self.PALETTE = dict(plinth=(131, 123, 112, 255), lintel=(168, 144, 114, 255),
                            hovel=(104, 75, 68, 255) if dark else (151, 86, 65, 255),
                            rim=(79, 63, 62, 255) if dark else (120, 69, 54, 255))
        r = self.w/2
        stretch = self.d/self.w
        body, thickness = r-.12, .40
        half = asin(DOOR_WIDTH/(2*(body-thickness)))
        door = -pi/2
        head = BASE+DOOR_HEIGHT
        shoulder = self.h*(.34 if profile == PROFILES[0] else .49)*self.vary('shoulder', .05)
        neck_y = .82*self.h
        throat = (.29 if profile == PROFILES[0] else .24)*body*self.vary('throat', .08)

        def radius(y):
            if y <= shoulder:
                return body
            if y >= neck_y:
                return throat
            t = (y-shoulder)/(neck_y-shoulder)
            # Smooth shoulder followed by a steeper taper, turning upright at the neck.
            return body+(throat-body)*t*t*(3-2*t)

        def brick(role, y0, y1, r0, r1, t, a, b, course):
            mesh = sector_mesh(0., 0., r0-t, r0, a, b, y0, y1, r1-t, r1)
            mesh.vertices[:, 2] *= stretch
            self.mesh(role, mesh, course=course, construction='coursed-masonry')

        def run(role, y0, y1, r0, r1, t, a, b, course, pitch=.36):
            for lo, hi in _bond(a, b, ceil((b-a)*max(r0, r1)/pitch), course % 2):
                brick(role, y0, y1, r0, r1, t, lo, hi, course)

        # Exact cardinal bounds are set by the four plinth quadrants.
        for i in range(4):
            run('plinth', 0., BASE, r, r, .60, door+i*pi/2, door+(i+1)*pi/2, -1, .65)

        course = 0
        for low, high, opening in ((BASE, head, True), (head, head+.20, False),
                                   (head+.20, shoulder, False), (shoulder, neck_y, False),
                                   (neck_y, self.h-.20, False)):
            for y0, y1 in _bond(low, high, ceil((high-low)/.18) if low != head else 1, False):
                cut = half if opening else half+.10/body if low == head else 0.
                if low == head:
                    brick('lintel', y0, y1, body, body, thickness, door-cut, door+cut, course)
                run('hovel', y0, y1, radius(y0), radius(y1), thickness,
                    door+cut, door+2*pi-cut, course)
                course += 1
        run('rim', self.h-.20, self.h, throat+.075, throat+.075, .475, door, door+2*pi, course)
        return self.document(dict(profile=profile, shoulder=shoulder, throat_diameter=2*(throat-.40),
                                  door_width=DOOR_WIDTH, door_height=DOOR_HEIGHT, courses=course))


def build_document(request):
    return BottleOven(request).compose()


def rule_checks(document, form):
    rules = document.metadata['bottleoven_rules']
    courses = {p.parameters['course'] for p in document.placements if p.role == 'hovel'}
    yield ('continuous_course_stack', courses == set(range(rules['courses'])),
           'Every hovel course is present.', 'A hovel course is missing.', [])
    heads = [p for p in document.placements if p.role == 'lintel']
    ok = len(heads) == 1 and abs(heads[0].position[1]-BASE-DOOR_HEIGHT-.10) < 1e-7
    yield ('stoking_entry_head', ok, 'The entry has a lintel at the fixed clear height.',
           'The stoking entry lintel is absent or misplaced.', [])
