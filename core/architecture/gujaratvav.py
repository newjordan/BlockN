"""Open, Gujarat-inspired vav: descending terraces terminate at a round well."""
from math import ceil, cos, pi, sin
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('gujaratvav', '1.0.0', 'Gujarati Terraced Vav Architect')
PRODUCT = STYLE = 'gujarati-terraced-vav'
SIZE = dict(width=(7., 11.), height=(3.2, 5.2), depth=(16., 24.))
PROFILES = ('two-terrace', 'three-terrace')
VARIANTS = ('honey-sandstone', 'rose-sandstone')
KINDS = dict(paving='floor', retaining='wall', backing='wall', tread='floor',
             landing='floor', coping='wall', well_ring='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Open sandstone terraces descending to a round draw well.',
                       (8.5, 4.4, 20.), VARIANTS, KINDS, size=SIZE,
                       lines={'descent': PROFILES})}
DEFAULT_SUBSTANCE = 'sandstone'
BASE = .22
RADIUS = 1.60


class GujaratVav(Composer):
    module = sys.modules[__name__]
    SIZE = (3.2, 24.)

    def compose(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        self.PALETTE = dict(wall=(178, 111, 91, 255), floor=(209, 148, 121, 255),
                            coping=(222, 168, 139, 255)) if self.variant == VARIANTS[1] else dict(
                            wall=(182, 146, 101, 255), floor=(213, 180, 131, 255),
                            coping=(228, 198, 151, 255))
        terraces = PROFILES.index(verse(self.request)['descent']) + 2
        count = ceil((h - BASE - .76) / .17)
        rise = (h - BASE - .76) / count
        going = .30 * self.vary('going', .05)
        flight_start = -d/2 + 1.
        shaft_z = d/2 - RADIUS
        rest = (shaft_z - RADIUS - flight_start - count*going) / terraces

        def masonry(role, a, b, y0, y1, z0, z1):
            for row, (lo, hi) in enumerate(_bond(y0, y1, ceil((y1-y0)/.33), False)):
                for left, right in _bond(a, b, ceil((b-a)/.90), row % 2):
                    for front, back in _bond(z0, z1, ceil((z1-z0)/.95), False):
                        self.member(role, left, right, lo, hi, front, back, construction='ashlar')

        def stair_surface(role, y, a, b, half, level):
            masonry('backing', -half, half, BASE, y-.12, a, b)
            for lo, hi in _bond(-half, half, ceil(2*half/.92), level % 2):
                for front, back in _bond(a, b, ceil((b-a)/.92), False):
                    self.member(role, lo, hi, y-.12, y, front, back, level=level, construction='ashlar')

        masonry('paving', -w/2, w/2, 0, BASE, -d/2, d/2)
        stair_surface('landing', h, -d/2, flight_start, w/2-.55, 0)
        z = flight_start
        for tier in range(terraces):
            half = w/2-.55-tier*.35
            a = z
            start, stop = tier*count//terraces, (tier+1)*count//terraces
            for i in range(start+1, stop+1):
                stair_surface('tread', h-i*rise, z, z+going, half, i)
                z += going
            end = shaft_z - RADIUS if tier == terraces-1 else z+rest
            stair_surface('landing', h-stop*rise, z, end, half, stop)
            for lo, hi in ((-w/2, -half), (half, w/2)):
                crown = h - tier*(h-BASE-.76)/terraces
                masonry('retaining', lo, hi, BASE, crown-.14, -d/2 if tier == 0 else a, end)
                masonry('coping', lo, hi, crown-.14, crown, -d/2 if tier == 0 else a, end)
            z = end

        # A real open shaft: separate wedge blocks with broken radial joints.
        for row in range(4):
            y = BASE+row*.26
            for i in range(16):
                a, b = [(i+t+(row%2)*.5)*pi/8 for t in (0, 1)]
                # Include the outer quadrant extrema without changing ring radius.
                angles = [a, b] + [k*pi/2 for k in range(5) if a < k*pi/2 < b]
                self.mesh('well_ring', hull([(r*cos(t), v, shaft_z+r*sin(t))
                                             for r in (1.16, RADIUS) for t in angles
                                             for v in (y, y+.26)]), course=row, construction='ashlar')
        return self.document(dict(terraces=terraces, risers=count, rise=rise, going=going,
                                  shaft_center=shaft_z, shaft_clear_radius=1.16*cos(pi/16)))


def build_document(request):
    return GujaratVav(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'sandstone'}


def rule_checks(document, form):
    def geometry(p):
        return (p.role, p.position, p.dimensions, p.block_type,
                p.parameters.get('vertices'), p.parameters.get('faces'))

    expected = {p.id: geometry(p) for p in build_document(document.request).placements}
    actual = {p.id: geometry(p) for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('continuous_vav_masonry', not bad and len(actual) == len(document.placements),
           'The descent, retaining courses and open well match the terraced plan.',
           'A masonry member is missing, duplicated or displaced.', bad)
