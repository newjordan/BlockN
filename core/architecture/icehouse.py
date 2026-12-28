"""Georgian estate icehouse: a sunken well and a corbelled masonry cap."""
from math import asin, ceil, cos, pi, sin, tau
import sys

from .historic import Composer, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('icehouse', '1.0.0', 'Georgian Estate Icehouse Architect')
PRODUCT = STYLE = 'georgian-estate-icehouse'
SIZE = dict(width=(5, 9), height=(5.2, 8), depth=(6, 11))
VARIANTS = ('red-brick-and-limestone', 'buff-brick-and-sandstone')
WELLS = ('straight-well', 'tapered-well')
KINDS = dict(flag='wall', well='wall', chamber='wall', jamb='wall', threshold='wall',
             lintel='beam', corbel='roof', coping='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Sunken ice well under a corbelled brick cap.',
                       (6.4, 6.2, 7.8), VARIANTS, KINDS, size=SIZE,
                       lines={'well-profile': WELLS})}
THICKNESS = .42
HALF_DOOR = .52
HEADROOM = 1.95
CAP = .16
CROWN_RADIUS = .27
MAX_SETBACK = .115


class Icehouse(Composer):
    module = sys.modules[__name__]
    SIZE = (5, 11)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        radius = min(self.w - .40, self.d - 1.55)*.47 * self.vary('diameter', .05)
        z = -self.d/2 + radius + .14
        sill = min(self.h*.32, self.h-3.65)
        spring = sill + HEADROOM + .24
        base_radius = radius if verse(self.request)['well-profile'] == WELLS[0] else radius*.72
        half_angle = asin(HALF_DOOR/(radius-THICKNESS))
        return radius, z, sill, spring, base_radius, half_angle

    def cap_courses(self, radius, spring):
        return max(ceil((radius-CROWN_RADIUS)/MAX_SETBACK), ceil((self.h-CAP-spring)/.23))

    def substance(self, role, kind):
        buff = self.variant == VARIANTS[1]
        if role in ('flag', 'threshold', 'lintel', 'coping'):
            return 'sandstone' if buff else 'limestone'
        return 'fired-clay-brick'

    def compose(self):
        r, z, sill, spring, base, half_angle = self.layout()
        buff = self.variant == VARIANTS[1]
        brick = (179, 143, 98, 255) if buff else (149, 76, 52, 255)
        stone = (196, 167, 124, 255) if buff else (201, 201, 182, 255)
        self.PALETTE = {role: brick if role in ('well', 'chamber', 'jamb', 'corbel') else stone
                        for role in KINDS}
        self.slab('flag', -self.w/2, self.w/2, -self.d/2, self.d/2, 0, .14, module=.83)
        self.ring('well', 0, z, base, THICKNESS, .14, sill, top_radius=r)
        # Leave the entire annular sector out of the chamber; one fitted
        # stone lintel closes it at the spring line of the brick cap.
        head = sill+HEADROOM
        bearing = half_angle+.16/(r-THICKNESS)
        self.ring('chamber', 0, z, r, THICKNESS, sill, spring,
                  gaps=[(pi/2, half_angle, sill, head), (pi/2, bearing, head, spring)])
        self.mesh('lintel', sector_mesh(0, z, r-THICKNESS, r,
                                       pi/2-bearing, pi/2+bearing, head, spring), entry='ring')
        start = z+r*cos(half_angle)
        end = self.d/2
        # The passage jambs begin at the exterior face of the round chamber.
        jamb_x = r*sin(half_angle)
        self.ashlar('jamb', (0, (.14+sill-.17)/2, (start+end)/2),
                    (2*(jamb_x+.24), sill-.31, end-start), foundation=True)
        self.slab('threshold', -jamb_x-.24, jamb_x+.24, start, end, sill-.17, sill, module=.64)
        for side in (-1, 1):
            left, right = sorted((side*jamb_x, side*(jamb_x+.24)))
            self.ashlar('jamb', ((left+right)/2, (sill+head)/2, (start+end)/2),
                        (right-left, head-sill, end-start), axis='z', side=side)
        n = ceil((end-start)/.47)
        for i in range(n):
            self.member('lintel', -jamb_x-.24, jamb_x+.24, head, spring,
                        start+(end-start)*i/n, start+(end-start)*(i+1)/n, entry='passage')

        # Constant-bed corbelling: limit the horizontal setback per course.
        # Fixed slope at each envelope, but longer spans require more rings.
        courses = self.cap_courses(r, spring)
        setback = (r-CROWN_RADIUS)/courses
        for i in range(courses):
            radius = r-setback*i
            y0 = spring+(self.h-CAP-spring)*i/courses
            y1 = spring+(self.h-CAP-spring)*(i+1)/courses
            # Preserve a substantial overlap; keep the uppermost rings hollow.
            self.ring('corbel', 0, z, radius, min(THICKNESS, radius-.11), y0, y1,
                      arc=(tau*(i%2)/24, tau*(i%2)/24+tau), ring_index=i)
        self.drum('coping', 0, z, self.h-CAP, self.h, .36, .30, sides=12)
        return self.document(dict(well_radius=base-THICKNESS, chamber_radius=r-THICKNESS,
                                  threshold_height=sill, corbel_courses=courses,
                                  corbel_setback=setback))


def build_document(request):
    return Icehouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'fired-clay-brick', 'limestone', 'sandstone'}


def rule_checks(document, form):
    model = Icehouse(document.request)
    r, z, sill, spring, _, _ = model.layout()
    parts = document.placements
    crown = [p for p in parts if p.role in ('corbel', 'coping')]
    expected = model.cap_courses(r, spring)
    rings = {p.parameters.get('ring_index') for p in crown if p.role == 'corbel'}
    yield ('icehouse_cap', rings == set(range(expected)) and
           sum(p.role == 'coping' for p in crown) == 1,
           'The corbel sequence terminates in a closing cap.', 'A ring or cap is missing.',
           [p.id for p in crown])
    lo = (-HALF_DOOR+.06, sill+.04, z+r-THICKNESS+.10)
    hi = (HALF_DOOR-.06, sill+HEADROOM-.04, model.d/2)
    blocked = [p.id for p in parts if all(c+s/2 > a+1e-6 and c-s/2 < b-1e-6
               for c,s,a,b in zip(p.position,p.dimensions,lo,hi))]
    yield ('icehouse_entry', not blocked, 'The raised loading passage is clear.',
           'A member obstructs the loading passage.', blocked)
