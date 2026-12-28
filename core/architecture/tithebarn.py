"""English medieval aisled barn: a threshing bay between repeatable oak frames."""
import math
import sys

from core.architectural_geometry import extrude_profile
from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('tithebarn', '1.0.0', 'English Aisled Tithe Barn Architect')
PRODUCT = STYLE = 'english-tithe-barn'
SIZE = {'width': (8, 14), 'height': (8, 12), 'depth': (16, 64)}
VARIANTS = ('weathered-oak-and-clay', 'tarred-oak-and-clay')
MAX_BAY = 4.5
KINDS = {'sill': 'foundation', 'post': 'column', 'tie': 'beam', 'brace': 'beam',
         'plate': 'beam', 'principal': 'beam', 'purlin': 'beam', 'boarding': 'wall',
         'gable': 'wall', 'jamb': 'column', 'lintel': 'beam', 'tile_course': 'roof'}
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = {'sill': 'sandstone', 'tile_course': 'clay-roof-tile'}
FORMS = {PRODUCT: form(PRODUCT, 'Aisled oak barn with opposing wagon doors into a threshing bay.',
                       (11, 9, 30), VARIANTS, KINDS, lines={}, size=SIZE, max_bay=MAX_BAY)}


class Barn(Composer):
    module = sys.modules[__name__]
    SIZE = (8, 64)

    def layout(self):
        w, h, d = (number(value, key, *SIZE[key]) for key, value in zip(SIZE, (self.w, self.h, self.d)))
        x, end = w/2, d/2-.30
        bays = math.ceil(2*end/MAX_BAY) | 1
        step = 2*end/bays
        slope = min(.94, max(.58, h*.50/x)) * self.vary('roof_pitch', .035)
        aisle = x*.56*self.vary('arcade_spacing', .05)
        return x, h, end, bays, step, slope, aisle

    def profile(self, role, points, start, end, **tags):
        mesh = extrude_profile(points, end-start)
        mesh.apply_translation((0, 0, (start+end)/2))
        self.mesh(role, mesh, **tags)

    def stick(self, role, a, b, start, end, thickness, **tags):
        dx, dy = b[0]-a[0], b[1]-a[1]
        offset = thickness/(2*math.hypot(dx, dy))
        u, v = -dy*offset, dx*offset
        self.profile(role, [(a[0]-u, a[1]-v), (b[0]-u, b[1]-v),
                            (b[0]+u, b[1]+v), (a[0]+u, a[1]+v)], start, end, **tags)

    def compose(self):
        x, h, end, bays, step, slope, aisle = self.layout()
        dark = self.variant == VARIANTS[1]
        self.PALETTE = {role: (78, 68, 56, 255) for role in KINDS}
        self.PALETTE.update(sill=(166, 146, 117, 255), tile_course=(151, 77, 54, 255),
                            boarding=(55, 48, 43, 255) if dark else (122, 103, 79, 255))
        self.PALETTE['gable'] = self.PALETTE['boarding']
        wall = x-.30
        door = min(1.45, step/2-.25)

        def roof(at):
            return h-slope*abs(at)

        def sill(x0, x1, z0, z1):
            # Low masonry plinth, with joints alternating along its long axis.
            self.ashlar('sill', ((x0+x1)/2, .24, (z0+z1)/2), (x1-x0, .48, z1-z0))

        def boards(x0, x1, y0, y1, z0, z1):
            n = math.ceil((z1-z0)/.24)
            for j in range(n):
                self.member('boarding', x0, x1, y0, y1,
                            z0+(z1-z0)*j/n, z0+(z1-z0)*(j+.96)/n)

        arcade_top = roof(aisle)-.26
        tie = arcade_top-.30
        for i in range(bays+1):
            z = -end+i*step
            a, b = max(-end, z-.13), min(end, z+.13)
            for side in (-1, 1):
                px = side*aisle
                self.member('sill', px-.21, px+.21, 0, .32, a, b)
                self.member('post', px-.14, px+.14, .32, arcade_top, a, b, station=i, side=side)
                self.stick('brace', (px, tie-.95), (px-side*.92, tie), a, b, .15)
                self.stick('principal', (0, h-.24), (side*wall, roof(wall)-.24), a, b, .24)
            self.member('tie', -aisle-.14, aisle+.14, tie-.16, tie+.05, a, b, station=i)

        for i in range(bays):
            a, b = -end+i*step, -end+(i+1)*step
            for side in (-1, 1):
                px = side*aisle
                self.member('plate', px-.13, px+.13, arcade_top-.10, arcade_top+.06, a, b)
                for at in (0.22, .48, .75, .95):
                    px = side*x*at
                    self.member('purlin', px-.055, px+.055, roof(px)-.17, roof(px)-.075, a, b)
                near, far = sorted((side*(wall-.16), side*wall))
                runs = ((a, b),) if i != bays//2 else ((a, -door), (door, b))
                for lo, hi in runs:
                    sill(near, far, lo, hi)
                    boards(near, far, .48, roof(wall)-.09, lo, hi)
                if i == bays//2:
                    for z in (-door, door):
                        self.member('jamb', near-.035, far+.035, 0, 3.06, z-.075, z+.075)
                    self.member('lintel', near, far, 2.93, 3.10, -door, door)
                    boards(near, far, 3.10, roof(wall)-.09, -door, door)

        # Vertical end boarding is individually cut to the roof; split at the ridge.
        strips = math.ceil(wall/.24)
        for side in (-1, 1):
            z0, z1 = sorted((side*end, side*(end-.13)))
            for left, right in ((-wall, 0), (0, wall)):
                sill(left, right, z0, z1)
                for i in range(strips):
                    a = left+(right-left)*i/strips
                    b = left+(right-left)*(i+.96)/strips
                    self.profile('gable', [(a, .48), (b, .48), (b, roof(b)-.07),
                                           (a, roof(a)-.07)], z0, z1)

        # Roof courses run from ridge to eave; stagger longitudinal joints by course.
        courses = math.ceil(math.hypot(x, x*slope)/.36)
        length = 2*(end+.30)
        segments = math.ceil(length/2.0)
        for side in (-1, 1):
            for course in range(courses):
                a, b = sorted((side*x*course/courses, side*x*(course+1)/courses))
                cuts = [-length/2, *(length*((i+(.5 if course%2 else 0))/segments-.5)
                                      for i in range(0 if course%2 else 1, segments)), length/2]
                for piece, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
                    self.profile('tile_course', [(a, roof(a)-.085), (b, roof(b)-.085),
                                                 (b, roof(b)), (a, roof(a))], lo, hi,
                                 side=side, course=course, piece=piece)
        return self.document({'bays': bays, 'bay_span': step, 'clear_wagon_width': 2*door-.15,
                              'roof_pitch_degrees': math.degrees(math.atan(slope))})


def build_document(request):
    return Barn(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    x, _, end, bays, step, _, aisle = Barn(document.request).layout()
    posts = [p for p in document.placements if p.role == 'post']
    actual = sorted((round(p.position[0], 6), round(p.position[2], 6)) for p in posts)
    expected = sorted((round(s*aisle, 6), round((max(-end, z-.13)+min(end, z+.13))/2, 6))
                      for i in range(bays+1) for z in [-end+i*step] for s in (-1, 1))
    yield ('arcade_grid', actual == expected, 'Paired arcade posts carry every transverse frame.',
           'Arcade posts are missing, duplicated or displaced.', [p.id for p in posts])
    blockers = [p.id for p in document.placements if abs(p.position[2]) < p.dimensions[2]/2+1 and p.position[1]-p.dimensions[1]/2 < 2.8]
    doors = sorted(p.position[0] for p in document.placements if p.role == 'lintel')
    opposed = len(doors) == 2 and math.isclose(doors[0], -x+.38) and math.isclose(doors[1], x-.38)
    yield ('threshing_passage', opposed and not blockers, 'Opposed wagon openings share a clear cross passage.',
           'A wagon opening is missing or the cross passage is blocked.', blockers)
