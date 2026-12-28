"""Roman water distribution headworks: a settling basin and three branch races."""
import math
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('castellum', '1.0.0', 'Roman Water Distribution Architect')
PRODUCT = STYLE = 'roman-water-distribution-castellum'
SIZE = {'width': (5, 12), 'height': (1.65, 3.5), 'depth': (8, 20)}
VARIANTS = ('limestone-and-pink-lining', 'brick-and-pink-lining')
KINDS = dict(foundation='foundation', lining='floor', basin_wall='wall', coping='wall',
             lintel='beam', race_bed='floor', race_cheek='wall')
DEFAULT_SUBSTANCE = 'limestone'
FORMS = {PRODUCT: form(PRODUCT, 'Roman settling basin with one inlet and three gravity-fed outlets.',
                      (7, 2.4, 11), VARIANTS, KINDS, lines={}, size=SIZE)}
WALL = .48
FLOOR = .28
OUT_SILL = .46
HEAD = .87


class Castellum(Composer):
    module = sys.modules[__name__]
    SIZE = (1.65, 20)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        front = self.d * .24 * self.vary('basin-length', .16)
        back = -self.d * .27
        inlet = self.h - .53
        inlet_half = .38
        outlet_half = .24
        spacing = self.w * .25 * self.vary('branch-spacing', .13)
        return back, front, inlet, inlet_half, outlet_half, (-spacing, 0., spacing)

    def substance(self, role, kind):
        if role in ('lining', 'race_bed'):
            return 'roman-concrete'
        if self.variant == VARIANTS[1] and role in ('basin_wall', 'race_cheek'):
            return 'fired-clay-brick'
        return 'limestone'

    def compose(self):
        back, front, inlet, ih, oh, outlets = self.layout()
        x, z = self.w/2, self.d/2
        masonry = (179, 107, 79, 255) if self.variant == VARIANTS[1] else (196, 181, 153, 255)
        self.PALETTE = dict(basin_wall=masonry, race_cheek=masonry, foundation=(152, 140, 120, 255),
                            coping=(217, 204, 177, 255), lintel=(213, 192, 159, 255),
                            lining=(180, 119, 105, 255), race_bed=(180, 119, 105, 255))
        self.slab('foundation', -x, x, back, front, 0, FLOOR-.06, module=.9)
        self.member('lining', -x+WALL, x-WALL, FLOOR-.06, FLOOR, back+WALL, front-WALL)

        def course(role, a, b, c, d, lo, hi, axis='x', module=.72):
            for row, (y0, y1) in enumerate(_bond(lo, hi, math.ceil((hi-lo)/.23), False)):
                for u, v in _bond(a, b, math.ceil((b-a)/module), row % 2):
                    plan = (u, v, c, d) if axis == 'x' else (c, d, u, v)
                    self.member(role, *plan[:2], y0, y1, *plan[2:], construction='coursed-masonry')

        top = self.h-.17
        for a, b in ((-x, -x+WALL), (x-WALL, x)):
            course('basin_wall', back+WALL, front-WALL, a, b, FLOOR-.06, top, 'z')
            course('coping', back+WALL, front-WALL, a, b, top, self.h, 'z')
        course('basin_wall', -x, x, back, back+WALL, FLOOR-.06, inlet)
        for a, b in ((-x, -ih), (ih, x)):
            course('basin_wall', a, b, back, back+WALL, inlet, top)
            course('coping', a, b, back, back+WALL, top, self.h)
        course('basin_wall', -x, x, front-WALL, front, FLOOR-.06, OUT_SILL)
        cursor = -x
        for n, u in enumerate(outlets):
            course('basin_wall', cursor, u-oh, front-WALL, front, OUT_SILL, HEAD+.21)
            self.member('lintel', u-oh, u+oh, HEAD, HEAD+.21, front-WALL, front, outlet=n)
            cursor = u+oh
        course('basin_wall', cursor, x, front-WALL, front, OUT_SILL, HEAD+.21)
        course('basin_wall', -x, x, front-WALL, front, HEAD+.21, top)
        course('coping', -x, x, front-WALL, front, top, self.h)

        def race(u, half, a, b, start, end):
            # Both inlet and branches fall toward +Z. Extrude the section across the race.
            base = min(start, end)-.18
            course('foundation', a, b, u-half-.22, u+half+.22, 0, base, 'z')
            section = [(a, base), (b, base), (b, end), (a, start)]
            self.mesh('race_bed', oriented_profile(section, 2*half, 'z', 0, u))
            for side in (-1, 1):
                cross = u + side*(half+.11)
                course('race_cheek', a, b, cross-.11, cross+.11, base,
                       max(start,end)+.24, 'z', module=.58)

        race(0, ih, -z, back, inlet+.11, inlet)
        for u in outlets:
            race(u, oh, front, z, OUT_SILL, OUT_SILL-.12)
        return self.document({'outlets': list(outlets), 'inlet_sill': inlet, 'outlet_sill': OUT_SILL,
                              'basin_length': front-back-2*WALL})


def substances_for(form):
    return {'limestone', 'fired-clay-brick', 'roman-concrete'}


def build_document(request):
    return Castellum(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    c = Castellum(document.request)
    back, front, inlet, ih, oh, outlets = c.layout()
    lintels = [p for p in document.placements if p.role == 'lintel']
    expected = [((u, HEAD+.105, front-WALL/2), (2*oh, .21, WALL)) for u in outlets]
    actual = sorted((p.position, p.dimensions) for p in lintels)
    complete = len(actual) == len(expected) and all(
        abs(a-b) < 1e-6 for (pa, da), (pb, db) in zip(actual, expected)
        for a, b in zip(pa + da, pb + db))
    yield ('castellum_lintels', complete, 'All three outlet throats are lintelled.',
           'Missing, displaced or duplicate lintel.', [p.id for p in lintels])

    corridors = [((-ih, inlet+.12, -c.d/2), (ih, inlet+.23, back+WALL))]
    corridors.extend(((u-oh, OUT_SILL, front-WALL), (u+oh, HEAD, c.d/2)) for u in outlets)
    blocked = [p.id for p in document.placements if any(
        all(o+s/2 > a+1e-6 and o-s/2 < b-1e-6
            for o,s,a,b in zip(p.position, p.dimensions, lo, hi)) for lo,hi in corridors)]
    yield ('castellum_open_races', not blocked, 'The inlet and all three branches are open.',
           'A member obstructs a water race.', blocked)
    blocked = [p.id for p in document.placements
               if p.position[1]+p.dimensions[1]/2 > FLOOR+1e-6
               and abs(p.position[0])-p.dimensions[0]/2 < c.w/2-WALL-1e-6
               and p.position[2]+p.dimensions[2]/2 > back+WALL+1e-6
               and p.position[2]-p.dimensions[2]/2 < front-WALL-1e-6]
    yield ('castellum_open_basin', not blocked, 'The basin is open above its lining.',
           'A member intrudes into the open basin.', blocked)
