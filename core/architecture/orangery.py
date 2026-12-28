"""Georgian lean-to orangery with a south-facing sash front."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('orangery', '1.0.0', 'Georgian Estate Orangery Architect')
PRODUCT = STYLE = 'georgian-estate-orangery'
SIZE = dict(width=(7, 19), height=(4.2, 6), depth=(3.4, 5.6))
VARIANTS = ('red-brick-and-slate', 'buff-brick-and-clay')
SASHES = ('six-light', 'eight-light')
KINDS = dict(flag='wall', brickwork='wall', sill='wall', lintel='beam', sash='beam',
             glass='window', rafter='beam', tile='roof')
FORMS = {PRODUCT: form(PRODUCT, 'South-facing sash bays against a tall masonry back wall.',
                       (11, 4.8, 4.4), VARIANTS, KINDS, size=SIZE,
                       lines={'sash-pattern': SASHES}, south_axis='-Z')}
FLOOR, WALL, EAVE, DOOR, HEAD = .18, .34, .16, 1.20, 2.48
SKIN = .075


class Orangery(Composer):
    module = sys.modules[__name__]
    SIZE = (3.4, 19)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        front, back = -self.d/2+EAVE, self.d/2-EAVE
        span = self.w-.32
        target = 2.65*self.vary('bay-pitch', .10)
        bays = max(3, 2*ceil((span/target-1)/2)+1)
        pitch = min(.38*self.vary('roof-pitch', .12), (self.h-3.52)/(self.d-EAVE))
        return front, back, span/bays, bays, pitch

    def substance(self, role, kind):
        clay = self.variant == VARIANTS[1]
        return dict(brickwork='fired-clay-brick', flag='sandstone' if clay else 'limestone',
                    sill='sandstone' if clay else 'limestone', lintel='sandstone' if clay else 'limestone',
                    sash='oak', rafter='oak', glass='window-glass',
                    tile='terracotta' if clay else 'slate')[role]

    def compose(self):
        front, back, spacing, bays, pitch = self.layout()
        clay = self.variant == VARIANTS[1]
        self.PALETTE = dict(brickwork=(189, 150, 99, 255) if clay else (156, 80, 58, 255),
                            sash=(225, 227, 210, 255), rafter=(108, 81, 56, 255),
                            glass=(132, 176, 185, 150),
                            tile=(159, 84, 56, 255) if clay else (57, 71, 83, 255))
        edge = self.w/2-.16
        top = lambda z: self.h-pitch*(self.d/2-z)
        # Bearing elevations use the low end of each wall's roof contact.
        front_head = top(front)-SKIN-.19
        back_head = top(back-WALL)-SKIN-.19
        self.slab('flag', -self.w/2, self.w/2, -self.d/2, self.d/2, 0, FLOOR, module=.83)

        def wall(x0, x1, z0, z1, low, high):
            self.ashlar('brickwork', ((x0+x1)/2, (low+high)/2, (z0+z1)/2),
                        (x1-x0, high-low, z1-z0), axis='x')

        wall(-edge, edge, back-WALL, back, FLOOR, back_head)
        # Side returns have level beds; cut only the units meeting the rake.
        lo, hi = front+WALL, back-WALL
        soffit = lambda z: top(z)-SKIN-.19
        count = ceil((back_head-FLOOR)/.19)
        for side in (-1, 1):
            host = self.host('brickwork')
            cross = side*(edge-WALL/2)
            for i in range(count):
                y0 = FLOOR+(back_head-FLOOR)*i/count
                y1 = FLOOR+(back_head-FLOOR)*(i+1)/count
                start = lo+max(0, (y0-soffit(lo))/pitch)
                for a, b in _bond(lo, hi, ceil((hi-lo)/.45), bool(i%2)):
                    a = max(a, start)
                    if b-a < 1e-8:
                        continue
                    ya, yb = min(y1, soffit(a)), min(y1, soffit(b))
                    knee = lo+(y1-soffit(lo))/pitch
                    profile = [(a, y0), (b, y0), (b, yb)]
                    if a+1e-8 < knee < b-1e-8:
                        profile.append((knee, y1))
                    if ya-y0 > 1e-8:
                        profile.append((a, ya))
                    self.stone('brickwork', oriented_profile(profile, WALL, 'z', 0, cross), host, i)

        jamb = -edge
        rows = 3 if verse(self.request)['sash-pattern'] == SASHES[0] else 4
        z = front+.12
        for i in range(bays):
            x = (i-bays//2)*spacing
            entry = i == bays//2
            half = DOOR/2 if entry else min(.92, spacing*.36)
            a, b = x-half, x+half
            wall(jamb, a, front, front+WALL, FLOOR, front_head)
            jamb = b
            head = HEAD if entry else front_head-.21
            self.member('lintel', a-.08, b+.08, head, head+.21, front-.025, front+WALL, bay=i)
            if entry:
                wall(a, b, front, front+WALL, head+.21, front_head)
                continue
            wall(a, b, front, front+WALL, FLOOR, .68)
            for c, d in ((a-.055, x), (x, b+.055)):
                self.member('sill', c, d, .68, .80, front-.045, front+WALL, bay=i)
            ys = [.80+(head-.80)*k/rows for k in range(rows+1)]
            xs = (a+.032, x, b-.032)
            bar = .032
            for u in xs:
                self.member('sash', u-bar, u+bar, .80, head, z, z+.058, bay=i)
            for c, d in zip(xs, xs[1:]):
                for j, y in enumerate(ys):
                    self.member('sash', c+bar, d-bar, max(.80, y-bar), min(head, y+bar),
                                z, z+.058, bay=i)
            for col, (c, d) in enumerate(zip(xs, xs[1:])):
                for row, (y0, y1) in enumerate(zip(ys, ys[1:])):
                    self.member('glass', c+bar, d-bar, y0+bar, y1-bar, z+.021, z+.033,
                                bay=i, column=col, row=row)
        wall(jamb, edge, front, front+WALL, FLOOR, front_head)

        def roof(role, a, b, c, d, drop, thickness):
            y, v = top(c)-drop, top(d)-drop
            self.mesh(role, oriented_profile([(c, y-thickness), (d, v-thickness), (d, v), (c, y)],
                                             b-a, 'z', 0, (a+b)/2))

        count = ceil((2*edge-.14)/.61)
        for i in range(count+1):
            x = -edge+.07+(2*edge-.14)*i/count
            roof('rafter', x-.06, x+.06, -self.d/2+.06, self.d/2-.06, SKIN, .19)
        courses = ceil(self.d/.30)
        for i in range(courses):
            c, d = (-self.d/2+self.d*k/courses for k in (i, i+1))
            for a, b in _bond(-self.w/2, self.w/2, ceil(self.w/.36), bool(i%2)):
                roof('tile', a, b, c, d, 0, SKIN)
        return self.document(dict(south_axis='-Z', front_bays=bays, roof_pitch=pitch, sash_rows=rows))


def build_document(request):
    return Orangery(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'fired-clay-brick', 'sandstone', 'limestone', 'oak', 'window-glass', 'terracotta', 'slate'}


def rule_checks(document, form):
    model = Orangery(document.request)
    front, _, _, bays, _ = model.layout()
    rows = 3 if verse(document.request)['sash-pattern'] == SASHES[0] else 4
    glass = [p for p in document.placements if p.role == 'glass']
    actual = Counter((p.parameters.get('bay'), p.parameters.get('column'), p.parameters.get('row'))
                     for p in glass if front < p.position[2] < front+WALL)
    expected = Counter((i, c, r) for i in range(bays) if i != bays//2
                       for c in range(2) for r in range(rows))
    yield ('orangery_sashes', actual == expected and len(glass) == sum(expected.values()),
           'Every south-facing sash has its complete pane grid.',
           'A sash pane is missing, duplicated, or off the south front.', [p.id for p in glass])
    lo = (-DOOR/2+.025, FLOOR+.025, front-.08)
    hi = (DOOR/2-.025, HEAD-.025, front+WALL+.22)
    blocked = [p.id for p in document.placements if all(c+s/2 > a+1e-6 and c-s/2 < b-1e-6
               for c, s, a, b in zip(p.position, p.dimensions, lo, hi))]
    yield ('orangery_entry', not blocked, 'The central doorway opens into the hall.',
           'A member blocks the central doorway.', blocked)
