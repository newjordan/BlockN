"""Late-medieval stone curtain range with an open corbelled wall-walk."""
from collections import Counter
import math
import sys

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('machicolation', '1.0.0', 'Machicolated Curtain Architect')
PRODUCT = STYLE = 'medieval-machicolated-curtain'
SIZE = {'width': (2.8, 4.5), 'height': (6, 12), 'depth': (7, 28)}
VARIANTS = ('honey-limestone', 'red-sandstone')
KINDS = dict(plinth='wall', curtain='wall', corbel='wall', lintel='wall',
             deck='floor', parapet='wall', merlon='wall', coping='wall', guard='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Coursed castle curtain with a projecting, open-bottomed parapet.',
                       (3.4, 8.6, 13.5), VARIANTS, KINDS, lines={}, size=SIZE)}
END = .27


class Machicolation(Composer):
    module = sys.modules[__name__]
    SIZE = (2.8, 28)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        length = self.d-2*END
        count = math.ceil(length/(1.55*self.vary('corbel-spacing', .12)))
        return [-length/2 + length*i/count for i in range(count+1)]

    def substance(self, role, kind):
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        stations = self.layout()
        outer, inner = -self.w/2, self.w/2
        front, back = outer+.91, inner-.12
        walk = self.h-1.42
        red = self.variant == VARIANTS[1]
        stone = (165, 102, 81, 255) if red else (190, 174, 142, 255)
        trim = (194, 133, 105, 255) if red else (221, 205, 168, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(dict.fromkeys(('coping', 'corbel', 'lintel', 'plinth'), trim))
        end = self.d/2

        def course(role, x0, x1, y0, y1, z0=-end, z1=end, **tags):
            self.ashlar(role, ((x0+x1)/2, (y0+y1)/2, (z0+z1)/2),
                        (x1-x0, y1-y0, z1-z0), axis='z', **tags)

        self.ashlar('plinth', ((front-.22+inner)/2, .235, 0), (inner-front+.22, .47, self.d))
        self.ashlar('curtain', ((front+back)/2, (.47+walk-.14)/2, 0),
                    (back-front, walk-.14-.47, self.d))
        for i, z in enumerate(stations):
            # Each upper block projects farther but overlaps its predecessor
            # and bonds back into the face of the curtain.
            for step, reach in enumerate((.29, .48, .67, .86)):
                y = walk-1.06+step*.23
                self.member('corbel', front-reach, front+.16, y, y+.23,
                            z-END, z+END, station=i, step=step)
        for i, (a, b) in enumerate(zip(stations, stations[1:])):
            lo = -end if i == 0 else a
            hi = end if i == len(stations)-2 else b
            self.member('lintel', outer+.04, outer+.43, walk-.14, walk,
                        lo, hi, bay=i, unit="lintel")
            for x0, x1 in _bond(front, back, math.ceil((back-front)/.85), False):
                for z0, z1 in _bond(lo, hi, math.ceil((hi-lo)/.85), False):
                    self.member('deck', x0, x1, walk-.14, walk, z0, z1, bay=i)
            mid = (a+b)/2
            course('merlon', outer+.06, outer+.40, walk+.79, self.h-.10,
                   mid-.27, mid+.27, bay=i)
            self.member('coping', outer, outer+.46, self.h-.10, self.h,
                        mid-.31, mid+.31, bay=i)
        course('parapet', outer+.06, outer+.40, walk, walk+.79)
        course('guard', inner-.43, inner, walk, walk+.89)
        return self.document({'bays': len(stations)-1, 'clear_drop_width': .48,
                              'wall_walk_elevation': walk})


def substances_for(form):
    return {'limestone', 'sandstone'}


def build_document(request):
    return Machicolation(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    architect = Machicolation(document.request)
    stations = architect.layout()
    corbels = [p for p in document.placements if p.role == 'corbel']
    expected = Counter((i, j) for i in range(len(stations)) for j in range(4))
    actual = Counter((p.parameters.get('station'), p.parameters.get('step')) for p in corbels)
    yield ('corbel_stacks', actual == expected, 'Each station has four corbel stones.',
           'A corbel stone is missing or repeated.', [p.id for p in corbels])
    outer = -architect.w/2
    walk = architect.h-1.42
    probes = [(outer+.43, outer+.91, walk-1.06, walk, a+END, b-END)
              for a, b in zip(stations, stations[1:])]
    probes.append((outer+1.01, architect.w/2-.46, walk, walk+1.2,
                   -architect.d/2, architect.d/2))
    blocked = []
    for p in document.placements:
        bounds = list(zip(p.position, p.dimensions))
        if any(all(min(c+s/2, hi)-max(c-s/2, lo) > 1e-6
                   for (c, s), lo, hi in zip(bounds, q[::2], q[1::2])) for q in probes):
            blocked.append(p.id)
    yield ('open_wall_walk', not blocked, 'The walk and floor slots between corbels are open.',
           'A member blocks the walk or a floor slot.', blocked)
