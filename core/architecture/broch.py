"""Northern Scottish broch: a battered double wall enclosing an open court."""
from collections import Counter
from functools import cached_property
import math
import sys

from .historic import Composer, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('broch', '1.0.0', 'Scottish Broch Architect')
PRODUCT = STYLE = 'shetland-dry-stone-broch'
SIZE = {'width': (11, 17), 'height': (5.5, 10), 'depth': (11, 17)}
VARIANTS = ('grey-flagstone', 'warm-sandstone')
KINDS = dict(base='wall', outer_leaf='wall', inner_leaf='wall',
             threshold='floor', lintel='wall', scarcement='wall', gallery_cap='wall')
DEFAULT_SUBSTANCE = 'sandstone'
FORMS = {PRODUCT: form(PRODUCT, 'Battered dry-stone tower with an intramural gallery and open court.',
                       (13, 7, 13), VARIANTS, KINDS, lines={}, size=SIZE)}
FRONT = -math.pi / 2
BACK = math.pi / 2
ENTRY_HEAD = 1.95
GALLERY_FLOOR = 2.28
GALLERY_HEAD = 3.68
HATCH_HEAD = 3.40
CAP_TOP = 3.95


class Broch(Composer):
    module = sys.modules[__name__]
    SIZE = (5.5, 17)

    @cached_property
    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        return (max(self.w, self.d)/2, .097*self.vary('outer-batter', .22),
                .27*self.vary('course-rise', .12))

    def outer(self, y):
        radius, batter, _ = self.layout
        return radius - batter*y

    def sections(self, low, opening=None, level=0):
        radius = self.outer(low)
        # Shared angular bond aligns the radial ends of the two leaves.
        count = 4*math.ceil(math.tau*radius / (4*.78))
        step = math.tau/count
        start = FRONT if opening is None else opening[0]+opening[1]
        end = start+math.tau if opening is None else start+math.tau-2*opening[1]
        if opening is None:
            start += step*.5*(level % 2)
            end += step*.5*(level % 2)
        cuts = [start]
        phase = FRONT+step*.5*(level % 2)
        for i in range(math.floor((start-phase)/step)+1, math.ceil((end-phase)/step)):
            cut = phase+i*step
            if start+.11/radius < cut < end-.11/radius:
                cuts.append(cut)
        cuts.append(end)
        return list(zip(cuts, cuts[1:]))

    def stone_slice(self, role, a, b, low, high, inside, outside, **tags):
        mesh = sector_mesh(0, 0, self.outer(low)-inside, self.outer(low)-outside,
                           a, b, low, high, self.outer(high)-inside, self.outer(high)-outside,
                           segments=max(2, math.ceil((b-a)/.10)))
        radius, _, _ = self.layout
        mesh.apply_scale((self.w/(2*radius), 1, self.d/(2*radius)))
        key = len(self.placements)
        shade = self.vary(f'stone-{key}', .13)
        self.PALETTE[role] = (*[round(c*shade) for c in self.base_color], 255)
        self.mesh(role, mesh, **tags)

    def portal(self, y, inset, half_width):
        # Size by the narrowest, innermost face after optional oval scaling.
        radius, _, _ = self.layout
        return math.asin(half_width / ((self.outer(y)-inset)*self.w/(2*radius)))

    def compose(self):
        _, batter, target = self.layout
        self.base_color = (126, 128, 122) if self.variant == VARIANTS[0] else (159, 130, 102)
        self.PALETTE = {'threshold': (*self.base_color, 255)}
        entry = self.portal(ENTRY_HEAD, 2.18, .49)
        hatch = self.portal(HATCH_HEAD, 2.18, .36)

        def courses(low, high):
            n = math.ceil((high-low)/target)
            for row in range(n):
                yield row, low+(high-low)*row/n, low+(high-low)*(row+1)/n

        # A deep solid base surrounds the lintelled radial entrance. Three
        # radial bands with offset joints represent the body of the wall.
        for row, low, high in courses(0, ENTRY_HEAD):
            for j, (inside, outside) in enumerate(((2.18, 1.48), (1.48, .67), (.67, 0))):
                for a,b in self.sections(low, (FRONT, entry), row+2-j):
                    self.stone_slice('base', a,b,low,high,inside,outside)
        for inside, outside in ((2.18, 1.48), (1.48, .67), (.67, 0)):
            for a,b in self.sections(ENTRY_HEAD, (FRONT, entry+.055), 1):
                self.stone_slice('base', a,b,ENTRY_HEAD,GALLERY_FLOOR,inside,outside)
            self.stone_slice('lintel',FRONT-entry-.055,FRONT+entry+.055,
                             ENTRY_HEAD,GALLERY_FLOOR,inside,outside)
        # A small threshold supplies the front datum below the clear passage.
        self.member('threshold', -.43,.43,0,.14,-self.d/2,-self.d/2+.47)

        # Projecting ledge on the court face, not a conjectural timber floor.
        for a,b in self.sections(GALLERY_FLOOR-.18):
            self.stone_slice('scarcement',a,b,GALLERY_FLOOR-.18,GALLERY_FLOOR,2.40,2.18)
        for row, low, high in courses(GALLERY_FLOOR,GALLERY_HEAD):
            for a,b in self.sections(low, level=row):
                self.stone_slice('outer_leaf',a,b,low,high,.64,0)
        for row, low, high in courses(GALLERY_FLOOR,HATCH_HEAD):
            for a,b in self.sections(low, (BACK,hatch), row+1):
                self.stone_slice('inner_leaf',a,b,low,high,2.18,1.48)
        for a,b in self.sections(HATCH_HEAD, (BACK,hatch+.055), 1):
            self.stone_slice('inner_leaf',a,b,HATCH_HEAD,GALLERY_HEAD,2.18,1.48)
        self.stone_slice('lintel',BACK-hatch-.055,BACK+hatch+.055,
                         HATCH_HEAD,GALLERY_HEAD,2.18,1.48)
        # Radial cap slabs bridge the .84 m void and seat on both leaves.
        for i,(a,b) in enumerate(self.sections(GALLERY_HEAD, level=1)):
            self.stone_slice('gallery_cap',a,b,GALLERY_HEAD,CAP_TOP,2.18,0,slab=i)
        # Leave the upper gallery roof off so the wall section is readable.
        for row,low,high in courses(CAP_TOP,self.h):
            for a,b in self.sections(low, level=row):
                self.stone_slice('outer_leaf',a,b,low,high,.64,0)
            for a,b in self.sections(low, level=row+1):
                self.stone_slice('inner_leaf',a,b,low,high,2.18,1.48)
        return self.document({'outer_batter': batter, 'gallery_levels': 1,
                              'plan': 'circular' if self.w == self.d else 'oval'})


def build_document(request):
    return Broch(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    tower = Broch(document.request)
    caps = [p for p in document.placements if p.role == 'gallery_cap']
    expected = Counter(range(len(tower.sections(GALLERY_HEAD, level=1))))
    actual = Counter(p.parameters.get('slab') for p in caps)
    yield ('continuous_gallery_cap', actual == expected, 'Every gallery slab is present.',
           'A gallery slab is missing or duplicated.', [p.id for p in caps])
    radius, _, _ = tower.layout

    def probe(angle, inset, y):
        r = tower.outer(y)-inset
        return (r*math.cos(angle)*tower.w/(2*radius), y,
                r*math.sin(angle)*tower.d/(2*radius))

    def blocked(points):
        return [p.id for p in document.placements if any(all(
            abs(a-b) < d/2-1e-6 for a,b,d in zip(p.position, point, p.dimensions))
            for point in points)]

    entry = blocked([probe(FRONT,j*.24,y) for j in range(10) for y in (.35,1.65)])
    yield ('open_radial_entry', not entry, 'The ground entrance is open.',
           'A stone blocks the ground entrance.', entry)
    # Axial probes avoid the corners of the curved stones' bounding boxes.
    gallery = blocked([probe(a,1.06,3) for a in (0, BACK, math.pi, FRONT)] +
                      [probe(BACK,1.82,3), probe(BACK,2.1,3)])
    yield ('open_intramural_gallery', not gallery, 'The gallery and its court-side opening are clear.',
           'A stone blocks a gallery clearance probe.', gallery)
