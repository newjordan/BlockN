"""Venetian villa farm wing: round brick arcades and a long tiled roof."""
from math import ceil, floor
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('barchessa', '1.0.0', 'Venetian Villa Barchessa Architect')
PRODUCT = STYLE = 'venetian-villa-barchessa'
ARCADES = ('single-front', 'double-sided')
VARIANTS = ('russet-brick-and-clay', 'cream-limewash-and-clay')
DECK, HALF, SPRING, RING = .16, 1.18, 2.35, .24
KINDS = dict(footing='foundation', paving='floor', brick='wall', voussoir='arch',
             tie='beam', rafter='beam', tile='roof', ridge='roof')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
SUBSTANCES = dict(footing='limestone', paving='terracotta', tie='oak', rafter='oak',
                  tile='terracotta', ridge='terracotta')
FORMS = {PRODUCT: form(PRODUCT, 'Arcaded Veneto villa service wing under a clay-tiled gable.',
                       (17, 6.5, 7), VARIANTS, KINDS, lines={'arcade': ARCADES},
                       size=dict(width=(10, 28), height=(6, 9), depth=(5, 10)))}
random_controls = controls_for(sys.modules[__name__])


class Barchessa(Poem):
    module = sys.modules[__name__]
    SIZE = (5, 28)

    def layout(self):
        a, b = self.w/2, self.d/2
        end, wall = a-.34, b-.36
        n = floor(2*end/(3.32*self.vary('bay-module', .055)))
        marks = [-end+2*end*i/n for i in range(n+1)]
        eave = self.h-min(self.h-4.35, b*.43*self.vary('roof-pitch', .12))
        return marks, wall, eave

    def compose(self):
        pale = self.variant == VARIANTS[1]
        brick = (211, 191, 154, 255) if pale else (157, 74, 51, 255)
        self.PALETTE = dict.fromkeys(KINDS, brick)
        self.PALETTE.update(footing=(155, 144, 124, 255), paving=(145, 97, 74, 255),
                            voussoir=(186, 148, 110, 255) if pale else (190, 105, 73, 255),
                            tie=(88, 60, 41, 255), rafter=(98, 69, 47, 255),
                            tile=(149, 84, 62, 255) if pale else (165, 77, 52, 255),
                            ridge=(171, 92, 64, 255))
        a, b = self.w/2, self.d/2
        marks, wall, eave = self.layout()
        end = marks[-1]
        radius = HALF+RING
        self.slab('footing', -end-.18, end+.18, -wall-.18, wall+.18, 0, .105, module=1.25)
        self.slab('paving', -end-.18, end+.18, -wall-.18, wall+.18, .105, DECK, module=.63)

        def masonry(axis, cross, left, right, low, high):
            self.ashlar('brick', ((left+right)/2, (low+high)/2, cross) if axis == 'x'
                        else (cross, (low+high)/2, (left+right)/2),
                        (right-left, high-low, .34) if axis == 'x' else
                        (.34, high-low, right-left), axis=axis)

        def roof(z):
            return self.h-.09-(self.h-.09-eave)*abs(z)/b

        for side, cross in (('front', -wall), ('rear', wall)):
            if side == 'rear' and self.line('arcade') == ARCADES[0]:
                masonry('x', cross, -end, end, DECK, roof(wall)-.12)
                continue
            tongue = -end
            for i, (l, r) in enumerate(zip(marks, marks[1:])):
                mid = (l+r)/2
                masonry('x', cross, tongue, mid-radius, DECK, SPRING+radius)
                for u, v in ((mid-radius, mid-HALF), (mid+HALF, mid+radius)):
                    masonry('x', cross, u, v, DECK, SPRING)
                self.arch_head('brick', 'x', mid, cross, .34, HALF, SPRING, RING,
                               opening_id=f'{side}-{i}', voussoir_role='voussoir', face=side)
                tongue = mid+radius
            masonry('x', cross, tongue, end, DECK, SPRING+radius)
            masonry('x', cross, -end, end, SPRING+radius, roof(wall)-.12)

        for x in (-end, end):
            masonry('z', x, -wall, wall, DECK, roof(wall)-.12)
            # The raked masonry above the end wall follows the two roof planes.
            for lo, hi in ((-wall, 0), (0, wall)):
                for l,r in _bond(lo, hi, ceil(wall/.42), False):
                    self.mesh('brick', hull([(u,y,z) for u in (x-.17,x+.17)
                                              for z in (l,r) for y in (roof(wall)-.12, roof(z)-.075)]))

        def slope(role, l, r, z0, z1, drop, thick):
            self.mesh(role, hull([(x,roof(z)-drop-t,z) for x in (l,r)
                                  for z in (z0,z1) for t in (0,thick)]))

        for x in marks:
            y = roof(wall)-.12
            self.member('tie', x-.10, x+.10, y-.10, y+.095, -wall-.16, wall+.16)
            for l,r in ((-b,0),(0,b)):
                slope('rafter', x-.075, x+.075, l, r, .035, .18)
        courses = ceil(b/.37)
        for j in range(courses):
            lo, hi = max(0,b*j/courses-.055), b*(j+1)/courses
            for l,r in _bond(-a, a, ceil(self.w/.43), bool(j%2)):
                slope('tile', l,r,lo,hi,0,.055)
                slope('tile', l,r,-hi,-lo,0,.055)
        for l,r in _bond(-a,a,ceil(self.w/.44),False):
            section = [(-.16,roof(-.16)-.03),(-.09,self.h-.033),(0,self.h),
                       (.09,self.h-.033),(.16,roof(.16)-.03),(0,self.h-.115)]
            self.mesh('ridge', hull([(x,y,z) for x in (l,r) for z,y in section]))
        return self.document(dict(bays=len(marks)-1, arcade=self.line('arcade'),
                                  opening_width=2*HALF))


def build_document(request):
    return Barchessa(request).compose()


def rule_checks(document, _form):
    composer = Barchessa(document.request)
    marks, wall, _ = composer.layout()
    masonry = [p for p in document.placements if p.role in ('brick', 'voussoir')]
    for face, cross in [('front', -wall)] + ([('rear', wall)] if composer.line('arcade') == ARCADES[1] else []):
        blocked = []
        for l,r in zip(marks, marks[1:]):
            mid = (l+r)/2
            blocked.extend(p.id for p in masonry if
                           abs(p.position[2]-cross) < p.dimensions[2]/2 and
                           abs(p.position[0]-mid) < HALF+p.dimensions[0]/2-1e-6 and
                           p.position[1]-p.dimensions[1]/2 < SPRING-1e-6)
        yield (f'clear_{face}_arcade', not blocked, 'Arcade openings are clear below springing.',
               'Masonry obstructs an arcade opening.', blocked)
