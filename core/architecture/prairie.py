"""Prairie School house: continuous window ribbons under a low hipped canopy."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('prairie', '1.0.0', 'Prairie School Ribbon House Architect')
PRODUCT = STYLE = 'prairie-ribbon-house'
SIZE = dict(width=(6, 11), height=(4.2, 5.8), depth=(12, 22))
PROFILES = ('sheltering-eaves', 'deep-eaves')
VARIANTS = ('red-brick-and-clay', 'buff-brick-and-slate')
KINDS = dict(plinth='foundation', brick='wall', sill='trim', mullion='beam', glazing='window',
             frieze='beam', doorhead='beam', soffit='roof', tile='roof')
SUBSTANCES = dict(plinth='limestone', brick='fired-clay-brick', sill='limestone',
                  mullion='oak', glazing='window-glass', frieze='oak', doorhead='oak',
                  soffit='oak', tile='clay-roof-tile')
FORMS = {PRODUCT: form(PRODUCT, 'Prairie School brick house with ribbon windows and low hipped eaves.',
                       (8, 4.8, 16), VARIANTS, KINDS, size=SIZE, lines={'eaves': PROFILES})}
PLINTH, SILL, HEAD = .16, 1.02, 2.43
WALL, PIER, DOOR = .28, .64, .61


class RibbonHouse(Composer):
    module = sys.modules[__name__]
    SIZE = (4.2, 22)

    def layout(self):
        for name, span in zip(SIZE, (self.w, self.h, self.d)):
            number(span, name, *SIZE[name])
        overhang = 1.12 if verse(self.request)['eaves'] == PROFILES[1] else .73
        rise = min(self.h-3.04, self.w/2*.29*self.vary('hip-pitch', .12))
        return self.w/2-overhang, self.d/2-overhang, self.h-rise

    def substance(self, role, kind):
        return 'slate' if role == 'tile' and self.variant == VARIANTS[1] else super().substance(role, kind)

    def ribbon(self):
        x, z, eave = self.layout()
        start, end = -z+PIER, z-PIER
        count = ceil((end-start)/(1.14*self.vary('casement-spacing', .12)))
        for side in (-1, 1):
            a, b = sorted((side*x, side*(x-WALL)))
            mid = (a+b)/2
            for i, (l, r) in enumerate(_bond(start, end, count, False)):
                yield 'sill', (a, b, SILL-.10, SILL, l, r)
                if i:
                    yield 'mullion', (a, b, SILL, HEAD, l-.043, l+.043)
                yield 'glazing', (mid-.015, mid+.015, SILL, HEAD,
                                  l+(.043 if i else 0), r-(.043 if i+1<count else 0))
                yield 'frieze', (a, b, HEAD, eave-.16, l, r)

    def roof_patches(self):
        x, z = self.w/2, self.d/2
        _, _, eave = self.layout()
        rise, ridge = self.h-eave, z-x
        courses = ceil(x/.39)
        for side in (-1, 1):
            # Common hip pitch on every face; the two end faces close at the ridge tips.
            for face, span in (('long', z), ('end', x)):
                for i in range(courses):
                    distances = (x*i/courses, x*(i+1)/courses)
                    divisions = _bond(-1, 1, ceil(2*(span-distances[0])/.86), i%2)
                    for j, (l, r) in enumerate(divisions):
                        points = []
                        for t in distances:
                            for f in (l, r):
                                u, y = f*(span-t), eave+rise*t/x
                                for py in (y-.10, y):
                                    points.append((side*(x-t), py, u) if face == 'long'
                                                  else (u, py, side*(ridge+x-t)))
                        yield (side, face, i, j), points

    def shaded(self, role, shade):
        r, g, b, a = self.PALETTE[role]
        return r+shade, g+shade, b+shade, a

    def compose(self):
        x, z, eave = self.layout()
        buff = self.variant == VARIANTS[1]
        self.PALETTE = dict(plinth=(157,148,127,255), brick=(178,149,110,255) if buff else (144,75,52,255),
                            sill=(208,190,156,255), mullion=(70,54,37,255), glazing=(96,125,127,255),
                            frieze=(82,62,43,255), doorhead=(82,62,43,255), soffit=(115,85,55,255),
                            tile=(83,93,101,255) if buff else (134,73,50,255))
        self.slab('plinth', -x, x, -z, z, 0, PLINTH, module=.78)

        def brick(a, b, bottom, top, l, r, across):
            for i, (y0, y1) in enumerate(_bond(bottom, top, ceil((top-bottom)/.105), False)):
                for j, (u, v) in enumerate(_bond(l, r, ceil((r-l)/.34), i%2)):
                    bounds = (a,b,y0,y1,u,v) if across == 'z' else (u,v,y0,y1,a,b)
                    self.member('brick', *bounds)
                    shade = (0, -6, 5, -3, 3)[(j*7+i*3)%5]
                    self.placements[-1].material = self.shaded('brick', shade)

        for side in (-1, 1):
            a, b = sorted((side*x, side*(x-WALL)))
            brick(a, b, PLINTH, eave-.16, -z, -z+PIER, 'z')
            brick(a, b, PLINTH, eave-.16, z-PIER, z, 'z')
            brick(a, b, PLINTH, SILL-.10, -z+PIER, z-PIER, 'z')
        for role, bounds in self.ribbon():
            self.member(role, *bounds)

        # End entry sits beneath the hip, without interrupting either glazed ribbon.
        brick(z-WALL, z, PLINTH, eave-.16, -x+WALL, x-WALL, 'x')
        for l, r in ((-x+WALL, -DOOR), (DOOR, x-WALL)):
            brick(-z, -z+WALL, PLINTH, eave-.16, l, r, 'x')
        self.member('doorhead', -DOOR, DOOR, 2.28, 2.44, -z, -z+WALL)
        brick(-z, -z+WALL, 2.44, eave-.16, -DOOR, DOOR, 'x')
        self.slab('soffit', -self.w/2, self.w/2, -self.d/2, self.d/2,
                  eave-.16, eave-.10, module=1.05)
        for (side, face, course, panel), points in self.roof_patches():
            shade = (0, -4, 3)[(panel*7+course+side)%3]
            self.mesh('tile', hull(points), side=side, face=face, course=course, panel=panel)
            # Shade by a few tones without carving artificial gaps into the cladding.
            self.placements[-1].material = self.shaded('tile', shade)
        return self.document({'overhang': self.w/2-x, 'eave_height': eave})


def substances_for(form):
    return set(SUBSTANCES.values()) | {'slate'}


def build_document(request):
    return RibbonHouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    house = RibbonHouse(document.request)
    _, z, _ = house.layout()

    def signature(role, lo, hi):
        return role, tuple(round(v, 6) for v in (*lo, *hi))

    def measured(p):
        return signature(p.role, [c-d/2 for c,d in zip(p.position,p.dimensions)],
                         [c+d/2 for c,d in zip(p.position,p.dimensions)])

    roles = {'glazing', 'sill', 'mullion', 'frieze'}
    band = [p for p in document.placements if p.role in roles]
    expected = Counter(signature(role, bounds[::2], bounds[1::2]) for role, bounds in house.ribbon())
    yield ('ribbon_bays', Counter(map(measured, band)) == expected,
           'Both window ribbons have all their casements.',
           'A ribbon member is missing, duplicated, or displaced.', [p.id for p in band])
    covering = [p for p in document.placements if p.role == 'tile']
    expected = Counter((key, signature('tile', tuple(map(min, zip(*points))), tuple(map(max, zip(*points)))))
                       for key, points in house.roof_patches())
    actual = Counter((tuple(p.parameters.get(k) for k in ('side', 'face', 'course', 'panel')), measured(p))
                     for p in covering)
    yield ('hip_courses', actual == expected, 'All four hip faces close in complete courses.',
           'A hip course has missing, duplicated, or displaced roofing.', [p.id for p in covering])
    target = ((-DOOR, DOOR), (PLINTH, 2.28), (-z-.1, -z+WALL+.1))
    blocked = [p.id for p in document.placements
               if all(min(c+d/2, hi)-max(c-d/2, lo)>1e-6
                      for c,d,(lo,hi) in zip(p.position, p.dimensions, target))]
    yield ('open_entry', not blocked, 'The recessed end entry remains clear.',
           'A member intrudes into the end entry.', blocked)
