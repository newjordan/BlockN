"""New York cast-iron commercial loft: stacked fronts and timber floor grids."""
import math
import sys
from collections import Counter

from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('castiron', '1.0.0', 'SoHo Cast-Iron Loft Architect')
PRODUCT = STYLE = 'soho-cast-iron-loft'
SIZE = {'width': (9, 33), 'height': (12, 29), 'depth': (9, 30)}
VARIANTS = ('ivory-and-red-brick', 'sage-and-buff-brick')
KINDS = dict(footing='foundation', party_wall='wall', rear_wall='wall',
             column='column', capital='column', plinth='column', spandrel='beam',
             sash='window', glass='window', girder='beam', joist='beam',
             decking='floor', cornice='roof', bracket='beam', flashing='roof')
DEFAULT_SUBSTANCE = 'cast-iron'
SUBSTANCES = dict(footing='cast-concrete', party_wall='fired-clay-brick',
                  rear_wall='fired-clay-brick', sash='softwood', glass='window-glass',
                  girder='softwood', joist='softwood', decking='softwood', flashing='lead-sheet')
FORMS = {PRODUCT: form(PRODUCT, 'Cast storefront and repetitive loft floors behind masonry party walls.',
                       (16, 18, 16), VARIANTS, KINDS, lines={}, size=SIZE)}


class Loft(Composer):
    module = sys.modules[__name__]
    SIZE = (9, 33)

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        bays = math.ceil((w-.6)/3.3) | 1
        runs = math.ceil((d-.62)/4.6)
        top = h-.50
        ground = 4.35*self.vary('storefront-height', .06)
        upper = math.ceil((top-ground)/4.0)
        xs = [-w/2+.30+(w-.60)*i/bays for i in range(bays+1)]
        zs = [-d/2+.32+(d-.62)*i/runs for i in range(runs+1)]
        ys = [0.] + [ground+(top-ground)*i/upper for i in range(upper+1)]
        return xs, ys, zs

    def compose(self):
        xs, ys, zs = self.layout()
        x, z = self.w/2, self.d/2
        front = zs[0]
        entry = (len(xs)-2)//2
        iron, brick = ((224, 214, 190, 255), (142, 77, 59, 255)) if self.variant == VARIANTS[0] else (
            (110, 134, 112, 255), (182, 146, 109, 255))
        self.PALETTE = {role: iron for role in KINDS}
        self.PALETTE.update(party_wall=brick, rear_wall=brick, glass=(67, 97, 106, 255),
                            sash=(75, 65, 53, 255), flashing=(101, 107, 112, 255),
                            decking=(152, 110, 68, 255), footing=(129, 124, 116, 255),
                            girder=(112, 76, 50, 255), joist=(112, 76, 50, 255))
        # Party walls and rear piers are laid in courses, separately from the iron front.
        for a in (-x+.15, x-.15):
            self.ashlar('party_wall', (a, ys[-1]/2, .16), (.30, ys[-1], self.d-.32), axis='z')
            self.member('footing', a-.15, a+.15, 0, .16, -z+.32, z)
        for level, (lo, hi) in enumerate(zip(ys, ys[1:])):
            for i, a in enumerate(xs):
                self.member('plinth', a-.145, a+.145, lo, lo+.20, front-.145, front+.145)
                self.member('column', a-.105, a+.105, lo+.20, hi-.46,
                            front-.105, front+.105, 'CYLINDER', level=level, station=i, row=0)
                self.member('capital', a-.155, a+.155, hi-.46, hi-.30, front-.155, front+.155)
                for j, b in enumerate(zs[1:-1], 1):
                    if 0 < i < len(xs)-1:
                        if level == 0:
                            self.member('footing', a-.22, a+.22, 0, .12, b-.22, b+.22)
                        self.member('column', a-.085, a+.085, lo, hi-.30,
                                    b-.085, b+.085, 'CYLINDER', level=level, station=i, row=j)
            for bay, (a,b) in enumerate(zip(xs, xs[1:])):
                self.member('spandrel', a, b, hi-.30, hi, front-.15, front+.15)
                left, right = a+.105, b-.105
                sill = lo+(.40 if level == 0 else .55)
                transom = lo+2.52 if level == 0 else hi-.86
                for rear in (False, True):
                    face = zs[-1]+.16 if rear else front+.07
                    l, r = (a+.35, b-.35) if rear else (left, right)
                    open_entry = not rear and level == 0 and bay == entry
                    if rear:
                        # Window left out of the wall, with a bonded sill and brick head.
                        stops = ((a-.30 if bay == 0 else a, l, lo, hi),
                                 (r,b+.30 if bay == len(xs)-2 else b,lo,hi),
                                 (l,r,lo,sill), (l,r,hi-.30,hi))
                        for u,v,y0,y1 in stops:
                            self.ashlar('rear_wall', ((u+v)/2,(y0+y1)/2,face),
                                        (v-u,y1-y0,.28), axis='x')
                    mid = (l+r)/2
                    for u,v in ((l,l+.055),(r-.055,r)):
                        self.member('sash',u,v,lo if open_entry else sill,hi-.30,face-.04,face+.04)
                    for bottom, top in ([(transom,hi-.30)] if open_entry else
                                        [(sill,transom),(transom,hi-.30)]):
                        for y in (bottom, top-.055):
                            self.member('sash',l,r,y,y+.055,face-.04,face+.04)
                        self.member('sash',mid-.027,mid+.027,bottom,top,face-.04,face+.04)
                        for u,v in ((l+.055,mid-.027),(mid+.027,r-.055)):
                            self.member('glass',u,v,bottom+.055,top-.055,face-.018,face+.018)
                    if not open_entry and not rear:
                        self.member('spandrel',left,right,lo,sill,front-.075,front+.12)
                for row, (c,e) in enumerate(zip(zs,zs[1:])):
                    self.member('girder', a,b,hi-.30,hi-.10,c-.075,c+.075)
                    if row == len(zs)-2:
                        self.member('girder', a,b,hi-.30,hi-.10,e-.075,e+.075)
                    n = math.ceil((b-a)/.55)
                    for k in range(n):
                        u,v = a+(b-a)*k/n,a+(b-a)*(k+1)/n
                        mid = (u+v)/2
                        self.member('joist',mid-.04,mid+.04,hi-.21,hi-.05,c,e)
                        roof = level == len(ys)-2
                        if roof:
                            u = -x if bay == 0 and k == 0 else u
                            v = x if bay == len(xs)-2 and k == n-1 else v
                        start = c-.12 if row == 0 else c
                        end = (z if roof else e+.12) if row == len(zs)-2 else e
                        self.member('decking',u,v,hi-.05,hi,start,end)
                        if roof:
                            mid_z = (start+end)/2
                            self.member('flashing',u,v,hi,hi+.025,start,mid_z)
                            self.member('flashing',u,v,hi,hi+.025,mid_z,end)
        for a,b in zip([-x,*xs[1:-1]],[*xs[1:-1],x]):
            for k, projection in enumerate((.14,.21,.32)):
                self.member('cornice',a,b,ys[-1]+k*.50/3,ys[-1]+(k+1)*.50/3,
                            front-projection,front+.12)
            for u in (a+(b-a)/3,a+2*(b-a)/3):
                self.member('bracket',u-.075,u+.075,ys[-1]-.23,ys[-1]+.10,front-.15,front)
        return self.document({'front_bays': len(xs)-1, 'depth_bays': len(zs)-1,
                              'storeys': len(ys)-1, 'entry_bay': entry})


def build_document(request):
    return Loft(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    xs, ys, zs = Loft(document.request).layout()
    columns = [p for p in document.placements if p.role == 'column']
    expected = Counter((i,j,k) for i in range(len(xs)) for j in range(len(zs)-1)
                       if j == 0 or 0 < i < len(xs)-1 for k in range(len(ys)-1))
    actual = Counter()
    for p in columns:
        i,j,k = (p.parameters.get(key) for key in ('station','row','level'))
        if (i,j,k) in expected:
            target = (xs[i], (ys[k]+ys[k+1])/2-(.13 if j == 0 else .15), zs[j])
            if all(abs(a-b) < 1e-6 for a,b in zip(target,p.position)):
                actual[i,j,k] += 1
    yield ('stacked_columns', actual == expected and len(columns) == sum(expected.values()), 'Columns align on the loft grid.',
           'A stacked column is missing, moved, or duplicated.', [p.id for p in columns])
    mid = (len(xs)-2)//2
    a,b = xs[mid]+.17,xs[mid+1]-.17
    blockers = [p.id for p in document.placements if p.position[0]+p.dimensions[0]/2 > a+1e-6
                and p.position[0]-p.dimensions[0]/2 < b-1e-6
                and p.position[1]-p.dimensions[1]/2 < 2.50
                and abs(p.position[2]-zs[0]) < p.dimensions[2]/2+.15]
    yield ('storefront_entry', not blockers, 'The central storefront entry is open.',
           'A member obstructs the central storefront entry.', blockers)
