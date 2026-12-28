"""Batanes stone house: sheltered openings beneath a low-skirted cogon hip."""
from math import ceil, hypot
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('ivatan', '1.0.0', 'Ivatan Stone House Architect')
PRODUCT = STYLE = 'ivatan-stone-house'
WINDOWS = ('rear-end', 'paired-side')
VARIANTS = ('dark-rubble-and-gold-cogon', 'limewashed-and-weathered-cogon')
KINDS = dict(floor='floor', rubble='wall', lintel='beam', plate='beam',
             rafter='beam', purlin='beam', cogon='roof', cap='roof')
DEFAULT_SUBSTANCE = 'hardwood'
SUBSTANCES = dict(floor='basalt', rubble='basalt', cogon='thatch', cap='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'Ivatan rubble-walled dwelling with a deep cogon hip.',
                       (5.8, 4.8, 8.8), VARIANTS, KINDS, lines={'windows': WINDOWS},
                       size=dict(width=(4.8, 7.2), height=(4.3, 6.), depth=(7.2, 12.)),
                       ratios={'depth/width': (1.35, 2.3)})}
random_controls = controls_for(sys.modules[__name__])
SILL, WALL, THICK, EAVE, DOOR = .14, 2.42, .62, 2.34, .98


class Ivatan(Poem):
    module = sys.modules[__name__]
    SIZE = (4.3, 12.)

    def layout(self):
        a, b = self.w/2, self.d/2
        # Eaves project beyond the walls; end hips rise to a capped ridge.
        ridge = b-a*self.vary('hip-run', .085)
        t = (WALL+.25-EAVE)/(self.h-EAVE)
        return a*(1-t)+.075*t, b*(1-t)+ridge*t, ridge

    def walls(self):
        x, z, _ = self.layout()
        window = (.31, 1.22, 1.79)
        return [('front', x, -z+THICK/2, [(-DOOR/2, DOOR/2, SILL, SILL+1.87)]),
                ('rear', x, z-THICK/2,
                 [(-window[0], *window)] if self.line('windows') == WINDOWS[0] else []),
                ('left', z-THICK, -x+THICK/2, []),
                ('right', z-THICK, x-THICK/2,
                 [(mid-window[0], mid+window[0], *window[1:]) for mid in (-z*.42,z*.42)]
                 if self.line('windows') == WINDOWS[1] else [])]

    def compose(self):
        pale = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (91, 66, 44, 255))
        self.PALETTE.update(floor=(114, 110, 100, 255), lintel=(115, 106, 91, 255),
                            rubble=(207, 198, 174, 255) if pale else (111, 104, 92, 255),
                            cogon=(142, 135, 113, 255) if pale else (171, 137, 79, 255),
                            cap=(122, 115, 94, 255) if pale else (142, 107, 59, 255))
        x, z, ridge = self.layout()
        self.slab('floor', -x, x, -z, z, 0, SILL, module=.71)
        for face, span, cross, openings in self.walls():
            end = face in ('front', 'rear')

            def point(u, y, v):
                return (u,y,cross+v) if end else (cross+v,y,u)

            def block(role, l, r, y0, y1, depth, **tags):
                p, q = point(l,y0,-depth/2), point(r,y1,depth/2)
                self.member(role,p[0],q[0],y0,y1,p[2],q[2],face=face,**tags)

            levels = sorted({SILL, WALL, *(SILL+i*(WALL-SILL)/9 for i in range(1,9)),
                             *(y for _,_,low,high in openings for y in (low,high,high+.14))})
            for row, (y0,y1) in enumerate(zip(levels, levels[1:])):
                runs = []
                left = -span
                for l,r,low,high in openings:
                    if low <= y0 < high+.14:
                        if y0 >= high:
                            l, r = l-.095, r+.095
                        runs.append((left,l))
                        left = r
                runs.append((left,span))
                for l,r in runs:
                    for u,v in _bond(l,r,ceil((r-l)/.49),row%2):
                        # Bevel only the joint faces; a broad middle bed retains the full wall depth.
                        bevel = min(.022,(v-u)/6,(y1-y0)/4)
                        pts = [point(U,Y,V) for Y,L,R in ((y0,u+bevel,v-bevel),
                               (y0+bevel,u,v),(y1-bevel,u,v),(y1,u+bevel,v-bevel))
                               for U in (L,R) for V in (-THICK/2,THICK/2)]
                        self.mesh('rubble',hull(pts),face=face,course=row)
            for l,r,_,high in openings:
                block('lintel',l-.095,r+.095,high,high+.14,THICK)
            for l,r in _bond(-span,span,ceil(2*span/2),False):
                block('plate',l,r,WALL,WALL+.13,THICK)

        a,b = self.w/2,self.d/2
        rim = [(-a,-b),(a,-b),(a,b),(-a,b)]
        top = [(-.075,-ridge),(.075,-ridge),(.075,ridge),(-.075,ridge)]
        for i in range(4):
            j = (i+1)%4
            length = self.w if i%2 == 0 else self.d

            def point(s,t,drop):
                px,pz = ((1-t)*((1-s)*u+s*v)+t*((1-s)*r+s*k)
                         for u,v,r,k in zip(rim[i],rim[j],top[i],top[j]))
                return px,EAVE+t*(self.h-EAVE)-drop,pz

            def strip(role,l,r,t0,t1,upper,lower,**tags):
                self.mesh(role,hull([point(s,t,drop) for s in (l,r) for t in (t0,t1)
                                     for drop in (upper,lower)]),slope=i,**tags)

            count = ceil(length/.63)
            for k in range(count+1):
                s = k/count
                strip('rafter',max(0,s-.05/length),min(1,s+.05/length),0,1,.17,.31)
            for k in range(1,5):
                t = k/5
                for l,r in _bond(0,1,ceil(length*(1-t)/1.8),False):
                    strip('purlin',l,r,t-.013,t+.013,.12,.21)
            courses = ceil(hypot(self.h-EAVE, b-ridge if i%2 == 0 else a-.075)/.31)
            for k in range(courses):
                t = k/courses
                count = ceil(((1-t)*length+t*(2*ridge if i%2 else .15))/.69)
                for l,r in _bond(0,1,count,k%2):
                    strip('cogon',l,r,t,min(1,(k+1.18)/courses),0,.18,course=k)
        self.slab('cap',-.075,.075,-ridge,ridge,self.h-.18,self.h,module=.70)
        return self.document(dict(doorway=[DOOR,1.87], wall_thickness=THICK,ridge_length=2*ridge))


def build_document(request):
    return Ivatan(request).compose()


def rule_checks(document, _form):
    walls = Ivatan(document.request).walls()
    blocked = []
    for face,_,_,openings in walls:
        axis = 0 if face in ('front','rear') else 2
        for l,r,lo,hi in openings:
            for p in document.placements:
                if p.role not in ('rubble','lintel') or p.parameters.get('face') != face:
                    continue
                u,y = p.position[axis],p.position[1]
                du,dy = p.dimensions[axis]/2,p.dimensions[1]/2
                if u+du > l+1e-7 and u-du < r-1e-7 and y+dy > lo+1e-7 and y-dy < hi-1e-7:
                    blocked.append(p.id)
    yield ('clear_reveals',not blocked,'Door and ventilation reveals stay clear through the thick walls.',
           'Masonry or lintels obstruct an opening.',blocked)
