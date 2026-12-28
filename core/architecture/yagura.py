"""Timber sericulture farmhouse with a ventilated ridge monitor."""
from collections import Counter
from math import ceil
import sys

from .historic import _bond, oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, form, controls_for

ARCHITECT = ArchitectInfo('yagura', '1.0.0', 'Yagura Farmhouse Architect')
PRODUCT = STYLE = 'yagura-silk-farmhouse'
SIZE = dict(width=(6, 12), height=(5, 9), depth=(7, 20))
VARIANTS = ('cedar-and-charcoal', 'black-timber-and-silver')
PROFILES = ('low-monitor', 'tall-monitor')
KINDS = dict(pad='wall', post='post', tie='beam', rafter='beam', batten='beam', infill='wall',
             board='wall', tile='roof', cap='roof', lattice='beam', louver='beam', lintel='beam')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(pad='granite', infill='lime-plaster', tile='clay-roof-tile', cap='clay-roof-tile')
FORMS = {PRODUCT: form(PRODUCT, 'Timber silk farmhouse with a ventilated ridge monitor.',
                       (8, 6.5, 12), VARIANTS, KINDS, size=SIZE, lines={'monitor': PROFILES})}
ENTRY, HEAD = .68, 2.10


class Yagura(Poem):
    module = sys.modules[__name__]
    SIZE = (5, 20)

    def layout(self):
        x, z = self.w/2-.48, self.d/2-.42
        n = ceil(2*z/(2.45*self.vary('bay-pitch', .08)))
        frames = tuple(-z+2*z*i/n for i in range(n+1))
        monitor = self.h-(.97 if self.line('monitor') == PROFILES[0] else 1.42)
        eave = max(2.55, monitor-.56*(x-.68)*self.vary('pitch', .09))
        return x, frames, monitor, eave

    def compose(self):
        x, frames, monitor, eave = self.layout()
        z = frames[-1]
        dark = self.variant == VARIANTS[1]
        timber = (61, 53, 47) if dark else (107, 66, 42)
        clay = (124, 129, 132) if dark else (58, 63, 70)
        self.PALETTE = dict.fromkeys(KINDS, timber+(255,))
        self.PALETTE.update(infill=(233, 222, 194, 255), pad=(130, 126, 116, 255), cap=clay+(255,))

        def section(role, a, b, ya, yb, thickness, za, zb, **tags):
            self.mesh(role, oriented_profile([(a,ya-thickness),(b,yb-thickness),(b,yb),(a,ya)],
                                             zb-za, 'x', 0, (za+zb)/2), **tags)

        def plaster(a, b, low, high, cross, axis):
            face = cross + (.06 if cross > 0 else -.06)
            self.mesh('infill', oriented_profile([(a,low),(b,low),(b,high),(a,high)],
                                                 .025, axis, 0, face))

        def main_y(u):
            return monitor+(eave-monitor)*(abs(u)-.68)/(x-.68)

        def cap_y(u):
            return self.h-.24*abs(u)

        for i,t in enumerate(frames):
            for side in (-1,1):
                u = side*x
                self.member('pad',u-.19,u+.19,0,.22,t-.19,t+.19)
                self.member('post',u-.09,u+.09,.22,eave-.12,t-.088,t+.088)
                a,b = sorted((side*.68,side*(x+.31)))
                section('rafter',a,b,main_y(a)-.059,main_y(b)-.059,.15,t-.058,t+.058)
                a,b = sorted((0,side*.94))
                section('rafter',a,b,cap_y(a)-.059,cap_y(b)-.059,.12,t-.058,t+.058)
                self.member('post',side*.68-.06,side*.68+.06,monitor-.24,cap_y(.68)-.07,t-.062,t+.062)
            self.member('tie',-x-.11,x+.11,eave-.24,eave-.10,t-.07,t+.07)
            self.member('tie',-.74,.74,monitor-.14,monitor-.04,t-.062,t+.062)

        for i,(a,b) in enumerate(zip(frames,frames[1:])):
            for side in (-1,1):
                u = side*x
                left, right = a+.088, b-.088
                mid = (left+right)/2
                sill, head = 1.13, 1.88
                plaster(left,right,.97,sill,u,'z')
                plaster(left,right,head,eave-.20,u,'z')
                plaster(left,mid-.42,sill,head,u,'z')
                plaster(mid+.42,right,sill,head,u,'z')
                for v in (sill,head):
                    self.member('lattice',u-.078,u+.078,v-.025,v+.025,mid-.45,mid+.45)
                for j in range(9):
                    p = mid-.42+j*.105
                    self.member('lattice',u-.051,u+.051,sill,head,p-.018,p+.018)
                for l,r in _bond(a+.088,b-.088,ceil((b-a)/.22),False):
                    self.member('board',u-.085,u+.085,.22,.99,l,r-.004)
                levels = 3 if self.line('monitor') == PROFILES[0] else 5
                for row in range(levels):
                    y = monitor+.12+.205*row
                    l,r = sorted((side*.59,side*.77))
                    section('louver',l,r,y if side<0 else y+.08,y+.08 if side<0 else y,
                            .048,a+.062,b-.062,bay=i,side=side,row=row)

        for t in (-z,z):
            front = t < 0
            spans = ((-x+.09,-ENTRY),(ENTRY,x-.09)) if front else ((-x+.09,x-.09),)
            for a,b in spans:
                plaster(a,b,.97,eave-.17,t,'x')
                for l,r in _bond(a,b,ceil((b-a)/.23),False):
                    self.member('board',l,r-.004,.22,.99,t-.085,t+.085)
            if front:
                for a,b in ((-ENTRY-.10,-ENTRY),(ENTRY,ENTRY+.10)):
                    self.member('post',a,b,0,eave-.18,t-.09,t+.09)
                self.member('lintel',-ENTRY-.1,ENTRY+.1,HEAD,HEAD+.12,t-.085,t+.085)
                plaster(-ENTRY,ENTRY,HEAD+.12,eave-.17,t,'x')
            for side in (-1,1):
                for near,far,top,bottom in ((.68,x,main_y,eave-.17),(0,.68,cap_y,eave-.17)):
                    a,b = sorted((side*near,side*far))
                    for l,r in _bond(a,b,ceil((b-a)/.23),False):
                        r -= .003
                        self.mesh('board', oriented_profile([(l,bottom),(r,bottom),(r,top(r)-.061),
                                                             (l,top(l)-.061)],.105,'x',0,t))

        for role, inner, outer, profile in (('tile',.68,self.w/2,main_y),('cap',0,.97,cap_y)):
            rows = ceil((outer-inner)/.33)
            for side in (-1,1):
                for row,(a,b) in enumerate(_bond(inner,outer,rows,False)):
                    l,r = sorted((side*(a+.065),side*(a+.115)))
                    section('batten',l,r,profile(l)-.057,profile(r)-.057,.044,frames[0]-.08,frames[-1]+.08)
                    l,r = sorted((side*a,side*min(outer,b+.043)))
                    for j,(p,q) in enumerate(_bond(-self.d/2,self.d/2,ceil(self.d/.43),row%2)):
                        shade = self.pick(f'{role}-{side}-{row}-{j}',(-7,-3,0,4,8))
                        self.PALETTE[role] = tuple(c+shade for c in clay)+(255,)
                        section(role,l,r,profile(l),profile(r),.058,p,q-.004 if q<self.d/2 else q,
                                side=side,course=row)
        return self.document(dict(bays=len(frames)-1, monitor_spring=monitor, entry_width=2*ENTRY))


def build_document(request):
    return Yagura(request).compose()


random_controls = controls_for(sys.modules[__name__])


def rule_checks(document, form):
    model = Yagura(document.request)
    _, frames, _, _ = model.layout()
    levels = 3 if model.line('monitor') == PROFILES[0] else 5
    observed = Counter(tuple(p.parameters.get(k) for k in ('bay','side','row'))
                       for p in document.placements if p.role == 'louver')
    yield ('yagura_louvers', observed == Counter((i,s,j) for i in range(len(frames)-1)
                                                for s in (-1,1) for j in range(levels)),
           'Both faces of each monitor bay have a full louver bank.', 'Monitor louver grid is incomplete.', [])
    blocked = [p.id for p in document.placements if all(c+s/2 > a+1e-6 and c-s/2 < b-1e-6
               for c,s,a,b in zip(p.position,p.dimensions,(-ENTRY,0,frames[0]-.09),
                                  (ENTRY,HEAD,frames[0]+.09)))]
    yield ('yagura_entry', not blocked, 'The farmhouse entrance is clear.', 'The entrance is blocked.', blocked)
