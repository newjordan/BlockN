"""A Romanesque barrel-vaulted chapel: transverse arches and external buttresses."""
import math
import sys
from collections import Counter

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('romanesque', '1.0.0', 'Romanesque Chapel Architect')
PRODUCT = STYLE = 'romanesque-barrel-chapel'
SIZE = {'width': (6, 10), 'height': (8, 15), 'depth': (12, 36)}
VARIANTS = ('limestone-and-tile', 'sandstone-and-slate')
KINDS = dict(wall='wall', respond='wall', buttress='wall', portal='wall', window_arch='wall',
             vault='roof', transverse_arch='beam', rafter='beam', tile='roof')
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = dict(rafter='oak', tile='clay-roof-tile')
FORMS = {PRODUCT: form(PRODUCT, 'Buttressed Romanesque chapel with a round barrel vault.',
                       (8, 11, 20), VARIANTS, KINDS, lines={}, size=SIZE)}
RING = .23


class Chapel(Composer):
    module = sys.modules[__name__]

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        half = self.w / 2 - .91
        wall_z = self.d / 2 - .28
        bays = math.ceil(2 * wall_z / (3.5 * self.vary('bay-pitch', .09)))
        grid = [-wall_z + 2 * wall_z * i / bays for i in range(bays + 1)]
        spring = self.h - half - self.vary('roof-clearance', .06) * 1.65
        return half, spring, grid

    def substance(self, role, kind):
        if self.variant == VARIANTS[1]:
            return {'rafter': 'oak', 'tile': 'slate'}.get(role, 'sandstone')
        return super().substance(role, kind)

    def compose(self):
        half, spring, grid = self.layout()
        warm = self.variant == VARIANTS[1]
        stone = (177, 143, 113, 255) if warm else (204, 192, 167, 255)
        trim = (207, 177, 141, 255) if warm else (225, 214, 189, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(portal=trim, window_arch=trim, transverse_arch=trim,
                            rafter=(102, 71, 50, 255), tile=(72, 79, 90, 255) if warm else (151, 72, 51, 255))
        edge = half + .64
        eave = spring + 2.40

        def roof(x):
            return self.h - abs(x) / edge * (self.h - eave)

        def coursed(role, a, b, low, high, cross, thickness, axis):
            rows = math.ceil((high-low) / .39)
            for j in range(rows):
                y0, y1 = (low+(high-low)*k/rows for k in (j, j+1))
                for u, v in _bond(a, b, math.ceil((b-a)/.65), j % 2):
                    c, d = cross-thickness/2, cross+thickness/2
                    self.member(role, *((u,v,y0,y1,c,d) if axis == 'x' else (c,d,y0,y1,u,v)))

        def arc(role, inner, outer, za, zb, bay):
            n = math.ceil(math.pi * outer / .44) | 1
            for i in range(n):
                angles = [math.pi * j / (2*n) for j in (2*i, 2*i+1, 2*i+2)]
                profile = [(r*math.cos(t), spring+r*math.sin(t))
                           for r, aa in ((outer, angles), (inner, angles[::-1])) for t in aa]
                self.mesh(role, oriented_profile(profile, zb-za, 'x', 0, (za+zb)/2), bay=bay, stone=i)

        for i, (a,b) in enumerate(zip(grid, grid[1:])):
            mid = (a+b)/2
            sill = spring - 1.52
            head = spring - .66
            for side in (-1,1):
                x = side*(half+.25)
                coursed('wall', a,b,0,sill,x,.5,'z')
                for u,v in ((a,mid-.52),(mid+.52,b)):
                    coursed('wall', u,v,sill,spring,x,.5,'z')
                for u,v in ((mid-.52,mid-.34),(mid+.34,mid+.52)):
                    coursed('wall', u,v,sill,head,x,.5,'z')
                self.arch_head('wall','z',mid,x,.5,.34,head,.18,voussoir_role='window_arch')
                coursed('wall', mid-.52,mid+.52,head+.52,spring,x,.5,'z')
                coursed('wall', a,b,spring,eave-.14,x,.5,'z')
                left, right = x-.25, x+.25
                for u,v in _bond(a,b,math.ceil((b-a)/.65),False):
                    self.mesh('wall', oriented_profile([(left,eave-.14),(right,eave-.14),
                                                        (right,roof(right)-.08),(left,roof(left)-.08)],
                                                       v-u,'x',0,(u+v)/2))
            # Segment the barrel into longitudinal courses; each band is a ring of voussoirs.
            rows = math.ceil((b-a)/.65)
            for j in range(rows):
                arc('vault', half, half+RING, a+(b-a)*j/rows, a+(b-a)*(j+1)/rows, i)
            for u,v in ((-edge,0),(0,edge)):
                for j in range(math.ceil(edge/.50)):
                    n = math.ceil(edge/.50)
                    l,r = (u+(v-u)*k/n for k in (j,j+1))
                    z0 = -self.d/2 if i == 0 else a
                    z1 = self.d/2 if i == len(grid)-2 else b
                    for p,q in _bond(z0,z1,math.ceil((z1-z0)/.63),j%2):
                        self.mesh('tile', oriented_profile([(l,roof(l)-.08),(r,roof(r)-.08),
                                                              (r,roof(r)),(l,roof(l))],q-p,'x',0,(p+q)/2))
        for i,z in enumerate(grid):
            arc('transverse_arch', half-.16, half, z-.11,z+.11,i)
            for side in (-1,1):
                coursed('buttress', z-.24,z+.24,0,spring-.27,side*(half+.70),.42,'z')
                coursed('buttress', z-.24,z+.24,spring-.27,spring+.17,side*(half+.60),.22,'z')
                coursed('respond', z-.11,z+.11,0,spring,side*(half-.08),.16,'z')
                u,v = sorted((0,side*edge))
                self.mesh('rafter', oriented_profile([(u,roof(u)-.21),(v,roof(v)-.21),
                                                        (v,roof(v)-.08),(u,roof(u)-.08)],.12,'x',0,z))
        for end in (grid[0],grid[-1]):
            # West portal opens into the nave; the east wall closes the sanctuary.
            if end == grid[0]:
                for u,v in ((-half,-1.03),(1.03,half)):
                    coursed('wall',u,v,0,2.98,end,.5,'x')
                for u,v in ((-1.03,-.78),(.78,1.03)):
                    coursed('wall',u,v,0,1.95,end,.5,'x')
                self.arch_head('wall','x',0,end,.5,.78,1.95,.25,voussoir_role='portal')
                coursed('wall',-half,half,2.98,eave-.14,end,.5,'x')
            else:
                coursed('wall',-half,half,0,eave-.14,end,.5,'x')
            for u,v in ((-half,0),(0,half)):
                for a,b in _bond(u,v,math.ceil(half/.32),False):
                    y = min(roof(a),roof(b)) - .13
                    coursed('wall',a,b,eave-.14,y,end,.5,'x')
                    self.mesh('wall', oriented_profile([(a,y),(b,y),
                                                        (b,roof(b)-.08),(a,roof(a)-.08)],.5,'x',0,end))
        return self.document({'nave_bays': len(grid)-1, 'spring_height': spring, 'clear_span': 2*half})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values(), "sandstone", "slate"}


def build_document(request):
    return Chapel(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    half, spring, grid = Chapel(document.request).layout()
    arches = [p for p in document.placements if p.role == 'transverse_arch']
    expected = math.ceil(math.pi * half / .44) | 1
    counts = Counter((p.parameters.get('bay'), p.parameters.get('stone')) for p in arches)
    yield ('transverse_arches', counts == Counter((i,j) for i in range(len(grid)) for j in range(expected)),
           'Each buttress station has a complete transverse arch.', 'Incomplete transverse arch.', [p.id for p in arches])
    blocked = [p.id for p in document.placements
               if abs(p.position[0])-p.dimensions[0]/2 < .72
               and p.position[1]-p.dimensions[1]/2 < min(1.92, spring)
               and p.position[2]-p.dimensions[2]/2 < grid[-1]-.25-1e-6]
    yield ('clear_nave', not blocked, 'The west entry and nave axis remain clear.',
           'A member blocks the west entry or nave axis.', blocked)
