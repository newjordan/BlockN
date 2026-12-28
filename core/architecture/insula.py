"""Ostian-style brick apartment block with street-facing tabernae."""
import math
import sys
from collections import Counter

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('insula', '1.0.0', 'Roman Brick Insula Architect')
PRODUCT = STYLE = 'roman-brick-insula'
SIZE = {'width': (9, 28), 'height': (9, 18), 'depth': (7, 13)}
VARIANTS = ('red-brick-and-travertine', 'buff-brick-and-terracotta')
KINDS = dict(socle='foundation', brick='wall', lintel='beam', sill='trim', band='trim',
             joist='beam', deck='floor', tie='beam', rafter='beam', tile='roof', gable='wall')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(socle='limestone', brick='fired-clay-brick', lintel='limestone',
                  sill='limestone', band='fired-clay-brick', tile='clay-roof-tile', gable='fired-clay-brick')
FORMS = {PRODUCT: form(PRODUCT, 'Ostian brick apartments over repeated street-facing shops.',
                       (14, 12, 9), VARIANTS, KINDS, lines={}, size=SIZE)}


class Insula(Composer):
    module = sys.modules[__name__]

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        bays = math.ceil(self.w / (3.8 * self.vary('bay-pitch', .08)))
        grid = [self.w * (i / bays - .5) for i in range(bays + 1)]
        eave = self.h - self.d * .135 * self.vary('roof-rise', .10)
        ground = 3.38 * self.vary('shop-height', .05)
        upper = max(1, round((eave-ground)/2.95))
        floors = [0, *(ground + (eave-ground)*i/upper for i in range(upper+1))]
        return grid, floors

    def openings(self, grid, floors):
        for level, (base, top) in enumerate(zip(floors, floors[1:])):
            for bay, (a,b) in enumerate(zip(grid, grid[1:])):
                for face in (-1, 1):
                    shop = level == 0 and face == -1
                    half = .33*(b-a) if shop else .52
                    center = (a+b)/2
                    low = 0 if shop else base + .83
                    high = base + (2.40 if shop else min(2.13, top-base-.38))
                    yield level, bay, face, a, b, center-half, center+half, low, high

    def compose(self):
        grid, floors = self.layout()
        eave = floors[-1]
        red = self.variant == VARIANTS[0]
        brick = (164, 85, 62, 255) if red else (180, 133, 90, 255)
        stone = (210, 192, 160, 255) if red else (176, 104, 73, 255)
        self.PALETTE = dict(brick=brick, gable=brick, socle=(148,137,122,255),
                            lintel=stone, sill=stone, band=(119,65,49,255),
                            beam=(91,60,45,255), floor=(135,99,68,255), tile=(152,70,49,255))

        def brickwork(a,b,low,high,cross,axis,role='brick',thickness=.32):
            rows = math.ceil((high-low)/.245)
            count = math.ceil((b-a)/.53)
            for row in range(rows):
                y0,y1 = (low+(high-low)*k/rows for k in (row,row+1))
                for u,v in _bond(a,b,count,row % 2):
                    c,d = cross-thickness/2,cross+thickness/2
                    self.member(role, *((u,v,y0,y1,c,d) if axis == 'x' else (c,d,y0,y1,u,v)))

        face_z = self.d/2-.31
        for level,bay,face,a,b,l,r,low,high in self.openings(grid, floors):
            base, top = floors[level:level+2]
            z = face*face_z
            for u,v in ((a,l),(r,b)):
                start = base
                if level == 0:
                    brickwork(u,v,0,.24,z,'x','socle')
                    start = .24
                brickwork(u,v,start,high,z,'x')
            if low > base:
                brickwork(l,r,base,low-.10,z,'x', 'socle' if level == 0 else 'brick')
                self.member('sill',l,r,low-.10,low,z-.21,z+.21)
            for u,v in ((a,l-.13),(r+.13,b)):
                brickwork(u,v,high,high+.19,z,'x')
            self.member('lintel',l-.13,r+.13,high,high+.19,z-.19,z+.19,
                        level=level,bay=bay,face=face)
            brickwork(a,b,high+.19,top-.12,z,'x')
            for u,v in _bond(a,b,math.ceil((b-a)/.48),level % 2):
                self.member('band',u,v,top-.12,top,z-.215,z+.215)

        def roof(z):
            return self.h - abs(z)*2*(self.h-eave)/self.d

        for i,x in enumerate(grid):
            # Keep the party walls inside the tile envelope.
            x = max(-self.w/2+.16, min(self.w/2-.16,x))
            brickwork(-face_z+.16,face_z-.16,0,.24,x,'z','socle')
            brickwork(-face_z+.16,face_z-.16,.24,eave,x,'z')
            if i in (0,len(grid)-1):
                cap = self.h-.055
                slope = 2*(self.h-eave)/self.d
                rows = math.ceil((cap-eave)/.245)
                for row in range(rows):
                    y0,y1 = (eave+(cap-eave)*k/rows for k in (row,row+1))
                    span0 = min(face_z,(cap-y0)/slope)
                    span1 = min(face_z,max(0.,(cap-y1)/slope))
                    for u,v in _bond(-span0,span0,math.ceil(2*span0/.53),row % 2):
                        breaks = [u, *(k for k in (-span1,span1) if u < k < v), v]
                        top = [(k,min(y1,cap-abs(k)*slope)) for k in sorted(set(breaks),reverse=True)]
                        poly = [(u,y0),(v,y0),*(q for q in top if q[1] > y0+1e-8)]
                        self.mesh('gable',oriented_profile(poly,.32,'z',0,x))

        for level,y in enumerate(floors[1:-1],1):
            for bay,(a,b) in enumerate(zip(grid,grid[1:])):
                n = math.ceil(2*(face_z-.16)/.48)
                inset_l = .32 if bay == 0 else .16
                inset_r = .32 if bay == len(grid)-2 else .16
                for j in range(n):
                    z = (face_z-.16)*(2*(j+.5)/n-1)
                    self.member('joist',a+inset_l-.08,b-inset_r+.08,y-.23,y-.05,z-.05,z+.05,
                                level=level,bay=bay)
                for j in range(n):
                    z0,z1 = ((face_z-.16)*(2*k/n-1) for k in (j,j+1))
                    self.member('deck',a+inset_l,b-inset_r,y-.05,y,z0,z1)

        frames = math.ceil(self.w/.72)
        for i in range(frames):
            x = self.w*((i+.5)/frames-.5)
            self.member('tie',x-.055,x+.055,eave-.12,eave, -face_z,face_z)
            for a,b in ((-face_z,0),(0,face_z)):
                self.mesh('rafter',oriented_profile([(a,roof(a)-.20),(b,roof(b)-.20),
                          (b,roof(b)-.055),(a,roof(a)-.055)],.11,'z',0,x), frame=i)
        courses = math.ceil(self.d/1.05)
        for i in range(2*courses):
            a,b = (self.d*(j/(2*courses)-.5) for j in (i,i+1))
            for l,r in _bond(-self.w/2,self.w/2,math.ceil(self.w/.46),i % 2):
                self.mesh('tile', oriented_profile([(a,roof(a)-.055),(b,roof(b)-.055),
                           (b,roof(b)),(a,roof(a))],r-l,'z',0,(l+r)/2))
        return self.document(dict(shop_bays=len(grid)-1, storeys=len(floors)-1,
                                  eave_height=eave, shop_storey_height=floors[1], roof_frames=frames))


def build_document(request):
    return Insula(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    layout = Insula(document.request)
    grid,floors = layout.layout()
    openings = list(layout.openings(grid,floors))
    lintels = [p for p in document.placements if p.role == 'lintel']
    actual = Counter((p.parameters.get('level'),p.parameters.get('bay'),p.parameters.get('face')) for p in lintels)
    yield ('opening_lintels', actual == Counter(o[:3] for o in openings),
           'Each façade opening has a lintel.', 'Lintels are missing or duplicated.', [p.id for p in lintels])
    rafters = [p for p in document.placements if p.role == 'rafter']
    expected = Counter({(i,side): 1 for i in range(math.ceil(layout.w/.72)) for side in (-1,1)})
    yield ('paired_rafters', Counter((p.parameters.get('frame'), -1 if p.position[2] < 0 else 1)
                                    for p in rafters) == expected,
           'Each roof frame has two pitched rafters.', 'A roof frame has missing or duplicated rafters.',
           [p.id for p in rafters])
    blocked = []
    for p in document.placements:
        x,y,z = p.position
        dx,dy,dz = (d/2 for d in p.dimensions)
        if abs(z)+dz <= layout.d/2-.49+1e-6:
            continue
        for _,_,face,_,_,l,r,low,high in openings:
            if (face*z+dz > layout.d/2-.49+1e-6 and x+dx > l+1e-6 and x-dx < r-1e-6
                    and y+dy > low+1e-6 and y-dy < high-1e-6):
                blocked.append(p.id)
                break
    yield ('open_facade', not blocked, 'Shop doors and apartment window lights remain open.',
           'Members obstruct a façade opening.', blocked)
