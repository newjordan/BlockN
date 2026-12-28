"""New Mexican adobe mission: a flat-roofed nave behind a bell wall."""
from math import ceil, pi
import sys

import trimesh

from .historic import _bond, oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, form, roll

ARCHITECT = ArchitectInfo('adobemission', '1.0.0', 'New Mexican Adobe Mission Architect')
PRODUCT = STYLE = 'new-mexican-adobe-mission'
VARIANTS = ('ochre-adobe-and-pine', 'limewash-and-dark-pine')
CRESTS = ('single-bell', 'twin-bell')
SIZE = dict(width=(6., 10.), height=(6.8, 9.5), depth=(11., 22.))
KINDS = dict(base='foundation', adobe='wall', buttress='wall', arch='wall',
             coping='wall', viga='beam', lintel='beam', decking='roof', earth='roof',
             glass='window', bell='ornament')
DEFAULT_SUBSTANCE = 'mud-brick'
SUBSTANCES = dict(base='sandstone', viga='softwood', lintel='softwood', decking='softwood',
                  earth='earth-fill', glass='window-glass', bell='bell-bronze')
FORMS = {PRODUCT: form(PRODUCT, 'Buttressed adobe nave with a viga roof and an open bell wall.',
                       (8., 8., 15.), VARIANTS, KINDS, size=SIZE, lines={'crest': CRESTS})}
BASE, WALL, DOOR_HALF, DOOR_TOP = .18, .52, .68, 2.40


class Mission(Poem):
    module = sys.modules[__name__]
    SIZE = (6., 22.)

    def layout(self):
        roof = min(self.h-2.05, 4.65*self.vary('roof-datum', .045))
        half = .44*self.vary('bell-light', .08)
        bays = (0.,) if self.line('crest') == CRESTS[0] else (-.91, .91)
        return roof, half, bays

    def compose(self):
        roof, half, bays = self.layout()
        pale = self.variant == VARIANTS[1]
        clay = (213, 200, 173) if pale else (177, 121, 78)
        wood = (69, 49, 39, 255) if pale else (104, 69, 43, 255)
        self.PALETTE = dict.fromkeys(KINDS, (*clay, 255))
        self.PALETTE.update(base=(133, 103, 79, 255), earth=(108, 88, 66, 255),
                            viga=wood, lintel=wood, decking=wood, glass=(50, 67, 65, 255),
                            bell=(103, 78, 49, 255))
        x, z = self.w/2-.56, self.d/2
        self.slab('base', -x, x, -z, z, 0, BASE, module=1.15)

        def box(role, axis, cross, a, b, lo, hi, thickness=WALL, **tags):
            c, d = cross-thickness/2, cross+thickness/2
            bounds = (a,b,lo,hi,c,d) if axis == 'x' else (c,d,lo,hi,a,b)
            self.member(role, *bounds, **tags)

        def courses(axis, cross, a,b,lo,hi, **tags):
            if min(b-a, hi-lo) < 1e-7:
                return
            for j,(y0,y1) in enumerate(_bond(lo, hi, ceil((hi-lo)/.24), False)):
                shade = (-4, 1, 3, -1)[j%4]
                self.PALETTE['adobe'] = (*(v+shade for v in clay), 255)
                for u,v in _bond(a,b,ceil((b-a)/.60),j%2):
                    box('adobe', axis, cross, u,v,y0,y1, course=j, **tags)

        front = -z+WALL/2
        # Door and raised choir light are actual voids in the bonded brickwork.
        for lo,hi,gap,lintel in ((BASE,DOOR_TOP,DOOR_HALF,False),
                                 (DOOR_TOP,DOOR_TOP+.19,DOOR_HALF+.17,True),
                                 (DOOR_TOP+.19,3.05,0.,False), (3.05,3.72,.32,False),
                                 (3.72,3.86,.49,True), (3.86,roof+.46,0.,False)):
            if gap:
                courses('x', front,-x,-gap,lo,hi)
                courses('x', front,gap,x,lo,hi)
                if lintel:
                    box('lintel','x',front,-gap,gap,lo,hi, opening='entry' if gap > .5 else 'choir')
                elif lo == 3.05:
                    box('glass','x',front,-gap,gap,lo,hi,.035)
            else:
                courses('x',front,-x,x,lo,hi)
        courses('x',z-WALL/2,-x,x,BASE,roof+.46)

        # Repeating nave bays: side lights sit between the battered buttresses.
        a, b = -z+WALL, z-WALL
        count = ceil((b-a)/3.6)
        for sign in (-1, 1):
            side = sign*(x-WALL/2)
            for i in range(count):
                u,v = (a+(b-a)*k/count for k in (i,i+1))
                mid = (u+v)/2
                courses('z',side,u,v,BASE,2.73)
                courses('z',side,u,mid-.28,2.73,3.53)
                courses('z',side,mid+.28,v,2.73,3.53)
                box('glass','z',side,mid-.28,mid+.28,2.73,3.53,.035)
                courses('z',side,u,mid-.43,3.53,3.68)
                courses('z',side,mid+.43,v,3.53,3.68)
                box('lintel','z',side,mid-.43,mid+.43,3.53,3.68)
                courses('z',side,u,v,3.68,roof+.46)
            for i in range(count+1):
                mid = a+.44 + (b-a-.88)*i/count
                top = roof-.52
                for j,(lo,hi) in enumerate(_bond(BASE,top,ceil((top-BASE)/.24),False)):
                    def edge(y):
                        return sign*(x+.56-.49*(y-BASE)/(top-BASE))
                    pts = [(sign*x,lo),(edge(lo),lo),(edge(hi),hi),(sign*x,hi)]
                    self.mesh('buttress', oriented_profile(pts,.66,'x',0,mid), side=sign, bay=i, course=j)
                box('base','z',sign*(x+.28),mid-.33,mid+.33,0,BASE,.56)
        n = ceil((b-a)/.62)
        for i in range(n):
            mid = a+(b-a)*(i+.5)/n
            box('viga','z',0,mid-.105,mid+.105,roof-.43,roof-.22,2*x+.38, bay=i)
        self.slab('decking', -x+WALL,x-WALL,a,b,roof-.22,roof-.14,module=.7)
        self.slab('earth', -x+WALL,x-WALL,a,b,roof-.14,roof,module=1.2)

        spring, sill = self.h-.92, roof+.63
        edge = max(abs(mid) for mid in bays)+half+.50
        courses('x',front,-edge,edge,roof+.46,sill)
        outer = half+.20
        for lo,hi,gap in ((sill,spring,half),(spring,spring+outer,outer)):
            ends = [-edge, *(m+s*gap for m in bays for s in (-1,1)), edge]
            for u,v in zip(ends[::2], ends[1::2]):
                courses('x',front,u,v,lo,hi)
        courses('x',front,-edge,edge,spring+outer,self.h-.14)
        for u,v in _bond(-edge,edge,ceil(2*edge/.61),False):
            box('coping','x',front,u,v,self.h-.14,self.h)
        for i,mid in enumerate(bays):
            self.arch_head('adobe','x',mid,front,WALL,half,spring,.20,
                           opening_id=f'bell-{i}',voussoir_role='arch')
            box('lintel','x',front,mid-half-.10,mid+half+.10,spring-.06,spring+.065,.13,bay=i)
            section = [(0,.39),(.082,.39),(.11,.25),(.17,.085),(.22,.03),(.22,0),
                       (.183,0),(.135,.08),(.076,.25),(.047,.35),(0,.35),(0,.39)]
            bell = trimesh.creation.revolve(section[::-1], sections=32)
            bell.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,(1,0,0)))
            bell.apply_translation((mid,spring-.45,front))
            self.mesh('bell',bell,bay=i)
        return self.document({'roof_datum': roof, 'entry': [2*DOOR_HALF, DOOR_TOP-BASE],
                              'nave_bays': count, 'bell_lights': len(bays)})


def build_document(request):
    return Mission(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    mission = Mission(document.request)
    _, half, bays = mission.layout()
    bells = [p for p in document.placements if p.role == 'bell']
    yield ('bell_lights', len(bells) == len(bays) and all(
        abs(p.position[0]-mid)+p.dimensions[0]/2 < half
        for p,mid in zip(sorted(bells,key=lambda p:p.position[0]),bays)),
        'Each arch has one suspended bell.', 'Missing or misplaced bell.', [p.id for p in bells])
    front = -mission.d/2+WALL/2
    blocked = [p.id for p in document.placements if abs(p.position[2]-front)<WALL/2
               and abs(p.position[0])-p.dimensions[0]/2 < DOOR_HALF-1e-7
               and p.position[1]-p.dimensions[1]/2 < DOOR_TOP-1e-7
               and p.position[1]+p.dimensions[1]/2 > BASE+1e-7]
    yield ('clear_entry', not blocked, 'The fixed nave entrance is clear.', 'Entry is blocked.', blocked)
