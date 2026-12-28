"""Lofoten rorbu: a level timber cabin on a falling shore."""
from math import ceil, sqrt
import sys

from .historic import Composer, _bond, hull, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('rorbu', '1.0.0', 'Lofoten Fishing Cabin Architect')
PRODUCT = STYLE = 'lofoten-stilt-rorbu'
SIZE = dict(width=(4., 6.), height=(4.9, 7.), depth=(6., 14.))
VARIANTS = ('iron-red-and-slate', 'ochre-and-slate')
PROFILES = ('shallow-shore', 'steep-shore')
KINDS = dict(foot='foundation', pile='column', brace='beam', bearer='beam',
             joist='beam', deck='floor', stud='column', plate='beam', board='wall',
             trim='beam', glass='window', slate='roof', rafter='beam')
FORMS = {PRODUCT: form(PRODUCT, 'Lofoten fishing cabin with a shore-side landing and braced stilt frames.',
                       (5., 5.8, 9.), VARIANTS, KINDS, size=SIZE, lines={'shore': PROFILES})}
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(foot='granite', slate='slate', glass='window-glass')
DECK = 1.85


class Rorbu(Composer):
    module = sys.modules[__name__]
    SIZE = (4., 14.)
    TIMBER_KINDS = frozenset({'column', 'beam', 'floor', 'wall'})

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        x = self.w/2-.38
        front, rear = -self.d/2+.40, self.d/2-.85
        count = ceil((rear-front)/(2.35*self.vary('frame-spacing', .10)))
        stations = [front+(rear-front)*i/count for i in range(count+1)]
        rise = .58 if verse(self.request)['shore'] == PROFILES[0] else 1.12
        pitch = min(.65*self.vary('roof-pitch', .10), (self.h-DECK-2.37)/(self.w/2))
        return x, stations, rise, pitch

    def compose(self):
        x, stations, rise, pitch = self.layout()
        front, rear = stations[0], stations[-1]
        half, end = self.w/2, self.d/2
        plate = self.h-pitch*x-.27
        red = self.variant == VARIANTS[0]
        self.PALETTE = dict.fromkeys(KINDS, (89, 65, 48, 255))
        self.PALETTE.update(foot=(104,109,111,255), slate=(53,66,78,255),
                            board=(145,50,38,255) if red else (180,119,44,255),
                            trim=(224,215,188,255), glass=(65,101,115,255), deck=(139,113,85,255))
        for i, z in enumerate(stations):
            foot = .23+rise*i/(len(stations)-1)
            self.member('joist', -x-.12,x+.12,DECK-.24,DECK-.08,z-.085,z+.085, frame=i)
            for side in (-1,1):
                u = side*(x-.16)
                self.member('foot',u-.22,u+.22,foot-.23,foot,z-.20,z+.20, frame=i,side=side)
                self.member('pile',u-.105,u+.105,foot,DECK-.24,z-.105,z+.105,frame=i,side=side)
                # Knee brace runs from the pile to the underside of the transverse joist.
                v = u-side*.57
                y0, y1 = max(foot+.07,DECK-.87), DECK-.23
                length = sqrt((v-u)**2+(y1-y0)**2)
                dx, dy = -.048*(y1-y0)/length, .048*(v-u)/length
                self.mesh('brace', hull([(a+s*dx,b+s*dy,z+t*.05)
                                         for a,b in ((u,y0),(v,y1)) for s in (-1,1) for t in (-1,1)]),
                          frame=i,side=side)
                self.member('stud',side*x-.065,side*x+.065,DECK,plate,z-.065,z+.065,frame=i)
        for a,b in zip(stations,stations[1:]):
            for side in (-1,1):
                u = side*(x-.16)
                self.member('bearer',u-.095,u+.095,DECK-.37,DECK-.20,a,end-.19 if b == rear else b)
                u = side*x
                self.member('plate',u-.07,u+.07,plate-.16,plate,a,b)
                center = (a+b)/2
                lo, hi = center-.46,center+.46
                sill, head = DECK+.83,DECK+1.79
                for left,right in ((a,lo),(lo,hi),(hi,b)):
                    opening = left == lo
                    for c,d in _bond(left,right,ceil((right-left)/.16),False):
                        self.member('board',u-.033,u+.033,DECK,sill if opening else plate,c,d-.003)
                        if opening:
                            self.member('board',u-.033,u+.033,head,plate,c,d-.003)
                self.member('glass',u-.019,u+.019,sill,head,lo,hi)
                for v in (lo,center,hi):
                    self.member('trim',u-.06,u+.06,sill-.04,head+.04,v-.035,v+.035)
                for y in (sill,(sill+head)/2,head):
                    self.member('trim',u-.06,u+.06,y-.035,y+.035,lo-.035,hi+.035)
        # End-wall boards terminate at the rake; the uphill gable retains a real doorway.
        for z in (front,rear):
            for l,r in ((-x,-.49),(-.49,0),(0,.49),(.49,x)):
                bottom = DECK+2.03 if z == rear and max(abs(l),abs(r)) <= .49 else DECK
                for a,b in _bond(l,r,ceil((r-l)/.16),False):
                    b -= .003
                    points = [(a,bottom),(b,bottom),(b,self.h-pitch*abs(b)-.13),
                              (a,self.h-pitch*abs(a)-.13)]
                    self.mesh('board',oriented_profile(points,.07,'x',0,z))
        for u in (-.53,.53):
            self.member('trim',u-.04,u+.04,DECK,DECK+2.07,rear-.065,rear+.065)
        self.member('trim',-.57,.57,DECK+2.03,DECK+2.10,rear-.065,rear+.065)
        # Short floorboards span adjacent joists; the last joist carries the landing.
        limits = [front-.10,*stations[1:-1],rear,end-.17]
        self.member('joist',-x-.12,x+.12,DECK-.24,DECK-.08,end-.35,end-.19)
        for u,v in _bond(-x-.12,x+.12,ceil((2*x+.24)/.18),False):
            for a,b in zip(limits,limits[1:]):
                self.member('deck',u,v-.003,DECK-.08,DECK,a,b)
        for side in (-1,1):
            self.roof_plane('slate',[(0,self.h,-end),(0,self.h,end),
                                     (side*half,self.h-pitch*half,end),(side*half,self.h-pitch*half,-end)],
                            thickness=.045,course=.23,piece=.31,rafter='rafter',spacing=.51,
                            section=(.075,.19),side=side)
        return self.document(dict(bays=len(stations)-1, shore_rise=rise, roof_pitch=pitch, deck_height=DECK))


def build_document(request):
    return Rorbu(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    model = Rorbu(document.request)
    x, stations, rise, _ = model.layout()
    expected = []
    for i,z in enumerate(stations):
        foot = .23+rise*i/(len(stations)-1)
        for s in (-1,1):
            expected.append((s*(x-.16),(foot+DECK-.24)/2,z,.21,DECK-.24-foot,.21))
    piles = [p for p in document.placements if p.role == 'pile']
    def rounded(rows):
        return sorted(tuple(round(v,6) for v in row) for row in rows)
    yield ('rorbu_pile_bearings', rounded((*p.position,*p.dimensions) for p in piles) == rounded(expected),
           'Piles meet their stepped bearings and the level deck.', 'A pile is missing or displaced.',
           [p.id for p in piles])
    blocked = [p.id for p in document.placements if all(
        min(c+d/2,hi)-max(c-d/2,lo)>1e-6 for c,d,(lo,hi) in zip(
            p.position,p.dimensions,((-.47,.47),(DECK,DECK+2.02),(stations[-1]-.15,model.d/2-.18))))]
    yield ('rorbu_landing_clearance', not blocked, 'The shore landing connects to the cabin.',
           'A member blocks the shore landing or its doorway.', blocked)
