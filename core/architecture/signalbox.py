"""British mechanical signal box: brick locking room and a glazed operating cabin."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('signalbox', '1.0.0', 'Victorian Railway Signal Box Architect')
PRODUCT = STYLE = 'victorian-railway-signal-box'
SIZE = dict(width=(5.8, 10), height=(5.0, 6.2), depth=(3.9, 6.2))
PROFILES = ('left-hand', 'right-hand')
VARIANTS = ('red-brick-and-cream', 'blue-brick-and-green')
KINDS = dict(footing='foundation', brick='wall', joist='beam', floor='floor', sill='beam',
             board='wall', sash='beam', glass='window', head='beam', stringer='beam',
             tread='stair', landing='floor', newel='column', handrail='beam',
             wallplate='beam', rafter='beam', slate='roof')
SUBSTANCES = {role: 'oak' for role in KINDS} | dict(footing='limestone', brick='fired-clay-brick',
                                                  glass='window-glass', slate='slate')
FORMS = {PRODUCT: form(PRODUCT, 'Brick locking room beneath a glazed railway operating cabin.',
                       (7.4, 5.7, 4.7), VARIANTS, KINDS, size=SIZE, lines={'stair': PROFILES})}
LEVEL, RISERS, GOING = 2.16, 12, .25
WALL, SILL, HEAD = .23, 3.02, 4.12


class SignalBox(Composer):
    module = sys.modules[__name__]
    SIZE = (3.9, 10)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        return self.w/2-.32, -self.d/2+1.06, self.d/2-.32

    def stair(self):
        x, front, _ = self.layout()
        end = x-.06
        start = end-1.02-(RISERS-1)*GOING
        sign = 1 if verse(self.request)['stair'] == PROFILES[0] else -1
        return start, end, front, sign

    def glazing(self):
        x, front, back = self.layout()
        _, end, _, sign = self.stair()
        jambs = sorted((sign*(end-.92), sign*(end-.08)))
        runs = [(-x, jambs[0], front, False), (jambs[1], x, front, False),
                (-x, x, back-.15, False), (front+.15, back-.15, -x, True),
                (front+.15, back-.15, x-.15, True)]
        transom = SILL + .63*self.vary('transom-height', .12)
        for low, high, line, side in runs:
            # The short stub between door and corner is a solid jamb panel.
            n = ceil((high-low)/(.96*self.vary('sash-bay-width', .12)))
            def panel(role, a, b, y0, y1, inset=0.):
                u, v = line+inset, line+.15-inset
                return role, (u,v,y0,y1,a,b) if side else (a,b,y0,y1,u,v)
            for a,b in _bond(low, high, n, False):
                yield panel('board', a,b,LEVEL,SILL-.11)
                yield panel('sill', a,b,SILL-.11,SILL)
                if b-a < .30:
                    yield panel('sash', a,b,SILL,HEAD)
                    continue
                yield panel('sash', a,a+.05,SILL,HEAD)
                yield panel('sash', b-.05,b,SILL,HEAD)
                yield panel('sash', a+.05,b-.05,transom,transom+.05)
                for y0,y1 in ((SILL,transom),(transom+.05,HEAD)):
                    yield panel('glass', a+.05,b-.05,y0,y1,.062)

    def flights(self):
        start,end,front,sign = self.stair()
        rise = LEVEL/RISERS
        def prism(a,b,z0,z1,l0,l1,h0,h1):
            return [(sign*x,y,z) for x,lo,hi in ((a,l0,h0),(b,l1,h1))
                    for y in (lo,hi) for z in (z0,z1)]
        last = end-1.02
        # Each tread has a sloped underside seated on both continuous stringers.
        def seat(j):
            return .005+(10*rise-.005)*j/(RISERS-1)
        for z0 in (front-1.01, front-.15):
            yield 'stringer', prism(start,last,z0,z0+.11,0,seat(11)-.16,seat(0),seat(11))
        for i in range(RISERS-1):
            a = start+i*GOING
            yield 'tread', prism(a,a+GOING,front-1.06,front,seat(i),seat(i+1),
                                 (i+1)*rise,(i+1)*rise)
        yield 'landing', prism(last,end,front-1.06,front,LEVEL-.18,LEVEL-.18,LEVEL,LEVEL)
        for t in (0, 3, 6, 9, 11, 14):
            a = start+t*GOING
            y = (min(t+1, RISERS))*rise
            yield 'newel', prism(a,a+.08,front-1.04,front-.96,y,y,y+.91,y+.91)
        yield 'handrail', prism(start,last+.08,front-1.05,front-.95,rise+.88,LEVEL+.88,rise+.96,LEVEL+.96)
        yield 'handrail', prism(last+.08,end,front-1.05,front-.95,LEVEL+.88,LEVEL+.88,LEVEL+.96,LEVEL+.96)
        for a in (last, end-.14):
            for z in (front-1.02, front-.16):
                yield 'newel', prism(a,a+.12,z,z+.12,0,0,LEVEL-.18,LEVEL-.18)
        yield 'newel', prism(end-.08,end,front-.16,front-.08,LEVEL,LEVEL,LEVEL+.94,LEVEL+.94)
        yield 'handrail', prism(end-.10,end,front-1.05,front-.08,LEVEL+.88,LEVEL+.88,LEVEL+.96,LEVEL+.96)

    def compose(self):
        x,f,b = self.layout()
        _,end,_,sign = self.stair()
        left,right = sorted((sign*(end-.92), sign*(end-.08)))
        blue = self.variant == VARIANTS[1]
        trim = (52,92,73,255) if blue else (225,209,164,255)
        self.PALETTE = dict.fromkeys(KINDS, trim) | {
            'footing': (129,124,110,255), 'brick': (82,89,100,255) if blue else (151,79,59,255),
            'board': (161,174,146,255) if blue else (197,168,116,255), 'glass': (93,128,137,225),
            'tread': (121,97,70,255), 'floor': (132,111,86,255), 'slate': (67,77,87,255)}
        self.slab('footing', -x,x,f,b,0,.14,module=.9)
        for low,high,line,side in ((-x,x,f,False), (-x,x,b-WALL,False),
                                   (f+WALL,b-WALL,-x,True), (f+WALL,b-WALL,x-WALL,True)):
            for i,(y0,y1) in enumerate(_bond(.14,LEVEL-.24,23,False)):
                for j,(a,c) in enumerate(_bond(low,high,ceil((high-low)/.34),i%2)):
                    self.member('brick', *((line,line+WALL,y0,y1,a,c) if side else (a,c,y0,y1,line,line+WALL)))
                    r,g,bb,alpha = self.PALETTE['brick']
                    delta = (0,5,-5,2,-2)[(i*7+j*3)%5]
                    self.placements[-1].material = (r+delta,g+delta,bb+delta,alpha)
        for a,c in _bond(-x,x,ceil(2*x/.50),False):
            mid = (a+c)/2
            self.member('joist',mid-.055,mid+.055,LEVEL-.24,LEVEL-.055,f,b)
        self.slab('floor',-x,x,f,b,LEVEL-.055,LEVEL,module=.9)
        for role,bounds in self.glazing():
            self.member(role,*bounds)
        for role,points in self.flights():
            self.mesh(role,hull(points))
        eave = max(4.52,self.h-(b-f)*.28)
        for low,high,line,side in ((-x,x,f,False),(-x,x,b-.15,False),
                                  (f+.15,b-.15,-x,True),(f+.15,b-.15,x-.15,True)):
            for a,c in _bond(low,high,ceil((high-low)/1.2),False):
                self.member('head', *((line,line+.15,HEAD,eave-.20,a,c) if side else (a,c,HEAD,eave-.20,line,line+.15)))
            self.member('wallplate', *((line,line+.15,eave-.20,eave-.10,low,high) if side
                                       else (low,high,eave-.20,eave-.10,line,line+.15)))
        # Low slate gable over the cabin; each slate is a fitted patch.
        roof_f,roof_b = f-.32,self.d/2
        ridge = (roof_f+roof_b)/2
        def height(z):
            return self.h-(self.h-eave)*abs(z-ridge)/(roof_b-ridge)
        def roof(role,a,c,u,v,top,thick):
            self.mesh(role,hull([(xx,height(z)-offset,z) for xx in (a,c) for z in (u,v)
                                 for offset in (top,top+thick)]))
        for a,c in _bond(-self.w/2,self.w/2,ceil(self.w/.64),False):
            mid = (a+c)/2
            for u,v in ((roof_f,ridge),(ridge,roof_b)):
                roof('rafter',mid-.05,mid+.05,u,v,.055,.145)
        for u,v in ((roof_f,ridge),(ridge,roof_b)):
            for i,(aa,bb) in enumerate(_bond(u,v,ceil((v-u)/.30),False)):
                for a,c in _bond(-self.w/2,self.w/2,ceil(self.w/.48),i%2):
                    roof('slate',a,c,aa,bb,0,.055)
        # Fitted vertical boards close both triangular gable ends under the rafters.
        for side in (-1,1):
            a,c = sorted((side*x,side*(x-.15)))
            for u,v in ((f,ridge),(ridge,b)):
                for aa,bb in _bond(u,v,ceil((v-u)/.23),False):
                    self.mesh('board', hull([(xx,yy,z) for xx in (a,c) for z in (aa,bb)
                                             for yy in (eave-.10,height(z)-.055)]))
        return self.document({'operating_floor': LEVEL, 'stair_risers': RISERS, 'stair_going': GOING,
                              'upper_door': [left,right]})


def build_document(request):
    return SignalBox(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    box = SignalBox(document.request)
    def key(role, lo, hi):
        return role, tuple(round(v,6) for v in (*lo,*hi))
    def measure(p):
        return key(p.role,[c-d/2 for c,d in zip(p.position,p.dimensions)],
                   [c+d/2 for c,d in zip(p.position,p.dimensions)])
    flights = list(box.flights())
    for code, roles, expected in (
        ('operating_cabin_sashes', {'sill','sash','glass'},
         (key(r,b[::2],b[1::2]) for r,b in box.glazing() if r in {'sill','sash','glass'})),
        ('complete_external_stair', {r for r,_ in flights},
         (key(r,tuple(map(min,zip(*p))),tuple(map(max,zip(*p)))) for r,p in flights)),
    ):
        placed = [p for p in document.placements if p.role in roles]
        yield code, Counter(map(measure,placed)) == Counter(expected), 'All members match their bays.', \
            'A member is missing, duplicated, or displaced.', [p.id for p in placed]
    _,end,f,sign = box.stair()
    target = (tuple(sorted((sign*(end-.92),sign*(end-.08)))),(LEVEL,HEAD),(f,f+.15))
    blocked = [p.id for p in document.placements if all(min(c+d/2,hi)-max(c-d/2,lo)>1e-6
               for c,d,(lo,hi) in zip(p.position,p.dimensions,target))]
    yield 'clear_landing_door', not blocked, 'The stair lands at a clear cabin doorway.', \
        'A member obstructs the cabin doorway.', blocked
