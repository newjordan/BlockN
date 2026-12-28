"""Provençal mas: a south-facing farmhouse with a terracotta génoise cornice."""
from math import ceil, cos, floor, pi, sin
import sys

from .historic import hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('provencalmas', '1.0.0', 'Provençal Génoise Farmhouse Architect')
PRODUCT = STYLE = 'provencal-genoise-mas'
VARIANTS = ('honey-stone-and-olive', 'limewash-and-blue')
CORNICES = ('double-genoise', 'triple-genoise')
KINDS = dict(plinth='foundation', wall='wall', lintel='ornament', shutter='ornament',
             glass='window', genoise='ornament', tile='roof', rafter='beam')
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = dict(tile='terracotta', genoise='terracotta', shutter='painted-timber',
                  rafter='softwood', glass='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'South-facing masonry mas with stacked channel-tile eaves.',
                       (11., 6.4, 7.), VARIANTS, KINDS, lines={'cornice': CORNICES},
                       size=dict(width=(7., 19.), height=(5.8, 8.), depth=(5.5, 10.)))}
random_controls = controls_for(sys.modules[__name__])
DOOR = 1.10
THRESHOLD, HEAD = .14, 2.29


def bays(width):
    span = width-.20
    n = 2*max(1, floor((span-2.15)/4.3))+1
    return [span*i/n for i in range(-(n//2), n//2+1)]


def spans(lo, hi, limit):
    n = max(1, ceil((hi-lo)/limit))
    return [(lo+(hi-lo)*i/n, lo+(hi-lo)*(i+1)/n) for i in range(n)] if hi-lo > 1e-7 else []


class Mas(Poem):
    module = sys.modules[__name__]
    SIZE = (5.5, 19.)

    def compose(self):
        lime = self.variant == VARIANTS[1]
        self.PALETTE = dict(plinth=(153,138,110,255), wall=(230,222,200,255) if lime else (193,163,119,255),
                            lintel=(217,198,163,255), shutter=(78,117,139,255) if lime else (102,113,75,255),
                            glass=(49,69,76,255), genoise=(173,91,59,255), tile=(143,75,51,255),
                            rafter=(103,76,55,255))
        a, b = self.w/2, self.d/2
        x, z = a-.10, b-.32
        rows = 2+CORNICES.index(self.line('cornice'))
        rise = min(b*.35, (self.h-4.24-.13-.17*rows)/1.12)
        eave = self.h - rise*self.vary('roof-pitch', .12)
        wall_top = eave-.13-.17*rows

        def band(lo, hi, edge, plane, sign, openings, axis):
            def member(role, l, r, y, top, near, far, **tags):
                p, q = plane-sign*near, plane-sign*far
                args = (l,r,y,top,p,q) if axis == 'x' else (p,q,y,top,l,r)
                self.member(role, *args, **tags)

            cuts = sorted({lo, hi, .28, *[y for _,_,s,t in openings for y in (s,t)]})
            for low, high in zip(cuts, cuts[1:]):
                for y, top in spans(low,high,.27):
                    cursor = -edge
                    blocked = [(l,r) for l,r,s,t in openings if s <= y and top <= t]
                    for l,r in [*blocked,(edge,edge)]:
                        for u,v in spans(cursor,l,.60):
                            member('plinth' if top <= .28 else 'wall',u,v,y,top,0,.31)
                        cursor = r
            for l,r,y,top in openings:
                if y == THRESHOLD:
                    member('lintel',l,r,0,y,-.075,.31)
                else:
                    member('glass',l,r,y,top,.11,.126)
                    member('lintel',l-.07,r+.07,y-.07,y,-.078,.08)
                    for u,v in ((l-.31,l-.016),(r+.016,r+.31)):
                        for p,q in spans(u,v,.07):
                            member('shutter',p,q-.004,y,top,-.041,-.018)
                        for h in (y+.17,top-.21):
                            member('shutter',u,v,h,h+.045,-.053,-.041)
                member('lintel',l-.085,r+.085,top,top+.12,-.035,.31)

        front = [(c-.34,c+.34,s,s+1.04) for c in bays(self.w) for s in (1.,3.05)
                 if c or s > 1.]
        front += [(-DOOR/2,DOOR/2,THRESHOLD,HEAD)]
        band(0,wall_top,x,-z,-1,sorted(front),'x')
        rear = [(c-.25,c+.25,3.30,3.98) for c in bays(self.w)[::2]]
        band(0,wall_top,x,z,1,rear,'x')
        for sign in (-1,1):
            band(0,wall_top,z-.31,sign*x,sign,[],'z')
            for left,right in ((-z,0),(0,z)):
                for l,r in spans(left,right,.54):
                    self.mesh('wall',hull([(sign*u,y,v) for u in (x-.31,x) for v in (l,r)
                                           for y in (wall_top,self.h-(self.h-eave)*abs(v)/b-.11)]))

        for sign in (-1,1):
            for row in range(rows):
                base = wall_top+.17*row
                nose = z+.09+.095*row
                for l,r in spans(-x,x,.215):
                    centre = (l+r)/2
                    # Each channel end is a lower half-round clay shell, not a solid bead.
                    for segment in range(5):
                        angles = [pi*(segment+k)/5 for k in (0,1)]
                        self.mesh('genoise', hull([(centre+radius*cos(t),base+.10-radius*sin(t),sign*v)
                                                  for radius in ((r-l)/2,(r-l)/2-.021)
                                                  for t in angles for v in (z-.105,nose)]),
                                  tier=row, side=sign)
                for l,r in spans(-x,x,.56):
                    self.member('wall',l,r,base+.101,base+.17,sign*(z-.28),sign*nose)
            # The upper masonry bed closes the gap to the underside of the rafters.
            for l,r in spans(-x,x,.60):
                self.member('wall',l,r,eave-.13,eave-.025,sign*(z-.31),sign*z)
            self.roof_plane('tile',[(-a,eave,sign*b),(a,eave,sign*b),(a,self.h,0),(-a,self.h,0)],
                            thickness=.042,course=.29,piece=.23,rafter='rafter',spacing=.60,
                            section=(.074,.14))
        return self.document(dict(cornice=self.line('cornice'), bays=len(bays(self.w)), door=[DOOR,HEAD-THRESHOLD]))


def build_document(request):
    return Mas(request).compose()


def rule_checks(document, _form):
    mas = Mas(document.request)
    tiles = [p for p in document.placements if p.role == 'genoise']
    rows = 2+CORNICES.index(mas.line('cornice'))
    expected = 5*len(spans(-mas.w/2+.10,mas.w/2-.10,.215))
    ok = len(tiles) == 2*rows*expected and all(
        sum((p.position[2]*sign > 0) and p.parameters.get('tier') == row for p in tiles) == expected
        for row in range(rows) for sign in (-1,1))
    yield ('genoise_tiers', ok, 'Both eaves have the specified full tile courses.',
           'A génoise course is missing or incomplete.', [])
    blocked = [p.id for p in document.placements
               if abs(p.position[2]+mas.d/2-.32) < .07+p.dimensions[2]/2
               and abs(p.position[0]) < DOOR/2+p.dimensions[0]/2-1e-7
               and p.position[1]+p.dimensions[1]/2 > THRESHOLD+1e-7
               and p.position[1]-p.dimensions[1]/2 < HEAD-1e-7]
    yield ('south_entry', not blocked, 'The south doorway is clear.', 'A member blocks the south doorway.', blocked)
