"""Canarian street house with a continuous roofed timber balcony."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('canarian', '1.0.0', 'Canarian Timber Balcony Architect')
PRODUCT = STYLE = 'canarian-balcony-house'
SIZE = dict(width=(6., 13.), height=(6.4, 8.5), depth=(5.5, 9.))
PROFILES = ('turned-balusters', 'boarded-apron')
VARIANTS = ('tea-pine-and-lime', 'green-paint-and-ochre')
KINDS = dict(plinth='foundation', wall='wall', surround='trim', lintel='beam',
             floor='floor', joist='beam', rail='beam', post='column', baluster='trim',
             apron='wall', gable='wall', rafter='beam', tile='roof', ridge='roof')
SUBSTANCES = dict(plinth='basalt', wall='tuff', surround='basalt', lintel='basalt',
                  gable='tuff', tile='clay-roof-tile', ridge='clay-roof-tile')
DEFAULT_SUBSTANCE = 'softwood'
FORMS = {PRODUCT: form(PRODUCT, 'Lime-plastered street house with a roofed Canarian timber balcony.',
                       (9., 7.4, 7.), VARIANTS, KINDS.keys() - {'apron', 'baluster'}, size=SIZE, lines={'parapet': PROFILES})}
DECK, DOOR, POST = 2.8, .92, .14


class Canarian(Composer):
    module = sys.modules[__name__]
    SIZE = (5.5, 13.)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        x = self.w/2-.21
        front = -self.d/2+1.28*self.vary('balcony-depth', .05)
        rear = self.d/2-.22
        n = ceil(2*x/(2.24*self.vary('bay-width', .06)))
        return x, front, rear, [-x+2*x*i/n for i in range(n+1)]

    def compose(self):
        x, front, rear, stations = self.layout()
        edge = -self.d/2
        post_z = edge+.20
        eave = DECK+2.64
        canopy = eave-.45
        green = self.variant == VARIANTS[1]
        wood = (54, 92, 64, 255) if green else (105, 62, 35, 255)
        plaster = (227, 191, 135, 255) if green else (239, 231, 211, 255)
        stone = (77, 74, 71, 255)
        self.PALETTE = dict.fromkeys(KINDS, wood)
        self.PALETTE.update(plinth=stone, surround=stone, lintel=stone, wall=plaster,
                            gable=plaster, tile=(162, 78, 51, 255), ridge=(147, 67, 44, 255))
        self.slab('plinth', -x,x,front,rear,0,.18,module=.66)
        self.slab('floor', -x+.28,x-.28,front+.28,rear-.28,DECK-.16,DECK,module=.44)

        def courses(a,b,lo,hi,c,d,axis='x',face='side'):
            for j,(y0,y1) in enumerate(_bond(lo,hi,ceil((hi-lo)/.30),False)):
                for l,r in _bond(a,b,max(1,ceil((b-a)/.58)),j%2):
                    coords = (l,r,y0,y1,c,d) if axis == 'x' else (c,d,y0,y1,l,r)
                    self.member('wall',*coords,course=j,face=face)

        for a,b in ((-x,-x+.28),(x-.28,x)):
            courses(front+.28,rear-.28,.18,eave-.17,a,b,'z')
        courses(-x,x,.18,eave-.17,rear-.28,rear,face='rear')
        middle = (len(stations)-1)//2
        boarded = verse(self.request)['parapet'] == PROFILES[1]
        for i,(a,b) in enumerate(zip(stations,stations[1:])):
            mid = (a+b)/2
            for level,lo,hi in ((0,.18,DECK),(1,DECK,eave-.17)):
                door = level == 1 or i == middle
                width = DOOR if door else .68
                sill = lo if door else .98
                head = lo+2.08 if door else 1.94
                l,r = mid-width/2,mid+width/2
                for u,v in ((a,l-.10),(r+.10,b)):
                    courses(u,v,lo,hi,front,front+.28,face='street')
                if sill > lo:
                    courses(l-.10,r+.10,lo,sill,front,front+.28,face='street')
                courses(l-.10,r+.10,head+.13,hi,front,front+.28,face='street')
                for u,v in ((l-.10,l),(r,r+.10)):
                    self.member('surround',u,v,sill,head,front-.025,front+.28)
                self.member('lintel',l-.10,r+.10,head,head+.13,front-.035,front+.28,
                            level=level,bay=i,opening=width)

            for l,r in _bond(a,b,ceil((b-a)/.16),False):
                self.member('floor',l,r,DECK-.075,DECK,edge+.085,front)
            for l,r in _bond(a,b,ceil((b-a)/.43),False):
                q = (l+r)/2
                self.member('joist',q-.056,q+.056,DECK-.24,DECK-.075,edge+.095,front+.24)
            u,v = a+POST/2,b-POST/2
            for y in (DECK+.05,DECK+.92):
                self.member('rail',u,v,y,y+.075,post_z-.059,post_z+.059,bay=i)
            for l,r in _bond(u,v,ceil((v-u)/(.16 if boarded else .19)),False):
                q = (l+r)/2
                if boarded:
                    self.member('apron',l+.006,r-.006,DECK+.125,DECK+.92,
                                post_z-.028,post_z+.028,bay=i)
                else:
                    self.lathe('baluster',q,post_z,[(DECK+.125,.034),(DECK+.26,.026),
                               (DECK+.46,.043),(DECK+.67,.021),(DECK+.92,.031)],sides=8,bay=i)
        for i,u in enumerate(stations):
            self.member('post',u-POST/2,u+POST/2,DECK,canopy-.19,post_z-.07,post_z+.07,station=i)
        for s in (-1,1):
            # Return rail between each end post and the facade.
            for y in (DECK+.05,DECK+.92):
                self.member('rail',s*x-.059,s*x+.059,y,y+.075,post_z+.07,front)
            for a,b in _bond(post_z+.07,front,ceil((front-post_z-.07)/.18),False):
                if boarded:
                    self.member('apron',s*x-.028,s*x+.028,DECK+.125,DECK+.92,a+.006,b-.006)
                else:
                    self.lathe('baluster',s*x,(a+b)/2,[(DECK+.125,.031),(DECK+.46,.041),
                               (DECK+.68,.022),(DECK+.92,.031)],sides=8)
        self.member('rail',-x-.08,x+.08,canopy-.19,canopy-.08,post_z-.08,post_z+.08)

        w = self.w/2
        ridge_z = (front+rear)/2
        peak = self.h-.07
        def tile(z0,y0,z1,y1,roof):
            self.roof_plane('tile',[(-w,y0,z0),(w,y0,z0),(w,y1,z1),(-w,y1,z1)],
                            thickness=.05,course=.29,piece=.26,rafter='rafter',spacing=.61,
                            section=(.075,.13),roof=roof)
        tile(edge,canopy-.07,front+.06,eave-.10,'balcony')
        for z in (front-.16,self.d/2):
            tile(z,eave,ridge_z,peak,'main')
        for z in (front,rear):
            for a,b in _bond(min(z,ridge_z),max(z,ridge_z),ceil(abs(z-ridge_z)/.20),False):
                def top(t):
                    return peak-(peak-eave)*abs(t-ridge_z)/abs((front-.16 if z==front else self.d/2)-ridge_z)-.075
                for s in (-1,1):
                    self.mesh('gable',oriented_profile([(a,eave-.17),(b,eave-.17),(b,top(b)),(a,top(a))],
                                                       .18,'z',0,s*(x-.09)))
        # Long wall heads close the shell underneath the rafter feet.
        for z in (front,rear):
            courses(-x,x,eave-.17,eave-.042,z-.06,z+.06,face='wall-head')
        for a,b in _bond(-w,w,ceil(self.w/.45),False):
            self.mesh('ridge',oriented_profile([(ridge_z-.12,peak-.10),(ridge_z+.12,peak-.10),
                                               (ridge_z,self.h)],b-a,'z',0,(a+b)/2))
        return self.document(dict(balcony_bays=len(stations)-1, balcony_door_width=DOOR))


def build_document(request):
    return Canarian(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, front, _, stations = Canarian(document.request).layout()
    posts = sorted((p for p in document.placements if p.role == 'post'), key=lambda p:p.position[0])
    good = len(posts) == len(stations) and all(
        abs(p.position[0]-x)<1e-7 and p.position[2]<front
        and abs(p.position[1]-p.dimensions[1]/2-DECK)<1e-7 for p,x in zip(posts,stations))
    yield ('canarian_gallery_bearings', good, 'Each balcony bay has canopy bearings at both ends.',
           'Balcony bearing missing or displaced.', [])
    upper = [p for p in document.placements if p.role == 'lintel' and p.parameters.get('level') == 1]
    street = [p for p in document.placements if p.role == 'wall' and p.parameters['face'] == 'street']
    mids = [(a+b)/2 for a,b in zip(stations,stations[1:])]
    blocked = [p.id for p in street if (p.position[1]+p.dimensions[1]/2 > DECK+1e-7
               and p.position[1]-p.dimensions[1]/2 < DECK+2.08-1e-7
               and any(abs(p.position[0]-m)<(p.dimensions[0]+DOOR)/2-1e-7 for m in mids))]
    good = sorted(p.parameters['bay'] for p in upper) == list(range(len(mids))) and not blocked
    yield ('canarian_balcony_access', good, 'Every balcony bay has a clear fixed-width doorway.',
           'Upper doorway is missing or blocked.', blocked)
