"""Newfoundland outport fishing stage: work shed and open waterside landing."""
from math import ceil
import sys

from .historic import Composer, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('fishingstage', '1.0.0', 'Newfoundland Fishing Stage Architect')
PRODUCT = STYLE = 'newfoundland-fishing-stage'
SIZE = dict(width=(4.6, 7), height=(5.4, 7.2), depth=(8, 15))
VARIANTS = ('ochre-red-and-pine', 'silver-board-and-charcoal')
PROFILES = ('straight-wharf', 'notched-landing')
KINDS = dict(pad='wall', pile='column', cap='beam', girder='beam', brace='beam', decking='floor',
             stud='column', plate='beam', sill='beam', board='wall', batten='wall',
             lintel='beam', rafter='beam', roof='roof', fender='column')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = {'pad': 'granite', 'roof': 'cedar'}
FORMS = {PRODUCT: form(PRODUCT, 'Board-and-batten work shed on a braced timber stage with a boat landing.',
                       (5.6, 6.1, 11), VARIANTS, KINDS, size=SIZE, lines={'landing': PROFILES})}
DECK, DOOR, HEAD, NOTCH, APRON = 1.72, 1.38, 3.84, 1.56, 2.45


class FishingStage(Composer):
    module = sys.modules[__name__]
    SIZE = (4.6, 15)

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        x, land, water = w/2-.25, -d/2, d/2
        front = water-APRON
        rear = land+.25
        bays = ceil((front-rear)/(2.1*self.vary('bent-spacing', .13)))
        stations = [rear+(front-rear)*i/bays for i in range(bays+1)]
        rise = min(.60*self.vary('roof-pitch', .16)*w/2, h-4.38)
        return x, land, water, front, stations, rise

    def compose(self):
        x, land, water, front, frames, rise = self.layout()
        notched = verse(self.request)['landing'] == PROFILES[1]
        red = self.variant == VARIANTS[0]
        timber = (132,105,77,255) if red else (110,105,97,255)
        siding = (155,63,44,255) if red else (158,151,134,255)
        self.PALETTE = dict.fromkeys(KINDS, timber) | dict.fromkeys(('board','batten'), siding)
        self.PALETTE.update(pad=(113,110,104,255), roof=(94,81,68,255) if red else (68,69,70,255),
                            lintel=(210,185,149,255) if red else (87,82,74,255))
        eave = self.h-rise*x/(self.w/2)-.15
        stations = frames+[water-1.12, water-.14]
        split = stations[-2]

        for i, z in enumerate(stations):
            spans = [(-x,x)] if not (notched and i == len(stations)-1) else [(-x,-NOTCH/2),(NOTCH/2,x)]
            for a,b in spans:
                self.member('cap', a,b,DECK-.28,DECK-.07,z-.10,z+.10,bent=i)
            piles = (-x+.13,x-.13) if not (notched and i >= len(frames)) else (-x+.13,-NOTCH/2-.13,NOTCH/2+.13,x-.13)
            for u in piles:
                self.member('pad',u-.18,u+.18,0,.22,z-.14,z+.14,bent=i)
                self.member('pile',u-.105,u+.105,.22,DECK-.28,z-.105,z+.105,bent=i)
            if i:
                a = stations[i-1]
                for u in (piles if i == len(stations)-1 else (piles[0],piles[-1])):
                    self.member('girder',u-.08,u+.08,DECK-.47,DECK-.28,a,z)
                for u in (piles[0],piles[-1]):
                    y0,y1 = (.35,DECK-.37) if i%2 else (DECK-.37,.35)
                    self.mesh('brace', hull([(u+s*.05,y+t*.06,v) for y,v in ((y0,a),(y1,z))
                                             for s in (-1,1) for t in (-1,1)]),bent=i)

        def deck(a,b,c,d):
            n = ceil((b-a)/.22)
            for i in range(n):
                self.member('decking',a+(b-a)*i/n,b if i==n-1 else a+(b-a)*(i+1)/n-.004,
                            DECK-.07,DECK,c,d)

        for a,b in zip([land]+stations[:-2],stations[:-1]):
            deck(-x,x,a,b)
        if notched:
            deck(-x,-NOTCH/2,split,water)
            deck(NOTCH/2,x,split,water)
        else:
            deck(-x,x,split,water)
        for u in (-NOTCH/2-.095,NOTCH/2+.095) if notched else (-x+.13,x-.13):
            self.member('fender',u-.09,u+.09,.38,DECK+.32,water-.16,water)

        def boards(a,b,base,top,point):
            n = ceil((b-a)/.23)
            for i in range(n):
                c,d = a+(b-a)*i/n,a+(b-a)*(i+1)/n
                for role, lo,hi,t0,t1 in [('board',c,d,-.024,.024),
                        *([('batten',d-.023,d+.023,.023,.05)] if i<n-1 else [])]:
                    self.mesh(role,hull([point(u,y,t) for u in (lo,hi) for t in (t0,t1)
                                         for y in (base,top(u))]))

        rear = frames[0]
        for side in (-1,1):
            u = side*x
            for i,z in enumerate(frames):
                self.member('stud',u-.055,u+.055,DECK,eave,z-.055,z+.055,bent=i)
            for a,b in zip(frames,frames[1:]):
                self.member('plate',u-.07,u+.07,eave-.16,eave,a,b)
                self.member('sill',u-.07,u+.07,DECK,DECK+.12,a,b)
                boards(a,b,DECK,lambda _: eave,lambda z,y,t:(u+side*t,y,z))
        for z,side in ((rear,-1),(front,1)):
            def point(u,y,t):
                return u,y,z+side*t
            for a,b in ((-x,-DOOR/2),(DOOR/2,x)) if side==1 else ((-x,x),):
                boards(a,b,DECK,lambda _: eave,point)
                self.member('sill',a,b,DECK,DECK+.12,z-.07,z+.07)
            for a,b in ((-x,0),(0,x)):
                boards(a,b,eave,lambda u: self.h-rise*abs(u)/(self.w/2)-.12,point)
            self.member('plate',-x,x,eave-.14,eave,z-.07,z+.07)
        for a,b in ((-DOOR/2-.10,-DOOR/2),(DOOR/2,DOOR/2+.10)):
            self.member('stud',a,b,DECK,eave,front-.08,front+.08)
        self.member('lintel',-DOOR/2-.10,DOOR/2+.10,HEAD,HEAD+.15,front-.10,front+.09)
        boards(-DOOR/2,DOOR/2,HEAD+.15,lambda _: eave,lambda u,y,t:(u,y,front+t))
        for side in (-1,1):
            u = side*self.w/2
            self.roof_plane('roof',[(u,self.h-rise,land),(u,self.h-rise,front+.24),
                                    (0,self.h,front+.24),(0,self.h,land)],
                            thickness=.055,course=.24,piece=.36,rafter='rafter',spacing=.60)
        return self.document(dict(landing=verse(self.request)['landing'], shed_bays=len(frames)-1,
                                  work_deck=DECK, shed_entry_width=DOOR))


def build_document(request):
    return FishingStage(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'softwood','cedar','granite'}


def rule_checks(document, form):
    model = FishingStage(document.request)
    _,_,water,front,frames,_ = model.layout()
    placements = document.placements

    def intersect(p, lo, hi):
        return all(c+s/2>a+1e-5 and c-s/2<b-1e-5 for c,s,a,b in zip(p.position,p.dimensions,lo,hi))

    blocked = [p.id for p in placements if intersect(p,(-DOOR/2,DECK,front-.06),
                                                       (DOOR/2,HEAD,front+.06))]
    yield ('working_entry', not blocked, 'The shed opening is clear.', 'The shed opening is blocked.', blocked)
    notched = verse(document.request)['landing'] == PROFILES[1]
    centre = [p.id for p in placements if p.role=='decking' and
              intersect(p,(-NOTCH/2,DECK-.07,water-1.12),(NOTCH/2,DECK,water))]
    yield ('landing_shape', bool(centre) != notched, 'The deck matches the landing profile.',
           'The waterside deck does not match the landing profile.', centre if notched else [])
    expected = {i: (4 if notched and i >= len(frames) else 2) for i in range(len(frames)+2)}
    observed = {i: sum(p.role=='pile' and p.parameters.get('bent')==i for p in placements) for i in expected}
    yield ('pile_bents', observed == expected, 'The stage has the required pile pairs.',
           'The stage is missing a pile or has an extra pile.', [])
