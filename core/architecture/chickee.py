"""Seminole and Miccosukee-inspired open chickee with a palm-thatched hip."""
from math import ceil
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('chickee', '1.0.0', 'Florida Chickee Architect')
PRODUCT = STYLE = 'florida-palm-thatch-chickee'
SIZE = dict(width=(7., 13.), height=(4.6, 6.2), depth=(3.6, 5.))
VARIANTS = ('fresh-palm', 'weathered-palm')
PROFILES = ('low-platform', 'high-platform')
KINDS = dict(post='column', bearer='beam', sill='beam', joist='beam', deck='floor',
             step='stair', plate='beam', tie='beam', ridge='beam', hip='beam',
             rafter='beam', thatch='roof')
DEFAULT_SUBSTANCE = 'softwood'  # catalog softwood proxy for cypress
SUBSTANCES = dict(thatch='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'Open-sided Florida chickee with a raised deck and palm-thatched hip.',
                       (9., 5.4, 4.5), VARIANTS, KINDS, size=SIZE,
                       lines={'platform': PROFILES})}


class Chickee(Composer):
    module = sys.modules[__name__]
    SIZE = (3.6, 13.)
    TIMBER_KINDS = frozenset({'column', 'beam', 'floor', 'stair'})

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        x, z = self.w/2, self.d/2
        end, side = x-.63, z-.68
        bays = ceil(2*end/(2.55*self.vary('bent-spacing', .08)))
        stations = [-end+2*end*i/bays for i in range(bays+1)]
        deck = .48 if verse(self.request)['platform'] == PROFILES[0] else .78
        rise = min(z*.87*self.vary('pitch', .12), self.h-deck-2.45)
        return stations, side, deck, self.h-rise, x-z

    def compose(self):
        marks, side, deck, eave, ridge_end = self.layout()
        x, z = self.w/2, self.d/2
        weathered = self.variant == VARIANTS[1]
        wood = (126, 112, 89, 255) if weathered else (105, 76, 49, 255)
        self.PALETTE = dict.fromkeys(KINDS, wood)
        self.PALETTE.update(deck=(153, 137, 112, 255), step=(143, 124, 96, 255))
        seat = eave+(self.h-eave)*(z-side)/z-.35
        for i, u in enumerate(marks):
            for sign in (-1, 1):
                v = sign*side
                self.member('post', u-.095,u+.095,0,seat,v-.095,v+.095,frame=i,side=sign)
            self.member('bearer',u-.095,u+.095,deck-.28,deck-.14,-side-.13,side+.13,frame=i)
            self.member('tie',u-.065,u+.065,seat-.13,seat,-side-.1,side+.1,frame=i)
        left, right = marks[0]-.13, marks[-1]+.13
        for sign in (-1, 1):
            v = sign*side
            self.member('sill',left,right,deck-.14,deck-.045,v-.10,v+.10)
            self.member('plate',left,right,seat,seat+.15,v-.10,v+.10)
        # Joists run across the deck; boards span a single bay with splices at bents.
        for a,b in zip([left,*marks[1:-1]], [*marks[1:-1],right]):
            for l,r in _bond(a,b,ceil((b-a)/.40),False):
                self.member('joist',l,min(l+.085,r),deck-.14,deck-.045,-side-.13,side+.13)
            for c,d in _bond(-side-.13,side+.13,ceil((2*side+.26)/.16),False):
                self.member('deck',a,b,deck-.045,deck,c,d-.004)
        # Broad, short access treads centered in the first open bay.
        entry = (marks[0]+marks[1])/2
        steps = ceil(deck/.19)-1
        for i in range(steps):
            front = -side-.13-.135*(steps-i)
            self.member('step',entry-.49,entry+.49,0,deck*(i+1)/(steps+1),front,front+.135)

        high = self.h
        top = seat+.15
        self.member('plate',left,left+.16,seat,top,-side,side)
        self.member('plate',right-.16,right,seat,top,-side,side)
        self.member('ridge',-ridge_end,ridge_end,high-.33,high-.18,-.07,.07)
        for sign in (-1, 1):
            for end in (-1, 1):
                # Diagonal rafters under the four seams; the roof courses are
                # individually clipped to the hips by roof_plane.
                a = (end*ridge_end,high-.18,0.)
                b = (end*(x-.11),eave-.09,sign*(z-.11))
                self.mesh('hip',hull([(u+q,y-t,v-q*sign*end) for u,y,v in (a,b)
                                     for q in (-.045,.045) for t in (0.,.15)]),end=end,side=sign)
            tones = ((155,133,92,255),(168,146,103,255)) if weathered else (
                     (133,120,67,255),(145,129,73,255))
            self.PALETTE['thatch'] = tones[0]
            self.roof_plane('thatch',[(-x,eave,sign*z),(x,eave,sign*z),
                                      (ridge_end,high,0),(-ridge_end,high,0)],
                            thickness=.14,course=.28,piece=.55,rafter='rafter',spacing=.47,face=f'side{sign}')
            self.PALETTE['thatch'] = tones[1]
            self.roof_plane('thatch',[(sign*x,eave,-z),(sign*x,eave,z),(sign*ridge_end,high,0)],
                            thickness=.14,course=.28,piece=.55,rafter='rafter',spacing=.47,face=f'end{sign}')
        return self.document(dict(bays=len(marks)-1,platform_height=deck,ridge_length=2*ridge_end))


def build_document(request):
    return Chickee(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    obj = Chickee(document.request)
    marks, side, deck, eave, _ = obj.layout()
    seat = eave+(obj.h-eave)*(obj.d/2-side)/(obj.d/2)-.35
    posts = [p for p in document.placements if p.role == 'post']
    rounded = lambda rows: sorted(tuple(round(v,6) for v in row) for row in rows)
    expected = [(u,seat/2,s*side,.19,seat,.19) for u in marks for s in (-1,1)]
    yield ('paired_bents', rounded((*p.position,*p.dimensions) for p in posts) == rounded(expected),
           'Paired posts occupy the bent stations.', 'A bent post is missing or displaced.', [p.id for p in posts])
    openings = [((a+.18,b-.18),(deck,deck+1.85),(-side-.15,side+.15))
                for a,b in zip(marks,marks[1:])]
    blocked = [p.id for p in document.placements if any(
        all(min(c+d/2,hi)-max(c-d/2,lo)>1e-6 for c,d,(lo,hi) in zip(p.position,p.dimensions,void))
        for void in openings)]
    yield ('open_platform', not blocked, 'Every deck bay remains open.', 'A member blocks a deck bay.', blocked)
