"""Charleston single house: narrow street gable and a screened side piazza."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, _bond, hull, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('charleston', '1.0.0', 'Charleston Single House Architect')
PRODUCT = STYLE = 'charleston-single-house'
SIZE = dict(width=(6., 9.), height=(7.5, 11.), depth=(9., 19.))
VARIANTS = ('cream-and-green', 'blue-and-white')
PROFILES = ('right-piazza', 'left-piazza')
KINDS = dict(plinth='foundation', step='stair', joist='beam', decking='floor',
             siding='wall', gable='wall', screen='wall', post='column', girder='beam',
             rail='trim', baluster='trim', sash='trim', glass='window', door='door',
             rafter='beam', roof='roof', ridge='trim')
SUBSTANCES = dict(plinth='fired-clay-brick', step='fired-clay-brick', glass='window-glass',
                  roof='copper-sheet', ridge='copper-sheet')
DEFAULT_SUBSTANCE = 'softwood'
FORMS = {PRODUCT: form(PRODUCT, 'Street-gabled single house with stacked side piazzas.',
                       (7.2, 8.8, 13.), VARIANTS, KINDS, size=SIZE, lines={'piazza': PROFILES})}


class SingleHouse(Composer):
    module = sys.modules[__name__]
    SIZE = (6., 19.)

    def compose(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        profile = verse(self.request)['piazza']
        side = 1 if profile == PROFILES[0] else -1
        blue = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (116, 150, 166, 255) if blue else (218, 192, 147, 255))
        self.PALETTE.update(dict.fromkeys(('sash', 'post', 'rail', 'baluster', 'girder'), (235, 230, 211, 255)))
        self.PALETTE.update(plinth=(126, 78, 62, 255), step=(126, 78, 62, 255),
                            glass=(48, 76, 87, 255), decking=(135, 109, 83, 255),
                            door=(42, 72, 61, 255), roof=(66, 86, 83, 255), ridge=(66, 86, 83, 255))
        left, outer = -w/2, w/2
        wall = outer-1.82
        peak = (left+wall)/2
        front, back = -d/2+.72, d/2-.22
        deck = .51
        eave = h-min(2., (wall-left)*.39)*self.vary('roof-rise', .08)
        levels = 3 if h >= 10 else 2
        rise = (eave-deck)/levels
        bays = _bond(front, back, ceil((back-front)/(2.62*self.vary('bay-length', .06))), False)

        def box(role, x0, x1, y0, y1, z0, z1, **tags):
            return self.member(role, min(side*x0, side*x1), max(side*x0, side*x1), y0, y1, z0, z1, **tags)

        def boards(a, b, lo, hi, cross, axis):
            for y0, y1 in _bond(lo, hi, ceil((hi-lo)/.18), False):
                for p, q in _bond(a, b, ceil((b-a)/2.5), False):
                    if axis == 'z':
                        box('siding', cross, cross+.11, y0, y1, p, q)
                    else:
                        box('siding', p, q, y0, y1, cross, cross+.11)

        for a,b in bays:
            for x0,x1 in _bond(left+.14,wall,ceil((wall-left-.14)/2.4),False):
                box('plinth',x0,x1,0,deck,a,b)
        for i in range(3):
            box('step', wall+.41, outer-.35, i*deck/3, (i+1)*deck/3, -d/2+i*.24, front)

        posts = [front+.08, *(b for _,b in bays[:-1]), back-.08]
        post = outer-.18
        for z in posts:
            box('plinth', post-.12, post+.12, 0, deck-.19, z-.08,z+.08)

        for level in range(levels):
            y = deck+level*rise
            top = y+rise if level < levels-1 else eave-.35
            for a,b in bays:
                box('girder', post-.067, post+.067, y-.19,y-.045,a,b, level=level)
                for z in (a+.035,(a+b)/2):
                    box('joist', wall-.08,post+.09,y-.14,y-.045,z,z+.07, level=level)
                for p,q in _bond(a,b,ceil((b-a)/.145),False):
                    box('decking', wall,post+.09,y-.045,y,p,q, level=level)
            for z in posts:
                box('post', post-.065,post+.065,y,top,z-.07,z+.07,level=level)
            for a,b in zip(posts, posts[1:]):
                for yl in (.12,.83):
                    box('rail',post-.04,post+.04,y+yl,y+yl+.055,a+.07,b-.07,level=level)
                for p,q in _bond(a+.07,b-.07,ceil((b-a)/.145),False):
                    z = (p+q)/2
                    box('baluster',post-.022,post+.022,y+.175,y+.83,z-.018,z+.018,level=level)
            # Guard the short ends too, except where the street stair arrives.
            for z in ([front+.08, back-.08] if level else [back-.08]):
                for yl in (.12,.83):
                    box('rail',wall,post-.048,y+yl,y+yl+.055,z-.035,z+.035,level=level)
                for a,b in _bond(wall,post-.048,ceil((post-.048-wall)/.145),False):
                    x = (a+b)/2
                    box('baluster',x-.018,x+.018,y+.175,y+.83,z-.022,z+.022,level=level)
            boards(front,back,y,y+rise,left+.14,'z')
            boards(left+.14,wall,y,y+rise,back-.11,'x')
            for i,(a,b) in enumerate(bays):
                z = (a+b)/2
                l,r = z-.46,z+.46
                low, high = (y,y+2.05) if i == 0 else (y+.73,y+1.92)
                boards(a,l,y,y+rise,wall-.11,'z')
                boards(r,b,y,y+rise,wall-.11,'z')
                if i:
                    boards(l,r,y,low,wall-.11,'z')
                boards(l,r,high,y+rise,wall-.11,'z')
                box('door' if i == 0 else 'glass',wall-.095,wall-.073,low,high,l,r,level=level,bay=i)
                for c in (l,r-.05):
                    box('sash',wall-.08,wall+.025,low,high,c,c+.05)
                for t in ((low, high-.05) if i == 0 else (low,(low+high)/2,high-.05)):
                    box('sash',wall-.08,wall+.025,t,t+.05,l+.05,r-.05)
            # Two vertically aligned street sashes, not an entry on the gable.
            cuts = [left+.14]
            for fraction in (.28,.72):
                x = (left+.14)+(wall-left-.14)*fraction
                cuts.extend((x-.39,x+.39))
            cuts.append(wall)
            for i,(a,b) in enumerate(zip(cuts,cuts[1:])):
                if i % 2 == 0:
                    boards(a,b,y,y+rise,front,'x')
                else:
                    low, high = y+.73,y+1.92
                    boards(a,b,y,low,front,'x')
                    boards(a,b,high,y+rise,front,'x')
                    box('glass',a,b,low,high,front+.068,front+.09,level=level,street=True)
                    for x in (a,b-.052):
                        box('sash',x,x+.052,low,high,front-.022,front+.07)
                    for t in (low,(low+high)/2,high-.05):
                        box('sash',a+.052,b-.052,t,t+.05,front-.022,front+.07)
        # A street-facing privacy door enters the piazza rather than the house.
        for a,b in ((wall,wall+.41),(outer-.35,post+.065)):
            box('screen',a,b,deck,deck+2.19,front,front+.10)
        box('screen',wall+.41,outer-.35,deck+2.07,deck+2.19,front,front+.10)
        box('door',wall+.42,outer-.36,deck,deck+2.07,front+.02,front+.08,street_screen=True)
        for z in (front+.055,back-.055):
            # Cut each gable board to the rake; the top course is triangular.
            for t,u in _bond(0,1,ceil((h-.09-eave)/.18),False):
                def edge(x, fraction):
                    return side*(x+(peak-x)*fraction), eave+(h-.09-eave)*fraction

                poly = [edge(left+.14,t),edge(wall,t),edge(wall,u)]
                if u < 1:
                    poly.append(edge(left+.14,u))
                self.mesh('gable', oriented_profile(poly,.11,'x',0,z))
        for a,b in bays:
            box('girder',post-.077,post+.077,eave-.41,eave-.315,a,b,level=levels)

        def slope(role, a,b, low,high, p,q, thick):
            self.mesh(role,hull([(side*x,y-t,z) for x,y in ((a,low),(b,high))
                                for t in (0.,thick) for z in (p,q)]))

        slopes = ((left,peak,eave,h-.045),(peak,wall+.08,h-.045,eave),
                  (wall-.07,outer,eave-.10,eave-.29))
        for a,b,low,high in slopes:
            for p,q in _bond(front-.16,d/2,ceil((d/2-front+.16)/.46),False):
                for t,u in _bond(0,1,ceil(abs(b-a)/2.25),False):
                    slope('roof',a+(b-a)*t,a+(b-a)*u,low+(high-low)*t,
                          low+(high-low)*u,p,q,.045)
            for p,_ in _bond(front,back,ceil((back-front)/.58),False):
                slope('rafter',a,b,low-.045,high-.045,p,p+.065,.095)
        for a,b in _bond(front-.16,d/2,ceil(d/1.8),False):
            box('ridge',peak-.042,peak+.042,h-.066,h,a,b)
        return self.document(dict(piazza=profile, levels=levels, longitudinal_bays=len(bays)))


def build_document(request):
    return SingleHouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    roles = {'post', 'girder', 'rail', 'baluster', 'decking', 'joist', 'screen', 'door'}

    def seats(placements):
        return Counter((p.role, p.position, p.dimensions) for p in placements if p.role in roles)

    passed = seats(document.placements) == seats(build_document(document.request).placements)
    yield ('continuous_side_piazza', passed, 'Deck, posts, guards, and doors occupy their designed bays.',
           'A piazza member or entrance is missing or out of position.', [])
