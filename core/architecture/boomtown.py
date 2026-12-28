"""Timber commercial false front with a working gable set behind the parapet."""
from math import ceil
import sys

from .historic import hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('boomtown', '1.0.0', 'Western Boomtown Storefront Architect')
PRODUCT = STYLE = 'western-boomtown-storefront'
VARIANTS = ('sage-and-ivory', 'umber-and-cream')
CROWNS = ('bracketed-cornice', 'stepped-parapet')
KINDS = dict(sill='foundation', siding='wall', stile='ornament', glass='window',
             fascia='ornament', crown='ornament', rafter='beam', shingle='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(sill='limestone', glass='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'Boarded Western commercial building with a gable concealed by a false front.',
                       (7.2, 6., 10.), VARIANTS, KINDS, lines={'crown': CROWNS},
                       size=dict(width=(5.4, 11.), height=(5.4, 7.), depth=(7., 16.)))}
random_controls = controls_for(sys.modules[__name__])
DOOR, THRESHOLD, HEAD = 1.08, .18, 2.36
LIGHT = .82


def display_centers(width):
    count = int((width/2-.44-.72)/1.06)
    return sorted(sign*(1.18+i*1.06) for sign in (-1, 1) for i in range(count))


class Storefront(Poem):
    module = sys.modules[__name__]
    SIZE = (5.4, 16.)

    def compose(self):
        sage = self.variant == VARIANTS[0]
        trim = (231, 222, 196, 255) if sage else (239, 213, 163, 255)
        self.PALETTE = dict(sill=(149, 138, 122, 255), siding=(109, 130, 108, 255) if sage else (132, 78, 53, 255),
                            stile=trim, crown=trim, fascia=(49, 69, 56, 255) if sage else (83, 49, 36, 255),
                            glass=(58, 88, 98, 255), rafter=(116, 85, 59, 255), shingle=(87, 79, 70, 255))
        a,b = self.w/2,self.d/2
        x, front, back = a-.19,-b+.19,b-.28
        eave = 3.22
        ridge = min(self.h-.61, eave+x*.46*self.vary('roof-pitch', .10))
        stepped = self.line('crown') == CROWNS[1]

        def split(lo, hi, limit):
            n = max(1, ceil((hi-lo)/limit))
            return [(lo+(hi-lo)*i/n,lo+(hi-lo)*(i+1)/n) for i in range(n)]

        def wall(start,end,z,top,openings=(),side=0):
            cuts = sorted({start,end,*(u for l,r,_,_ in openings for u in (l,r))})
            for l,r in zip(cuts,cuts[1:]):
                opening = next(((lo,hi) for u,v,lo,hi in openings if u <= l and r <= v), None)
                bands = [(THRESHOLD,top)] if opening is None else [(THRESHOLD,opening[0]),(opening[1],top)]
                for p,q in split(l,r,.19):
                    for lo,hi in bands:
                        if hi > lo:
                            # Individual vertical boards with a small seam and a raised batten.
                            if side:
                                self.member('siding',side*x,side*(x-.095),lo,hi,p,q)
                                self.member('stile',side*x,side*(x+.014),lo,hi,p,p+.022)
                            else:
                                inward = 1 if z == front else -1
                                self.member('siding',p,q,lo,hi,z,z+.095*inward)
                                self.member('stile',p,p+.022,lo,hi,z,z-.014*inward)
                for p,q in split(l,r,.55):
                    if side:
                        self.member('sill',side*(x+.03),side*(x-.13),0,THRESHOLD,p,q)
                    else:
                        inward = 1 if z == front else -1
                        self.member('sill',p,q,0,THRESHOLD,z-.038*inward,z+.13*inward)

        lights = [(c-LIGHT/2,c+LIGHT/2,.77,HEAD) for c in display_centers(self.w)]
        wall(-x,x,front,self.h-.53 if stepped else self.h-.15,
             sorted([(-DOOR/2,DOOR/2,THRESHOLD,HEAD),*lights]))
        for l,r,lo,hi in [(-DOOR/2,DOOR/2,THRESHOLD,HEAD),*lights]:
            for p,q in ((l-.062,l),(r,r+.062)):
                self.member('stile',p,q,lo,hi,front-.045,front+.065)
            self.member('stile',l-.062,r+.062,hi,hi+.066,front-.045,front+.065)
            if lo != THRESHOLD:
                self.member('stile',l-.062,r+.062,lo-.065,lo,front-.085,front+.067)
                self.member('glass',l,r,lo,hi,front+.061,front+.074)
                self.member('stile',l,r,hi-.32,hi-.291,front+.024,front+.061)
        self.member('fascia',-x,x,2.62,3.16,front-.052,front+.01)
        for y in (2.57,3.16):
            self.member('stile',-x,x,y,y+.05,front-.073,front+.02)
        crown_spans = [(-a,a,self.h)] if not stepped else [(-a,a,self.h-.43),(-a*.69,a*.69,self.h-.21),(-a*.40,a*.40,self.h)]
        base = self.h-.15 if not stepped else self.h-.53
        for l,r,top in crown_spans:
            for p,q in split(max(l,-x),min(r,x),.19):
                self.member('siding',p,q,base,top-.08,front,front+.095)
            self.member('crown',l,r,top-.08,top,-b,front+.13)
            base = top-.031
        if not stepped:
            for l,r in split(-x+.08,x-.08,.49):
                self.mesh('crown',hull([(u,y,z) for u in (l,l+.075) for y,z in
                                        ((self.h-.36,front+.015),(self.h-.10,front+.015),
                                         (self.h-.10,-b+.025))]))

        for side in (-1,1):
            wall(front,back,0,eave,side=side)
        wall(-x,x,back,eave)
        for l,r in split(-x,x,.18):
            def top(u):
                return eave+(ridge-eave)*(1-abs(u)/x)
            for p,q in ((l,min(r,0)),(max(l,0),r)):
                if q>p:
                    self.mesh('siding',hull([(u,y,z) for u in (p,q) for y in (eave-.035,top(u))
                                             for z in (back-.095,back)]))
        for side in (-1,1):
            outer_eave = eave-(ridge-eave)*(a-x)/x
            self.roof_plane('shingle',[(side*a,outer_eave,front+.09),(side*a,outer_eave,b),
                                      (0,ridge,b),(0,ridge,front+.09)], thickness=.027,
                            course=.23,piece=.27,rafter='rafter',spacing=.61,section=(.07,.145))
        return self.document(dict(crown=self.line('crown'), displays=len(lights), door=[DOOR,HEAD-THRESHOLD]))


def build_document(request):
    return Storefront(request).compose()


def rule_checks(document, _form):
    house = Storefront(document.request)
    front = -house.d/2+.19
    roof = [p for p in document.placements if p.role == 'shingle']
    crowns = [p for p in document.placements if p.role == 'crown']
    lights = [p for p in document.placements if p.role == 'glass']
    blocked = [p.id for p in document.placements if
               abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-7 and
               abs(p.position[2]-front)-p.dimensions[2]/2 < .075 and
               p.position[1]+p.dimensions[1]/2 > THRESHOLD+1e-7 and
               p.position[1]-p.dimensions[1]/2 < HEAD-1e-7]
    yield ('street_entrance', not blocked, 'The fixed street doorway is clear.', 'A member blocks the doorway.', blocked)
    yield ('display_lights', len(lights) == len(display_centers(house.w)),
           'Every street display bay is glazed.', 'A display pane is missing or duplicated.', [p.id for p in lights])
    yield ('false_front', bool(roof and crowns) and max(p.position[1]+p.dimensions[1]/2 for p in roof) <
           max(p.position[1]+p.dimensions[1]/2 for p in crowns),
           'The street crown overtops the working gable.', 'The working roof overtops the false front.', [p.id for p in roof])
