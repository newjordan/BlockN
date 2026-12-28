"""Basque farmhouse with a recessed atari and a framed, plastered gable."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, _bond, hull, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('caserio', '1.0.0', 'Basque Caserío Architect')
PRODUCT = STYLE = 'basque-caserio-farmhouse'
SIZE = dict(width=(8., 12.), height=(6.8, 8.5), depth=(9., 15.))
PROFILES = ('single-lintel', 'central-post')
VARIANTS = ('oxblood-and-cream', 'dark-oak-and-limewash')
KINDS = dict(masonry='wall', infill='wall', frame='beam', brace='beam', lintel='beam',
             portal_post='column', floor='floor', door='door', glass='window',
             rafter='beam', tile='roof', ridge='roof')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(masonry='limestone', infill='lime-plaster', tile='terracotta',
                  ridge='terracotta', glass='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'Stone farmhouse with a recessed atari beneath a timber-framed gable.',
                       (10., 7.6, 12.), VARIANTS, KINDS.keys()-{"portal_post"}, size=SIZE,
                       lines={'atari': PROFILES})}
PORTAL_HALF, PORTAL_HEAD, RECESS = 1.67, 2.48, 1.85


class Caserio(Composer):
    module = sys.modules[__name__]
    SIZE = (6.8, 15.)

    def layout(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        rise = .31*w*self.vary('pitch', .08)
        return w, h, d, rise, ceil((d-1.4)/(.86*self.vary('rafter-pitch', .1)))

    def compose(self):
        w, h, d, rise, bays = self.layout()
        posted = verse(self.request)['atari'] == PROFILES[1]
        red = self.variant == VARIANTS[0]
        wood = (123, 52, 40) if red else (73, 55, 42)
        clay = (159, 80, 49) if red else (119, 74, 57)
        self.PALETTE = dict.fromkeys(KINDS, (*wood, 255))
        self.PALETTE.update(masonry=(158, 144, 123, 255) if red else (133, 133, 125, 255),
                            infill=(231, 218, 188, 255) if red else (227, 224, 211, 255),
                            glass=(67, 95, 103, 255), door=(84, 72, 53, 255), ridge=(*clay, 255))
        x, z, t = w/2-.40, d/2-.70, .38
        front, rear = -z, z
        atari_back = front+RECESS
        floor = PORTAL_HEAD+.24
        eave = h-.12-rise*x/(w/2)

        # Abut the side runs against the masonry cheeks rather than crossing them.
        def stone(l, r, a, b, top, face):
            self.ashlar('masonry', ((l+r)/2, top/2, (a+b)/2), (r-l, top, b-a),
                        axis='x' if face in ('cheek', 'rear', 'recess') else 'z', face=face)

        for l,r in ((-x,-PORTAL_HALF), (PORTAL_HALF,x)):
            stone(l,r,front,front+t,floor,'cheek')
        for l,r in ((-x,-x+t), (x-t,x)):
            stone(l,r,front+t,rear-t,eave,'side')
        stone(-x,x,rear-t,rear,eave,'rear')
        # The atari has two real door openings in its back wall, not decals.
        spans = [(-x+t,-1.30), (-.42,.42), (1.30,x-t)]
        for l,r in spans:
            stone(l,r,atari_back,atari_back+t,floor,'recess')
        for l,r in ((-1.30,-.42), (.42,1.30)):
            self.member('frame',l,r,2.08, floor, atari_back,atari_back+t)
            for a,b in _bond(l,r,5,False):
                self.member('door',a+.004,b-.004,0,2.08,atari_back+.03,atari_back+.10)
        self.member('lintel',-PORTAL_HALF-.24,PORTAL_HALF+.24,PORTAL_HEAD,floor,front-.065,front+.23)
        if posted:
            self.member('portal_post',-.13,.13,0,PORTAL_HEAD,front+.06,front+.25)
        for l,r in _bond(-x+t,x-t,ceil(2*x/.24),False):
            self.member('floor',l,r,floor-.11,floor,front+.23,rear-t)

        def roof(u):
            return h-.07-rise*abs(u)/(w/2)

        def prism(role, points, a, b, **tags):
            self.mesh(role, oriented_profile(points,b-a,'x',0,(a+b)/2), **tags)

        def sloped(role,l,r,a,b,drop,thickness,**tags):
            yl,yr = roof(l)-drop, roof(r)-drop
            prism(role,[(l,yl-thickness),(r,yr-thickness),(r,yr),(l,yl)],a,b,**tags)

        # Framed front: vertical studs meet the rake; window cells occur only
        # in the two bays next to the ridge. Plaster stops at their jambs.
        side_cells = ceil(x/1.35)
        cuts = [x*i/side_cells for i in range(side_cells+1)]
        self.member('frame',-x,x,floor,floor+.13,front-.06,front+.20)
        self.member('frame',-.07,.07,floor,h-.26,front-.06,front+.20)
        for sign in (-1,1):
            for a,b in zip(cuts,cuts[1:]):
                l,r = sorted((sign*a,sign*b))
                top_l,top_r = roof(l)-.17,roof(r)-.17
                base = floor+.13
                if a == 0:
                    m = (l+r)/2
                    sill,head = 3.02,3.71
                    for i,j in ((l,m-.33),(m+.33,r)):
                        prism('infill',[(i,base),(j,base),(j,roof(j)-.17),(i,roof(i)-.17)],front+.012,front+.17)
                    for lo,hi in ((base,sill),(head,min(top_l,top_r))):
                        prism('infill',[(m-.33,lo),(m+.33,lo),(m+.33,hi),(m-.33,hi)],front+.012,front+.17)
                    cap_l,cap_r = roof(m-.33)-.17,roof(m+.33)-.17
                    cap = min(top_l,top_r)
                    prism('infill',[(m-.33,cap),(m+.33,cap),(m+.33,cap_r),(m-.33,cap_l)],front+.012,front+.17)
                    self.member('glass',m-.33,m+.33,sill,head,front+.022,front+.045)
                    for u in (m-.33,m,m+.33):
                        self.member('frame',u-.027,u+.027,sill-.04,head+.04,front-.028,front+.05)
                    for y in (sill,head):
                        self.member('frame',m-.36,m+.36,y-.035,y+.035,front-.045,front+.05)
                else:
                    prism('infill',[(l,base),(r,base),(r,top_r),(l,top_l)],front+.012,front+.17)
                u = sign*b
                i,j = sorted((u,u-sign*.105))
                prism('frame',[(i,base),(j,base),(j,roof(j)-.17),(i,roof(i)-.17)],front-.06,front+.19)
                if a > 0:
                    y = min(top_l,top_r)-.22
                    end = sign*a
                    self.mesh('brace',hull([(u1,v+dy,k) for u1,v in ((end,base+.12),(u,y))
                                            for dy in (-.052,.052) for k in (front-.06,front+.02)]))
            l,r = sorted((0,sign*x))
            sloped('frame',l,r,front-.085,front+.20,.12,.16)
        prism('infill',[(-x,eave),(x,eave),(0,h-.12)],rear-t,rear)

        for side in (-1,1):
            l,r = sorted((0,side*w/2))
            for i in range(bays+1):
                zc = -z+2*z*i/bays
                sloped('rafter',l,r,zc-.043,zc+.043,.051,.14,station=i,side=side)
            courses = _bond(0,w/2,ceil(w/.74),False)
            for i,(inner,outer) in enumerate(courses):
                a,b = sorted((side*max(0,inner-.055),side*outer))
                for j,(lo,hi) in enumerate(_bond(-d/2,d/2,ceil(d/.36),bool(i%2))):
                    tone = self.pick(f'tile-{side}-{i}-{j}', (0, -8, 4, 9, -14))
                    self.PALETTE['tile'] = tuple(c+tone for c in clay)+(255,)
                    sloped('tile',a,b,lo+.004,hi-.004,0,.049,course=i,side=side)
        for a,b in _bond(-d/2,d/2,ceil(d/.43),False):
            prism('ridge',[(-.19,roof(.19)-.014),(0,h-.071),(.19,roof(.19)-.014),
                           (.13,h-.036),(0,h),(-.13,h-.036)],a,b if b == d/2 else b-.003)
        return self.document(dict(atari=PROFILES[posted], recess=RECESS, rafter_bays=bays))


def build_document(request):
    return Caserio(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, _, d, _, bays = Caserio(document.request).layout()
    front = -d/2+.70
    blocked = [p.id for p in document.placements if p.role in ('masonry','door','floor')
               and abs(p.position[0])-p.dimensions[0]/2 < PORTAL_HALF-1e-6
               and p.position[1]-p.dimensions[1]/2 < PORTAL_HEAD-1e-6
               and p.position[2]-p.dimensions[2]/2 < front+RECESS-1e-6]
    yield ('clear_atari', not blocked, 'The recessed porch is open.', 'The porch is obstructed.', blocked)
    posts = [p for p in document.placements if p.role == 'portal_post']
    posted = verse(document.request)['atari'] == PROFILES[1]
    yield ('atari_profile', len(posts) == posted, 'The opening matches its profile.', 'Incorrect post count.', [])
    pairs = Counter((p.parameters['station'],p.parameters['side']) for p in document.placements if p.role == 'rafter')
    yield ('paired_rafters', pairs == {(i,s): 1 for i in range(bays+1) for s in (-1,1)},
           'Each roof station has two slopes.', 'Incomplete roof framing.', [])
