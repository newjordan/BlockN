"""Maramureș-inspired wooden church: log nave, gallery and shingled spire."""
from math import ceil
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('maramures', '1.0.0', 'Maramureș Wooden Church Architect')
PRODUCT = STYLE = 'maramures-wooden-church'
SIZE = dict(width=(5., 8.), height=(11., 17.), depth=(9., 16.))
PROFILES = ('single-eave', 'flared-eave')
VARIANTS = ('silver-oak-and-grey-shingle', 'dark-oak-and-brown-shingle')
KINDS = dict(plinth='wall', log='wall', gable='wall', jamb='beam', head='beam',
             glass='window', rafter='beam', shingle='roof', post='column',
             shaft='wall', deck='floor', rail='beam', baluster='column', spire='roof')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(plinth='limestone', glass='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'Log church with a west bell gallery and steep shingled spire.',
                       (6.4, 14., 12.), VARIANTS, KINDS, size=SIZE, lines={'eaves': PROFILES})}


class Maramures(Composer):
    module = sys.modules[__name__]
    SIZE = (5., 17.)

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        eave = 2.92 * self.vary('wall-head', .045)
        ridge = eave + .51*w
        return w, h, d, eave, ridge, -d/2+2.05, ridge+.48

    def compose(self):
        w, h, d, eave, ridge, center, deck = self.layout()
        flared = verse(self.request)['eaves'] == PROFILES[1]
        dark = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (93, 62, 44, 255) if dark else (143, 121, 96, 255))
        self.PALETTE.update(plinth=(139, 134, 121, 255), glass=(79, 119, 133, 195),
                            jamb=(184, 150, 103, 255), head=(184, 150, 103, 255))
        shingle = (89, 65, 51, 255) if dark else (105, 108, 106, 255)
        self.PALETTE.update(shingle=shingle, spire=shingle)
        x, z, sill = w/2-.40, d/2-.40, .27
        bays = ceil(2*z/(2.8*self.vary('window-bays', .08)))
        stations = [(a+b)/2 for a,b in _bond(-z+.30, z-.30, bays, False)]
        self.shell('plinth', -x,x,-z,z,0,sill,.28)
        faces = [('front', 'x', -z, -x, x), ('back', 'x', z, -x, x),
                 ('left', 'z', -x, -z+.21, z-.21), ('right', 'z', x, -z+.21, z-.21)]

        def stick(role, axis, cross, a, b, y0, y1, thickness, **tags):
            lo,hi = sorted((cross, cross-thickness if cross > 0 else cross+thickness))
            if axis == 'x':
                self.member(role,a,b,y0,y1,lo,hi,**tags)
            else:
                self.member(role,lo,hi,y0,y1,a,b,**tags)

        for face, axis, cross, start, end in faces:
            # Horizontal wall timbers stop at the jambs. Course breaks also land
            # at the head and sill so there are no wafer-thin clipped logs.
            cuts = sorted({sill,eave, *([2.38] if face == 'front' else [1.42,2.23] if axis == 'z' else [])})
            for low, high in zip(cuts,cuts[1:]):
                marks = [(-.515,.515)] if face == 'front' and high <= 2.38 else []
                if axis == 'z' and low == 1.42:
                    marks = [(s-.24,s+.24) for s in stations]
                edges = [start, *(v for pair in marks for v in pair), end]
                for y0,y1 in _bond(low,high,ceil((high-low)/.21),False):
                    for a,b in zip(edges[::2],edges[1::2]):
                        stick('log',axis,cross,a,b,y0+.005,y1,.21,face=face)
        for side in (-1,1):
            a,b = sorted((side*.515, side*.63))
            stick('jamb','x',-z,a,b,sill,2.38,.25)
        stick('head','x',-z,-.63,.63,2.38,2.50,.25)
        for station in stations:
            for side in (-1,1):
                cross = side*(x-.12)
                stick('glass','z',cross,station-.24,station+.24,1.42,2.23,.025)
                for offset in (-.24,.24):
                    stick('jamb','z',side*x,station+offset-.04,station+offset+.04,1.39,2.26,.10)
                for level in (1.42,2.23):
                    stick('head','z',side*x,station-.30,station+.30,level-.04,level+.04,.12)

        # A compound roof can widen its skirt without flattening the upper pitch.
        half = w/2
        breaks = [(0.,ridge), (half,eave)]
        if flared:
            breaks.insert(1, (half*.77, eave+.37))

        def roof_y(a):
            for (l,y0),(r,y1) in zip(breaks,breaks[1:]):
                if a <= r:
                    return y0+(y1-y0)*(a-l)/(r-l)
            return eave

        for side in (-1,1):
            for u,v in _bond(0,x,ceil(x/.19),False):
                for end in (-z,z):
                    top = roof_y(v)-.045
                    if top > eave+.03:
                        stick('gable','x',end,side*u,side*(v-.006),eave,top,.075)
            for (a,_),(b,_) in zip(breaks,breaks[1:]):
                # Leave a square opening for the tower instead of burying the
                # tower inside uninterrupted roofing.
                bands = [(a,b,(-d/2,d/2))] if a >= .88 else [
                    (a,min(b,.88),(-d/2,center-.88)),
                    (a,min(b,.88),(center+.88,d/2)),
                    *(([(.88,b,(-d/2,d/2))]) if b > .88 else [])]
                for u,v,(p,q) in bands:
                    self.roof_plane('shingle',[(side*v,roof_y(v),p),(side*v,roof_y(v),q),
                                               (side*u,roof_y(u),q),(side*u,roof_y(u),p)],
                                    course=.26,piece=.29,rafter='rafter',spacing=.65,section=(.08,.15))

        cap = deck+1.53
        for sx in (-1,1):
            for sz in (-1,1):
                px,pz = sx*.77, center+sz*.77
                self.member('post',px-.11,px+.11,0,cap,pz-.11,pz+.11,corner=(sx,sz))
        for a,b in _bond(-.88,.88,10,False):
            self.member('deck',a,b,deck-.12,deck,center-.88,center+.88)
            for side in (-1,1):
                for axis in ('x','z'):
                    cross = side*.88
                    bottom = roof_y(max(abs(a),abs(b)) if axis == 'x' else .88)-.16
                    if axis == 'x':
                        self.member('shaft',a,b-.004,bottom,deck,center+cross-side*.065,center+cross)
                    else:
                        self.member('shaft',cross-side*.065,cross,bottom,deck,center+a,center+b-.004)
        tip = (0,h,center)
        for side in (-1,1):
            for axis in ('x','z'):
                def point(along, y, cross):
                    return (along,y,center+cross) if axis == 'x' else (cross,y,center+along)
                for level in (deck-.23,deck+.06,deck+.66,cap-.12):
                    p,q = point(-.93,level,side*.72),point(.93,level+.11,side*.92)
                    self.member('rail',p[0],q[0],p[1],q[1],p[2],q[2])
                for along in (-.55,-.33,-.11,.11,.33,.55):
                    p,q = point(along-.024,deck+.13,side*.84),point(along+.024,deck+.69,side*.90)
                    self.member('baluster',p[0],q[0],p[1],q[1],p[2],q[2])
                self.roof_plane('spire',[point(-1.05,cap,side*1.05),point(1.05,cap,side*1.05),tip],
                                course=.23,piece=.25,rafter='rafter',spacing=.47,section=(.08,.13))
        # Small timber finial closes the clipped shingle courses at the apex.
        self.mesh('spire',hull([(u,h-.19,center+v) for u in (-.045,.045) for v in (-.045,.045)]+[tip]))
        return self.document(dict(eaves=verse(self.request)['eaves'], window_bays=bays,
                                  tower_center=center, gallery_deck=deck, entry_width=1.03))


def build_document(request):
    return Maramures(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, _, depth, _, _, center, deck = Maramures(document.request).layout()
    posts = [p for p in document.placements if p.role == 'post']
    yield ('tower_posts', len(posts) == 4 and {tuple(p.parameters.get('corner', ())) for p in posts} ==
           {(-1,-1),(-1,1),(1,-1),(1,1)} and all(abs(p.position[1]-p.dimensions[1]/2)<1e-8
           and p.position[1]+p.dimensions[1]/2 > deck+1.4 for p in posts),
           'Four continuous posts support the gallery.', 'A tower post is missing or discontinuous.', [])
    blocked = [p.id for p in document.placements if p.role in ('log','head','jamb') and
               p.position[2] < -depth/2+.68 and
               abs(p.position[0])-p.dimensions[0]/2 < .515-1e-8 and
               p.position[1]-p.dimensions[1]/2 < 2.38-1e-8]
    yield ('clear_west_door', not blocked, 'West door retains its clear opening.', 'Door is obstructed.', blocked)
    blocked = [p.id for p in document.placements if p.role in ('shaft','shingle','deck') and
               abs(p.position[2]-center)-p.dimensions[2]/2 < .88 and
               abs(p.position[0])-p.dimensions[0]/2 < .88 and
               p.position[1]+p.dimensions[1]/2 > deck+.17 and
               p.position[1]-p.dimensions[1]/2 < deck+1.4]
    yield ('open_gallery', not blocked and any(p.role == 'rail' for p in document.placements),
           'Guarded gallery remains open above its balustrades.', 'Gallery is missing or infilled.', blocked)
