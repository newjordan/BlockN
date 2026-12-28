"""A Moroccan-inspired courtyard house: rooms behind a four-sided arcade."""
from collections import Counter
from math import ceil, cos, pi, sin
import sys

from .historic import Composer, _bond, hull, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('riad', '1.0.0', 'Moroccan Courtyard Riad Architect')
PRODUCT = STYLE = 'moroccan-arcaded-riad'
SIZE = dict(width=(9., 17.), height=(4.6, 6.4), depth=(9., 17.))
PROFILES = ('round-arcade', 'raised-arcade')
VARIANTS = ('fez-blue-and-ivory', 'marrakesh-green-and-ochre')
KINDS = dict(base='foundation', pavement='floor', mosaic='floor', wall='wall', pier='wall',
             impost='trim', arch='wall', spandrel='wall', lintel='beam', joist='beam',
             terrace='roof', coping='trim', basin='trim', basin_floor='floor')
SUBSTANCES = dict.fromkeys(KINDS, 'limestone')
SUBSTANCES.update(wall='lime-plaster', spandrel='lime-plaster', arch='lime-plaster',
                  mosaic='glazed-tile', basin_floor='glazed-tile', terrace='terracotta', joist='cedar')
FORMS = {PRODUCT: form(PRODUCT, 'Moroccan courtyard house with arcaded galleries and a tiled basin.',
                       (12., 5.4, 14.), VARIANTS, KINDS, size=SIZE,
                       lines={'arcade-profile': PROFILES})}
PAVING = .16
BAND = .40


class Riad(Composer):
    module = sys.modules[__name__]
    SIZE = (4.6, 17.)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        gallery = 2.05*self.vary('gallery-depth', .09)
        spring = 2.23+(self.h-4.6)*.29
        raised = verse(self.request)['arcade-profile'] == PROFILES[1]
        return self.w/2-gallery, self.d/2-gallery, spring, 1.35 if raised else 1.

    def along(self, role, axis, a, b, y0, y1, c, d, **tags):
        bounds = (a,b,y0,y1,c,d) if axis == 'x' else (c,d,y0,y1,a,b)
        self.member(role, *bounds, **tags)

    def masonry(self, role, axis, a, b, y0, y1, c, d):
        for row, (lo, hi) in enumerate(_bond(y0,y1,ceil((y1-y0)/.30),False)):
            for l,r in _bond(a,b,ceil((b-a)/.72),row % 2):
                self.along(role,axis,l,r,lo,hi,c,d)

    def arcade(self, axis, side, span, cross, spring, rise, ceiling):
        c,d = sorted((side*cross,side*(cross+BAND)))
        bays = max(1, round(2*span/2.55))
        pitch = 2*span/bays
        radius = min(.93, pitch/2-.36)
        outer = radius+.20
        count = (ceil(pi*outer/.24) | 1)
        head = spring+outer*rise+.06
        start = -span
        for bay in range(bays):
            mid = -span+(bay+.5)*pitch
            self.masonry('pier',axis,start,mid-radius,PAVING,spring-.15,c,d)
            self.along('impost',axis,start,mid-radius,spring-.15,spring,c,d)
            left = mid-pitch/2
            for a,b in ((left,mid-outer),(mid+outer,left+pitch)):
                self.masonry('spandrel',axis,a,b,spring,head,c,d)

            def arc(r, i):
                t = pi*i/count
                return (mid-r*cos(t), spring+(r*rise*sin(t) if 0 < i < count else 0))

            for i in range(count):
                a,b = arc(outer,i),arc(outer,i+1)
                def profile(role, polygon, **tags):
                    self.mesh(role, oriented_profile(polygon,BAND,axis,0,(c+d)/2), **tags)
                profile('arch', [a,b,arc(radius,i+1),arc(radius,i)],
                        axis=axis, side=side, bay=bay, stone=i, unit='voussoir')
                profile('spandrel',[a,b,(b[0],head),(a[0],head)])
            start = mid+radius
        self.masonry('pier',axis,start,span,PAVING,spring-.15,c,d)
        self.along('impost',axis,start,span,spring-.15,spring,c,d)
        self.masonry('spandrel',axis,-span,span,head,ceiling,c,d)
        return bays

    def compose(self):
        x,z,spring,rise = self.layout()
        w,d = self.w/2,self.d/2
        deck = self.h-.55
        warm = self.variant == VARIANTS[1]
        plaster = (208,151,105,255) if warm else (241,226,195,255)
        accent = (42,106,83,255) if warm else (34,77,151,255)
        self.PALETTE = dict.fromkeys(KINDS, (181,163,137,255))
        self.PALETTE.update(wall=plaster, spandrel=plaster, arch=plaster, mosaic=accent,
                            basin_floor=accent, joist=(92,54,33,255), terrace=(171,104,74,255),
                            impost=(226,190,146,255), coping=(221,192,150,255))
        self.slab('base',-w,w,-d,d,0,.10,module=1.2)
        self.slab('pavement',-w,w,-d,d,.10,PAVING,module=.62)
        bays = {}
        for axis, span, cross, outer_span, outer_cross in (
                ('x',x,z,w,d), ('z',z,x,d,w)):
            bays[axis] = self.arcade(axis,1,span,cross,spring,rise,deck-.18)
            self.arcade(axis,-1,span,cross,spring,rise,deck-.18)
            for side in (-1,1):
                c, e = sorted((side*outer_cross,side*(outer_cross-.34)))
                a,b = (-outer_span,outer_span) if axis == 'x' else (-outer_span+.34,outer_span-.34)
                if axis == 'x' and side == -1:
                    entry = -x+x/bays['x']  # first south arcade bay
                    for l,r in ((a,entry-.61),(entry+.61,b)):
                        self.masonry('wall',axis,l,r,PAVING,2.38,c,e)
                    self.along('lintel',axis,entry-.61,entry+.61,2.38,2.57,c,e)
                    for l,r in ((a,entry-.61),(entry+.61,b)):
                        self.masonry('wall',axis,l,r,2.38,2.57,c,e)
                    self.masonry('wall',axis,a,b,2.57,self.h-.10,c,e)
                else:
                    self.masonry('wall',axis,a,b,PAVING,self.h-.10,c,e)
                for l,r in _bond(a,b,ceil((b-a)/.66),False):
                    self.along('coping',axis,l,r,self.h-.10,self.h,c,e)

                inner, outside = sorted((side*cross,side*(outer_cross-.34)))
                # The longitudinal strips own the roof corners; the returns stop at them.
                limit = outer_span-.34 if axis == 'x' else span
                bounds = (-limit,limit,inner,outside) if axis == 'x' else (inner,outside,-limit,limit)
                self.slab('terrace',*bounds,deck-.18,deck,module=.64)
                for l,r in _bond(-limit,limit,ceil(2*limit/.58),False):
                    m = (l+r)/2
                    far = side*(outer_cross-.15)
                    near = side*(cross+.10)
                    self.along('joist',axis,m-.06,m+.06,deck-.34,deck-.18,*sorted((near,far)))
        # Fill the four corners under the intersecting arcade heads on separate piers.
        for sx in (-1,1):
            for sz in (-1,1):
                a,b = sorted((sx*x,sx*(x+BAND)))
                c,dz = sorted((sz*z,sz*(z+BAND)))
                self.masonry('pier','x',a,b,PAVING,deck-.18,c,dz)

        # Diagonal two-tone cuts inset into a continuous rectangular paving border.
        for axis, span, cross in (('x',x,z),('z',z,x)):
            reach = span-.38 if axis == 'z' else span
            for side in (-1,1):
                c,e = sorted((side*(cross-.38),side*cross))
                for index,(a,b) in enumerate(_bond(-reach,reach,ceil(2*reach/.28),False)):
                    corners = [(a,c),(b,c),(b,e),(a,e)]
                    if index % 2:
                        corners = corners[1:]+corners[:1]
                    self.mesh('mosaic',hull([(u,y,v) if axis == 'x' else (v,y,u)
                                             for u,v in corners[:3] for y in (PAVING,PAVING+.025)]))
        # An octagonal basin remains hollow above its tiled bed.
        radius = min(1.16,x*.45,z*.45)
        def octagon(r):
            return [(r*cos(i*pi/4),r*sin(i*pi/4)) for i in range(8)]
        outer, inner = octagon(radius), octagon(radius-.16)
        self.mesh('basin_floor',hull([(u,y,v) for u,v in inner for y in (PAVING,PAVING+.10)]))
        for i in range(8):
            j = (i+1)%8
            self.mesh('basin',hull([(u,y,v) for u,v in (outer[i],outer[j],inner[j],inner[i])
                                   for y in (PAVING,PAVING+.46)]), side=i)
        return self.document(dict(court_width=2*x,court_depth=2*z,arcade_bays=bays,
                                  spring_height=spring,rise_ratio=rise))


def build_document(request):
    return Riad(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return set(SUBSTANCES.values())


def rule_checks(document, form):
    model = Riad(document.request)
    x,z,spring,rise = model.layout()
    for axis, span, cross in (('x',x,z),('z',z,x)):
        for side in (-1,1):
            model.arcade(axis,side,span,cross,spring,rise,model.h-.73)

    def signature(p):
        return (tuple(p.parameters.get(k) for k in ('axis','side','bay','stone')),
                tuple(round(v,6) for v in (*p.position,*p.dimensions)))

    actual = [p for p in document.placements if p.role == 'arch']
    expected = Counter(map(signature,(p for p in model.placements if p.role == 'arch')))
    seen = Counter(map(signature,actual))
    yield ('riad_arcade', seen == expected, 'All galleries have complete arch rings.',
           'Missing, duplicated or displaced arch stones.',
           [p.id for p in actual if seen[signature(p)] > expected[signature(p)]])
    blocked = [p.id for p in document.placements
               if p.position[1]+p.dimensions[1]/2 > .70
               and abs(p.position[0])-p.dimensions[0]/2 < x-1e-6
               and abs(p.position[2])-p.dimensions[2]/2 < z-1e-6]
    yield ('riad_open_court', not blocked, 'The courtyard is open to the sky.',
           'A member intrudes into the courtyard sky opening.', blocked)
