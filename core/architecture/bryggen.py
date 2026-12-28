"""Bryggen-inspired timber warehouse with stacked quay-side loading mouths."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('bryggen', '1.0.0', 'Bergen Bryggen Warehouse Architect')
PRODUCT = STYLE = 'bergen-bryggen-warehouse'
SIZE = dict(width=(5., 7.), height=(7.5, 11.), depth=(8., 20.))
VARIANTS = ('ochre-and-clay', 'oxide-red-and-slate')
PROFILES = ('single-leaf', 'double-leaf')
KINDS = dict(stone='wall', post='beam', tie='beam', joist='beam', floor='floor',
             board='wall', trim='beam', shutter='wall', rafter='beam', batten='beam',
             tile='roof', girt='beam', hoist='beam', rope='beam')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(stone='granite')
FORMS = {PRODUCT: form(PRODUCT, 'Steep quay gable with stacked timber loading doors and a projecting hoist.',
                       (5.8, 9.4, 13.), VARIANTS, KINDS, size=SIZE,
                       lines={'loading-doors': PROFILES})}


class Bryggen(Composer):
    module = sys.modules[__name__]
    SIZE = (5., 20.)

    def substance(self, role, kind):
        if role == 'tile':
            return 'slate' if self.variant == VARIANTS[1] else 'clay-roof-tile'
        return super().substance(role, kind)

    def layout(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        front, back = -d/2+.82, d/2-.28
        bays = ceil((back-front)/(2.45*self.vary('frame-pitch', .12)))
        stations = [front+(back-front)*i/bays for i in range(bays+1)]
        levels = 3 if h >= 9.2 else 2
        return w, h, d, stations, levels, verse(self.request)['loading-doors']

    def compose(self):
        w, h, d, stations, levels, profile = self.layout()
        red = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (85,58,41,255))
        self.PALETTE.update(stone=(115,118,115,255), board=(141,50,39,255) if red else (187,124,54,255),
                            trim=(227,214,177,255), shutter=(72,95,84,255),
                            tile=(58,69,78,255) if red else (152,70,49,255))
        self.PALETTE.update(rope=(181,158,110,255))
        half, x = w/2, w/2-.28
        front, back = stations[0], stations[-1]
        pitch = min(1.14*self.vary('roof-pitch', .09), (h-(.46+levels*2.15+.22))/x)
        eave = h-pitch*x-.17
        sill = .46
        ys = [sill+(eave-sill)*i/levels for i in range(levels+1)]
        opening = .62 if profile == PROFILES[0] else .79

        def roof(u):
            return h-pitch*abs(u)

        def prism(role, points, a, b, **tags):
            self.mesh(role, oriented_profile(points, b-a, 'x', 0, (a+b)/2), **tags)

        def slope(role, l, r, a, b, drop, thick, **tags):
            yl, yr = roof(l)-drop, roof(r)-drop
            prism(role, [(l,yl-thick),(r,yr-thick),(r,yr),(l,yl)], a,b, **tags)

        for a,b in ((front-.10,front+.10),(back-.10,back+.10)):
            for l,r in _bond(-x-.10,x+.10,ceil(2*x/.59),False):
                self.member('stone',l,r-.006,0,.33,a,b)
        for i,z in enumerate(stations):
            for side in (-1,1):
                u = side*x
                self.member('stone',u-.13,u+.13,0,.33,z-.12,z+.12)
                self.member('post',u-.09,u+.09,.33,eave,z-.09,z+.09,frame=i)
                l,r = sorted((0,side*half))
                rz = z+.12 if i == 0 else z
                slope('rafter',l,r,rz-.085,rz+.085,.14,.15,frame=i,side=side)
            self.member('tie',-x,x,eave-.13,eave,z-.085,z+.085,frame=i)

        for i,(a,b) in enumerate(zip(stations,stations[1:])):
            for side in (-1,1):
                u = side*x
                for lo,hi in _bond(a,b,ceil((b-a)/.235),False):
                    self.member('board',u-.043,u+.043,sill,eave,lo,hi-.003,bay=i)
            for level,y in enumerate(ys[:-1]):
                for side in (-1,1):
                    u = side*x
                    self.member('girt',u-.095,u+.095,y-.25,y-.13,a,b,bay=i,level=level)
                for z in (a,(a+b)/2):
                    self.member('joist',-x,x,y-.13,y-.026,z-.045,z+.045,bay=i,level=level)
                for l,r in _bond(-x,x,ceil(2*x/.24),False):
                    self.member('floor',l,r-.003,y-.026,y,a,b,bay=i,level=level)

        for z, quay in ((front,True),(back,False)):
            ranges = [(-x,-opening),(-opening,opening),(opening,x)] if quay else [(-x,x)]
            for left,right in ranges:
                middle = quay and left == -opening
                for l,r in _bond(left,right,ceil((right-left)/.22),False):
                    r -= .003
                    for level,(y,top) in enumerate(zip(ys,ys[1:])):
                        bottom = y+1.88 if middle else y
                        self.member('board',l,r,bottom,top,z-.05,z+.05,quay=quay,level=level)
            for left,right in ((-x,0),(0,x)):
                for l,r in _bond(left,right,ceil(x/.22),False):
                    r -= .003
                    prism('board',[(l,eave),(r,eave),(r,roof(r)-.15),(l,roof(l)-.15)],z-.05,z+.05)
        for level,y in enumerate(ys[:-1]):
            for side in (-1,1):
                u = side*opening
                self.member('trim',u-.045,u+.045,y,y+1.94,front-.085,front+.03,level=level)
                if side == 1 or profile == PROFILES[1]:
                    l,r = sorted((u+side*.045,u+side*(2*opening if profile == PROFILES[0] else opening)))
                    for lo,hi in _bond(l,r,ceil((r-l)/.17),False):
                        self.member('shutter',lo,hi-.002,y+.04,y+1.82,front-.115,front-.046,level=level)
            self.member('trim',-opening-.07,opening+.07,y+1.88,y+1.97,front-.09,front+.05,level=level)
        self.member('hoist',-.10,.10,eave+.38,eave+.59,-d/2,stations[1]+.08)
        self.member('rope',-.014,.014,eave-.45,eave+.40,-d/2+.05,-d/2+.078)

        courses = ceil(half/.32)
        for side in (-1,1):
            for i in range(courses):
                l,r = sorted((side*half*i/courses,side*half*(i+1)/courses))
                for a,b in zip(stations,stations[1:]):
                    u = (l+r)/2
                    slope('batten',u-.03,u+.03,a,b,.055,.088)
                for a,b in _bond(-d/2,d/2,ceil(d/.49),i%2):
                    slope('tile',l,r,a,b-.003 if b < d/2-1e-8 else b,0,.055)
        return self.document(dict(loading_doors=profile, storeys=levels, frame_bays=len(stations)-1,
                                  roof_pitch=pitch, opening_width=2*opening))


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values(), 'clay-roof-tile', 'slate'}


def build_document(request):
    return Bryggen(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    def seats(parts, roles):
        return Counter((p.role, tuple(round(v, 7) for v in (*p.position,*p.dimensions)))
                       for p in parts if p.role in roles)

    model = Bryggen(document.request)
    _, _, _, stations, levels, profile = model.layout()
    expected = model.compose().placements
    for code, roles in [('quay_loading_gear', {'shutter','hoist','rope','trim'}),
                        ('warehouse_frame', {'post','tie','joist','rafter','batten','floor','girt'})]:
        yield (code, seats(document.placements, roles) == seats(expected, roles),
               'All members occupy their designed seats.', 'A designed member is absent or displaced.', [])
    half = .62 if profile == PROFILES[0] else .79
    front = stations[0]
    floors = sorted({round(p.position[1]+p.dimensions[1]/2, 7) for p in expected if p.role == 'floor'})
    blockers = []
    for p in document.placements:
        x,y,z = p.position
        dx,dy,dz = (n/2 for n in p.dimensions)
        if (abs(x)-dx < half-.055 and abs(z-front)-dz < .025
                and any(y+dy > f+.04 and y-dy < f+1.86 for f in floors)):
            blockers.append(p.id)
    yield ('open_loading_stack', len(floors)==levels and not blockers,
           'Each quay-side loading mouth is clear.', 'A loading mouth is obstructed.', blockers)
