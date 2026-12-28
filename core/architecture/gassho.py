"""Shirakawa-go inspired gasshō-zukuri farmhouse with a clear attic."""
from collections import Counter
import math
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('gassho', '1.0.0', 'Gasshō Farmhouse Architect')
PRODUCT = STYLE = 'shirakawa-gassho-farmhouse'
SIZE = {'width': (6, 10), 'height': (8, 13), 'depth': (9, 24)}
VARIANTS = ('golden-thatch-and-cedar', 'weathered-thatch-and-smoked-cedar')
KINDS = dict(pad='wall', post='beam', sill='beam', plate='beam', tie='beam',
             rafter='beam', collar='beam', purlin='beam', board='wall',
             attic_joist='beam', attic_floor='floor', shutter='wall', thatch='roof')
DEFAULT_SUBSTANCE = 'cedar'
SUBSTANCES = {'pad': 'granite', 'thatch': 'thatch'}
FORMS = {PRODUCT: form(PRODUCT, 'Steep thatched farmhouse with timber frames and a ventilated attic.',
                       (8, 10, 14), VARIANTS, KINDS, lines={}, size=SIZE)}


class Farmhouse(Composer):
    module = sys.modules[__name__]
    SIZE = (6, 24)
    TIMBER_KINDS = frozenset({'beam', 'floor'})

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        x, z = self.w/2-.52, self.d/2-.55
        bays = math.ceil(2*z/(2.55*self.vary('frame-spacing', .11)))
        rise = min(self.w/2*1.34*self.vary('roof-pitch', .08), self.h-2.9)
        return x, tuple(-z+2*z*i/bays for i in range(bays+1)), rise/(self.w/2)

    def compose(self):
        x, grid, pitch = self.layout()
        z = grid[-1]
        old = self.variant == VARIANTS[1]
        self.PALETTE = dict(pad=(126,122,114,255), beam=(77,57,42,255),
                            board=(90,75,61,255) if old else (152,114,78,255),
                            floor=(134,103,73,255), shutter=(66,51,40,255),
                            thatch=(115,105,83,255) if old else (175,145,89,255))

        def roof(u):
            return self.h-pitch*abs(u)

        def slope(role, l, r, a, b, drop, thickness, **tags):
            yl, yr = roof(l)-drop, roof(r)-drop
            points = [(l,yl-thickness),(r,yr-thickness),(r,yr),(l,yl)]
            self.mesh(role, oriented_profile(points,b-a,'x',0,(a+b)/2), **tags)

        plate = roof(x)-.59
        floor = plate-.20
        for i, at in enumerate(grid):
            for side in (-1,1):
                u = side*(x-.12)
                self.member('pad',u-.19,u+.19,0,.25,at-.18,at+.18)
                self.member('post',u-.12,u+.12,.25,plate,at-.11,at+.11)
                l,r = sorted((0,side*self.w/2))
                slope('rafter',l,r,at-.095,at+.095,.32,.25,frame=i,side=side)
            self.member('tie',-x,x,floor-.22,floor,at-.10,at+.10)
            collar = roof(x*.55)-.48
            self.member('collar',-x*.55,x*.55,collar-.18,collar,at-.08,at+.08)
        for a,b in zip(grid,grid[1:]):
            for side in (-1,1):
                l,r = sorted((side*x,side*(x-.24)))
                self.member('sill',l,r,.25,.44,a,b)
                self.member('plate',l,r,plate-.17,plate,a,b)
                n = math.ceil((b-a-.22)/.25)
                for j in range(n):
                    lo = a+.11+(b-a-.22)*j/n
                    hi = a+.11+(b-a-.22)*(j+1)/n
                    outer_l, outer_r = (r-.08,r) if side > 0 else (l,l+.08)
                    self.member('board',outer_l,outer_r,.44,plate-.17,lo,hi-.004)
            n = math.ceil((b-a)/.45)
            for j in range(n):
                lo, hi = a+(b-a)*j/n, a+(b-a)*(j+1)/n
                self.member('attic_joist',-x,x,floor-.16,floor,lo,lo+.065)
                self.member('attic_floor',-x,x,floor,floor+.07,lo,hi)
            for side in (-1,1):
                for j in range(1,5):
                    u = side*(self.w/2)*j/5
                    y = roof(u)-.32
                    self.member('purlin',u-.065,u+.065,y-.12,y,a,b)

        # Gable-end attic lights: actual gaps between spaced timber shutters.
        for end in (-1,1):
            a,b = sorted((end*z,end*(z+.10)))
            for l,r in ((-x,-.65),(-.65,0),(0,.65),(.65,x)):
                central = max(abs(l),abs(r)) <= .65
                n = math.ceil((r-l)/.24)
                for j in range(n):
                    lo,hi = l+(r-l)*j/n,l+(r-l)*(j+1)/n
                    if not (end < 0 and central):
                        self.member('board',lo,hi-.004,.25,floor,a,b)
                    if central:
                        self.member('board',lo,hi-.004,floor,floor+.36,a,b)
                    yl,yr = roof(lo)-.58,roof(hi-.004)-.58
                    bottom = floor+1.42 if central else floor
                    self.mesh('board',oriented_profile([(lo,bottom),(hi-.004,bottom),
                              (hi-.004,yr),(lo,yl)],b-a,'x',0,(a+b)/2))
            for j in range(7):
                u = -.57+j*.19
                self.member('shutter',u-.028,u+.028,floor+.36,floor+1.42,a,b)

        # Thick overlapping bands run from eaves to ridge, with staggered seams.
        courses = math.ceil(self.w/2/.38)
        for side in (-1,1):
            for k in range(courses):
                l,r = sorted((side*self.w/2*k/courses,
                              side*min(self.w/2,self.w/2*(k+1)/courses+.065)))
                a = -self.d/2
                b = a+(.62 if k%2 else 1.24)
                while a < self.d/2-1e-8:
                    if b > self.d/2-.14:
                        b = self.d/2
                    slope('thatch',l,r,a,b,.008*k,.32,course=k,side=side)
                    a,b = b,b+1.24
        return self.document({'frame_count': len(grid), 'roof_pitch': pitch})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values()}


def build_document(request):
    return Farmhouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    house = Farmhouse(document.request)
    x, grid, pitch = house.layout()
    rafters = [p for p in document.placements if p.role == 'rafter']
    actual = Counter((p.parameters.get('frame'),p.parameters.get('side')) for p in rafters)
    expected = Counter((i,side) for i in range(len(grid)) for side in (-1,1))
    yield ('paired_principals', actual == expected, 'Every frame has paired principal rafters.',
           'A frame is missing a principal rafter or has a duplicate.', [p.id for p in rafters])
    def blockers(probes):
        return [p.id for p in document.placements if any(all(
            abs(a-b) < d/2-1e-6 for a,b,d in zip(p.position,probe,p.dimensions))
            for probe in probes)]

    # The collar and diagonal rafters sit behind the ventilated end screens.
    blocked = blockers([(0,1.5,grid[0]-.098)])
    yield ('open_gable_entry', not blocked, 'The front gable entry is open.',
           'The front gable entry is blocked.', blocked)
    floor = house.h-pitch*x-.79
    blocked = blockers([(u,floor+.8,z) for u in (-.475,-.285,-.095,.095,.285,.475)
                        for z in (grid[0]-.098,grid[-1]+.098)])
    yield ('open_attic_lights', not blocked, 'Both gables have open attic lights.',
           'An attic light is blocked.', blocked)
