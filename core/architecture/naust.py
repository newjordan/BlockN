"""Western Norwegian timber naust: a boat shed built around its haulway."""
from collections import Counter
import math
import sys

from .historic import Composer, _bond, hull, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('naust', '1.0.0', 'Norwegian Timber Naust Architect')
PRODUCT = STYLE = 'norwegian-timber-naust'
SIZE = {'width': (4.8, 8), 'height': (4.7, 7), 'depth': (8, 24)}
VARIANTS = ('oxide-red-and-slate', 'silvered-pine-and-slate')
SCREENS = ('boarded', 'louvered')
KINDS = dict(pad='wall', runner='beam', post='beam', plate='beam', tie='beam',
             rafter='beam', purlin='beam', siding='wall', slate='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(pad='granite', slate='slate')
FORMS = {PRODUCT: form(PRODUCT, 'Timber fjord boathouse with an open shore gable and inclined haulway.',
                       (6, 5.6, 13), VARIANTS, KINDS,
                       lines={'land-gable': SCREENS}, size=SIZE)}


class Naust(Composer):
    module = sys.modules[__name__]
    SIZE = (4.7, 24)
    TIMBER_KINDS = frozenset({'beam'})

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        x, half_depth = self.w / 2 - .52, self.d / 2 - .36
        bays = math.ceil(2 * half_depth / (2.65 * self.vary('frame-spacing', .13)))
        grid = tuple(-half_depth + 2 * half_depth * i / bays for i in range(bays + 1))
        # Budget clearance to the underside of the projecting rafter too.
        pitch = min(.82 * self.vary('roof-pitch', .13), (self.h - 3.35) / x,
                    (self.h - 2.58 - .18 - .21) / (self.w/2))
        return x, grid, pitch

    def runner_top(self, z):
        # A shallow rise from the shore, capped so the back remains usable.
        return .21 + min(.78, self.d * .057) * (z + self.d / 2) / self.d

    def compose(self):
        x, grid, pitch = self.layout()
        silver = self.variant == VARIANTS[1]
        self.PALETTE = dict(pad=(117,118,112,255), beam=(94,74,57,255),
                            siding=(155,150,137,255) if silver else (143,57,43,255),
                            slate=(63,75,86,255))
        half = self.w / 2
        plate = self.h - pitch * x - .34
        screen = verse(self.request)['land-gable']

        def roof(u):
            return self.h - pitch * abs(u)

        def profile(role, points, a, b, **tags):
            self.mesh(role, oriented_profile(points, b-a, 'x', 0, (a+b)/2), **tags)

        def slope(role, l, r, a, b, drop, thickness, **tags):
            yl, yr = roof(l)-drop, roof(r)-drop
            profile(role, [(l,yl-thickness),(r,yr-thickness),(r,yr),(l,yl)], a,b,**tags)

        for i, z in enumerate(grid):
            self.member('tie', -x-.10,x+.10,plate-.18,plate+.02,z-.10,z+.10,frame=i)
            for side in (-1, 1):
                u = side*x
                self.member('pad',u-.21,u+.21,0,.34,z-.20,z+.20,frame=i,side=side)
                self.member('post',u-.10,u+.10,.34,plate,z-.10,z+.10,frame=i,side=side)
                l,r = sorted((0,side*half))
                slope('rafter',l,r,z-.085,z+.085,.18,.21,frame=i,side=side)

        for a,b in zip(grid,grid[1:]):
            for side in (-1, 1):
                u = side*x
                self.member('plate',u-.10,u+.10,plate-.12,plate+.02,a,b)
                for lo,hi in _bond(a+.10,b-.10,math.ceil((b-a-.20)/.23),False):
                    l,r = sorted((u+side*.048,u+side*.112))
                    self.member('siding',l,r,.34,plate-.08,lo,hi-.004)
                for j in range(1, math.ceil(half/.69)+1):
                    u = side*half*j/(math.ceil(half/.69)+.4)
                    slope('purlin',u-.062,u+.062,a,b,.06,.12)

        # Board the land gable in narrow pieces, leaving a band of open slats
        # in the ventilated version. The entire shore gable stays open.
        a,b = grid[-1]-.06, grid[-1]+.025
        vent_top = plate + .12
        self.member('plate', -x,x,.33,.45,b,b+.11)
        if screen == 'louvered':
            self.member('plate', -1,1,vent_top-.05,vent_top+.06,a,b+.11)
            for u in (-.88,.88):
                self.member('post',u-.04,u+.04,vent_top-.86,vent_top+.06,a-.045,b+.11,
                            gable_jamb=True)
        for edge, end in ((-x,-.88),(-.88,0),(0,.88),(.88,x)):
            vent = screen == 'louvered' and max(abs(edge),abs(end)) <= .88
            for l,r in _bond(edge,end,math.ceil((end-edge)/.23),False):
                r -= .004
                if vent:
                    self.member('siding',l,r,.34,vent_top-.84,a,b)
                bottom = vent_top if vent else .34
                profile('siding',[(l,bottom),(r,bottom),(r,roof(r)-.08),(l,roof(l)-.08)],a,b)
        if screen == 'louvered':
            for j in range(5):
                y = vent_top-.76+j*.15
                self.mesh('siding', hull([(u,y+dy+.55*(z-a),z) for u in (-.88,.88)
                                          for z in (a-.045,b+.035) for dy in (0,.047)]))

        cuts = (-self.d/2, *grid, grid[-1]+.12)
        for side in (-1, 1):
            u = side*self.w*.16
            for i,z in enumerate(grid):
                height = self.runner_top(z)-.14
                for low,high in _bond(0,height,math.ceil(height/.28),False):
                    self.member('pad',u-.17,u+.17,low,high,z-.15,z+.15,
                                bearing=i,side=side)
            for i,(a,b) in enumerate(zip(cuts,cuts[1:])):
                self.mesh('runner', hull([(v,self.runner_top(z)-drop,z) for v in (u-.085,u+.085)
                                          for z in (a,b) for drop in (0,.14)]), span=i,side=side)

        courses = math.ceil(half/.31)
        for side in (-1, 1):
            for i in range(courses):
                l,r = sorted((side*half*i/courses,side*half*(i+1)/courses))
                for a,b in _bond(-self.d/2,self.d/2,math.ceil(self.d/.48),i%2):
                    slope('slate',l,r,a,b-.003 if b < self.d/2-1e-8 else b,0,.06)
        return self.document({'frames': len(grid), 'roof_pitch': pitch, 'land_gable': screen,
                              'haulway_rise': self.runner_top(grid[-1]) - .21})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values()}


def build_document(request):
    return Naust(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    house = Naust(document.request)
    x, grid, _ = house.layout()
    for role, count, key in (('post',len(grid),'frame'),('rafter',len(grid),'frame'),
                             ('runner',len(grid)+1,'span')):
        parts = [p for p in document.placements if p.role == role and not p.parameters.get('gable_jamb')]
        actual = Counter((p.parameters.get(key),p.parameters.get('side')) for p in parts)
        expected = Counter((i,s) for i in range(count) for s in (-1,1))
        yield (f'naust_paired_{role}', actual == expected, f'Paired {role} members are complete.',
               f'A {role} member is absent or duplicated.', [p.id for p in parts])

    # Check a continuous central clearance above the runners. The principal
    # rafters' bounding boxes start above this volume even at minimum height.
    lo = (-x*.62, 1.0, -house.d/2)
    hi = (x*.62, 2.58, grid[-1]-.12)
    blocked = [p.id for p in document.placements if all(
        center+size/2 > low+1e-6 and center-size/2 < high-1e-6
        for center,size,low,high in zip(p.position,p.dimensions,lo,hi))]
    yield ('naust_open_haulway', not blocked, 'The shore gable and central haulway are clear.',
           'A member intrudes into the haulway clearance.', blocked)
