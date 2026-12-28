"""Galician granite hórreo with ventilated stone walls and rodent stops."""
from collections import Counter
import math
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('horreo', '1.0.0', 'Galician Hórreo Architect')
PRODUCT = STYLE = 'galician-granite-horreo'
SIZE = {'width': (2.3, 3.5), 'height': (3.8, 5.2), 'depth': (4.8, 14)}
VARIANTS = ('granite-and-slate', 'granite-and-clay-tile')
KINDS = dict(foot='wall', cap='wall', sill='beam', deck='floor', post='wall',
             slat='wall', lintel='beam', gable='wall', purlin='beam',
             rafter='beam', tile='roof', finial='wall')
DEFAULT_SUBSTANCE = 'granite'
SUBSTANCES = dict(tile='slate', purlin='oak', rafter='oak')
FORMS = {PRODUCT: form(PRODUCT, 'Raised Galician grain store with open stone ventilation slots.',
                       (2.8, 4.3, 8), VARIANTS, KINDS, lines={}, size=SIZE)}
FLOOR = 1.22


class Horreo(Composer):
    module = sys.modules[__name__]
    SIZE = (2.3, 14)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        x, z = self.w/2-.26, self.d/2-.32
        bays = math.ceil(2*z/(1.85*self.vary('bay-pitch', .09)))
        grid = tuple(-z+2*z*i/bays for i in range(bays+1))
        ridge = self.h-.49
        pitch = .44*self.vary('roof-pitch', .13)
        return x, grid, ridge, pitch

    def substance(self, role, kind):
        if role == 'tile' and self.variant == VARIANTS[1]:
            return 'clay-roof-tile'
        return super().substance(role, kind)

    def compose(self):
        x, grid, ridge, pitch = self.layout()
        z = grid[-1]
        self.PALETTE = dict(wall=(171,165,150,255), cap=(190,183,165,255),
                            slat=(159,153,138,255), beam=(179,173,153,255),
                            purlin=(91,65,48,255), rafter=(107,76,53,255),
                            tile=(79,87,96,255) if self.variant == VARIANTS[0] else (165,88,63,255))

        def roof(u):
            return ridge-pitch*abs(u)

        def profile(role, points, a, b, **tags):
            self.mesh(role, oriented_profile(points, b-a, 'x', 0, (a+b)/2), **tags)

        def slope(role, l, r, a, b, drop, thickness, **tags):
            yl, yr = roof(l)-drop, roof(r)-drop
            profile(role, [(l,yl-thickness),(r,yr-thickness),(r,yr),(l,yl)], a,b,**tags)

        def stone_stack(role, l, r, low, high, a, b, **tags):
            courses = math.ceil((high-low)/.72)
            for i in range(courses):
                self.member(role,l,r,low+(high-low)*i/courses,
                            low+(high-low)*(i+1)/courses,a,b,course=i,**tags)

        top = roof(x)-.20
        for i, at in enumerate(grid):
            for side in (-1, 1):
                u = side*(x-.12)
                profile('foot', [(u-.19,0),(u+.19,0),(u+.13,.80),(u-.13,.80)],
                        at-.15,at+.15, frame=i, side=side)
                self.member('cap',u-.29,u+.29,.80,.95,at-.26,at+.26,frame=i,side=side)
                stone_stack('post',u-.12,u+.12,FLOOR,top,at-.11,at+.11,frame=i,side=side)
            for side in (-1, 1):
                l,r = sorted((0,side*self.w/2))
                slope('rafter',l,r,at-.055,at+.055,.08,.12,frame=i,side=side)
        for bay,(a,b) in enumerate(zip(grid,grid[1:])):
            self.member('deck',-x,x,1.08,FLOOR,a-.11 if bay == 0 else a,
                        b+.11 if bay == len(grid)-2 else b)
            for side in (-1,1):
                l,r = sorted((side*x,side*(x-.24)))
                sa,sb = a-.11 if bay == 0 else a, b+.11 if bay == len(grid)-2 else b
                self.member('sill',l,r,.95,1.08,sa,sb)
                self.member('lintel',l,r,top-.17,top,sa,sb)
                count = math.ceil((b-a-.22)/.23)
                for j in range(count):
                    at = a+.11+(b-a-.22)*(j+.5)/count
                    half = (b-a-.22)/count*.32
                    stone_stack('slat',l,r,FLOOR,top-.17,at-half,at+half,bay=bay,side=side)
        for u in (-x+.12,0,x-.12):
            y = roof(u)-.20
            self.member('purlin',u-.055,u+.055,y-.10,y,-z-.12,z+.12)

        # Entry in the front gable; no permanent steps bypass the rodent stops.
        for end in (-1,1):
            a,b = sorted((end*(z-.08),end*(z+.11)))
            for l,r in ((-x,-.37),(-.37,0),(0,.37),(.37,x)):
                low = FLOOR+1.32 if end == -1 and max(abs(l),abs(r)) <= .37 else FLOOR
                # Course the gable, cutting the top stones to the rake.
                yl, yr = roof(l)-.20, roof(r)-.20
                spring = min(yl,yr)
                stone_stack('gable',l,r,low,spring,a,b)
                tip = (r,yr) if yr > yl else (l,yl)
                profile('gable',[(l,spring),(r,spring),tip],a,b)

        # Lapped courses with staggered end joints.
        courses = math.ceil(self.w/2/.29)
        for side in (-1,1):
            for j in range(courses):
                l,r = sorted((side*self.w/2*j/courses,
                              side*min(self.w/2,self.w/2*(j+1)/courses+.045)))
                length = .47
                cuts = [-self.d/2]
                at = cuts[0]+length*(.5 if j%2 else 1)
                while at < self.d/2-.07:
                    cuts.append(at)
                    at += length
                cuts.append(self.d/2)
                for a,b in zip(cuts,cuts[1:]):
                    slope('tile',l,r,a,b,.018*j,.075,course=j,side=side)
        for end in (-1,1):
            at = end*z
            self.member('finial',-.16,.16,ridge-.12,ridge+.06,at-.11,at+.11)
            if end < 0:
                self.member('finial',-.048,.048,ridge+.06,self.h,at-.045,at+.045)
                self.member('finial',-.18,.18,ridge+.29,ridge+.37,at-.044,at+.044)
            else:
                profile('finial',[(-.12,ridge+.06),(.12,ridge+.06),(0,self.h-.04)],at-.08,at+.08)
        return self.document({'storage_bays': len(grid)-1, 'roof_pitch': pitch})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, 'clay-roof-tile', *SUBSTANCES.values()}


def build_document(request):
    return Horreo(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    x, grid, ridge, pitch = Horreo(document.request).layout()
    supports = [p for p in document.placements if p.role in ('cap','foot')]
    expected = Counter((role,i,side) for role in ('cap','foot')
                       for i in range(len(grid)) for side in (-1,1))
    actual = Counter((p.role,p.parameters.get('frame'),p.parameters.get('side')) for p in supports)
    yield ('raised_supports', actual == expected, 'Every frame has paired capped supports.',
           'A frame is missing a support or projecting cap, or has a duplicate.', [p.id for p in supports])
    # Probe the clear strip at every internal joint between stone slats.
    probes = []
    for a,b in zip(grid,grid[1:]):
        count = math.ceil((b-a-.22)/.23)
        for j in range(1,count):
            probes.append(a+.11+(b-a-.22)*j/count)
    y = (FLOOR+ridge-pitch*x-.37)/2
    blocked = [p.id for p in document.placements if abs(p.position[1]-y) < p.dimensions[1]/2-1e-6
               and any(abs(p.position[0]-s*(x-.12)) < p.dimensions[0]/2-1e-6 for s in (-1,1))
               and any(abs(p.position[2]-v) < p.dimensions[2]/2-1e-6 for v in probes)]
    yield ('open_ventilation', not blocked, 'The long walls have open ventilation slots.',
           'A ventilation slot is blocked.', blocked)
