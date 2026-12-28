"""English raised granary on mushroom-shaped staddle stones."""
import math
import sys
from collections import Counter

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('staddle', '1.0.0', 'English Staddle Granary Architect')
PRODUCT = STYLE = 'english-staddle-granary'
SIZE = {'width': (4, 7), 'height': (4.5, 6.5), 'depth': (5, 18)}
VARIANTS = ('tarred-oak-and-clay', 'silvered-oak-and-slate')
KINDS = dict(foot='wall', cap='wall', sill='beam', joist='beam', deck='floor',
             post='beam', boarding='wall', plate='beam', tie='beam', rafter='beam', tile='roof')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(foot='limestone', cap='limestone', tile='clay-roof-tile')
FORMS = {PRODUCT: form(PRODUCT, 'English boarded granary raised on projecting staddle caps.',
                      (5, 5.1, 9), VARIANTS, KINDS, lines={}, size=SIZE)}
FLOOR = 1.12


class Granary(Composer):
    module = sys.modules[__name__]
    SIZE = (4, 18)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        x, z = self.w/2-.34, self.d/2-.36
        bays = math.ceil(2*z / (2.4*self.vary('bay-spacing', .09)))
        grid = [-z + 2*z*i/bays for i in range(bays+1)]
        rise = self.w/2 * self.vary('roof-pitch', .13) * .72
        # Keep the end tie above the loading doorway at low envelopes.
        rise = min(rise, (self.h - FLOOR - 1.86 - .40) * (self.w/2) / x)
        return x, grid, rise

    def substance(self, role, kind):
        if role == 'tile' and self.variant == VARIANTS[1]:
            return 'slate'
        return super().substance(role, kind)

    def compose(self):
        x, grid, rise = self.layout()
        z = grid[-1]
        pale = self.variant == VARIANTS[1]
        self.PALETTE = dict(foot=(143,137,122,255), cap=(172,166,148,255),
                            boarding=(152,146,130,255) if pale else (63,49,39,255),
                            beam=(92,73,54,255), floor=(131,108,81,255),
                            tile=(77,87,96,255) if pale else (159,81,53,255))

        def roof(u):
            return self.h - rise * abs(u)/(self.w/2)

        def profile(role, points, a, b, **tags):
            self.mesh(role, oriented_profile(points, b-a, 'x', 0, (a+b)/2), **tags)

        def roofing(role, l, r, a, b, drop, thickness, **tags):
            yl, yr = roof(l)-drop, roof(r)-drop
            profile(role, [(l,yl-thickness),(r,yr-thickness),(r,yr),(l,yl)], a,b,**tags)

        bearing = x-.24
        for i, at in enumerate(grid):
            for side in (-1, 1):
                u = side*bearing
                profile('foot', [(u-.20,0),(u+.20,0),(u+.125,.64),(u-.125,.64)],
                        at-.17,at+.17, frame=i,side=side)
                profile('cap', [(u-.31,.64),(u+.31,.64),(u+.25,.81),(u-.25,.81)],
                        at-.28,at+.28, frame=i,side=side)
                xx = side*(x-.085)
                self.member('post', xx-.085,xx+.085,FLOOR,roof(x)-.18,at-.085,at+.085)
            self.member('tie', -x,x,roof(x)-.36,roof(x)-.19,at-.09,at+.09)
            for side in (-1,1):
                l,r = sorted((0,side*self.w/2))
                roofing('rafter',l,r,at-.075,at+.075,.08,.19,frame=i,side=side)
        for a,b in zip(grid,grid[1:]):
            for side in (-1,1):
                u = side*bearing
                self.member('sill',u-.13,u+.13,.81,.99,a,b)
                l,r = sorted((side*x,side*(x-.17)))
                self.member('plate',l,r,roof(x)-.35,roof(x)-.18,a,b)
                for za,zb in _bond(a,b,math.ceil((b-a)/.24),False):
                    self.member('boarding',l,r,FLOOR,roof(x)-.18,za,zb-.008)
        joists = _bond(-z-.085,z+.085,math.ceil((2*z+.17)/.42),False)
        seams = [(a + min(a+.10,b))/2 for a,b in joists]
        for a,b in joists:
            self.member('joist',-x,x,.99,1.07,a,min(a+.10,b))
        for i,(a,b) in enumerate(_bond(-x,x,math.ceil(2*x/.22),False)):
            cuts = [-z-.085, *seams[6+3*(i%2)::12], z+.085]
            for za,zb in zip(cuts,cuts[1:]):
                self.member('deck',a,b,1.07,FLOOR,za,zb)

        # The front loading door is raised with the floor, so a removable
        # access ladder need not provide a permanent bypass around the stones.
        door_top = FLOOR+1.86
        for end in (-1,1):
            a,b = sorted((end*(z+.085),end*(z-.025)))
            runs = ((-x,-.55),(-.55,0),(0,.55),(.55,x)) if end < 0 else ((-x,0),(0,x))
            for l,r in runs:
                for ll,rr in _bond(l,r,math.ceil((r-l)/.22),False):
                    low = door_top if end < 0 and -.55 <= l and r <= .55 else FLOOR
                    profile('boarding',[(ll,low),(rr-.008,low),(rr-.008,roof(rr-.008)-.08),
                                        (ll,roof(ll)-.08)],a,b)
        for side in (-1,1):
            l,r = sorted((0,side*self.w/2))
            for i,(a,b) in enumerate(_bond(l,r,math.ceil((r-l)/.32),False)):
                for za,zb in _bond(-self.d/2,self.d/2,math.ceil(self.d/.58),i%2):
                    roofing('tile',a,b,za,zb,0,.08)
        return self.document({'staddle_pairs':len(grid), 'floor_height':FLOOR})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, 'slate', *SUBSTANCES.values()}


def build_document(request):
    return Granary(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    x, grid, _ = Granary(document.request).layout()
    stones = [p for p in document.placements if p.role in ('foot','cap')]
    expected = Counter((role,i,side) for role in ('foot','cap') for i in range(len(grid)) for side in (-1,1))
    actual = Counter()
    for p in stones:
        i, side = (p.parameters.get(k) for k in ('frame','side'))
        if isinstance(i,int) and 0 <= i < len(grid) and side in (-1,1):
            y = .32 if p.role == 'foot' else .725
            if all(abs(a-b) < 1e-6 for a,b in zip(p.position,(side*(x-.24),y,grid[i]))):
                actual[p.role,i,side] += 1
    yield ('staddle_pairs', actual == expected, 'All staddle feet and caps occupy their bearing positions.',
           'A staddle member is missing, repeated, or displaced.', [p.id for p in stones])
    probes = ((0,.39,0,.5,.38,grid[-1]), (0,FLOOR+.91,grid[0]-.080,.49,.90,.004))
    blocked = [p.id for p in document.placements if any(
        all(abs(v-c) < h+w/2-1e-6 for v,c,h,w in zip(q[:3],p.position,q[3:],p.dimensions))
        for q in probes)]
    yield ('clear_granary', not blocked, 'The loading door and ventilated undercroft stay open.',
           'The loading door or undersill passage is blocked.', blocked)
