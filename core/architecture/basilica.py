"""Roman civic basilica: trabeated nave arcades, side aisles and clerestory."""
import math
import sys
from collections import Counter

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('basilica', '1.0.0', 'Roman Civic Basilica Architect')
PRODUCT = STYLE = 'roman-civic-basilica'
SIZE = {'width': (12, 24), 'height': (9, 16), 'depth': (18, 54)}
VARIANTS = ('limestone-and-red-tile', 'brick-and-buff-tile')
KINDS = dict(wall='wall', base='wall', pier='wall', capital='wall', architrave='beam',
             tie='beam', rafter='beam', purlin='beam', tile='roof')
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = dict(architrave='oak', tie='oak', rafter='oak', purlin='oak', tile='clay-roof-tile')
FORMS = {PRODUCT: form(PRODUCT, 'Roman civic hall with a tall lit nave and two lean-to aisles.',
                      (16, 12, 32), VARIANTS, KINDS, lines={}, size=SIZE)}
FRAME_ROLES = ('base', 'pier', 'capital', 'tie', 'rafter')


class Basilica(Composer):
    module = sys.modules[__name__]

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        nave = self.w * .25
        eave = self.h - nave * .43 * self.vary('roof-rise', .09)
        end = self.d/2 - .62
        bays = math.ceil(2*end / (3.65 * self.vary('bay-spacing', .09)))
        return nave, eave, [-end + 2*end*i/bays for i in range(bays+1)]

    def substance(self, role, kind):
        if role in ('wall', 'pier') and self.variant == VARIANTS[1]:
            return 'fired-clay-brick'
        return super().substance(role, kind)

    def compose(self):
        nave, eave, grid = self.layout()
        outside = self.w/2
        aisle_high, aisle_low = eave*.67, eave*.49
        window_low, window_high = aisle_high+.22, eave-.48
        buff = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (215, 196, 161, 255))
        self.PALETTE.update(dict.fromkeys(('architrave', 'tie', 'rafter', 'purlin'), (102, 68, 43, 255)))
        self.PALETTE.update(wall=(163, 99, 74, 255) if buff else (190, 173, 145, 255),
                            pier=(167, 104, 80, 255) if buff else (210, 189, 150, 255),
                            tile=(188, 141, 91, 255) if buff else (153, 73, 51, 255))

        def courses(a, b, lo, hi, cross, axis, thick=.44):
            if b-a < 1e-7 or hi-lo < 1e-7:
                return
            rows = math.ceil((hi-lo)/.32)
            for i in range(rows):
                y, yy = (lo+(hi-lo)*k/rows for k in (i,i+1))
                for l,r in _bond(a,b,math.ceil((b-a)/.67),i%2):
                    c,d = cross-thick/2,cross+thick/2
                    self.member('wall', *((l,r,y,yy,c,d) if axis == 'x' else (c,d,y,yy,l,r)))

        def profile(role, points, a, b, **tags):
            self.mesh(role, oriented_profile(points, b-a, 'x', 0, (a+b)/2), **tags)

        def strip(role, a, b, roof, z0, z1, drop, thickness, **tags):
            y, yy = roof(a)-drop, roof(b)-drop
            profile(role, [(a,y-thickness),(b,yy-thickness),(b,yy),(a,y)], z0,z1,**tags)

        def nave_roof(x):
            return self.h - (self.h-eave)*abs(x)/(nave+.36)

        def aisle_roof(x):
            return aisle_high - (aisle_high-aisle_low)*(abs(x)-nave)/(outside-nave)

        def slopes(side):
            return ((sorted((0,side*(nave+.36))), nave_roof),
                    (sorted((side*nave,side*outside)), aisle_roof))

        for i,(a,b) in enumerate(zip(grid,grid[1:])):
            mid = (a+b)/2
            for side in (-1,1):
                x = side*nave
                self.member('architrave', x-.24,x+.24,aisle_high-.32,aisle_high,a,b)
                courses(a,b,aisle_high,window_low,x,'z')
                courses(a,mid-.46,window_low,window_high,x,'z')
                courses(mid+.46,b,window_low,window_high,x,'z')
                courses(a,b,window_high,eave-.07,x,'z')
                for za,zb in _bond(a,b,math.ceil((b-a)/.67),False):
                    l,r = x-.22,x+.22
                    profile('wall', [(l,eave-.07),(r,eave-.07),
                                     (r,nave_roof(r)-.075),(l,nave_roof(l)-.075)],za,zb)
                outer = side*(outside-.47)
                outer_top = aisle_roof(outer+side*.22)-.10
                courses(a,b,0,1.45,outer,'z')
                courses(a,mid-.52,1.45,2.52,outer,'z')
                courses(mid+.52,b,1.45,2.52,outer,'z')
                courses(a,b,2.52,outer_top,outer,'z')
                for (l,r),roof in slopes(side):
                    for j in range(1, math.ceil((r-l)/1.25)):
                        at = l + j*(r-l)/math.ceil((r-l)/1.25)
                        self.member('purlin',at-.066,at+.066,roof(at)-.23,roof(at)-.09,a,b)

        # Each slope is sheathed in staggered rows of individual clay tiles.
        for side in (-1,1):
            for (l,r),roof in slopes(side):
                rows = math.ceil((r-l)/.44)
                for j in range(rows):
                    x,xx = (l+(r-l)*k/rows for k in (j,j+1))
                    for za,zb in _bond(-self.d/2,self.d/2,math.ceil(self.d/.68),j%2):
                        strip('tile',x,xx,roof,za,zb,0,.075)

        for i,z in enumerate(grid):
            self.member('tie',-nave-.18,nave+.18,eave-.35,eave-.12,z-.13,z+.13,frame=i)
            for side in (-1,1):
                x = side*nave
                for role, half, low, high in (('base',.39,0,.36),('pier',.27,.36,aisle_high-.62),
                                               ('capital',.36,aisle_high-.62,aisle_high-.32)):
                    rows = math.ceil((high-low)/.32) if role == 'pier' else 1
                    for j in range(rows):
                        y,yy = (low+(high-low)*k/rows for k in (j,j+1))
                        self.member(role,x-half,x+half,y,yy,z-half,z+half,frame=i,side=side,course=j)
                for tier,((l,r),roof) in enumerate(slopes(side)):
                    strip('rafter',l,r,roof,z-.10,z+.10,.17,.22,frame=i,side=side,tier=tier)

        for z in (grid[0],grid[-1]):
            edge = outside-.25
            courses(-edge,-1.1,0,2.65,z,'x')
            courses(1.1,edge,0,2.65,z,'x')
            courses(-1.1,1.1,2.65,3.05,z,'x',thick=.54)
            for side in (-1,1):
                for ends,roof in ((sorted((0,side*nave)),nave_roof),
                                  (sorted((side*nave,side*edge)),aisle_roof)):
                    l,r = ends
                    top = min(roof(l),roof(r))-.22
                    courses(l,r,3.05,top,z,'x')
                    for a,b in _bond(l,r,math.ceil((r-l)/.68),False):
                        base = min(roof(a),roof(b))-.22
                        courses(a,b,top,base,z,'x')
                        profile('wall',[(a,base),(b,base),(b,roof(b)-.075),(a,roof(a)-.075)],z-.22,z+.22)
        return self.document({'bays':len(grid)-1, 'nave_width':2*nave, 'clerestory_sill':window_low})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values(), 'fired-clay-brick'}


def build_document(request):
    return Basilica(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    # Recompute the required structural stations rather than trusting document metadata.
    architect = Basilica(document.request)
    _, eave, grid = architect.layout()
    pier_rows = math.ceil((eave*.67-.62-.36)/.32)
    expected = Counter()
    for i in range(len(grid)):
        expected['tie',i,None,None,None] = 1
        for side in (-1,1):
            for role in ('base','capital'):
                expected[role,i,side,None,0] = 1
            for j in range(pier_rows):
                expected['pier',i,side,None,j] = 1
            for tier in (0,1):
                expected['rafter',i,side,tier,None] = 1
    members = [p for p in document.placements if p.role in FRAME_ROLES]
    actual = Counter((p.role, *(p.parameters.get(k) for k in ('frame','side','tier','course'))) for p in members)
    yield ('basilica_frames', actual == expected, 'Nave and aisle frames are complete.',
           'Missing or duplicate frame member.', [p.id for p in members])
    blocked = [p.id for p in document.placements if abs(p.position[0])-p.dimensions[0]/2 < 1.05
               and p.position[1]-p.dimensions[1]/2 < 2.6]
    yield ('clear_nave', not blocked, 'The nave connects both end portals.', 'Obstruction on the nave axis.', blocked)
