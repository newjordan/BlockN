"""Late-medieval English great hall with open oak hammerbeam frames."""
import math
import sys
from collections import Counter

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('hammerhall', '1.0.0', 'English Hammerbeam Hall Architect')
PRODUCT = STYLE = 'english-hammerbeam-hall'
SIZE = {'width': (8, 14), 'height': (9, 16), 'depth': (15, 48)}
VARIANTS = ('limestone-and-lead', 'sandstone-and-slate')
KINDS = dict(wall='wall', buttress='wall', tracery='wall', glazing='window',
             wallpost='beam', brace='beam', hammerbeam='beam', hammerpost='beam',
             rafter='beam', collar='beam', purlin='beam', covering='roof')
TIMBER = ('wallpost', 'brace', 'hammerbeam', 'hammerpost', 'rafter', 'collar', 'purlin')
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = dict.fromkeys(TIMBER, 'oak') | {'covering': 'lead-sheet', 'glazing': 'window-glass'}
FORMS = {PRODUCT: form(PRODUCT, 'Perpendicular great hall with an open oak hammerbeam roof.',
                      (11, 12, 27), VARIANTS, KINDS, lines={}, size=SIZE)}


class Hall(Composer):
    module = sys.modules[__name__]

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        wall = self.w / 2 - .66
        eave = self.h - min(self.h - 4.5, self.w * .46 * self.vary('roof-rise', .08))
        end = self.d / 2 - .34
        bays = math.ceil(2 * end / (3.8 * self.vary('bay-spacing', .08)))
        return wall, eave, [-end + 2*end*i/bays for i in range(bays+1)]

    def substance(self, role, kind):
        if self.variant == VARIANTS[1] and role not in (*TIMBER, 'glazing'):
            return 'slate' if role == 'covering' else 'sandstone'
        return super().substance(role, kind)

    def compose(self):
        wall, eave, grid = self.layout()
        edge = wall + .33
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (168, 132, 102, 255) if warm else (198, 190, 170, 255))
        self.PALETTE.update(dict.fromkeys(TIMBER, (105, 72, 46, 255)))
        self.PALETTE.update(glazing=(74, 109, 113, 255), covering=(67, 75, 87, 255) if warm else (108, 115, 120, 255))

        def roof(x):
            return self.h - abs(x)*(self.h-eave)/edge

        def courses(role, a, b, low, high, cross, thick, axis):
            rows = math.ceil((high-low)/.38)
            for j in range(rows):
                y, yy = (low+(high-low)*k/rows for k in (j,j+1))
                for u,v in _bond(a,b,math.ceil((b-a)/.72),j%2):
                    c,d = cross-thick/2,cross+thick/2
                    self.member(role, *((u,v,y,yy,c,d) if axis == 'x' else (c,d,y,yy,u,v)))

        def profile(role, points, depth, z, **params):
            self.mesh(role, oriented_profile(points, depth, 'x', 0, z), **params)

        def timber(role, a, b, size, z, **params):
            length = math.dist(a,b)
            dx,dy = -(b[1]-a[1])*size/(2*length), (b[0]-a[0])*size/(2*length)
            profile(role, [(a[0]+dx,a[1]+dy),(b[0]+dx,b[1]+dy),
                           (b[0]-dx,b[1]-dy),(a[0]-dx,a[1]-dy)], size,z,**params)

        for i,(a,b) in enumerate(zip(grid,grid[1:])):
            mid = (a+b)/2
            sill, head = 1.25, eave-.48
            for side in (-1,1):
                x = side*wall
                courses('wall',a,b,0,sill,x,.52,'z')
                courses('wall',a,b,head,eave-.08,x,.52,'z')
                for l,r in ((a,mid-.86),(mid+.86,b)):
                    courses('wall',l,r,sill,head,x,.52,'z')
                # Square-headed Perpendicular window: three lights, one transom.
                transom = sill+(head-sill)*.63
                rails = (mid-.86,mid-.29,mid+.29,mid+.86)
                for z in rails:
                    courses('tracery',z-.045,z+.045,sill,head,x,.44,'z')
                for l,r in zip(rails,rails[1:]):
                    self.member('tracery',x-.22,x+.22,transom-.035,transom+.035,l,r)
                    for low,high in ((sill,transom),(transom,head)):
                        count = math.ceil((high-low)/1.15)
                        for j in range(count):
                            y,yy = (low+(high-low)*k/count for k in (j,j+1))
                            self.member('glazing',x-.025,x+.025,y,yy,l,r)
                l,r = x-.26,x+.26
                top = min(roof(l),roof(r))-.08
                courses('wall',a,b,eave-.08,top,x,.52,'z')
                for u,v in _bond(a,b,math.ceil((b-a)/.62),False):
                    profile('wall',[(l,top-.001),(r,top-.001),(r,roof(r)-.08),
                                    (l,roof(l)-.08)],v-u,(u+v)/2)
            for u,v in ((-edge,0),(0,edge)):
                za = -self.d/2 if i == 0 else a
                zb = self.d/2 if i == len(grid)-2 else b
                strips = math.ceil(edge/.65)
                for j in range(strips):
                    x,xx = (u+(v-u)*k/strips for k in (j,j+1))
                    for l,r in _bond(za,zb,math.ceil((zb-za)/.82),j%2):
                        profile('covering',[(x,roof(x)-.08),(xx,roof(xx)-.08),
                                            (xx,roof(xx)),(x,roof(x))],r-l,(l+r)/2)
            for x in (-.73*wall,-.37*wall,0,.37*wall,.73*wall):
                top = roof(x)-.25
                self.member('purlin',x-.075,x+.075,top-.14,top,a,b)

        for frame,z in enumerate(grid):
            for side in (-1,1):
                courses('buttress',z-.27,z+.27,0,eave-.65,side*(wall+.43),.46,'z')
                foot, tip = side*(wall-.34), side*wall*.56
                seat = roof(foot)-.3
                tags = {'frame':frame,'side':side}
                timber('wallpost',(foot,eave-1.65),(foot,seat),.2,z,**tags)
                timber('hammerbeam',(foot,seat),(tip,seat),.24,z,**tags)
                timber('brace',(foot,eave-1.4),(tip,seat),.19,z,**tags)
                timber('hammerpost',(tip,seat),(tip,roof(tip)-.22),.19,z,**tags)
                timber('rafter',(foot,roof(foot)-.21),(0,self.h-.21),.2,z,**tags)
            x = wall*.31
            timber('collar',(-x,roof(x)-.26),(x,roof(x)-.26),.18,z,frame=frame)

        for z in (grid[0],grid[-1]):
            limit = wall+.26
            if z == grid[0]:
                for a,b in ((-limit,-1.15),(1.15,limit)):
                    courses('wall',a,b,0,2.93,z,.52,'x')
                for a,b in ((-1.15,-.90),(.90,1.15)):
                    courses('wall',a,b,0,1.78,z,.52,'x')
                self.arch_head('wall','x',0,z,.52,.90,1.78,.25,voussoir_role='tracery')
                courses('wall',-limit,limit,2.93,eave-.08,z,.52,'x')
            else:
                courses('wall',-limit,limit,0,eave-.08,z,.52,'x')
            for a,b in ((-limit,0),(0,limit)):
                for l,r in _bond(a,b,math.ceil((b-a)/.62),False):
                    top = min(roof(l),roof(r))-.081
                    courses('wall',l,r,eave-.08,top,z,.52,'x')
                    profile('wall',[(l,top),(r,top),(r,roof(r)-.08),(l,roof(l)-.08)],.52,z)
        return self.document({'bays':len(grid)-1, 'eave_height':eave, 'clear_span':2*wall-.52})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values(), 'sandstone', 'slate'}


def build_document(request):
    return Hall(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, _, grid = Hall(document.request).layout()
    roles = set(TIMBER) - {'purlin'}
    frames = [p for p in document.placements if p.role in roles]
    actual = Counter((p.role,p.parameters.get('frame'),p.parameters.get('side')) for p in frames)
    expected = Counter((role,i,side) for i in range(len(grid)) for role in roles
                       for side in ((None,) if role == 'collar' else (-1,1)))
    yield ('hammerbeam_frames', actual == expected, 'Every station has a complete hammerbeam frame.',
           'Missing or duplicate hammerbeam frame member.', [p.id for p in frames])
    blocked = [p.id for p in document.placements
               if abs(p.position[0])-p.dimensions[0]/2 < .84
               and p.position[1]-p.dimensions[1]/2 < 1.74
               and p.position[2]-p.dimensions[2]/2 < grid[-1]-.26-1e-6]
    yield ('clear_hall', not blocked, 'Entry and hall axis are clear.', 'Obstruction on the hall axis.', blocked)
