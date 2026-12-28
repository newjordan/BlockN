"""A Pamiri house with a timber chorkhona and an open crown."""
from math import ceil, cos, pi, sin
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('pamiri', '1.0.0', 'Pamiri Chorkhona House Architect')
PRODUCT = STYLE = 'pamiri-chorkhona-house'
SIZE = dict(width=(6., 11.), height=(3.5, 5.5), depth=(6., 10.))
VARIANTS = ('buff-earth-walnut', 'whitewash-dark-timber')
PROFILES = ('three-tiers', 'four-tiers')
KINDS = dict(wall='wall', jamb='column', lintel='beam', post='column', girder='beam',
             joist='beam', deck='roof', ring='beam', bench='floor', threshold='floor')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(wall='mud-brick', deck='mud-brick', bench='mud-brick', threshold='granite')
FORMS = {PRODUCT: form(PRODUCT, 'Earthen Pamiri house with a stepped timber skylight.',
                       (8., 4.4, 7.), VARIANTS, KINDS, size=SIZE, lines={'crown': PROFILES})}


class Pamiri(Composer):
    module = sys.modules[__name__]
    SIZE = (3.5, 11.)
    TIMBER_KINDS = frozenset({'column', 'beam'})

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        tiers = 3 + (verse(self.request)['crown'] == PROFILES[1])
        radius = min(self.w, self.d) * .24 * self.vary('lantern-span', .08)
        door = self.passage(.98) / 2
        clear_height = max(2.0, self.player.clearances().door_height) if self.player else 2.0
        return tiers, radius, self.h - tiers*.20, door, clear_height

    def ring_members(self, tiers, radius, roof):
        for level in range(tiers):
            r = radius * .69**level
            t = .21*r
            y = roof + level*.20
            angle = level*pi/4
            for side, (x0, x1, z0, z1) in enumerate((
                (-r, r, -r, -r+t), (-r, r, r-t, r),
                (-r, -r+t, -r+t, r-t), (r-t, r, -r+t, r-t),
            )):
                points = [(x*cos(angle)-z*sin(angle), v, x*sin(angle)+z*cos(angle))
                          for x in (x0,x1) for z in (z0,z1) for v in (y,y+.20)]
                yield level, side, points

    def compose(self):
        tiers, r, roof, door, clear = self.layout()
        x, z = self.w/2, self.d/2
        t, threshold = .43, .10
        head = clear + threshold
        if head+.20 >= roof-.20 or door+.22 >= r:
            raise ValueError('Requested door does not fit under the roof or between the posts')
        earth, wood = ((179,143,103,255), (105,65,40,255)) if self.variant == VARIANTS[0] else (
            (219,209,186,255), (66,47,37,255))
        self.PALETTE = dict.fromkeys(KINDS, wood)
        self.PALETTE.update(wall=earth, bench=earth, deck=(151,115,81,255), threshold=(116,112,105,255))
        for face, axis, a, b, c, d, front in (
            ('front','x',-x,x,-z,-z+t,True), ('back','x',-x,x,z-t,z,False),
            ('left','z',-z+t,z-t,-x,-x+t,False), ('right','z',-z+t,z-t,x-t,x,False),
        ):
            for tier, (y0,y1) in enumerate(((0.,head+.20),(head+.20,roof))):
                rows = ceil((y1-y0)/.25)
                for j,(lo,hi) in enumerate(_bond(y0,y1,rows,False)):
                    runs = ((a,-door-.11),(door+.11,b)) if front and tier == 0 else ((a,b),)
                    for start,end in runs:
                        for l,h in _bond(start,end,ceil((end-start)/.66),j%2):
                            bounds = (l,h,lo,hi,c,d) if axis == 'x' else (c,d,lo,hi,l,h)
                            self.member('wall', *bounds, face=face, construction='earthen block running bond')
        for sign in (-1,1):
            self.member('jamb',sign*door,sign*(door+.11),0,head,-z,-z+t)
            for a,b in _bond(-z+t+.55,z-t,ceil((self.d-2*t-.55)/.74),False):
                self.member('bench',sign*(x-t-.64),sign*(x-t),0,.42,a,b)
        self.member('lintel',-door-.11,door+.11,head,head+.20,-z,-z+t)
        self.member('threshold',-door,door,0,threshold,-z,-z+t)
        # Four central posts and an additional post offset from the entry axis.
        stations = [(a*r,b*r) for a in (-1,1) for b in (-1,1)] + [(r,-(z-t+r)/2)]
        for u,v in stations:
            self.member('post',u-.11,u+.11,0,roof-.29,v-.11,v+.11)
        for u in (-r,r):
            self.member('girder',u-.13,u+.13,roof-.29,roof-.12,-z+t,z-t)
        # Roof joists and individual earth deck strips stop at the square well.
        opening = .79*r
        cuts = (-z,-opening,opening,z)
        for a,b in zip(cuts,cuts[1:]):
            for l,h in _bond(a,b,ceil((b-a)/.34),False):
                runs = ((-x,-opening),(opening,x)) if a == -opening else ((-x,x),)
                for start,end in runs:
                    self.member('joist',start,end,roof-.23,roof-.12,l,min(l+.09,h))
                    for tile_start,tile_end in _bond(start,end,ceil((end-start)/.75),False):
                        self.member('deck',tile_start,tile_end,roof-.12,roof,l,h)
        for level, side, points in self.ring_members(tiers, r, roof):
            self.mesh('ring',hull(points),level=level,side=side,construction='overlapping rotated timber frame')
        return self.document(dict(crown_tiers=tiers, lower_well_span=2*opening))


def build_document(request):
    return Pamiri(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    obj = Pamiri(document.request)
    tiers, r, roof, door, clear = obj.layout()
    rings = [p for p in document.placements if p.role == 'ring']
    # Match actual mesh coordinates, not only tier labels or axis-aligned boxes.
    def key(p):
        return (p.parameters.get('level'), p.parameters.get('side'), p.position, p.dimensions,
                p.parameters.get('vertices'), p.parameters.get('faces'))
    for level, side, points in obj.ring_members(tiers, r, roof):
        obj.mesh('ring', hull(points), level=level, side=side)
    expected = [key(p) for p in obj.placements]
    actual = sorted(rings, key=lambda p: (p.parameters.get('level',-1),p.parameters.get('side',-1)))
    yield ('nested_crown', len(actual) == len(expected) and all(key(a) == b for a,b in zip(actual,expected)),
           'Rotating timber frames form the crown.', 'A crown member is missing or displaced.', [p.id for p in rings])
    openings = [((-door,door),(.10,.10+clear),(-obj.d/2,-obj.d/2+.43)),
                ((-.15,.15),(roof-.23,obj.h),(-.15,.15))]
    blocked = [p.id for p in document.placements if p.role != 'ring' and any(
        all(min(c+d/2,hi)-max(c-d/2,lo)>1e-6 for c,d,(lo,hi) in zip(p.position,p.dimensions,opening))
        for opening in openings)]
    yield ('clear_openings', not blocked, 'Entry and skylight are clear.', 'Entry or skylight is blocked.', blocked)
