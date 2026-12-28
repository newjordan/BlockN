"""Italian market loggia: two masonry arcades carry an open timber roof."""
import math
import sys
from collections import Counter

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('loggia', '1.0.0', 'Italian Market Loggia Architect')
PRODUCT = STYLE = 'italian-arcaded-market-loggia'
SIZE = {'width': (5, 9), 'height': (6.2, 10), 'depth': (9, 36)}
VARIANTS = ('pietra-serena-and-terracotta', 'warm-limestone-and-terracotta')
KINDS = dict(base='wall', pier='wall', impost='wall', arch='wall', spandrel='wall',
             plate='beam', tie='beam', rafter='beam', kingpost='beam', tile='roof')
DEFAULT_SUBSTANCE = 'sandstone'
SUBSTANCES = {role: 'oak' for role in ('plate', 'tie', 'rafter', 'kingpost')}
SUBSTANCES['tile'] = 'clay-roof-tile'
FORMS = {PRODUCT: form(PRODUCT, 'Open Italian market shelter with paired round-arched arcades.',
                      (6.8, 7.4, 16), VARIANTS, KINDS, lines={}, size=SIZE)}


class Loggia(Composer):
    module = sys.modules[__name__]
    SIZE = (5, 36)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        x, z = self.w/2-.56, self.d/2-.55
        bays = math.ceil(2*z/(3.45*self.vary('arcade-spacing', .08)))
        pitch = 2*z/bays
        half = pitch/2-.36
        rise = self.w*.27*self.vary('roof-rise', .12)
        seat = self.h-rise*x/(self.w/2)-.42
        spring = min(3.55, seat-half-.58)
        return x, [-z+pitch*i for i in range(bays+1)], half, rise, seat, spring

    def substance(self, role, kind):
        if self.variant == VARIANTS[1] and role not in SUBSTANCES:
            return 'limestone'
        return super().substance(role, kind)

    def compose(self):
        x, grid, half, rise, seat, spring = self.layout()
        warm = self.variant == VARIANTS[1]
        stone = (193,167,131,255) if warm else (138,148,151,255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(arch=(211,188,155,255) if warm else (163,170,171,255),
                            tile=(166,77,47,255), **dict.fromkeys(SUBSTANCES.keys()-{'tile'}, (91,61,42,255)))

        def roof(u):
            return self.h-rise*abs(u)/(self.w/2)

        def slope(role, l, r, a, b, drop, thick):
            yl, yr = roof(l)-drop, roof(r)-drop
            self.mesh(role, oriented_profile([(l,yl-thick),(r,yr-thick),(r,yr),(l,yl)],
                                              b-a,'x',0,(a+b)/2))

        for side in (-1, 1):
            u = side*x
            for i, z in enumerate(grid):
                self.member('base',u-.33,u+.33,0,.28,z-.43,z+.43,frame=i,side=side)
                rows = math.ceil((spring-.46)/.38)
                for j in range(rows):
                    a,b = (.28+(spring-.46)*k/rows for k in (j,j+1))
                    self.member('pier',u-.25,u+.25,a,b,z-.34,z+.34)
                self.member('impost',u-.30,u+.30,spring-.18,spring,z-.36,z+.36)
            for i,(a,b) in enumerate(zip(grid,grid[1:])):
                mid = (a+b)/2
                # Each ashlar has two straight chords; the infill starts on
                # those same chords, so no decorative skin bridges the void.
                outer = half+.36
                n = voussoir_count(half)
                for j in range(n):
                    angles = [math.pi*(j+k/2)/n for k in range(3)]
                    rim = [(outer*math.cos(t), spring+outer*math.sin(t)) for t in angles]
                    intrados = [(half*math.cos(t), spring+half*math.sin(t)) for t in reversed(angles)]
                    self.mesh('arch', oriented_profile(rim+intrados,.48,'z',mid,u),
                              bay=i, side=side, course=j, keystone=j == n//2)
                    for (r,yr),(l,yl) in zip(rim,rim[1:]):
                        rows = math.ceil((seat-min(yl,yr))/.38)
                        for k in range(rows):
                            ll,lh = (yl+(seat-yl)*f/rows for f in (k,k+1))
                            rl,rh = (yr+(seat-yr)*f/rows for f in (k,k+1))
                            self.mesh('spandrel', oriented_profile([(l,ll),(r,rl),(r,rh),(l,lh)],
                                                                  .48,'z',mid,u))
                self.member('plate',u-.14,u+.14,seat,seat+.18,a-.24 if i == 0 else a,
                            b+.24 if i == len(grid)-2 else b)
        for z in grid:
            self.member('tie',-x-.14,x+.14,seat+.18,seat+.32,z-.10,z+.10)
            self.member('kingpost',-.09,.09,seat+.32,self.h-.27,z-.08,z+.08)
            for side in (-1,1):
                l,r = sorted((0,side*self.w/2))
                slope('rafter',l,r,z-.08,z+.08,.10,.18)
        for side in (-1,1):
            l,r = sorted((0,side*self.w/2))
            for j,(a,b) in enumerate(_bond(l,r,math.ceil((r-l)/.38),False)):
                for c,d in _bond(-self.d/2,self.d/2,math.ceil(self.d/.57),j%2):
                    slope('tile',a,b,c,d,0,.10)
        return self.document({'arcade_bays':len(grid)-1, 'spring_height':spring})


def voussoir_count(half):
    return max(5, math.ceil(math.pi*half/.42) | 1)


def substances_for(form):
    return {DEFAULT_SUBSTANCE, 'limestone', *SUBSTANCES.values()}


def build_document(request):
    return Loggia(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    x, grid, half, _, _, _ = Loggia(document.request).layout()
    n = voussoir_count(half)
    arches = [p for p in document.placements if p.role == 'arch']
    expected = Counter((i,s,j) for i in range(len(grid)-1) for s in (-1,1) for j in range(n))
    actual = Counter(tuple(p.parameters.get(k) for k in ('bay','side','course')) for p in arches)
    yield ('loggia_arches', actual == expected, 'Each arcade bay has a full ring of voussoirs.',
           'An arcade ring has missing or duplicate voussoirs.', [p.id for p in arches])
    probes = [(0, 1.05, 0, .65, 1, document.request.depth/2)]
    probes += [(s*x, 1.05, (a+b)/2, .34, 1, min(.53,half-.04))
               for a,b in zip(grid,grid[1:]) for s in (-1,1)]
    blocked = [p.id for p in document.placements if any(
        all(abs(v-c) < h+w/2-1e-6 for v,c,h,w in zip(q[:3],p.position,q[3:],p.dimensions)) for q in probes)]
    yield ('loggia_passage', not blocked, 'The central aisle and side entrances stay open.',
           'A member obstructs the aisle or a side entrance.', blocked)
