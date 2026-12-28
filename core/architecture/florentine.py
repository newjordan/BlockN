"""Florentine Renaissance palazzo: diminishing rustication and a deep cornice."""
import math
import sys

from .historic import Composer, Voids, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('florentine', '1.0.0', 'Florentine Rusticated Palazzo Architect')
PRODUCT = STYLE = 'florentine-rusticated-palazzo'
SIZE = dict(width=(10., 20.), height=(9., 13.), depth=(7., 12.))
VARIANTS = ('pietra-forte-and-terracotta', 'pale-limestone-and-terracotta')
PROFILES = ('beveled-base', 'bold-base')
KINDS = dict(paving='foundation', masonry='wall', boss='wall', arch='wall', sill='wall',
             glazing='window', mullion='wall', belt='wall', bracket='beam', cornice='wall',
             floor='slab', tile='roof', rafter='beam')
DEFAULT_SUBSTANCE = 'sandstone'
SUBSTANCES = dict(paving='limestone', glazing='window-glass', floor='oak', tile='clay-roof-tile', rafter='oak')
FORMS = {PRODUCT: form(PRODUCT, 'Three-register Florentine palazzo with rusticated walls and a bracketed cornice.',
                       (14., 10.8, 9.), VARIANTS, KINDS, size=SIZE,
                       lines={'rustication': PROFILES})}


class Palazzo(Composer):
    module = sys.modules[__name__]
    SIZE = (7., 20.)

    def substance(self, role, kind):
        if self.variant == VARIANTS[1] and role not in SUBSTANCES:
            return 'limestone'
        return super().substance(role, kind)

    def compose(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        pale = self.variant == VARIANTS[1]
        stone = (197, 180, 150) if pale else (159, 133, 98)
        self.PALETTE = {role: (*stone, 255) for role in KINDS}
        self.PALETTE.update(glazing=(57, 70, 73, 255), paving=(129, 119, 104, 255),
                            floor=(119, 83, 51, 255), rafter=(106, 71, 45, 255), tile=(149, 70, 47, 255))
        profile = verse(self.request)['rustication']
        x, z = self.w/2-.35, self.d/2-.35
        t = .36
        roof = self.h-min(1.35, z*.27)
        top = roof-.48
        base = .16
        levels = [base, base+.39*(top-base), base+.72*(top-base), top]
        bays = max(3, 2*math.floor(x/(2.45*self.vary('bay-pitch', .08)))+1)
        self.slab('paving', -x,x,-z,z,0,base,module=1.6)

        def prism(role, points, axis, center, cross, depth, **tags):
            self.mesh(role, oriented_profile(points, depth, axis, center, cross), **tags)

        for tier, (low, high) in enumerate(zip(levels, levels[1:])):
            self.PALETTE['masonry'] = tuple(c+8*tier for c in stone)+(255,)
            self.PALETTE['boss'] = tuple(c-6+8*tier for c in stone)+(255,)
            for axis, length, cross, side, face in (
                    ('x', 2*x, -z+t/2, -1, 'front'), ('x', 2*x, z-t/2, 1, 'rear'),
                    ('z', 2*(z-t), -x+t/2, -1, 'left'), ('z', 2*(z-t), x-t/2, 1, 'right')):
                count = bays if axis == 'x' else max(2, round(length/2.65))
                pitch = length/count
                holes = Voids(low)
                windows = []
                door_spring = min(high-.69-.29, low+2.02)
                for i in range(count):
                    c = -length/2+(i+.5)*pitch
                    door = tier == 0 and face == 'front' and i == count//2
                    half = min(.69 if door else (.55 if tier == 1 else .44), pitch*.30)
                    sill = low if door else low+(.68 if tier == 0 else .42)
                    spring = (door_spring if tier == 0 else
                              min(high-half-.29, sill+(1.02 if tier == 1 else .74)))
                    opening = f'{face}-{tier}-{i}'
                    holes.arch(c, half, sill, spring, .17, opening, 'arch')
                    if not door:
                        windows.append((c, half, sill, spring, opening))
                start = len(self.placements)
                self.run('masonry', axis, 0, cross, length, low, high, t, holes, tier=tier, face=face)
                if tier < 2:
                    projection = (.115 if profile == PROFILES[1] else .065) if tier == 0 else .032
                    for p in self.placements[start:]:
                        if p.role != 'masonry' or p.block_type != 'CUBE':
                            continue
                        a, y, _ = p.position if axis == 'x' else p.position[::-1]
                        w, h, _ = p.dimensions if axis == 'x' else p.dimensions[::-1]
                        if min(w, h) < .13:
                            continue
                        edge = cross+side*t/2
                        r = w/2-.018
                        bevel = min(.055, r/3)
                        # The face of each boss is narrower than its bed; the recessed joints stay legible.
                        self.mesh('boss', oriented_profile(
                            [(edge,-r), (edge,r), (edge+side*projection,r-bevel),
                             (edge+side*projection,-r+bevel)], h-.035, 'z', 0, 0)
                            .apply_transform(_boss_transform(axis, a, y)), tier=tier, face=face, stone_id=p.id)
                for c, half, sill, spring, opening in windows:
                    ring = [(half*math.cos(math.pi*i/12), spring+half*math.sin(math.pi*i/12))
                            for i in range(13)]
                    prism('glazing', [(-half,sill),(half,sill),*ring], axis, c, cross-side*.09, .035,
                          opening_id=opening)
                    prism('sill', [(-half-.10,sill-.08),(half+.10,sill-.08),
                                   (half+.10,sill),(-half-.10,sill)], axis, c, cross+side*.09, .26,
                          opening_id=opening)
                    if tier == 1:
                        prism('mullion', [(-.045,sill),(.045,sill),(.045,spring+half-.01),
                                           (-.045,spring+half-.01)], axis, c, cross-side*.04, .08,
                              opening_id=opening)
            if tier < 2:
                self.slab('floor', -x+t,x-t,-z+t,z-t,high-.15,high,module=1.45)
                self.moulding('belt', x+.09, z+.09, high-.09, high+.025, .16)

        for axis, half, edge in (('x', x, z), ('z', z, x)):
            count = math.ceil(2*half/.61)
            for j in range(count):
                center = -half+(j+.5)*2*half/count
                for side in (-1, 1):
                    # Corbels widen outward as they rise toward the cornice bed.
                    prism('bracket', [(side*(edge-.10),top-.18),(side*edge,top-.18),
                                      (side*(edge+.23),top+.19),(side*(edge-.10),top+.19)],
                          'z' if axis == 'x' else 'x', 0, center, .17, side=side)
        for offset, low, high in ((.12, 0,.12), (.25,.12,.24), (.35,.24,.39), (.27,.39,.48)):
            self.moulding('cornice', x+offset, z+offset, top+low, top+high, .32)
        rx, rz = x-.035, z-.035
        ridge = min(rx, max(.30, rx-.76*rz))
        a,b,c,d = (-rx,roof,-rz),(rx,roof,-rz),(rx,roof,rz),(-rx,roof,rz)
        l,r = (-ridge,self.h,0),(ridge,self.h,0)
        for corners in ((a,b,r,l),(b,c,r),(c,d,l,r),(d,a,l)):
            self.roof_plane('tile', corners, thickness=.06, course=.34, piece=.40,
                            rafter='rafter', spacing=.72)
        return self.document(dict(registers=3, facade_bays=bays, rustication=profile))

    def moulding(self, role, x, z, low, high, depth):
        for side in (-1, 1):
            for a,b in _bond(-x,x,math.ceil(2*x/.85),False):
                self.member(role,a,b,low,high,side*(z-depth),side*z)
            for a,b in _bond(-z+depth,z-depth,math.ceil(2*z/.85),False):
                self.member(role,side*(x-depth),side*x,low,high,a,b)


def _boss_transform(axis, center, y):
    # The Z-oriented extrusion stores (vertical, along-wall, wall normal).
    # The front/back rotation reverses the symmetric along-wall section.
    if axis == 'x':
        return [[0,-1,0,center],[1,0,0,y],[0,0,1,0],[0,0,0,1]]
    return [[0,0,1,0],[1,0,0,y],[0,1,0,center],[0,0,0,1]]


def build_document(request):
    return Palazzo(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values()}


def rule_checks(document, form):
    roles = {'boss', 'arch', 'mullion', 'bracket', 'cornice', 'tile', 'rafter'}
    expected = {p.id: p for p in build_document(document.request).placements if p.role in roles}
    actual = {p.id: p for p in document.placements if p.role in roles}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('fitted_palazzo_members', not bad, 'Rustication, arches, cornice and roof retain their fitted members.',
           'A fitted member is missing or displaced.', bad)
