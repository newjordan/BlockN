"""Roman courtyard storehouse inspired by the repeated cell ranges at Ostia."""
import math
import sys
from collections import Counter

from .historic import Composer, number, oriented_profile, _bond
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('horreum', '1.0.0', 'Roman Courtyard Storehouse Architect')
PRODUCT = STYLE = 'roman-courtyard-horreum'
SIZE = {'width': (12, 22), 'height': (6, 8), 'depth': (12, 45)}
VARIANTS = ('red-brick-and-terracotta', 'buff-brick-and-terracotta')
KINDS = dict(socle='foundation', wall='wall', lintel='beam', tie='beam',
             rafter='beam', purlin='beam', tile='roof', gable_board='wall')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(socle='limestone', wall='fired-clay-brick', lintel='limestone',
                  tile='clay-roof-tile')
FORMS = {PRODUCT: form(PRODUCT, 'Paired ranges of Roman storage cells around an open loading court.',
                       (16, 7, 24), VARIANTS, KINDS, lines={}, size=SIZE)}


class Horreum(Composer):
    module = sys.modules[__name__]

    def layout(self):
        for label, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, label, *SIZE[label])
        wing = min(5.4, self.w * .32)
        end = self.d / 2 - .25
        bays = math.ceil(2 * end / (4.1 * self.vary('cell-pitch', .08)))
        grid = [-end + 2 * end * i / bays for i in range(bays + 1)]
        eave = self.h - wing * self.vary('roof-rise', .10) * .25
        return wing, grid, eave

    def compose(self):
        wing, grid, eave = self.layout()
        brick = (162, 87, 64, 255) if self.variant == VARIANTS[0] else (186, 144, 100, 255)
        self.PALETTE = dict(wall=brick, socle=(162, 151, 129, 255), lintel=(196, 181, 152, 255),
                            tile=(147, 65, 43, 255), gable_board=(117, 77, 53, 255), tie=(92, 58, 39, 255),
                            rafter=(92, 58, 39, 255), purlin=(92, 58, 39, 255))

        def masonry(a, b, low, high, cross, axis, role='wall'):
            rows = math.ceil((high-low)/(.39 if role == 'wall' else .28))
            count = math.ceil((b-a)/(.62 if role == 'wall' else .85))
            for i in range(rows):
                y0, y1 = (low+(high-low)*j/rows for j in (i, i+1))
                for u, v in _bond(a, b, count, i % 2):
                    bounds = (u,v,y0,y1,cross-.17,cross+.17)
                    if axis == 'z':
                        bounds = (cross-.17,cross+.17,y0,y1,u,v)
                    self.member(role, *bounds)

        for side in (-1, 1):
            inner, outer = self.w/2-wing, self.w/2
            lo, hi = sorted((side*inner, side*outer))
            mid = (lo+hi)/2
            rise = self.h-eave
            roof = lambda x: self.h - abs(x-mid) * 2 * rise / wing
            court_wall, outer_wall = side*(inner+.22), side*(outer-.22)
            for i, z in enumerate(grid):
                masonry(lo+.22, hi-.22, 0, .28, z, 'x', 'socle')
                masonry(lo+.22, hi-.22, .28, eave-.14, z, 'x')
                if i in (0, len(grid)-1):
                    n = math.ceil((wing/2-.22)/.20)
                    for edge in (lo+.22, hi-.22):
                        for j in range(n):
                            u,v = sorted(edge+(mid-edge)*k/n for k in (j,j+1))
                            self.mesh('gable_board', oriented_profile(
                                [(u,eave-.14),(v,eave-.14),(v,roof(v)-.08),(u,roof(u)-.08)],
                                .08, 'x', 0, z))
                self.member('tie', lo+.22,hi-.22,eave-.22,eave-.08,z-.09,z+.09)
                for a,b in ((lo,mid),(mid,hi)):
                    self.mesh('rafter', oriented_profile([(a,roof(a)-.23),(b,roof(b)-.23),
                                                         (b,roof(b)-.07),(a,roof(a)-.07)], .12,'x',0,z))
            for i,(a,b) in enumerate(zip(grid,grid[1:])):
                masonry(a,b,0,.28,outer_wall,'z','socle')
                masonry(a,b,.28,eave-.14,outer_wall,'z')
                l,r = (a+b)/2-.66,(a+b)/2+.66
                for u,v in ((a,l),(r,b)):
                    masonry(u,v,0,.28,court_wall,'z','socle')
                    masonry(u,v,.28,2.28,court_wall,'z')
                self.member('lintel',court_wall-.18,court_wall+.18,2.28,2.48,l-.16,r+.16,
                            side=side, cell=i)
                masonry(a,b,2.48,eave-.14,court_wall,'z')
                for x in (lo+.22,mid,hi-.22):
                    y = roof(x)-.19
                    self.member('purlin',x-.075,x+.075,y-.13,y,a,b)
                z0 = -self.d/2 if i == 0 else a
                z1 = self.d/2 if i == len(grid)-2 else b
                courses = math.ceil(wing/.76)
                for j in range(2*courses):
                    u,v = (lo+wing*k/(2*courses) for k in (j,j+1))
                    for s,t in _bond(z0,z1,math.ceil((z1-z0)/.58),j % 2):
                        self.mesh('tile', oriented_profile([(u,roof(u)-.08),(v,roof(v)-.08),
                                                           (v,roof(v)),(u,roof(u))], t-s,'x',0,(s+t)/2))
        return self.document({'cells_per_range': len(grid)-1, 'court_width': self.w-2*wing,
                              'eave_height': eave, 'cell_pitch': grid[1]-grid[0]})


def build_document(request):
    return Horreum(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    layout = Horreum(document.request)
    wing, grid, _ = layout.layout()
    inner = layout.w/2-wing
    lintels = [p for p in document.placements if p.role == 'lintel']
    expected = Counter((side, i) for side in (-1, 1) for i in range(len(grid)-1))
    actual = Counter((p.parameters.get('side'), p.parameters.get('cell')) for p in lintels)
    yield ('cell_lintels', actual == expected, 'Each cell has one stone lintel.',
           'Cell lintels are missing or duplicated.', [p.id for p in lintels])
    blocked = [p.id for p in document.placements if abs(p.position[0])-p.dimensions[0]/2 < inner-1e-6]
    yield ('open_loading_court', not blocked, 'The loading court remains open to the sky.',
           'Members intrude into the loading court.', blocked)
    blocked = []
    for p in document.placements:
        x,y,z = p.position
        dx,dy,dz = (d/2 for d in p.dimensions)
        if y-dy >= 2.28-1e-6 or not abs(abs(x)-(inner+.22)) < dx+.12:
            continue
        if any(abs(z-(a+b)/2) < dz+.66-1e-6 for a,b in zip(grid,grid[1:])):
            blocked.append(p.id)
    yield ('cell_door_clearance', not blocked, 'Cell openings face the court and remain clear.',
           'Members obstruct cell door openings.', blocked)
