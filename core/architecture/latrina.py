"""Roman communal latrine cutaway: seat slabs over open longitudinal drains."""
from collections import Counter
import math
import sys

import trimesh

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('latrina', '1.0.0', 'Roman Communal Latrine Architect')
PRODUCT = STYLE = 'roman-communal-latrine'
SIZE = {'width': (4, 8), 'height': (2, 4), 'depth': (4, 12)}
VARIANTS = ('brick-and-marble', 'limestone-and-sandstone')
KINDS = dict(wall='wall', rail='wall', lining='floor', paving='floor', seat='floor')
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = dict(wall='fired-clay-brick', seat='marble')
FORMS = {PRODUCT: form(PRODUCT, 'Open section through Roman communal benches and their drains.',
                       (5, 3, 7), VARIANTS, KINDS, lines={}, size=SIZE)}
WALL, BENCH, RAIL = .24, .64, .11
FLOOR, WALK, UNDERSIDE, TOP = .14, .39, .75, .83
RADIUS = .105


def seat_slab(x, a, b):
    """A solid rectangular slab with an actual circular through-hole."""
    hx, hz = BENCH/2, (b-a)/2
    z = (a+b)/2
    corner = math.atan2(hz, hx)
    angles = sorted([i*math.tau/24 for i in range(24)] +
                    [corner, math.pi-corner, math.pi+corner, math.tau-corner])
    angles = [t for i, t in enumerate(angles) if not i or t-angles[i-1] > 1e-9]
    outer, inner = [], []
    for t in angles:
        u, v = math.cos(t), math.sin(t)
        scale = 1/max(abs(u)/hx, abs(v)/hz)
        outer.append((x+scale*u, z+scale*v))
        inner.append((x+RADIUS*u, z+RADIUS*v))
    n = len(angles)
    vertices = [(u, y, v) for y in (UNDERSIDE, TOP) for u, v in outer+inner]
    faces = []
    for i in range(n):
        j = (i+1) % n
        for a0, b0, c0, d0 in ((i,j,n+j,n+i), (2*n+i,3*n+i,3*n+j,2*n+j),
                               (i,2*n+i,2*n+j,j), (n+i,n+j,3*n+j,3*n+i)):
            faces.extend(((a0,b0,c0), (a0,c0,d0)))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.fix_normals()
    return mesh


class Latrina(Composer):
    module = sys.modules[__name__]
    SIZE = (2, 12)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        x, z = self.w/2-WALL, self.d/2
        seats = _bond(-z, z-WALL, round((self.d-WALL)/(.59*self.vary('seat-pitch', .10))), False)
        return (-x+BENCH/2, x-BENCH/2), seats

    def substance(self, role, kind):
        if self.variant == VARIANTS[1]:
            return 'sandstone' if role == 'seat' else DEFAULT_SUBSTANCE
        return super().substance(role, kind)

    def compose(self):
        centers, seats = self.layout()
        x, z = self.w/2, self.d/2
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict(wall=(186, 168, 137, 255) if warm else (166, 94, 71, 255),
                            seat=(193, 154, 109, 255) if warm else (231, 223, 211, 255),
                            lining=(138, 100, 82, 255), rail=(178, 151, 126, 255),
                            paving=(161, 155, 140, 255))
        self.slab('lining', -x, x, -z, z, 0, FLOOR, module=.55)

        def wall(a, b, c, d, bottom, top, along_x=False):
            start, end = (a,b) if along_x else (c,d)
            for row, (lo, hi) in enumerate(_bond(bottom, top, math.ceil((top-bottom)/.20), False)):
                for u,v in _bond(start, end, math.ceil((end-start)/.43), row%2):
                    self.member('wall', *((u,v,lo,hi,c,d) if along_x else (a,b,lo,hi,u,v)),
                                construction='coursed masonry')

        cursor = -x+WALL
        for side, center in enumerate(centers):
            a,b = center-BENCH/2, center+BENCH/2
            wall(cursor, a+RAIL, z-WALL, z, FLOOR, UNDERSIDE, along_x=True)
            cursor = b-RAIL
            for i,(c,d) in enumerate(seats):
                self.mesh('seat', seat_slab(center,c,d), side=side, bay=i)
                for u,v in ((a,a+RAIL), (b-RAIL,b)):
                    self.member('rail',u,v,FLOOR,UNDERSIDE,c,d)
        wall(cursor, x-WALL, z-WALL, z, FLOOR, UNDERSIDE, along_x=True)
        wall(-x+WALL, x-WALL, z-WALL, z, UNDERSIDE, self.h, along_x=True)
        wall(-x, -x+WALL, -z, z, FLOOR, self.h)
        wall(x-WALL, x, -z, z, FLOOR, self.h)

        left, right = centers[0]+BENCH/2, centers[1]-BENCH/2
        # Raised aisle leaves two exposed, shallow wash gutters alongside the seats.
        self.slab('paving', left+.17, right-.17, -z, z-WALL, FLOOR, WALK, module=.55)
        return self.document({'seat_count': 2*len(seats), 'underseat_channels': 2,
                              'wash_gutters': 2, 'floor_height': WALK})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, 'sandstone', *SUBSTANCES.values()}


def build_document(request):
    return Latrina(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    room = Latrina(document.request)
    centers, bays = room.layout()
    seats = [p for p in document.placements if p.role == 'seat']
    def key(side, bay, position):
        return side, bay, tuple(round(v, 7) for v in position)

    expected = Counter(key(side, i, (x, (UNDERSIDE+TOP)/2, (a+b)/2))
                       for side,x in enumerate(centers) for i,(a,b) in enumerate(bays))
    actual = Counter(key(p.parameters.get('side'), p.parameters.get('bay'), p.position) for p in seats)
    yield ('latrina_seats', actual == expected, 'Both benches have complete rows of seat slabs.',
           'A seat slab is missing, duplicated or displaced.', [p.id for p in seats])

    def intrusions(corridors):
        return [p.id for p in document.placements if any(all(
            c+s/2 > a+1e-6 and c-s/2 < b-1e-6
            for c,s,a,b in zip(p.position, p.dimensions, lo, hi)) for lo, hi in corridors)]

    z = room.d/2
    span = BENCH/2-RAIL
    blocked = intrusions([((x-span,FLOOR,-z), (x+span,UNDERSIDE,z)) for x in centers])
    yield ('latrina_drains', not blocked, 'Both drains remain open through the rear wall.',
           'A member obstructs an underseat drain.', blocked)
    left, right = centers[0]+BENCH/2, centers[1]-BENCH/2
    blocked = intrusions([((left,FLOOR,-z), (left+.17,WALK,z-WALL)),
                          ((right-.17,FLOOR,-z), (right,WALK,z-WALL)),
                          ((left+.17,WALK,-z), (right-.17,WALK+1.6,z-WALL))])
    yield ('latrina_aisle', not blocked, 'Both wash gutters and the aisle are clear.',
           'A member obstructs a gutter or the aisle.', blocked)
