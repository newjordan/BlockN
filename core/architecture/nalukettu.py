"""Kerala courtyard-house study: four wings under double-pitched tiled roofs."""
from dataclasses import replace
from math import ceil
import sys

from .historic import Composer, Voids, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('nalukettu', '1.0.0', 'Kerala Nalukettu Courtyard Architect')
PRODUCT = STYLE = 'kerala-nalukettu-courtyard-house'
SIZE = dict(width=(10., 18.), height=(4.6, 6.2), depth=(12., 21.))
PROFILES = ('wide-court', 'deep-gallery')
VARIANTS = ('red-clay-and-laterite', 'aged-clay-and-granite')
KINDS = dict(plinth='foundation', threshold='stair', wall='wall', lintel='beam',
             pedestal='foundation', post='column', plate='beam', rafter='beam', tile='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Four tiled wings draining toward an open rectangular courtyard and out to the grounds.',
                       (14., 5.4, 17.), VARIANTS, KINDS, size=SIZE,
                       lines={'plan': PROFILES})}


def corners(x, z, y):
    return [(-x, y, -z), (x, y, -z), (x, y, z), (-x, y, z)]


class Nalukettu(Composer):
    module = sys.modules[__name__]
    SIZE = (4.6, 21.)

    def substance(self, role, kind):
        if role == 'tile':
            return 'terracotta'
        if role in {'lintel', 'post', 'plate', 'rafter'}:
            return 'oak'  # catalog hardwood proxy for the timber frame
        return 'laterite' if self.variant == VARIANTS[0] and role == 'wall' else 'granite'

    def mesh(self, role, mesh, **params):
        pid = super().mesh(role, mesh, **params)
        if role == "tile":
            tile = self.placements[-1]
            tone = self.vary(pid, .12)
            self.placements[-1] = replace(tile, material=tuple(round(c*tone) for c in tile.material[:3]) + (255,))
        return pid

    def compose(self):
        w, h, d = (number(v, axis, *SIZE[axis]) for axis, v in zip(SIZE, (self.w, self.h, self.d)))
        aged = self.variant == VARIANTS[1]
        self.PALETTE = dict(tile=(104, 70, 56, 255) if aged else (162, 72, 43, 255),
                            wall=(156, 151, 136, 255) if aged else (165, 104, 72, 255),
                            plinth=(138, 131, 112, 255), threshold=(145, 140, 129, 255),
                            pedestal=(122, 119, 109, 255), post=(87, 54, 36, 255),
                            plate=(79, 49, 33, 255), lintel=(91, 54, 32, 255), rafter=(108, 66, 42, 255))
        span = 2.65 if verse(self.request)['plan'] == PROFILES[0] else 3.4
        x, z = w/2, d/2
        cx, cz = x-span, z-span
        fall = self.vary('pitch', .10) * .76
        eave = h - fall*span/2
        floor, outer, inner = .28, .58, .46
        ox, oz = x-outer, z-outer
        ix, iz = cx+inner, cz+inner
        floor_x, floor_z = cx+.12, cz+.12
        for a, b, c, e in [(-ox-.16, ox+.16, -oz-.16, -floor_z),
                           (-ox-.16, ox+.16, floor_z, oz+.16),
                           (-ox-.16, -floor_x, -floor_z, floor_z),
                           (floor_x, ox+.16, -floor_z, floor_z)]:
            self.slab('plinth', a, b, c, e, 0, floor, module=.9)
        half = self.passage(1.5)/2
        door_height = max(2.14, self.player.clearances().door_height) if self.player else 2.14
        outer_top = eave + fall*outer - .15
        if half > 1.3 or floor+door_height+.15 > outer_top:
            raise ValueError('nalukettu player clearance exceeds the supported entrance size')
        self.member('threshold', -half-.15, half+.15, 0, floor/2, -z, -oz-.16)

        front = Voids(floor)
        front.rect(0, 2*half, floor, door_height, 'front-door')
        self.member('lintel', -half-.18, half+.18, floor+door_height, floor+door_height+.15, -oz-.14, -oz+.14)
        self.run('wall', 'x', 0, -oz, 2*ox+.28, floor, outer_top, .28, front)
        self.run('wall', 'x', 0, oz, 2*ox+.28, floor, outer_top, .28)
        for side in (-1, 1):
            windows = Voids(floor)
            for lo, hi in _bond(-oz+.14, oz-.14, ceil((2*oz-.28)/3.1), False):
                windows.rect((lo+hi)/2, .68, 1.20, .84, f'side-window-{lo:.2f}')
            self.run('wall', 'z', 0, side*ox, 2*oz-.28, floor, outer_top, .28, windows)

        # Corner posts are shared by adjoining runs. The front gallery keeps
        # the entrance axis clear by using an odd number of bays.
        inner_top = eave + fall*inner - .15
        posts = set()
        for axis, reach, cross in [('x', ix, iz), ('z', iz, ix)]:
            count = ceil(2*reach/self.vary('bay-spacing', .07)/2.25)
            if axis == 'x' and count % 2 == 0:
                count += 1
            for side in (-1, 1):
                bays = _bond(-reach, reach, count, False)
                if axis == 'x' and count > 1:
                    # Widen the middle opening between pedestal faces when a
                    # narrow plan would put those faces inside the doorway axis.
                    mid = count // 2
                    clear_edge = max(bays[mid][1], half+.16)
                    bays[mid-1:mid+2] = [(bays[mid-1][0], -clear_edge),
                                       (-clear_edge, clear_edge), (clear_edge, bays[mid+1][1])]
                for a,b in bays:
                    for along in (a,b):
                        posts.add((round(along if axis == 'x' else side*cross, 8),
                                   round(side*cross if axis == 'x' else along, 8)))
                    c, e = side*cross-.11, side*cross+.11
                    x0, x1, z0, z1 = (a, b, c, e) if axis == 'x' else (c, e, a, b)
                    self.member('plate', x0, x1, inner_top-.19, inner_top, z0, z1)
        for u,v in sorted(posts):
            self.member('pedestal', u-.16,u+.16,floor,floor+.22,v-.16,v+.16)
            self.member('post', u-.085,u+.085,floor+.22,inner_top-.19,v-.085,v+.085)

        outer_ring = corners(x,z,eave)
        ridge = corners(x-span/2,z-span/2,h)
        inner_ring = corners(cx,cz,eave)
        for i in range(4):
            j = (i+1) % 4
            for name, edge in [('outer', outer_ring), ('court', inner_ring)]:
                self.roof_plane('tile', [edge[i], edge[j], ridge[j], ridge[i]], thickness=.038,
                                course=.32, piece=.44, rafter='rafter', spacing=.65,
                                section=(.09,.19), wing=i, slope=name)
        return self.document(dict(court_width=2*cx, court_depth=2*cz, gallery_span=span, roof_pitch=fall))


def build_document(request):
    return Nalukettu(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'granite', 'laterite', 'oak', 'terracotta'}


def rule_checks(document, form):
    expected = build_document(document.request)
    rules = expected.metadata['nalukettu_rules']
    x,z = rules['court_width']/2, rules['court_depth']/2
    intrusions = [p.id for p in document.placements
                  if abs(p.position[0])-p.dimensions[0]/2 < x-1e-6
                  and abs(p.position[2])-p.dimensions[2]/2 < z-1e-6]
    yield ('open_court', not intrusions, 'The court is open to the sky.',
           'Members intrude into the open court.', intrusions)

    def signature(p):
        return p.role, p.position, p.dimensions, p.parameters.get('vertices'), p.parameters.get('faces')

    target = {p.id: signature(p) for p in expected.placements}
    actual = {p.id: signature(p) for p in document.placements}
    changed = sorted(key for key in target.keys() | actual.keys() if target.get(key) != actual.get(key))
    yield ('wing_assembly', not changed, 'The four wings retain their matching bearings, roof slopes and openings.',
           'A wing member is missing, moved or malformed.', changed)
