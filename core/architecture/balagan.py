"""Sakha balagan: inward-leaning log walls under a low earthen roof."""
from math import ceil
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('balagan', '1.0.0', 'Sakha Winter Balagan Architect')
PRODUCT = STYLE = 'sakha-winter-balagan'
VARIANTS = ('larch-and-green-turf', 'silver-larch-and-dry-turf')
WINDOWS = ('single', 'paired')
DOOR, HEAD, FLOOR = 1.02, 1.90, .12
KINDS = dict(sill='foundation', floorboard='floor', log='wall', jamb='beam', lintel='beam',
             pane='panel', tie='beam', rafter='beam', deck='roof', turf='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(pane='window-glass', turf='earth-fill')
FORMS = {PRODUCT: form(PRODUCT, 'Battered log winter house with a low turf hip.',
                       (5, 3.25, 7), VARIANTS, KINDS, lines={'windows': WINDOWS},
                       size=dict(width=(4, 7), height=(3, 4), depth=(5, 11)),
                       ratios={'depth/width': (1, 2.4)})}
random_controls = controls_for(sys.modules[__name__])


def runs(l, r, limit, stagger=False):
    return _bond(l, r, ceil((r-l)/limit), stagger)


class Balagan(Poem):
    module = sys.modules[__name__]
    SIZE = (3, 11)

    def compose(self):
        aged = self.variant == VARIANTS[1]
        timber = (119, 109, 94, 255) if aged else (119, 79, 50, 255)
        self.PALETTE = dict.fromkeys(KINDS, timber)
        self.PALETTE.update(sill=(70, 55, 43, 255), jamb=(76, 56, 41, 255),
                            lintel=(76, 56, 41, 255), pane=(117, 153, 158, 145),
                            turf=(125, 110, 62, 255) if aged else (86, 103, 53, 255))
        a, b = self.w/2, self.d/2
        rise = .35*self.vary('roof-rise', .20)
        wall_top = self.h-rise-.30
        x, z = a-.24, b-.24
        batter = .24*self.vary('wall-batter', .20)

        for l, r in runs(-x, x, .19):
            self.member('floorboard', l, r, FLOOR-.055, FLOOR, -z, z)
        for sign in (-1, 1):
            for l, r in runs(-z, z, 2.3):
                self.member('sill', sign*x-.12, sign*x+.12, 0, FLOOR, l, r)
            for l, r in runs(-x+.10, x-.10, 2.3):
                # Front threshold is flush with the finished floor.
                self.member('sill', l, r, 0, FLOOR, sign*z-.10, sign*z+.10)

        def face(axis, side, role, l, r, low, high, thick, name):
            points = []
            for y in (low, high):
                shift = batter*(y-FLOOR)/(wall_top-FLOOR)
                normal = side*((x if axis == 'z' else z)-shift)
                for p in (l(y), r(y)):
                    for n in (normal-thick/2, normal+thick/2):
                        points.append((n, y, p) if axis == 'z' else (p, y, n))
            self.mesh(role, hull(points), face=name)

        for axis, half in (('x', x), ('z', z)):
            for side in (-1, 1):
                name = ('front' if side < 0 else 'rear') if axis == 'x' else 'side'
                if name == 'front':
                    openings = [(-DOOR/2, DOOR/2, FLOOR, FLOOR+HEAD)]
                elif name == 'rear':
                    centres = (0.,) if self.line('windows') == 'single' else (-.59, .59)
                    openings = [(c-.24, c+.24, .97, 1.53) for c in centres]
                else:
                    openings = []

                def part(role, l, r, low, high, thick, limits=None):
                    left, right = limits or (l, r)

                    def edge(p, y):
                        shift = batter*(y-FLOOR)/(wall_top-FLOOR)
                        fraction = (p-left)/(right-left)
                        return p + shift*((1-fraction)*(left == -half)
                                          - fraction*(right == half))

                    face(axis, side, role, lambda y: edge(l, y), lambda y: edge(r, y),
                         low, high, thick, name)

                cursor = -half
                for l, r, low, high in openings:
                    for u, v in runs(cursor, l-.07, .23):
                        part('log', u, v, FLOOR, wall_top, .20, (cursor, l-.07))
                    part('jamb', l-.07, l, FLOOR, wall_top, .20)
                    part('jamb', r, r+.07, FLOOR, wall_top, .20)
                    part('lintel', l, r, high, high+.10, .20)
                    for u, v in runs(l, r, .23):
                        if low > FLOOR:
                            part('log', u, v, FLOOR, low, .20)
                        part('log', u, v, high+.10, wall_top, .20)
                    if low > FLOOR:
                        part('pane', l, r, low, high, .028)
                    cursor = r+.07
                for u, v in runs(cursor, half, .23):
                    part('log', u, v, FLOOR, wall_top, .20, (cursor, half))

        # Ceiling ties hold the wall heads apart; common and jack rafters
        # carry the deck down to the same wall plate on all four faces.
        for l, r in runs(-z+batter, z-batter, 1.25):
            centre = (l+r)/2
            self.member('tie', -x+batter-.08, x-batter+.08, wall_top-.08,
                        wall_top+.055, centre-.07, centre+.07)
        for sign in (-1, 1):
            for l, r in runs(-z+batter, z-batter, 2.4):
                self.member('tie', sign*(x-batter)-.10, sign*(x-batter)+.10,
                            wall_top-.015, wall_top+.08, l, r)
            for l, r in runs(-x+batter, x-batter, 2.4):
                self.member('tie', l, r, wall_top-.015, wall_top+.08,
                            sign*(z-batter)-.10, sign*(z-batter)+.10)
        hip = .70*a
        for sign in (-1, 1):
            for end in (False, True):
                edge = a if end else b

                def strip(role, low, high, u, v, drop, thick):
                    pts = []
                    for t in (low, high):
                        cross = b-hip*t if end else a*(1-t)
                        along = a*(1-t) if end else b-hip*t
                        top = self.h-rise*(1-t)-drop
                        for f in (u, v):
                            px, pz = (f*along, sign*cross) if end else (sign*cross, f*along)
                            pts.extend(((px, top, pz), (px, top-thick, pz)))
                    self.mesh(role, hull(pts), face='hip' if end else 'slope')

                for l, r in runs(-1, 1, .60/edge):
                    mid = (l+r)/2
                    strip('rafter', 0, 1, mid-.035/edge, mid+.035/edge, .18, .13)
                for l, r in runs(-1, 1, .24/edge):
                    strip('deck', 0, 1, l, r, .13, .051)
                courses = ceil(a/.42)
                for i in range(courses):
                    t = i/courses
                    width = a*(1-t) if end else b-hip*t
                    for l, r in runs(-1, 1, .70/width, i % 2):
                        strip('turf', t, (i+1)/courses, l, r, 0, .13)
        return self.document(dict(doorway=[DOOR, HEAD], wall_batter=batter))


def build_document(request):
    return Balagan(request).compose()


def rule_checks(document, _form):
    blocked = [p.id for p in document.placements if p.parameters.get('face') == 'front'
               and abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-7
               and p.position[1]-p.dimensions[1]/2 < FLOOR+HEAD-1e-7]
    yield ('clear_entry', not blocked, 'The fixed doorway is clear.',
           'A wall member obstructs the doorway.', blocked)
