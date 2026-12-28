"""Hebridean blackhouse: a hipped thatch roof set inside a double stone wall."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('blackhouse', '1.0.0', 'Hebridean Blackhouse Architect')
PRODUCT = STYLE = 'hebridean-thatched-blackhouse'
SIZE = dict(width=(5., 7.), height=(3.65, 5.), depth=(8., 17.))
VARIANTS = ('grey-granite-and-straw', 'dark-basalt-and-reed')
PROFILES = ('close-lashings', 'wide-lashings')
KINDS = dict(outer='wall', inner='wall', hearting='wall', cope='wall', lintel='beam',
             flag='floor', rafter='beam', thatch='roof', rope='roof', weight='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Double stone walls with an inset, rope-lashed hipped thatch roof.',
                       (6., 4.25, 12.), VARIANTS, KINDS, size=SIZE, lines={'lashings': PROFILES})}
WALL = .90
DOOR = .98
HEAD = 1.84


class Blackhouse(Composer):
    module = sys.modules[__name__]
    SIZE = (3.65, 17.)

    def substance(self, role, kind):
        return {'rope': 'hemp-rope', 'rafter': 'oak', 'thatch': 'thatch'}.get(
            role, 'granite' if self.variant == VARIANTS[0] else 'basalt')

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        x, z = self.w/2, self.d/2
        eave_x, eave_z = x-.62, z-.62
        seat = min(2.22, 2.11*self.vary('wall-seat', .035))
        ridge = eave_z-eave_x
        spacing = .83 if verse(self.request)['lashings'] == PROFILES[0] else 1.34
        bays = ceil(2*ridge/(spacing*self.vary('lash-spacing', .08)))
        stations = [-ridge+2*ridge*(i+.5)/bays for i in range(bays)]
        # The entrance is in a long side, away from the hips.
        return x, z, seat, eave_x, eave_z, ridge, stations, -.28*z

    def compose(self):
        x, z, seat, ex, ez, ridge, stations, door = self.layout()
        dark = self.variant == VARIANTS[1]
        base = (91, 91, 85) if dark else (147, 139, 126)
        self.PALETTE = dict.fromkeys(KINDS, base+(255,))
        self.PALETTE.update(thatch=(126, 106, 72, 255) if dark else (167, 137, 83, 255),
                            rope=(79, 65, 48, 255), rafter=(91, 65, 43, 255),
                            hearting=(100, 90, 75, 255), flag=(114, 105, 95, 255))
        for axis, a, b, edge, sign, open_door in (
            ('z', -z, z, x, -1, True), ('z', -z, z, x, 1, False),
            ('x', -x+WALL, x-WALL, z, -1, False), ('x', -x+WALL, x-WALL, z, 1, False),
        ):
            def block(role, lo, hi, y0, y1, n0, n1, **tags):
                ca, cb = sorted((sign*(edge-n0), sign*(edge-n1)))
                bounds = (ca, cb, y0, y1, lo, hi) if axis == 'z' else (lo, hi, y0, y1, ca, cb)
                self.member(role, *bounds, **tags)

            # Separate facing leaves with small stone packing between them.
            layers = (('outer', 0., .26), ('hearting', .26, .64), ('inner', .64, WALL))
            courses = ceil(HEAD/.25)
            for j in range(courses):
                spans = ((a, door-DOOR/2), (door+DOOR/2, b)) if open_door else ((a, b),)
                for role, n0, n1 in layers:
                    for start, stop in spans:
                        pieces = ceil((stop-start)/(.42 if role == 'hearting' else .57))
                        for k, (lo, hi) in enumerate(_bond(start, stop, pieces, bool(j%2))):
                            if role != 'hearting':
                                shade = (k*13+j*17)%29-14
                                self.PALETTE[role] = tuple(c+shade for c in base)+(255,)
                            # Recess alternating faces and expose joints without
                            # shaving the bearing surfaces against the packing.
                            reveal = .009 + .011*((k+3*j)%4)/3
                            if role == 'outer':
                                lo += .006 if lo > start else 0.
                                hi -= .006 if hi < stop else 0.
                                n0 = reveal if axis == 'z' else 0.
                            block(role, lo, hi, HEAD*j/courses, HEAD*(j+1)/courses,
                                  n0, n1, course=j)
            if open_door:
                left, right = door-DOOR/2-.18, door+DOOR/2+.18
                for n0, n1 in ((0., .45), (.45, WALL)):
                    block('lintel', left, right, HEAD, seat, n0, n1)
                spans = ((a, left), (right, b))
            else:
                spans = ((a, b),)
            for start, stop in spans:
                for lo, hi in _bond(start, stop, ceil((stop-start)/.63), False):
                    block('cope', lo, hi, HEAD, seat, 0., WALL)

        self.slab('flag', -x+WALL, x-WALL, -z+WALL, z-WALL, 0., .07, module=.68)
        for lo, hi in _bond(door-DOOR/2, door+DOOR/2, 2, False):
            self.member('flag', -x, -x+WALL, 0., .07, lo, hi)

        edge_y, peak = seat+.20, self.h-.026
        for s in (-1, 1):
            self.roof_plane('thatch', [(s*ex,edge_y,-ez),(s*ex,edge_y,ez),(0,peak,ridge),
                                       (0,peak,-ridge)], thickness=.17, course=.27, piece=.52,
                            rafter='rafter', spacing=.59, section=(.085,.17), side=s)
            self.roof_plane('thatch', [(-ex,edge_y,s*ez),(ex,edge_y,s*ez),(0,peak,s*ridge)],
                            thickness=.17, course=.27, piece=.52, rafter='rafter',
                            spacing=.59, section=(.085,.17), hip=s)
        for i, station in enumerate(stations):
            # Each transverse lashing follows the roof and drops onto the exposed wall head.
            anchor = ex+.27
            trace = [(-anchor,seat+.10),(-ex,edge_y),(0,peak),(ex,edge_y),(anchor,seat+.10)]
            for (a, ya), (b, yb) in zip(trace, trace[1:]):
                self.mesh('rope', oriented_profile([(a,ya-.012),(b,yb-.012),(b,yb+.026),
                                                    (a,ya+.026)], .032, 'x', 0, station), lashing=i)
            for s in (-1, 1):
                u = s*anchor
                profile = [(u-.11,seat),(u+.11,seat),(u+.08,seat+.13),(u-.064,seat+.15)]
                self.mesh('weight', oriented_profile(profile, .19, 'x', 0, station), lashing=i)
        return self.document(dict(wall_thickness=WALL, ridge_length=2*ridge, lashings=len(stations)))


def build_document(request):
    return Blackhouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'granite', 'basalt', 'thatch', 'oak', 'hemp-rope'}


def rule_checks(document, form):
    x, _, seat, ex, _, _, stations, door = Blackhouse(document.request).layout()
    weights = [p for p in document.placements if p.role == 'weight']
    ropes = [p for p in document.placements if p.role == 'rope']
    expected = sorted((round(s*(ex+.27), 6), round(z, 6)) for s in (-1, 1) for z in stations)
    actual = sorted((round(p.position[0], 6), round(p.position[2], 6)) for p in weights
                    if abs(p.position[1]-p.dimensions[1]/2-seat) < 1e-6)
    yield ('blackhouse_weighted_lashings', expected == actual and
           sorted(p.parameters.get('lashing', -1) for p in ropes) == sorted(list(range(len(stations)))*4),
           'Roof lashings have paired ledge weights.', 'A lashing or a seated weight is missing.',
           [p.id for p in weights+ropes])
    blocked = [p.id for p in document.placements if all(
        min(c+d/2, hi)-max(c-d/2, lo) > 1e-6 for c,d,(lo,hi) in zip(
            p.position, p.dimensions, ((-x,-x+WALL+.15),(.07,HEAD),(door-DOOR/2,door+DOOR/2))))]
    yield ('blackhouse_open_entry', not blocked, 'The doorway clears both stone leaves.',
           'A member blocks the deep doorway.', blocked)
