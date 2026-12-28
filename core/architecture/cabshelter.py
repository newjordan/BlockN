"""London cabmen's shelter: a glazed timber street room with built-in benches."""
from math import ceil
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('cabshelter', '1.0.0', "London Cabmen's Shelter Architect")
PRODUCT = STYLE = 'london-cabmens-shelter'
VARIANTS = ('shelter-green-and-slate', 'bottle-green-and-grey-slate')
ROOFS = ('hipped', 'gabled')
DOOR, HEAD, FLOOR = .92, 2.03, .14
KINDS = dict(kerb='foundation', floorboard='floor', post='column', rail='beam',
             dado='wall', glass='panel', mullion='beam', bench='equipment',
             rafter='beam', slate='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(kerb='granite', glass='window-glass', slate='slate')
FORMS = {PRODUCT: form(PRODUCT, 'Glazed street shelter with a painted timber dado and slate roof.',
                       (2.8, 3.45, 5.8), VARIANTS, KINDS, lines={'roof': ROOFS},
                       size=dict(width=(2.5, 3.3), height=(3.25, 4.1), depth=(4.4, 8.4)))}
random_controls = controls_for(sys.modules[__name__])


def pieces(a, b, maximum):
    return _bond(a, b, ceil((b-a)/maximum), False)


class CabShelter(Poem):
    module = sys.modules[__name__]
    SIZE = (2.5, 8.4)

    def compose(self):
        dark = self.variant == VARIANTS[1]
        green = (27, 65, 52, 255) if dark else (60, 107, 70, 255)
        trim = (123, 151, 118, 255) if dark else (180, 189, 141, 255)
        self.PALETTE = dict.fromkeys(KINDS, green)
        self.PALETTE.update(kerb=(102, 104, 98, 255), floorboard=(114, 86, 63, 255),
                            bench=(155, 111, 68, 255), mullion=trim, rail=trim,
                            glass=(134, 175, 175, 116),
                            slate=(112, 110, 108, 255) if dark else (65, 77, 90, 255))
        a, b = self.w/2, self.d/2
        x, z = a-.18, b-.18
        rise = self.w*.235*self.vary('roof-rise', .09)
        eave = self.h-rise
        # At a hip, the end slope has the same pitch as the side slope.
        hip = a if self.line('roof') == ROOFS[0] else 0.
        plate = eave+rise*min((a-x)/a, .18/hip if hip else 1)-.09
        knee = FLOOR+.93
        door_top = FLOOR+HEAD
        side_bays = tuple(pieces(-z, z, 1.13))

        for l, r in pieces(-x-.06, x+.06, .18):
            self.member('floorboard', l, r, .08, FLOOR, -z-.06, z+.06)
        for s in (-1, 1):
            for l, r in pieces(-z-.08, z+.08, .56):
                self.member('kerb', s*x-.09, s*x+.09, 0., .085, l, r)

        def wall(axis, normal, l, r, bottom, top, thick, role, face):
            n0, n1 = normal-thick/2, normal+thick/2
            box = (l, r, bottom, top, n0, n1) if axis == 'x' else (n0, n1, bottom, top, l, r)
            self.member(role, *box, face=face)

        def panel(axis, normal, l, r, face):
            def part(role, u, v, y, t, thickness):
                wall(axis, normal, u, v, y, t, thickness, role, face)
            for u, v in pieces(l, r, .16):
                part('dado', u+.002, v-.002, FLOOR, knee, .065)
            part('rail', l, r, FLOOR+.04, FLOOR+.13, .102)
            part('rail', l, r, knee-.04, knee+.045, .11)
            part('rail', l, r, plate-.12, plate, .12)
            for u, v in pieces(l, r, .36):
                mid = (u+v)/2
                part('glass', u, mid, knee+.045, plate-.115, .02)
                part('glass', mid, v, knee+.045, plate-.115, .02)
                part('mullion', mid-.015, mid+.015, knee+.041, plate-.115, .052)
                if v < r-1e-8:
                    part('mullion', v-.016, v+.016, knee+.041, plate-.115, .052)
            transom = (knee+plate)/2
            part('mullion', l, r, transom-.017, transom+.017, .052)

        for s in (-1, 1):
            for t in [side_bays[0][0], *(v for _, v in side_bays)]:
                wall('z', s*x, t-.052, t+.052, FLOOR, plate, .104, 'post', 'side')
            for l, r in side_bays:
                panel('z', s*x, l+.05, r-.05, 'side')
                # Seat planks meet supports which bear directly on the floor.
                u, v = sorted((s*(x-.39), s*(x-.035)))
                self.member('bench', u, v, FLOOR+.41, FLOOR+.46, l+.052, r-.052)
                t = (l+r)/2
                self.member('bench', u+.04, v-.015, FLOOR, FLOOR+.415, t-.05, t+.05)
        panel('x', z, -x+.051, x-.051, 'rear')
        for l, r in ((-x+.051, -DOOR/2-.075), (DOOR/2+.075, x-.051)):
            panel('x', -z, l, r, 'front')
        for l, r in ((-DOOR/2-.076, -DOOR/2), (DOOR/2, DOOR/2+.076)):
            wall('x', -z, l, r, FLOOR, plate, .115, 'post', 'front')
        wall('x', -z, -DOOR/2, DOOR/2, door_top, door_top+.09, .115, 'rail', 'front')
        wall('x', -z, -DOOR/2, DOOR/2, door_top+.09, plate, .065, 'dado', 'front')

        def strip(role, side, low, high, l, r, end=False, drop=0., thick=.035):
            """Interpolate the two along-course boundaries on one roof plane."""
            vertices = []
            for t in (low, high):
                edge = a*(1-t) if end else b-hip*t
                cross = b-hip*t if end else a*(1-t)
                for u in (l, r):
                    along = u*edge
                    px, pz = (along, side*cross) if end else (side*cross, along)
                    top = eave+rise*t-drop
                    vertices += [(px, top, pz), (px, top-thick, pz)]
            self.mesh(role, hull(vertices), roof_face=('end' if end else 'side'))

        for side in (-1, 1):
            for end in ((False, True) if hip else (False,)):
                edge = a if end else b
                for u, v in pieces(-1, 1, .60/edge):
                    at = (u+v)/2
                    strip('rafter', side, 0., 1., at-.035/edge, at+.035/edge,
                          end, drop=.033, thick=.115)
                courses = ceil(a/.23)
                for k in range(courses):
                    low, high = k/courses, (k+1)/courses
                    width = (a*(1-low) if end else b-hip*low)
                    for u, v in _bond(-1, 1, ceil(2*width/.31), k % 2):
                        strip('slate', side, low, high, u, v, end)
            if not hip:
                for l, r in (*pieces(-x, 0., .16), *pieces(0., x, .16)):
                    self.mesh('dado', hull([(u, y, side*z+offset) for u in (l, r)
                                            for y in (plate-.01, self.h-rise*abs(u)/a-.044)
                                            for offset in (-.034, .034)]), face='gable')
        return self.document(dict(window_bays_per_side=len(side_bays), doorway=[DOOR, HEAD]))


def build_document(request):
    return CabShelter(request).compose()


def rule_checks(document, _form):
    blocked = [p.id for p in document.placements if p.parameters.get('face') == 'front'
               and abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-7
               and p.position[1]-p.dimensions[1]/2 < FLOOR+HEAD-1e-7]
    yield ('clear_shelter_door', not blocked, 'The fixed front doorway is clear.',
           'A member obstructs the shelter doorway.', blocked)
