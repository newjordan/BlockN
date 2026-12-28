"""Fan-plan steam locomotive shed: every service road points toward one turntable."""
from math import atan2, ceil, cos, hypot, sin
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('roundhouse', '1.0.0', 'Brick Locomotive Roundhouse Architect')
PRODUCT = STYLE = 'brick-locomotive-roundhouse'
VARIANTS = ('red-brick-and-blue-slate', 'buff-brick-and-grey-slate')
PITCHES = ('high-yard-front', 'high-rear-wall')
DOOR, HEAD, FLOOR = 3.6, 4.5, .12
GAUGE, RAIL_WIDTH = 1.435, .07
KINDS = dict(footing='foundation', floor='floor', pier='column', brick='wall',
             lintel='beam', light='window', rafter='beam', purlin='beam', slate='roof', rail='beam')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
SUBSTANCES = dict(footing='cast-concrete', floor='cast-concrete', lintel='wrought-iron',
                  light='window-glass', rafter='softwood', purlin='softwood', slate='slate', rail='wrought-iron')
FORMS = {PRODUCT: form(PRODUCT, 'Radial brick locomotive shed with one service road per bay.',
                       (30., 7., 10.), VARIANTS, KINDS, lines={'pitch': PITCHES},
                       size=dict(width=(25., 49.), height=(6.4, 9.), depth=(8., 12.)))}
random_controls = controls_for(sys.modules[__name__])


class Roundhouse(Poem):
    module = sys.modules[__name__]
    SIZE = (6.4, 49.)

    def compose(self):
        buff = self.variant == VARIANTS[1]
        brick = (184, 150, 104, 255) if buff else (143, 73, 53, 255)
        self.PALETTE = dict.fromkeys(KINDS, brick)
        self.PALETTE.update(footing=(91, 87, 82, 255), floor=(89, 85, 77, 255),
                            lintel=(58, 62, 61, 255), light=(102, 143, 146, 255),
                            rafter=(107, 76, 54, 255), purlin=(120, 86, 57, 255),
                            slate=(102, 105, 104, 255) if buff else (60, 73, 86, 255),
                            rail=(61, 60, 57, 255))
        sag = .19*self.d*self.vary('fan-sagitta', .14)
        radius = ((self.w/2)**2+sag**2)/(2*sag)
        angle = atan2(self.w/2, radius-sag)
        inner = (radius-self.d)/cos(angle)
        centre = self.d/2-radius
        bays = 2*max(2, int(inner*angle/5.1))
        high_front = self.line('pitch') == PITCHES[0]
        rise = min(1.25, .115*self.d)*self.vary('roof-rise', .1)

        def height(v):
            return self.h-rise*(v if high_front else 1-v)

        for bay in range(bays):
            a, b = [angle*(2*i/bays-1) for i in (bay, bay+1)]
            chord = 2*sin((b-a)/2)
            front, back = inner*chord, radius*chord

            def piece(role, u0, u1, v0, v1, bottom, top):
                # u traverses a straight chord; v follows radial bay divisions.
                points = []
                for v in (v0, v1):
                    r = inner+(radius-inner)*v
                    for u in (u0, u1):
                        x = r*(sin(a)*(1-u)+sin(b)*u)
                        z = centre+r*(cos(a)*(1-u)+cos(b)*u)
                        points.extend(((x, bottom(v), z), (x, top(v), z)))
                self.mesh(role, hull(points), bay=bay)

            def box(role, u0, u1, v0, v1, y0, y1):
                piece(role, u0, u1, v0, v1, lambda _: y0, lambda _: y1)

            half = DOOR/(2*front)
            left, right = .5-half, .5+half
            wall = .36/(radius-inner)
            for u0, u1 in _bond(0, 1, ceil(back/2), False):
                for v0, v1 in _bond(0, 1, ceil((radius-inner)/2), False):
                    box('floor', u0, u1, v0, v1, 0, FLOOR)
            box('lintel', left-.025, right+.025, 0, wall, FLOOR+HEAD, FLOOR+HEAD+.22)
            front_top = min(height(0), height(wall))-.15
            lintel_top = FLOOR+HEAD+.22
            for low, high, spans, role in ((FLOOR, lintel_top, ((0, left), (right, 1)), 'pier'),
                                           (lintel_top, front_top, ((0, 1),), 'brick')):
                for course, (y0, y1) in enumerate(_bond(low, high, ceil((high-low)/.21), False)):
                    for start, end in spans:
                        for u0, u1 in _bond(start, end, ceil((end-start)*front/.58), course % 2):
                            box(role, u0, u1, 0, wall, y0, y1)
            rear_top = min(height(1-wall), height(1))-.15
            for low, high, spans in ((FLOOR, 2.45, ((0, 1),)),
                                      (2.45, 4.35, ((0, .30), (.70, 1))),
                                      (4.35, rear_top, ((0, 1),))):
                for course, (y0, y1) in enumerate(_bond(low, high, ceil((high-low)/.21), False)):
                    for start, end in spans:
                        for u0, u1 in _bond(start, end, ceil((end-start)*back/.58), course % 2):
                            box('brick', u0, u1, 1-wall, 1, y0, y1)
            for i in range(3):
                u0, u1 = .30+i*.4/3, .30+(i+1)*.4/3
                box('light', u0+.004, u1-.004, 1-wall*.5, 1-wall*.39, 2.48, 4.32)
                box('lintel', u0, u0+.008, 1-wall*.55, 1-wall*.32, 2.45, 4.35)
            box('lintel', .28, .72, 1-wall, 1, 4.35, 4.49)
            # Only the two end walls close the fan; the bays share one interior.
            if bay in (0, bays-1):
                u0, u1 = (0, .035) if bay == 0 else (.965, 1)
                for v0, v1 in _bond(wall, 1-wall, ceil((radius-inner)/.61), False):
                    top = min(height(v0), height(v1))-.15
                    box('footing', u0, u1, v0, v1, 0, FLOOR)
                    for y0, y1 in _bond(FLOOR, top, ceil((top-FLOOR)/.22), False):
                        box('brick', u0, u1, v0, v1, y0, y1)
            for u in (.023, .33, .67, .977):
                piece('rafter', u-.018, u+.018, 0, 1,
                      lambda v: height(v)-.29, lambda v: height(v)-.075)
            rows = ceil((radius-inner)/.38)
            for j in range(rows):
                v0, v1 = j/rows, (j+1)/rows
                if j % 3 == 0:
                    piece('purlin', 0, 1, v0, v0+.27/rows,
                          lambda v: height(v)-.16, lambda v: height(v)-.046)
                for u0, u1 in _bond(0, 1, ceil(back/.48), j % 2):
                    piece('slate', u0, u1, v0, v1, lambda v: height(v)-.054, height)
            # Constant track gauge: the parallel rails do not fan within a bay.
            for side in (-1, 1):
                offset = side*(GAUGE+RAIL_WIDTH)/2
                pts = []
                for v in (.008, .96):
                    r = inner+(radius-inner)*v
                    for dx in (offset-RAIL_WIDTH/2, offset+RAIL_WIDTH/2):
                        u = .5+dx/(r*chord)
                        x = r*(sin(a)*(1-u)+sin(b)*u)
                        z = centre+r*(cos(a)*(1-u)+cos(b)*u)
                        pts.extend(((x, FLOOR, z), (x, FLOOR+.075, z)))
                self.mesh('rail', hull(pts), bay=bay)
        return self.document(dict(stalls=bays, doorway=[DOOR, HEAD], track_gauge=GAUGE))


def build_document(request):
    return Roundhouse(request).compose()


def rule_checks(document, _form):
    tracks = {}
    for p in document.placements:
        if p.role == 'rail':
            tracks.setdefault(p.parameters['bay'], []).append(p)
    expected = {p.parameters['bay'] for p in document.placements if p.role == 'lintel'}
    bad = []
    for rails in tracks.values():
        if len(rails) == 2:
            (x, _, z), (xx, _, zz) = (p.position for p in rails)
            if abs(hypot(x-xx, z-zz)-RAIL_WIDTH-GAUGE) < 1e-5:
                continue
        bad.extend(p.id for p in rails)
    yield ('service_roads', bool(expected) and tracks.keys() == expected and not bad,
           'Every stall has a standard-gauge service road.', 'Stall track pair or gauge is incorrect.', bad)
