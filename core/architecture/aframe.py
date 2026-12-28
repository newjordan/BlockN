"""Mid-century A-frame: repeated timber couples and a glazed gable screen."""
from collections import Counter
from math import ceil, hypot
import sys

from .historic import oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('aframe', '1.0.0', 'Mid-century A-frame Architect')
PRODUCT = STYLE = 'midcentury-aframe-cabin'
VARIANTS = ('cedar-and-verdigris', 'silverwood-and-brown-copper')
GABLES = ('panoramic', 'central-lantern')
SIZE = dict(width=(6., 11.), height=(5.5, 10.), depth=(6., 20.))
KINDS = dict(plinth='foundation', floorboard='floor', rafter='beam', ridge='beam',
             batten='beam', roof_pan='roof', standing_seam='roof', mullion='beam',
             glass='window', siding='wall', door='door', transom='beam')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(plinth='cast-concrete', roof_pan='copper-sheet', standing_seam='copper-sheet',
                  glass='window-glass', siding='cedar', door='cedar')
FORMS = {PRODUCT: form(PRODUCT, 'A steep timber A-frame on a low plinth with a glazed gable.',
                       (8., 7., 11.), VARIANTS, KINDS, size=SIZE,
                       ratios={'height/width': (.77, 1.15)}, lines={'gable': GABLES})}
random_controls = controls_for(sys.modules[__name__])
DECK, EAVE, DOOR_HALF, DOOR_H = .36, .49, .52, 2.07


class AFrame(Poem):
    module = sys.modules[__name__]
    SIZE = (5.5, 20.)

    def layout(self):
        bays = ceil(self.d/(2.45*self.vary('couple-pitch', .12)))
        runs = ceil(hypot(self.w/2, self.h-EAVE)/2.55)
        strips = ceil(self.d/.62)
        return bays, runs, strips

    def compose(self):
        bays, runs, strips = self.layout()
        half, depth = self.w/2, self.d/2
        brown = self.variant == VARIANTS[1]
        wood = (152, 145, 132, 255) if brown else (153, 85, 46, 255)
        frame = (51, 46, 41, 255) if brown else (75, 46, 28, 255)
        copper = (102, 65, 50, 255) if brown else (59, 112, 104, 255)
        self.PALETTE = dict.fromkeys(KINDS, frame)
        self.PALETTE.update(plinth=(138, 135, 124, 255), floorboard=(170, 133, 86, 255),
                            siding=wood, door=wood, roof_pan=copper,
                            standing_seam=tuple(int(c*.78) for c in copper[:3])+(255,),
                            glass=(133, 188, 195, 110))

        def height(x):
            return self.h-(self.h-EAVE)*abs(x)/half

        def strip(role, x0, x1, z0, z1, offset, thickness, **tags):
            a, b = height(x0)-offset, height(x1)-offset
            profile = [(x0, a-thickness), (x1, b-thickness), (x1, b), (x0, a)]
            self.mesh(role, oriented_profile(profile, z1-z0, 'x', 0., (z0+z1)/2), **tags)

        for i in range(bays):
            a, b = self.d*(i/bays-.5), self.d*((i+1)/bays-.5)
            self.member('plinth', -half, half, 0., DECK-.09, a, b, bay=i)
            boards = ceil(self.w/.23)
            for j in range(boards):
                x = -half+self.w*j/boards
                self.member('floorboard', x, x+self.w/boards, DECK-.09, DECK, a, b, bay=i)
            self.member('ridge', -.09, .09, self.h-.39, self.h-.22, a, b, bay=i)
            for side in (-1, 1):
                for j in range(1, runs):
                    x = side*half*j/runs
                    strip('batten', x-.035, x+.035, a, b, .045, .08, bay=i, side=side)
        for i in range(bays+1):
            z = min(depth-.34, max(-depth+.34, self.d*(i/bays-.5)))
            for side in (-1, 1):
                slope = (self.h-EAVE)/half
                heel = half-(DECK+.34-EAVE)/slope
                toe = heel+.09
                points = [(0., self.h-.34), (side*heel, DECK), (side*toe, DECK),
                          (side*toe, height(toe)-.105), (0., self.h-.105)]
                if side < 0:
                    points.reverse()
                self.mesh('rafter', oriented_profile(points, .17, 'x', 0., z), station=i, side=side)
        for side in (-1, 1):
            for j in range(runs):
                x0, x1 = sorted((side*half*j/runs, side*half*(j+1)/runs))
                for i in range(strips):
                    a, b = self.d*(i/strips-.5), self.d*((i+1)/strips-.5)
                    strip('roof_pan', x0, x1, a, b, .025, .035, side=side, run=j, pan=i)
                    strip('standing_seam', x0, x1, b-.025, b, 0., .026,
                          side=side, run=j, pan=i)

        # The gable is a clipped stick-built screen, not a triangular infill mesh.
        outer = half-.16
        segments = ceil((outer-DOOR_HALF)/.76)
        edges = [DOOR_HALF+(outer-DOOR_HALF)*i/segments for i in range(segments+1)]
        xs = [-x for x in reversed(edges)]+edges
        door_top = DECK+DOOR_H
        for front in (True, False):
            z = (-1 if front else 1)*(depth-.14)
            def panel(role, xa, xb, ya, yb, thickness, **tags):
                # Clip first against each of the two roof planes; the centre bay straddles the ridge.
                spans = [(xa, 0.), (0., xb)] if xa < 0 < xb else [(xa, xb)]
                for a, b in spans:
                    cap = lambda x: height(x)-.092
                    slope = (cap(b)-cap(a))/(b-a)
                    if max(cap(a), cap(b)) <= ya+1e-8:
                        continue
                    if cap(a) < ya:
                        a += (ya-cap(a))/slope
                    if cap(b) < ya:
                        b += (ya-cap(b))/slope
                    cuts = [a, b]
                    if min(cap(a), cap(b)) < yb < max(cap(a), cap(b)):
                        cuts.insert(1, a+(yb-cap(a))/slope)
                    points = [(a, ya), (b, ya)]+[(x, min(yb, cap(x))) for x in reversed(cuts)]
                    points = [p for i, p in enumerate(points) if hypot(p[0]-points[i-1][0], p[1]-points[i-1][1]) > 1e-8]
                    self.mesh(role, oriented_profile(points, thickness, 'x', 0., z), front=front, **tags)

            for i, x in enumerate(xs):
                panel('mullion', x-.038, x+.038, DECK, self.h, .14, post=i)
            for i, (left, right) in enumerate(zip(xs, xs[1:])):
                center = left < 0 < right
                a, b = left+.038, right-.038
                glazed = front and (self.line('gable') == GABLES[0] or center)
                if front and center:
                    self.member('door', -DOOR_HALF+.04, DOOR_HALF-.04, DECK, door_top-.006,
                                z-.035, z+.035, front=True)
                    panel('transom', a, b, door_top, door_top+.085, .14, light=i)
                y = door_top+.085 if center and front else DECK
                course = 0
                while y < height(min((a, b), key=abs) if not center else 0.)-.092:
                    step = 1.13*self.vary('glazing-course', .08) if glazed else .21
                    panel('glass' if glazed else 'siding', a, b, y, y+step-.035,
                          .024 if glazed else .044, light=i, course=course)
                    panel('transom', a, b, y+step-.035, y+step, .11, light=i, course=course)
                    y += step
                    course += 1
        return self.document(dict(bays=bays, roof_runs=runs, roof_pans_per_run=strips,
                                  entry=(2*(DOOR_HALF-.038), DOOR_H)))


def build_document(request):
    return AFrame(request).compose()


def rule_checks(document, _form):
    cabin = AFrame(document.request)
    bays, runs, strips = cabin.layout()
    for role, keys, expected in (
        ('rafter', ('station', 'side'), ((i, s) for i in range(bays+1) for s in (-1, 1))),
        ('roof_pan', ('side', 'run', 'pan'), ((s, j, k) for s in (-1, 1) for j in range(runs) for k in range(strips))),
    ):
        actual = Counter(tuple(p.parameters.get(key) for key in keys)
                         for p in document.placements if p.role == role)
        yield (role+'_layout', actual == Counter(expected), f'Every {role} is in its schedule.',
               f'The {role} schedule has missing or duplicated members.', [])
    opening = [p.id for p in document.placements if p.role != 'door'
               and p.position[2]-p.dimensions[2]/2 < -cabin.d/2+.23
               and abs(p.position[0])-p.dimensions[0]/2 < DOOR_HALF-.038-1e-7
               and p.position[1]-p.dimensions[1]/2 < DECK+DOOR_H-1e-7
               and p.position[1]+p.dimensions[1]/2 > DECK+1e-7]
    yield ('clear_entry', not opening, 'The door fits a clear frame.',
           'A member encroaches on the door opening.', opening)
