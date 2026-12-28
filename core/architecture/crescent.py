"""Georgian crescent: radial row houses behind a continuous concave front."""
from math import ceil, cos, pi, sin, tan
import sys

from .historic import _bond, sector_mesh
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('crescent', '1.0.0', 'Georgian Crescent Architect')
PRODUCT = STYLE = 'georgian-crescent-terrace'
VARIANTS = ('honey-limestone', 'pale-limestone')
ORDERS = ('giant-pilasters', 'banded-ashlar')
SIZE = dict(width=(32., 72.), height=(10., 16.), depth=(13., 24.))
KINDS = dict(plinth='foundation', ashlar='wall', brick='wall', party_wall='wall',
             floor='floor', rafter='beam', pane='window', sash='trim', head='beam', sill='trim',
             string='trim', cornice='trim', pilaster='column', slate='roof', chimney='chimney')
SUBSTANCES = dict(brick='fired-clay-brick', chimney='fired-clay-brick',
                  floor='oak', rafter='oak', sash='oak', pane='window-glass', slate='slate')
FORMS = {PRODUCT: form(PRODUCT, 'Curved Georgian row houses with a common ashlar elevation.',
                       (42., 12., 16.), VARIANTS, set(KINDS)-{'pilaster'}, size=SIZE,
                       ratios={'depth/width': (.29, .45)}, lines={'order': ORDERS})}
random_controls = controls_for(sys.modules[__name__])


class Crescent(Poem):
    module = sys.modules[__name__]
    SIZE = (10., 72.)

    def compose(self):
        order = self.line('order')
        stone = (199, 167, 112) if self.variant == VARIANTS[0] else (213, 205, 180)
        self.PALETTE = dict(wall=(*stone, 255), trim=(*stone, 255),
                            brick=(131, 76, 61, 255), chimney=(121, 71, 57, 255),
                            slate=(61, 70, 81, 255), pane=(57, 76, 85, 255),
                            sash=(222, 217, 196, 255), floor=(127, 93, 65, 255),
                            plinth=(138, 128, 110, 255))
        # Outside back is the convex arc; the inner plinth defines the front corners.
        span = 7.2
        low, high = 0., pi/2
        for _ in range(48):
            a = (low+high)/2
            if self.w/2*tan(a/2)+span*cos(a) < self.d:
                low = a
            else:
                high = a
        a = (low+high)/2
        outer = self.w/(2*sin(a))
        inner = outer-span
        front, back = inner+.22, outer-.12
        count = max(3, round((2*a*front)/7.4))
        storeys = 3 if self.h < 13.6 else 4
        eave = max(.24+2.35*storeys, self.h-2.65*self.vary('roof-rise', .10))
        step = 2*a/(3*count)

        def piece(role, l, r, y0, y1, ri, ro, ri1=None, ro1=None, **tags):
            # Split on the centre meridian to preserve the exact convex envelope.
            cuts = (l, 0., r) if role in ('plinth', 'slate') and l < -1e-10 and r > 1e-10 else (l, r)
            for x, z in zip(cuts, cuts[1:]):
                self.mesh(role, sector_mesh(0., 0., ri, ro, pi/2+x, pi/2+z, y0, y1,
                                            ri1, ro1, segments=2), **tags)

        def masonry(role, l, r, y0, y1, ri, ro, **tags):
            if r-l < 1e-8 or y1-y0 < 1e-8:
                return
            brick = role == 'brick'
            rows = ceil((y1-y0)/(.24 if brick else .48))
            blocks = ceil((r-l)*ro/(.52 if brick else 1.18))
            for row in range(rows):
                ya, yb = (y0+(y1-y0)*i/rows for i in (row, row+1))
                for l0, r0 in _bond(l, r, blocks, row % 2):
                    piece(role, l0, r0, ya, yb, ri, ro, course=row, **tags)

        ridge = (front+back)/2
        peak = self.h-.82

        def party(l, r, boundary):
            for row in range(ceil((eave-.24)/.46)):
                y0 = .24+row*.46
                y1 = min(eave, y0+.46)
                for ri, ro in _bond(front+.34, back-.34, 7, row % 2):
                    piece('party_wall', l, r, y0, y1, ri, ro, boundary=boundary, course=row)
            for row in range(ceil((peak-eave)/.24)):
                y0 = eave+row*.24
                y1 = min(peak, y0+.24)
                f = (y1-eave)/(peak-eave)
                ri, ro = front+.12+(ridge-front-.12)*f, back-.12+(ridge-back+.12)*f
                if ro-ri > .04:
                    for j, k in _bond(ri, ro, max(1, ceil((ro-ri)/1.1)), row % 2):
                        piece('party_wall', l, r, y0, y1, j, k, boundary=boundary, attic=True)

        for bay in range(3*count):
            house, column = divmod(bay, 3)
            l, r = -a+bay*step, -a+(bay+1)*step
            mid = (l+r)/2
            tags = dict(house=house, bay=bay)
            for j in range(4):
                for u, v in _bond(l, r, ceil((r-l)*outer/1.45), j % 2):
                    piece('plinth', u, v, 0., .24, inner+span*j/4, inner+span*(j+1)/4, **tags)
            # Orthogonal to the street at each property line, not parallel slabs.
            if column == 0:
                w = .19/front
                left, right = (l, l+w) if bay == 0 else (l-w/2, l+w/2)
                party(left, right, house)
                if order == ORDERS[0] and bay:
                    for y0, y1, mul in ((.30, .56, 1.2), (.56, eave-.55, 1.), (eave-.55, eave-.32, 1.25)):
                        for j in range(ceil((y1-y0)/.62)):
                            ya = y0+j*.62
                            piece('pilaster', l-w*mul, l+w*mul, ya, min(y1, ya+.62),
                                  inner+.03, front, **tags)
            if bay == 3*count-1:
                party(r-.19/front, r, count)

            for level in range(storeys):
                y0 = .24+(eave-.24)*level/storeys
                y1 = .24+(eave-.24)*(level+1)/storeys
                if level:
                    for u, v in _bond(l, r, ceil((r-l)*back/.30), False):
                        piece('floor', u, v, y0-.08, y0, front+.32, back-.32, **tags)
                for is_front, radius, ri, ro, role in ((True, front, front, front+.36, 'ashlar'),
                                                       (False, back, back-.36, back, 'brick')):
                    door = level == 0 and column == 1
                    # Dimension the opening at the narrowest radius through the reveal.
                    half = (.55 if door else .51)/ri
                    u, v = mid-half, mid+half
                    sill = y0 if door else y0+.70
                    head = y0+2.05 if door else min(y0+2.15, y1-.27)
                    for lo, hi in ((l, u), (v, r)):
                        masonry(role, lo, hi, y0, head, ri, ro, **tags)
                    masonry(role, l, r, head+.17, y1, ri, ro, **tags)
                    masonry(role, l, u-.07/ri, head, head+.17, ri, ro, **tags)
                    masonry(role, v+.07/ri, r, head, head+.17, ri, ro, **tags)
                    piece('head', u-.07/ri, v+.07/ri, head, head+.17, ri, ro, **tags)
                    if door:
                        continue
                    masonry(role, u, v, y0, sill-.11, ri, ro, **tags)
                    piece('sill', u, v, sill-.11, sill, ri, ro, **tags)
                    face = radius+(.09 if is_front else -.09)
                    piece('pane', u, v, sill, head, face, face+.018, **tags)
                    face += -.022 if is_front else .019
                    for k in (u+.025/ri, mid, v-.025/ri):
                        piece('sash', k-.021/ri, k+.021/ri, sill, head, face, face+.021, **tags)
                    for y in (sill, sill+.58*(head-sill), head-.042):
                        piece('sash', u, v, y, y+.042, face, face+.021, **tags)
                if level:
                    piece('string', l, r, y0, y0+.10, inner+.12, front, **tags)
            piece('cornice', l, r, eave-.23, eave, inner+.05, front, **tags)
            for start in (inner+.10, outer):
                for rail in (.25, .75):
                    mid_rail = l+step*rail
                    piece('rafter', mid_rail-.055/back, mid_rail+.055/back, eave, peak,
                          start-.23, start-.085, ridge-.23, ridge-.085, **tags)
                n = ceil((peak-eave)/.25)
                for course in range(n):
                    f, g = course/n, (course+1)/n
                    p, q = start+(ridge-start)*f, start+(ridge-start)*g
                    # Slate bands have radial lap; like real slates they are laid from eave up.
                    for u, v in _bond(l, r, ceil((r-l)*max(p,q)/.48), course % 2):
                        piece('slate', u, v, eave+(peak-eave)*f, eave+(peak-eave)*g,
                              p-.085, p, q-.085, q, **tags)
            piece('slate', l, r, peak-.07, peak+.04, ridge-.12, ridge+.04, **tags)
            if column == 0:
                shaft = l+.32/front
                for row in range(5):
                    piece('chimney', shaft, shaft+.68/front, peak-.08+row*.18, peak+.10+row*.18,
                          ridge-.33, ridge+.27, **tags)
        return self.document(dict(houses=count, storeys=storeys, front_radius=front, order=order))


def build_document(request):
    return Crescent(request).compose()


def rule_checks(document, form):
    rules = document.metadata['crescent_rules']
    walls = {p.parameters['boundary'] for p in document.placements if p.role == 'party_wall'}
    yield ('radial_party_walls', walls == set(range(rules['houses']+1)),
           'Each property line has a radial wall.', 'A radial wall is missing.', [])
    bays = {p.parameters['bay'] for p in document.placements if p.role == 'pane'}
    yield ('continuous_window_rhythm', bays == set(range(3*rules['houses'])),
           'Every bay has glazed sashes.', 'A facade bay is missing its glazing.', [])
