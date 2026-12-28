"""Dutch market waag: a stepped brick gable and a sheltered weighing apron."""
from math import ceil
import sys

from .historic import _bond, hull, oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('waag', '1.0.0', 'Dutch Market Weigh House Architect')
PRODUCT = STYLE = 'dutch-market-weigh-house'
VARIANTS = ('red-brick-and-blue-tile', 'ochre-brick-and-red-tile')
CANOPIES = ('posted', 'bracketed')
DOOR, HEAD, FLOOR = 2.24, 2.72, .14
KINDS = dict(plinth='foundation', paving='floor', brick='wall', coping='trim',
             pane='window', mullion='trim', post='column', brace='beam',
             lintel='beam', rafter='beam', tile='roof', apron_tile='roof')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
SUBSTANCES = dict(plinth='limestone', paving='limestone', coping='limestone',
                  pane='window-glass', mullion='softwood', post='hardwood',
                  brace='hardwood', lintel='limestone', rafter='softwood',
                  tile='terracotta', apron_tile='terracotta')
FORMS = {PRODUCT: form(PRODUCT, 'Brick market weigh house with a stepped gable and loading canopy.',
                       (7, 8, 11), VARIANTS, KINDS.keys() - {'post'}, lines={'canopy': CANOPIES},
                       size=dict(width=(5.6, 10), height=(7, 10), depth=(8, 17)))}
random_controls = controls_for(sys.modules[__name__])


class Waag(Poem):
    module = sys.modules[__name__]
    SIZE = (5.6, 17)

    def compose(self):
        warm = self.variant == VARIANTS[1]
        brick = (171, 121, 75, 255) if warm else (133, 62, 49, 255)
        tile = (155, 70, 44, 255) if warm else (60, 77, 91, 255)
        self.PALETTE = dict.fromkeys(KINDS, (85, 58, 39, 255))
        self.PALETTE.update(brick=brick, coping=(207, 193, 164, 255),
                            plinth=(133, 129, 116, 255), paving=(159, 150, 133, 255),
                            lintel=(203, 182, 150, 255), mullion=(202, 192, 158, 255),
                            pane=(72, 104, 110, 180), tile=tile, apron_tile=tile)
        a, b = self.w/2, self.d/2
        x, front, back = a-.20, -b+1.65, b-.20
        eave = self.h*.61*self.vary('wall-plate', .045)
        ridge = self.h-.43
        bays = ceil((back-front-.4)/2.35)
        self.slab('plinth', -x, x, front, back, 0, FLOOR, module=1.05)
        self.slab('paving', -1.65, 1.65, -b, front, FLOOR, FLOOR+.025, module=.64)
        self.slab('paving', -x, x, front, back, FLOOR, FLOOR+.025, module=.64)
        floor = FLOOR+.025

        def strip(role, axis, l, r, y0, y1, c, t, **tags):
            p, q = c-t/2, c+t/2
            if axis == 'x':
                self.member(role, l, r, y0, y1, p, q, **tags)
            else:
                self.member(role, p, q, y0, y1, l, r, **tags)

        def masonry(axis, l, r, low, high, cross, face):
            n = ceil((high-low)/.106)
            for j in range(n):
                for u, v in _bond(l, r, ceil((r-l)/.39), bool(j%2)):
                    strip('brick', axis, u, v, low+(high-low)*j/n,
                          low+(high-low)*(j+1)/n, cross, .24, face=face)

        def window(axis, mid, cross, low, high):
            l, r = mid-.44, mid+.44
            strip('pane', axis, l, r, low, high, cross, .035)
            for u in (l+.025, mid, r-.025):
                strip('mullion', axis, u-.025, u+.025, low, high, cross, .09)
            for y in (low, (low+high)/2, high-.05):
                strip('mullion', axis, l, r, y, y+.05, cross, .09)
            strip('coping', axis, l-.10, r+.10, low-.085, low, cross, .35)

        for side in (-1, 1):
            cross = side*(x-.12)
            for l, r in _bond(front+.12, back-.12, bays, False):
                mid = (l+r)/2
                masonry('z', l, r, FLOOR, 1.18, cross, 'side')
                masonry('z', l, r, 2.64, eave, cross, 'side')
                for u, v in ((l, mid-.44), (mid+.44, r)):
                    masonry('z', u, v, 1.18, 2.64, cross, 'side')
                window('z', mid, cross, 1.18, 2.64)

        for c, face in ((front, 'market'), (back, 'rear')):
            if face == 'market':
                for l, r in ((-x, -DOOR/2), (DOOR/2, x)):
                    masonry('x', l, r, FLOOR, floor+HEAD+.16, c, face)
                strip('lintel', 'x', -DOOR/2, DOOR/2, floor+HEAD,
                      floor+HEAD+.16, c, .27, face=face)
                masonry('x', -x, x, floor+HEAD+.16, eave, c, face)
            else:
                masonry('x', -x, x, FLOOR, eave, c, face)
            # Each tread projects beyond the pitched roof behind the gable.
            steps = ceil(x/.59)
            for i in range(steps):
                outer, inner = x*(steps-i)/steps, x*(steps-i-1)/steps
                y0 = eave+(self.h-eave)*i/steps
                y1 = eave+(self.h-eave)*(i+1)/steps
                masonry('x', -outer, outer, y0, y1-.09, c, face)
                for l, r in ((-outer, -inner), (inner, outer)) if inner else ((-outer, outer),):
                    strip('coping', 'x', l, r, y1-.09, y1, c, .35, face=face)
                if inner:
                    masonry('x', -inner, inner, y1-.09, y1, c, face)

        def pitch(u):
            return ridge-(ridge-eave)*abs(u)/a

        def sloped(role, l, r, z0, z1, drop, thickness, **tags):
            y, v = pitch(l)-drop, pitch(r)-drop
            self.mesh(role, oriented_profile([(l,y-thickness), (r,v-thickness),
                                              (r,v), (l,y)], z1-z0, 'x', 0, (z0+z1)/2), **tags)

        span = back-front-.24
        frames = ceil(span/.76)
        for i in range(frames+1):
            z = front+.12+span*i/frames
            for l, r in ((-a, 0), (0, a)):
                sloped('rafter', l, r, z-.045, z+.045, .06, .15)
        courses = ceil(a/.30)
        for i in range(courses):
            u, v = a*(i+1)/courses, max(0, a*i/courses-.05)
            for z0, z1 in _bond(front+.12, b, ceil((b-front)/.37), bool(i%2)):
                for l, r in ((-u, -v), (v, u)):
                    sloped('tile', l, r, z0, z1, 0, .063, course=i)

        def apron(z):
            return 3.17+.53*(z+b)/1.65

        def diagonal(role, u, start, end):
            self.mesh(role, hull([(u+s, y+t, z) for z, y in (start, end)
                                  for s in (-.055, .055) for t in (-.061, .061)]))

        posted = self.line('canopy') == 'posted'
        for u in (-1.55, 1.55):
            if posted:
                self.member('post', u-.075, u+.075, floor, 3.06, -b+.08, -b+.23)
                diagonal('brace', u, (-b+.155, 2.50), (-b+.62, apron(-b+.62)-.14))
            else:
                diagonal('brace', u, (front, 2.12), (-b+.155, apron(-b+.155)-.14))
        self.member('rafter', -1.77, 1.77, 2.99, 3.10, -b+.09, -b+.22)
        for u in (-1.66, -.83, 0, .83, 1.66):
            diagonal('rafter', u, (-b, apron(-b)-.10), (front, apron(front)-.10))
        for z0, z1 in _bond(-b, front, 7, False):
            l = max(-b, z0-.045)
            for u, v in _bond(-1.82, 1.82, 12, False):
                self.mesh('apron_tile', hull([(s, apron(z)-t, z) for s in (u, v)
                                              for z in (l, z1) for t in (0, .052)]))
        return self.document(dict(bays=bays, canopy=self.line('canopy'), doorway=[DOOR, HEAD]))


def build_document(request):
    return Waag(request).compose()


def rule_checks(document, _form):
    blocked = [p.id for p in document.placements
               if p.parameters.get('face') == 'market'
               and abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-7
               and p.position[1]-p.dimensions[1]/2 < FLOOR+.025+HEAD-1e-7]
    yield ('clear_market_portal', not blocked, 'Market portal is clear.',
           'Masonry obstructs the market portal.', blocked)
