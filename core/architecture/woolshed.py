"""Australian shearing shed with a raised timber floor and ridge monitor."""
from math import ceil
import sys

from .historic import oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('woolshed', '1.0.0', 'Australian Monitor Woolshed Architect')
PRODUCT = STYLE = 'australian-monitor-woolshed'
SIZE = dict(width=(8., 14.), height=(5.5, 8.), depth=(10., 30.))
VARIANTS = ('silver-and-jarrah', 'oxide-and-grey')
MONITORS = ('glazed', 'louvred')
KINDS = dict(stump='foundation', deck='floor', post='column', tie='beam',
             board='wall', rafter='beam', sheet='roof', monitor_frame='beam',
             glass='window', louvre='trim', step='floor')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(stump='sandstone', sheet='wrought-iron', glass='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'Raised weatherboard shearing shed under a two-sided ridge monitor.',
                       (10., 6.4, 18.), VARIANTS, KINDS.keys()-{'glass', 'louvre'},
                       size=SIZE, lines={'monitor': MONITORS})}
random_controls = controls_for(sys.modules[__name__])
FLOOR, ENTRY, HEAD = .34, 2.40, 2.45


class Woolshed(Poem):
    module = sys.modules[__name__]
    SIZE = (5.5, 30.)

    def compose(self):
        red = self.variant == VARIANTS[1]
        glazed = self.line('monitor') == MONITORS[0]
        board = (148, 144, 128) if red else (132, 82, 59)
        self.PALETTE = dict(stump=(145, 130, 108, 255), deck=(123, 99, 75, 255),
                            post=(92, 69, 52, 255), tie=(92, 69, 52, 255),
                            sheet=(135, 67, 49, 255) if red else (150, 163, 167, 255),
                            monitor_frame=(72, 63, 49, 255), glass=(107, 154, 164, 210),
                            louvre=(91, 76, 60, 255), step=(123, 99, 75, 255))
        x, z = self.w/2, self.d/2
        wall, end = x-.26, z-.42
        monitor = .22*self.w
        eave = self.h - 2.02*self.vary('eave-drop', .08)
        lean, sill, cap = eave+.57, eave+.54, self.h-.54
        bays = ceil(2*end/(3.1*self.vary('bent-spacing', .09)))
        zs = [-end+2*end*i/bays for i in range(bays+1)]
        for i, u in enumerate(zs):
            for v in (-wall+.16, -monitor, monitor, wall-.16):
                self.member('stump', v-.15, v+.15, 0., FLOOR-.10, u-.15, u+.15, bent=i)
                self.member('post', v-.08, v+.08, FLOOR, cap if abs(v)==monitor else eave-.13,
                            u-.08, u+.08, bent=i)
            for a, b in zip((-wall, -monitor, monitor), (-monitor, monitor, wall)):
                self.member('tie', a, b, eave-.26, eave-.13, u-.09, u+.09, bent=i)
        self.slab('deck', -wall, wall, -end-.10, end+.10, FLOOR-.10, FLOOR, module=.5)
        self.member('step', -ENTRY/2, ENTRY/2, 0., FLOOR/2, -z, -end-.10)

        def colour(i, k):
            shade = self.pick(f'board-{i}-{k}', (-7, -3, 0, 3, 6))
            self.PALETTE['board'] = tuple(c+shade for c in board)+(255,)

        # Lap boards continue through the lower wall; stop at the loading jambs.
        levels = (FLOOR, FLOOR+HEAD, eave-.09)
        row = 0
        for low, high in zip(levels, levels[1:]):
            n = ceil((high-low)/.23)
            for j in range(n):
                a, b = low+(high-low)*j/n, low+(high-low)*(j+1)/n
                for i, (l, r) in enumerate(zip(zs, zs[1:])):
                    colour(i, row)
                    for s in (-1, 1):
                        self.member('board', s*(wall-.04), s*(wall+.02- .024*(row%2)), a, b,
                                    l-(.06 if i==0 else 0), r+(.06 if i==bays-1 else 0), course=row)
                for side in (-1, 1):
                    cuts = ((-wall, -ENTRY/2), (ENTRY/2, wall)) if side==-1 and low==FLOOR else ((-wall, wall),)
                    for l, r in cuts:
                        count = ceil((r-l)/2.8)
                        for k in range(count):
                            colour(k+row%2, row)
                            self.member('board', l+(r-l)*k/count, l+(r-l)*(k+1)/count,
                                        a, b, side*end-.06, side*end+.06, course=row)
                row += 1

        # Raked end closures fill the lean-tos and the upper monitor gables.
        for s in (-1, 1):
            for l, r, bottom, top_l, top_r in (
                    (s*wall, s*monitor, eave-.09, eave+.57*(x-wall)/(x-monitor)-.004, lean-.004),
                    (s*monitor, 0., eave-.09, cap+.54*.12/(monitor+.12)-.004, self.h-.004)):
                for k in range(ceil((max(top_l, top_r)-bottom)/.23)):
                    a, b = bottom+k*.23, bottom+(k+1)*.23
                    u = max(0., (a-top_l)/(top_r-top_l))
                    v = min(1., (b-top_l)/(top_r-top_l))
                    cuts = sorted({t for t in (u, v, 1.) if u <= t <= 1.})
                    if len(cuts) < 2:
                        continue
                    poly = [(l+(r-l)*cuts[0], a), (l+(r-l)*cuts[-1], a)]
                    poly += [(l+(r-l)*t, min(b, top_l+t*(top_r-top_l))) for t in reversed(cuts)
                             if top_l+t*(top_r-top_l)>a+1e-8]
                    colour(k, row+k)
                    for side in (-1, 1):
                        self.mesh('board', oriented_profile(poly, .12, 'x', 0., side*end))

        for s in (-1, 1):
            for a, ya, b, yb in ((x, eave, monitor, lean), (monitor+.12, cap, 0., self.h)):
                self.roof_plane('sheet', [(s*a, ya, -z), (s*a, ya, z), (s*b, yb, z), (s*b, yb, -z)],
                                thickness=.004, course=2.3, piece=.86, rafter='rafter', section=(.11, .14))
            for i, (a, b) in enumerate(zip(zs, zs[1:])):
                def strip(role, y0, y1, z0, z1, thickness):
                    self.member(role, s*monitor-thickness/2, s*monitor+thickness/2,
                                y0, y1, z0, z1, side=s, bay=i)
                strip('monitor_frame', sill, sill+.10, a, b, .14)
                strip('monitor_frame', cap-.12, cap-.025, a, b, .14)
                n = ceil((b-a)/.85)
                for j in range(n):
                    l, r = a+(b-a)*j/n, a+(b-a)*(j+1)/n
                    strip('monitor_frame', sill+.10, cap-.12, l, l+.06, .10)
                    if glazed:
                        strip('glass', sill+.10, cap-.12, l+.06, r, .027)
                    else:
                        count = ceil((cap-.12-sill-.10)/.12)
                        pitch = (cap-.12-sill-.10)/count
                        for k in range(count):
                            y = sill+.10+k*pitch
                            p = [(s*monitor-.08, y), (s*monitor+.08, y+.057*s),
                                 (s*monitor+.08, y+.057*s+.023), (s*monitor-.08, y+.023)]
                            if s==-1:
                                p = [(v, t+.057) for v, t in p]
                            self.mesh('louvre', oriented_profile(p, r-l-.06, 'x', 0., (l+.06+r)/2),
                                      side=s, bay=i)
                if i==bays-1:
                    strip('monitor_frame', sill+.10, cap-.12, b-.06, b, .10)
        return self.document(dict(monitor=self.line('monitor'), bays=bays, entry_width=ENTRY, entry_height=HEAD))


def build_document(request):
    return Woolshed(request).compose()


def rule_checks(document, form):
    parts = document.placements
    design = Woolshed(document.request)
    blocked = [p.id for p in parts if p.role == 'board' and p.position[2] < -design.d/2+.55
               and abs(p.position[0])-p.dimensions[0]/2 < ENTRY/2-1e-8
               and p.position[1]-p.dimensions[1]/2 < FLOOR+HEAD-1e-8]
    yield ('clear_loading_entry', not blocked, 'The loading entry stays clear.', 'Boards obstruct the entry.', blocked)
    role = 'glass' if design.line('monitor') == 'glazed' else 'louvre'
    groups = {(p.parameters['side'], p.parameters['bay']) for p in parts if p.role == role}
    frames = {(p.parameters['side'], p.parameters['bay']) for p in parts if p.role=='monitor_frame'}
    yield ('paired_monitor_bays', bool(groups) and groups == frames,
           'Both sides of the monitor are fitted out.', 'A monitor bay is missing its fittings.', [])
