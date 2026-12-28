"""Streamline Moderne passenger terminal organized by horizontal deck lines."""
import math
import sys
from collections import Counter

from core.architectural_geometry import extrude_profile
from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form

ARCHITECT = ArchitectInfo('streamline', '1.0.0', 'Streamline Moderne Ferry Terminal Architect')
STYLE = 'streamline-moderne'
PRODUCT = 'streamline-ferry-terminal'
SIZE = {'width': (16, 96), 'height': (4, 11), 'depth': (7, 22)}
VARIANTS = ('ivory-and-teal', 'ivory-and-oxblood')
KINDS = {'base': 'foundation', 'pier': 'column', 'wall': 'wall', 'glass': 'window',
         'frame': 'beam', 'deck': 'floor', 'coping': 'roof', 'stripe': 'wall'}
DEFAULT_SUBSTANCE = 'cast-concrete'
SUBSTANCES = {'glass': 'window-glass', 'frame': 'wrought-iron'}
MAX_BAY = 3.6
FORMS = {PRODUCT: form(PRODUCT, 'Rounded passenger hall with ribbon windows and flat deck lines.',
                       (32, 8, 12), VARIANTS, KINDS.keys()-{'deck'}, lines={}, size=SIZE, max_bay=MAX_BAY)}


class Terminal(Composer):
    module = sys.modules[__name__]
    SIZE = (4, 96)
    PALETTE = {'wall': (238, 225, 196, 255), 'pier': (230, 219, 195, 255),
               'base': (166, 161, 146, 255), 'deck': (247, 235, 214, 255),
               'coping': (247, 235, 214, 255), 'glass': (56, 96, 106, 255),
               'frame': (44, 54, 55, 255)}

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        r = min(d*.30, w*.21) * self.vary('nose_radius', .09)
        span = w-2*r
        bays = math.ceil(span/MAX_BAY) | 1
        # Keep occupied levels at human scale instead of stretching a single storey.
        levels = math.ceil((h-.28)/5.6)
        return w, h, d, r, bays, levels

    def prism(self, role, points, lo, hi, **tags):
        mesh = extrude_profile(points, hi-lo)
        mesh.apply_transform([[1, 0, 0, 0], [0, 0, 1, (lo+hi)/2],
                              [0, -1, 0, 0], [0, 0, 0, 1]])
        self.mesh(role, mesh, **tags)

    def compose(self):
        w, h, d, r, bays, levels = self.layout()
        self.PALETTE = {**self.PALETTE, 'stripe': ((32, 111, 107, 255) if self.variant == VARIANTS[0]
                                                else (125, 48, 47, 255))}
        x, z = w/2, d/2
        run = x-r
        # Four quarter-circle corner grids; identical stations carry every horizontal band.
        corners = ((1, 1), (-1, 1), (-1, -1), (1, -1))

        def contour(inset):
            points = []
            for start, (sx, sz) in enumerate(corners):
                for j in range(7):
                    a = (start+j/6)*math.pi/2
                    points.append((sx*run+(r-inset)*math.cos(a), sz*(z-r)+(r-inset)*math.sin(a)))
            return points

        def band(role, lo, hi, inset=0, thickness=.24, **tags):
            outer, inner = contour(inset), contour(inset+thickness)
            for i in range(len(outer)):
                j = (i+1) % len(outer)
                self.prism(role, [outer[i], outer[j], inner[j], inner[i]], lo, hi, **tags)

        self.prism('base', contour(0), 0, .28)
        step = (h-.28)/levels
        spacing = 2*run/bays
        for level in range(levels):
            low = .28+step*level
            top = .28+step*(level+1)
            sill = low+.88
            head = min(top-.65, sill+3.8)
            band('stripe', top-.49, top-.30, level=level)
            self.prism('coping' if level == levels-1 else 'deck', contour(0), top-.30, top, level=level)
            outer, inner = contour(.07), contour(.27)
            glass_outer, glass_inner = contour(.18), contour(.22)
            # Rounded ends are glazed, including the short straight edges between quarter arcs.
            for i in (*range(13), *range(14, 27)):
                j = i+1
                for lo, hi in ((low, sill), (head, top-.49)):
                    self.prism('wall', [outer[i], outer[j], inner[j], inner[i]], lo, hi, level=level)
                length = math.dist(glass_outer[i], glass_outer[j])
                sections = math.ceil(length/1.4)
                for section in range(sections):
                    a, b = section/sections, (section+1)/sections

                    def at(line, t):
                        return tuple(u+(v-u)*t for u, v in zip(line[i], line[j]))

                    self.prism('glass', [at(glass_outer, a), at(glass_outer, b),
                                         at(glass_inner, b), at(glass_inner, a)],
                               sill, head, level=level)
            for side in (-1, 1):
                def panel(role, a, b, lo, hi, inset, thick, **tags):
                    near, far = sorted((side*(z-inset), side*(z-inset-thick)))
                    self.member(role, a, b, lo, hi, near, far, level=level, side=side, **tags)

                for i in range(bays+1):
                    px = -run+i*spacing
                    panel('pier', max(-run, px-.13), min(run, px+.13), low, top-.49, .07, .32, station=i)
                for i in range(bays):
                    a = -run+i*spacing+.13
                    b = -run+(i+1)*spacing-.13
                    entrance = level == 0 and i == bays//2
                    if not entrance:
                        panel('wall', a, b, low, sill, .07, .20)
                        for pane in range(3):
                            left, right = (a+(b-a)*k/3 for k in (pane, pane+1))
                            panel('glass', left, right-(.035 if pane < 2 else 0), sill, head, .18, .04,
                                  bay=i, pane=pane)
                            if pane < 2:
                                panel('frame', right-.035, right, sill, head, .13, .13)
                    panel('wall', a, b, head, top-.49, .07, .20)
        return self.document({'bays': bays, 'bay_span': spacing, 'levels': levels, 'corner_radius': r})


def build_document(request):
    return Terminal(request).compose()


def random_controls(product, rng):
    return {key: rng.randint(*limits) for key, limits in SIZE.items()}


def rule_checks(document, form):
    _, _, _, _, bays, levels = Terminal(document.request).layout()
    piers = Counter((p.parameters['level'], p.parameters['side'], p.parameters['station'])
                    for p in document.placements if p.role == 'pier')
    expected = Counter((level, side, i) for level in range(levels)
                       for side in (-1, 1) for i in range(bays+1))
    yield ('pier_grid', piers == expected, 'Façade piers repeat on each level.',
           'The façade pier grid has missing or duplicated stations.', [])
    panes = Counter((p.parameters['level'], p.parameters['side'], p.parameters['bay'], p.parameters['pane'])
                    for p in document.placements if p.role == 'glass' and 'bay' in p.parameters)
    expected = Counter((level, side, i, pane) for level in range(levels) for side in (-1, 1)
                       for i in range(bays) if level or i != bays//2 for pane in range(3))
    yield ('ribbon_windows', panes == expected, 'Ribbon glazing repeats around open central entrances.',
           'Ribbon glazing is missing, duplicated, or fills a central entrance.', [])
