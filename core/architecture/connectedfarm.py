"""New England connected farmstead: big house, little house, back house, barn."""
from dataclasses import dataclass
from math import ceil
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('connectedfarm', '1.0.0', 'New England Connected Farmstead Architect')
PRODUCT = STYLE = 'new-england-connected-farmstead'
SIZE = dict(width=(8., 15.), height=(7.5, 12.), depth=(21., 43.))
VARIANTS = ('white-and-oxblood', 'cream-and-weathered-pine')
PROFILES = ('centered-range', 'flush-dooryard')
KINDS = dict(plinth='foundation', clapboard='wall', barnboard='wall', gable='wall',
             barn_gable='wall', casing='column', sash='window', roof='roof', rafter='beam')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(plinth='granite', sash='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'Four connected gabled volumes from dwelling to barn.',
                       (11., 9., 30.), VARIANTS, KINDS, size=SIZE,
                       lines={'range_plan': PROFILES})}
PASSAGE = (-.51, .51, 0., 2.13)


@dataclass(frozen=True)
class Wing:
    name: str
    x: float
    half: float
    front: float
    back: float
    eave: float
    ridge: float


class ConnectedFarm(Composer):
    module = sys.modules[__name__]
    SIZE = (7.5, 43.)

    def layout(self):
        for axis, v in zip(SIZE, (self.w, self.h, self.d)):
            number(v, axis, *SIZE[axis])
        flush = verse(self.request)['range_plan'] == PROFILES[1]
        barn = self.w/2-.24
        cut = self.d/2
        for name, width, share, ridge, rise in (
                ('big-house', .83, .27, .90, .27), ('little-house', .64, .22, .72, .20),
                ('back-house', .52, .18, .56, .16), ('barn', 1., .33, 1., .32)):
            half = barn*width
            front, back = cut-self.d*share, cut
            cut = front
            yield Wing(name, half-barn if flush else 0., half, front, back,
                       self.h*(ridge-rise*self.vary(f'{name}-pitch', .08)), self.h*ridge)

    def compose(self):
        weathered = self.variant == VARIANTS[1]
        house = (226, 208, 165, 255) if weathered else (230, 229, 215, 255)
        barn = (139, 120, 95, 255) if weathered else (138, 57, 44, 255)
        self.PALETTE = dict(clapboard=house, barnboard=barn, gable=house, barn_gable=barn, casing=(248, 240, 214, 255),
                            sash=(78, 110, 122, 255), roof=(83, 80, 77, 255),
                            plinth=(133, 128, 118, 255), rafter=(119, 92, 66, 255))
        wings = list(self.layout())
        counts = {}
        for i, w in enumerate(wings):
            is_barn = w.name == 'barn'
            x0, x1 = w.x-w.half, w.x+w.half
            wall = 'barnboard' if is_barn else 'clapboard'

            def facade(axis, cross, a, b, openings, face):
                def piece(role, lo, hi, y0, y1, c0=-.075, c1=.075):
                    if axis == "x":
                        c0, c1 = max(c0, -self.d/2-cross), min(c1, self.d/2-cross)
                    args = (lo, hi, y0, y1, cross+c0, cross+c1) if axis == 'x' else (
                        cross+c0, cross+c1, y0, y1, lo, hi)
                    self.member(role, *args, wing=w.name, face=face)

                # Cuts align with window/door jambs and heads before siding is subdivided.
                xs = sorted({a, b, *(x for l, r, _, _ in openings for x in (l, r))})
                ys = sorted({0., .24, w.eave, *(y for _, _, s, h in openings for y in (s, h))})
                for l, r in zip(xs, xs[1:]):
                    for s, h in zip(ys, ys[1:]):
                        if any(u <= l and r <= v and bottom <= s and h <= top
                               for u, v, bottom, top in openings):
                            continue
                        role = 'plinth' if h <= .24 else wall
                        nx = ceil((r-l)/(.23 if is_barn and role == wall else 2.35))
                        ny = ceil((h-s)/(.18 if role == 'clapboard' else 4.))
                        for col in range(nx):
                            for row in range(ny):
                                lo, hi = l+(r-l)*col/nx, l+(r-l)*(col+1)/nx
                                y0, y1 = s+(h-s)*row/ny, s+(h-s)*(row+1)/ny
                                piece(role, lo, hi-(.003 if is_barn and role == wall else 0),
                                      y0, y1)
                for l, r, s, h in openings:
                    if s == 0:
                        # Exterior and connecting door openings retain their full clear width.
                        piece('casing', l-.065, l, s, h)
                        piece('casing', r, r+.065, s, h)
                        piece('casing', l-.065, r+.065, h, h+.065)
                        continue
                    piece('sash', l, r, s, h, -.028, .028)
                    for u in (l, (l+r)/2, r):
                        piece('casing', u-.023, u+.023, s, h, -.098, .098)
                    for y in (s, (s+h)/2, h):
                        piece('casing', l-.05, r+.05, y-.026, y+.026, -.10, .10)

            start, end = w.front+.075, w.back-.075
            bays = ceil((end-start)/(2.55*self.vary(f'{w.name}-window-spacing', .10)))
            centers = [start+(end-start)*(j+.5)/bays for j in range(bays)]
            counts[w.name] = bays
            for side in (-1, 1):
                windows = [(c-.36, c+.36, 1.02, 2.16) for c in centers]
                if is_barn:
                    windows = [(c-.29, c+.29, 2.60, 3.24) for c in centers]
                elif w.name == 'big-house' and side == -1:
                    c = centers[len(centers)//2]
                    windows[len(centers)//2] = (c-.51, c+.51, 0., 2.13)
                facade('z', w.x+side*(w.half-.075), start, end, windows, f'eave-{side}')
            for face, z in [('front', start), ('back', end)]:
                opening = [PASSAGE]
                if i == 0 and face == 'back':
                    opening = [(w.x-.40, w.x+.40, 1.02, 2.16)]
                if is_barn and face == 'front':
                    opening = [(-1.40, 1.40, 0., 2.85)]
                facade('x', z, x0, x1, opening, face)
                # Vertical gable boards terminate under each sloped roof face.
                for side in (-1, 1):
                    n = ceil(w.half/.23)
                    for j in range(n):
                        u, v = w.half*j/n, w.half*(j+1)/n
                        points = [(w.x+side*u, w.eave), (w.x+side*v, w.eave),
                                  (w.x+side*v, w.ridge-(w.ridge-w.eave)*v/(w.half+.24)-.045),
                                  (w.x+side*u, w.ridge-(w.ridge-w.eave)*u/(w.half+.24)-.045)]
                        self.mesh('barn_gable' if is_barn else 'gable',
                                  oriented_profile(points, .15, 'x', 0, z), wing=w.name, face=face)
            for side in (-1, 1):
                x = w.x+side*(w.half+.24)
                self.roof_plane('roof', [(w.x,w.ridge,w.front), (w.x,w.ridge,w.back),
                                         (x,w.eave,w.back), (x,w.eave,w.front)],
                                course=.25, piece=.65, rafter='rafter', spacing=.64, wing=w.name)
        return self.document(dict(range_plan=verse(self.request)['range_plan'], window_bays=counts))


def build_document(request):
    return ConnectedFarm(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    wings = list(ConnectedFarm(document.request).layout())
    ridges = {w.name: max((p.position[1]+p.dimensions[1]/2 for p in document.placements
                          if p.role == 'roof' and p.parameters['wing'] == w.name), default=0)
              for w in wings}
    yield ('stepped_roofline', all(abs(ridges[w.name]-w.ridge) < 1e-6 for w in wings),
           'All four stepped roofs reach their ridges.', 'A wing roof is missing or misplaced.', [])
    thresholds = {(w.name, 'front') for w in wings[:-1]} | {(w.name, 'back') for w in wings[1:]}
    blocked = [p.id for p in document.placements if p.role in {'clapboard', 'barnboard', 'plinth'}
               and (p.parameters['wing'], p.parameters['face']) in thresholds
               and abs(p.position[0])-p.dimensions[0]/2 < .51-1e-7
               and p.position[1]-p.dimensions[1]/2 < 2.13-1e-7]
    yield ('connected_passage', not blocked, 'The three interior thresholds are clear.',
           'Siding or plinth blocks an interior threshold.', blocked)
