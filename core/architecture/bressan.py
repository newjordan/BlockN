"""Bresse farmhouse with a ridge lantern over a masonry smoke stack."""
from itertools import pairwise
from math import ceil
import sys

from .historic import _bond, oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, form, roll

ARCHITECT = ArchitectInfo('bressan', '1.0.0', 'Bressan Farmhouse Architect')
PRODUCT = STYLE = 'bressan-saracen-chimney-farmhouse'
VARIANTS = ('red-brick-and-oak', 'buff-brick-and-dark-oak')
CROWNS = ('pyramidal', 'stepped')
SIZE = dict(width=(7., 11.), height=(6.2, 9.), depth=(10., 22.))
KINDS = dict(plinth='foundation', brick='wall', frame='beam', glass='window',
             rafter='beam', tile='roof', stack='wall', pier='column', crown='roof')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
SUBSTANCES = dict(plinth='limestone', frame='oak', rafter='softwood', glass='window-glass',
                  tile='clay-roof-tile')
FORMS = {PRODUCT: form(PRODUCT, 'Timber and brick farmhouse with an open ridge lantern.',
                       (8., 7.3, 14.), VARIANTS, KINDS, size=SIZE, lines={'crown': CROWNS})}
BASE, DOOR_TOP, DOOR_HALF = .28, 2.38, .58
STACK = .56


class Farmhouse(Poem):
    module = sys.modules[__name__]
    SIZE = (6., 22.)

    def layout(self):
        ridge = self.h - 2.05
        eave = 3.14 * self.vary('eave', .035)
        center = self.d * .13 * self.vary('hearth-position', .23)
        return ridge, eave, center

    def compose(self):
        ridge, eave, center = self.layout()
        warm = self.variant == VARIANTS[1]
        brick = (175, 143, 103) if warm else (157, 88, 62)
        timber = (60, 47, 38, 255) if warm else (103, 72, 48, 255)
        self.PALETTE = dict.fromkeys(KINDS, brick + (255,))
        self.PALETTE.update(plinth=(132, 126, 111, 255), frame=timber, rafter=timber,
                            glass=(67, 91, 98, 255), tile=(97, 86, 78, 255) if warm else (144, 76, 52, 255))
        x, z = self.w/2-.34, self.d/2-.34
        self.slab('plinth', -x, x, -z, z, 0, BASE, module=1.25)

        def elevation(axis, cross, half, front):
            bays = ceil(2*half / 2.05)
            if front and bays % 2 == 0:
                bays += 1
            edges = [-half + 2*half*i/bays for i in range(bays+1)]

            def box(role, a, b, lo, hi, thickness=.20, **tags):
                u, v = cross-thickness/2, cross+thickness/2
                coords = (u, v, lo, hi, a, b) if axis == 'side' else (a, b, lo, hi, u, v)
                self.member(role, *coords, **tags)

            for i, (a, b) in enumerate(pairwise(edges)):
                entry = front and i == bays//2
                window = not entry and (axis == 'side' or i == bays//2)
                mid = (a+b)/2
                gap = DOOR_HALF if entry else .39
                low, high = (BASE, DOOR_TOP) if entry else (1.08, 2.02)
                box('frame', a, a+.13, BASE, eave, .24)
                if i == bays-1:
                    box('frame', b-.13, b, BASE, eave, .24)
                marks = sorted({BASE, eave-.14, *((low, high) if entry or window else ())})
                for l, h in pairwise(marks):
                    opened = (entry or window) and low <= l and h <= high
                    right = b-.13 if i == bays-1 else b
                    spans = [(a+.13, mid-gap), (mid+gap, right)] if opened else [(a+.13, right)]
                    for c, d in spans:
                        for row, (ya, yb) in enumerate(_bond(l, h, ceil((h-l)/.16), False)):
                            self.PALETTE['brick'] = tuple(v + (-5, 1, 5)[row%3] for v in brick)+(255,)
                            for left, end in _bond(c, d, ceil((d-c)/.47), row%2):
                                box('brick', left, end, ya, yb, .18, facade=axis)
                box('frame', a, b, eave-.14, eave, .24)
                if entry or window:
                    box('frame', mid-gap-.06, mid+gap+.06, high, high+.09, .25, opening='entry' if entry else 'window')
                    for l, r in ((mid-gap-.06, mid-gap), (mid+gap, mid+gap+.06)):
                        box('frame', l, r, low, high, .25)
                if window:
                    box('glass', mid-gap, mid+gap, low, high, .035)
                    box('frame', mid-.021, mid+.021, low, high, .11)
                    box('frame', mid-gap, mid+gap, low-.06, low, .26)

        for sign in (-1, 1):
            elevation('side', sign*(x-.10), z, sign == -1)
            elevation('end', sign*(z-.10), x-.20, False)
            # Rake boards close the gable; their edges follow the actual pitch.
            peak = ridge-.07
            for lo, hi in _bond(eave, peak, ceil((peak-eave)/.18), False):
                for side in (-1, 1):
                    a = min(x, self.w/2*(ridge-lo)/(ridge-eave))
                    b = min(x, self.w/2*(ridge-hi)/(ridge-eave))
                    points = [(0, lo), (side*a, lo), (side*b, hi), (0, hi)]
                    self.mesh('frame', oriented_profile(points, .18, 'x', 0, sign*(z-.10)))

            def pitch(a, b, c, d):
                def point(run, zz):
                    return (sign*run, ridge-(ridge-eave)*run/(self.w/2), zz)
                self.roof_plane('tile', [point(b,c), point(b,d), point(a,d), point(a,c)],
                                thickness=.07, course=.29, piece=.57, rafter='rafter',
                                spacing=.72, side=sign)

            # Three rectangles per slope leave a square roof penetration.
            pitch(0, self.w/2, -self.d/2, center-STACK)
            pitch(0, self.w/2, center+STACK, self.d/2)
            pitch(STACK, self.w/2, center-STACK, center+STACK)

        def square(role, half, lo, hi, **tags):
            self.member(role, -half, half, lo, hi, center-half, center+half, **tags)

        sill = ridge+.48
        throat = .30

        def flue(outer, lo, hi, open_hearth=False):
            for sign in (-1, 1):
                a, b = sorted((sign*throat, sign*outer))
                self.member('stack', a, b, lo, hi, center-outer, center+outer)
                if not (open_hearth and sign == -1):
                    self.member('stack', -throat, throat, lo, hi, center+a, center+b)

        for bottom, top in ((BASE, 1.45), (1.45, sill)):
            for lo, hi in _bond(bottom, top, ceil((top-bottom)/.23), False):
                flue(STACK, lo, hi, open_hearth=top == 1.45)
        flue(.65, sill, sill+.13)
        for sx in (-1, 1):
            for sz in (-1, 1):
                a, b = sorted((sx*.47, sx*.63))
                c, d = sorted((center+sz*.47, center+sz*.63))
                self.member('pier', a, b, sill+.13, sill+.68, c, d, corner=[sx, sz])
        square('crown', .68, sill+.68, sill+.83)
        if self.line('crown') == CROWNS[1]:
            for i, half in enumerate((.56, .43, .30, .17)):
                square('crown', half, sill+.83+i*.185, sill+.83+(i+1)*.185)
        else:
            outline = [(-.63, -.63), (.63, -.63), (.63, .63), (-.63, .63)]
            for a, b in zip(outline, outline[1:]+outline[:1]):
                self.roof_plane('crown', [(a[0], sill+.83, center+a[1]), (b[0], sill+.83, center+b[1]),
                                         (0, self.h, center)], course=.23, piece=.43)
        return self.document({'entry': [2*DOOR_HALF, DOOR_TOP-BASE], 'ridge_height': ridge})


def build_document(request):
    return Farmhouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    hut = Farmhouse(document.request)
    ridge, _, center = hut.layout()
    piers = [p for p in document.placements if p.role == 'pier']
    corners = {(p.position[0] > 0, p.position[2] > center) for p in piers}
    yield ('four_open_lantern_corners', len(piers) == len(corners) == 4 and all(
        p.position[1]-p.dimensions[1]/2 > ridge and abs(p.position[0]) > p.dimensions[0]/2
        and abs(p.position[2]-center) > p.dimensions[2]/2 for p in piers),
        'Four separate piers hold the lantern open above the ridge.', 'Malformed lantern piers.', [])
    intrusion = [p.id for p in document.placements if p.role == 'tile'
                 and abs(p.position[0])-p.dimensions[0]/2 < STACK-.08
                 and abs(p.position[2]-center)-p.dimensions[2]/2 < STACK-1e-7]
    yield ('roof_penetration', not intrusion, 'Roof courses leave the stack opening clear.',
           'Roof courses intrude into the stack.', intrusion)
    x = hut.w/2-.44
    blocked = [p.id for p in document.placements if p.kind in ('wall', 'beam', 'window')
               and abs(p.position[0]+x)-p.dimensions[0]/2 < .10
               and abs(p.position[2])-p.dimensions[2]/2 < DOOR_HALF-1e-7
               and p.position[1]-p.dimensions[1]/2 < DOOR_TOP-1e-7
               and p.position[1]+p.dimensions[1]/2 > BASE+1e-7]
    yield ('clear_entry', not blocked, 'The fixed side entry is clear.', 'Entry obstructed.', blocked)
