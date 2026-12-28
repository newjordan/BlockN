"""Shaker meetinghouse: paired entries under a long, unsteepled gambrel."""
from itertools import pairwise
from math import ceil
import sys

from .historic import _bond, oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('shaker', '1.0.0', 'Shaker Meetinghouse Architect')
PRODUCT = STYLE = 'shaker-gambrel-meetinghouse'
SIZE = dict(width=(9, 20), height=(6.7, 11), depth=(6, 12))
VARIANTS = ('white-and-grey', 'cream-and-ochre')
PROFILES = ('low-shoulder', 'high-shoulder')
KINDS = dict(plinth='foundation', step='foundation', clapboard='wall', tie='beam',
             casing='beam', glass='window', rafter='beam', shingle='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(plinth='granite', step='granite', glass='window-glass', shingle='cedar')
FORMS = {PRODUCT: form(PRODUCT, 'Paired entrances, regular sash lights and an unsteepled gambrel.',
                       (13, 8, 8), VARIANTS, KINDS, size=SIZE, lines={'roof': PROFILES})}
BASE, ENTRY_WIDTH, ENTRY_HEIGHT = .36, 1.12, 2.20


class Meetinghouse(Poem):
    module = sys.modules[__name__]
    SIZE = (6, 20)

    def layout(self):
        x, z = self.w/2-.24, self.d/2-.25
        eave = max(4.45, self.h*.61)
        shoulder = eave + (self.h-eave)*(.58 if self.line('roof') == PROFILES[0] else .77)
        knee = self.d/2*self.vary('gambrel-knee', .06)*.67
        bays = max(4, ceil(2*x/2.6))
        centers = [-x+(i+.5)*2*x/bays for i in range(bays)]
        return x, z, eave, shoulder, knee, centers

    def compose(self):
        x, z, eave, shoulder, knee, centers = self.layout()
        warm = self.variant == VARIANTS[1]
        stone = (125, 123, 114, 255)
        siding = (228, 214, 179) if warm else (230, 230, 218)
        self.PALETTE = dict.fromkeys(KINDS, siding+(255,))
        self.PALETTE.update(plinth=stone, step=stone, glass=(62, 89, 102, 255),
                            casing=(156, 118, 58, 255) if warm else (198, 199, 185, 255),
                            shingle=(100, 83, 68, 255) if warm else (87, 91, 91, 255))
        self.slab('plinth', -x, x, -z, z, 0, BASE, module=1.1)

        def elevation(axis, cross, half, openings):
            def box(role, a, b, y0, y1, inner, outer, **tags):
                u, v = cross+inner, cross+outer
                coords = (a, b, y0, y1, u, v) if axis == 'x' else (u, v, y0, y1, a, b)
                self.member(role, *coords, **tags)

            marks = sorted({BASE, eave, *(y for _, _, lo, hi, _ in openings for y in (lo, hi))})
            for lo, hi in pairwise(marks):
                cuts = [(a, b) for a, b, low, high, _ in openings if low <= lo and hi <= high]
                spans = zip([-half, *(b for _, b in cuts)], [*(a for a, _ in cuts), half])
                for a, b in spans:
                    for row, (ya, yb) in enumerate(_bond(lo, hi, ceil((hi-lo)/.15), False)):
                        for k, (left, right) in enumerate(_bond(a, b, ceil((b-a)/3.2), row%2)):
                            shade = self.pick(f'board:{axis}:{cross}:{lo}:{row}:{a}:{k}', (-4, -1, 1, 3))
                            self.PALETTE['clapboard'] = tuple(c+shade for c in siding)+(255,)
                            box('clapboard', left, right, ya, yb, -.075, .075)
            for a, b, lo, hi, door in openings:
                for l, r in ((a-.07, a), (b, b+.07)):
                    box('casing', l, r, lo, hi+.07, -.105, .105)
                box('casing', a-.07, b+.07, hi, hi+.07, -.105, .105)
                if not door:
                    box('casing', a-.08, b+.08, lo-.055, lo, -.12, .12)
                    box('glass', a, b, lo, hi, -.018, .018)
                    for i in (1, 2):
                        c = a+(b-a)*i/3
                        box('casing', c-.015, c+.015, lo, hi, -.038, .038)
                    for i in (1, 2, 3):
                        y = lo+(hi-lo)*i/4
                        box('casing', a, b, y-.017, y+.017, -.038, .038)

        def light(c, y):
            return c-.47, c+.47, y, y+1.06, False

        for side in (-1, 1):
            front = side == -1
            openings = []
            for i, c in enumerate(centers):
                if front and i in (0, len(centers)-1):
                    a, b = c-ENTRY_WIDTH/2, c+ENTRY_WIDTH/2
                    openings.append((a, b, BASE, BASE+ENTRY_HEIGHT, True))
                    for j in range(2):
                        self.member('step', a-.13, b+.13, j*.18, (j+1)*.18, -z-.60+j*.28, -z)
                else:
                    openings.append(light(c, .99))
                openings.append(light(c, 3.05))
            elevation('x', side*z, x, sorted(openings))
            ends = (-z*.52, z*.52)
            elevation('z', side*x, z-.075, sorted(light(c, y) for c in ends for y in (.99, 3.05)))

            # Rake siding is clipped at the change of pitch, not stepped in pixels.
            for a, b, ya, yb in ((0, knee, self.h, shoulder), (knee, z, shoulder,
                                   eave+(shoulder-eave)*(.25/(self.d/2-knee)))):
                for sign in (-1, 1):
                    levels = sorted({eave, ya-.065, yb-.065,
                                     *(eave+i*.15 for i in range(1, ceil((ya-.065-eave)/.15)))})
                    for low, high in pairwise(levels):
                        r0 = min(b, a+(b-a)*(ya-.065-low)/(ya-yb))
                        r1 = min(b, a+(b-a)*(ya-.065-high)/(ya-yb))
                        points = [(sign*a, low), (sign*r0, low), (sign*r1, high), (sign*a, high)]
                        if r0-a > 1e-7 and high-low > .003:
                            if r1-a < 1e-7:
                                del points[2]
                            self.mesh('clapboard', oriented_profile(points, .14, 'z', 0, side*x))
            for band, (a, b, ya, yb) in enumerate(((0, knee, self.h, shoulder),
                                                   (knee, self.d/2, shoulder, eave))):
                edge = self.w/2
                self.roof_plane('shingle', [(-edge,ya,side*a), (edge,ya,side*a),
                                            (edge,yb,side*b), (-edge,yb,side*b)],
                                thickness=.043, course=.26, piece=.42, rafter='rafter',
                                spacing=.84, section=(.085, .15), side=side, band=band)
        for c in centers:
            self.member('tie', c-.08, c+.08, eave-.18, eave, -z, z)
        return self.document(dict(facade_bays=len(centers), entry_width=ENTRY_WIDTH,
                                  entry_height=ENTRY_HEIGHT))


def build_document(request):
    return Meetinghouse(request).compose()


random_controls = controls_for(sys.modules[__name__])


def rule_checks(document, form):
    _, z, _, _, _, centers = Meetinghouse(document.request).layout()
    boxes = [(c-ENTRY_WIDTH/2, c+ENTRY_WIDTH/2) for c in (centers[0], centers[-1])]
    blocked = [p.id for p in document.placements if any(all(
        min(center+size/2, hi)-max(center-size/2, lo) > 1e-6
        for center, size, (lo, hi) in zip(p.position, p.dimensions,
            (span, (BASE, BASE+ENTRY_HEIGHT), (-z-.075, -z+.075)))) for span in boxes)]
    yield ('shaker_clear_paired_entries', not blocked, 'Both entries retain their clear opening.',
           'A member obstructs a paired entry.', blocked)
    patches = {(p.parameters.get('side'), p.parameters.get('band'))
               for p in document.placements if p.role == 'shingle'}
    yield ('shaker_four_roof_planes', patches == {(-1, 0), (-1, 1), (1, 0), (1, 1)},
           'Both pitches are clad on both sides.', 'A gambrel roof plane is missing.', [])
