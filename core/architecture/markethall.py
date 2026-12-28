"""Open-sided English market hall: a hipped tiled roof on braced oak frames."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, hull, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('markethall', '1.0.0', 'English Oak Market Hall Architect')
PRODUCT = STYLE = 'english-oak-market-hall'
SIZE = dict(width=(4.6, 6.4), height=(4.6, 6.8), depth=(7.2, 12))
VARIANTS = ('limestone-and-clay', 'sandstone-and-slate')
BRACES = ('straight-knees', 'bowed-knees')
KINDS = dict(paving='wall', plinth='wall', post='beam', plate='beam', tie='beam',
             brace='beam', rafter='beam', hip='beam', ridge='beam', tile='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Open English market hall with oak frames and a hipped roof.',
                       (5.4, 5.4, 9), VARIANTS, KINDS, lines={'brace-profile': BRACES}, size=SIZE)}
FLOOR = .16
PLINTH = .44
POST = .24
SETBACK = .48


class MarketHall(Composer):
    module = sys.modules[__name__]
    SIZE = (4.6, 12)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        x, z = self.w/2-SETBACK, self.d/2-SETBACK
        bays = ceil(2*z/(2.35*self.vary('bay-module', .08)))
        # Shallow the roof on squat, wide halls rather than sacrificing headroom.
        pitch = min(.61*self.vary('pitch', .07), (self.h-3.30)/x)
        eave = self.h-pitch*self.w/2
        plate = eave+pitch*SETBACK-.15
        return x, tuple(-z+2*z*i/bays for i in range(bays+1)), eave, plate

    def substance(self, role, kind):
        warm = self.variant == VARIANTS[1]
        if kind == 'beam':
            return 'oak'
        if kind == 'roof':
            return 'slate' if warm else 'terracotta'
        return 'sandstone' if warm else 'limestone'

    def compose(self):
        x, frames, eave, plate = self.layout()
        warm = self.variant == VARIANTS[1]
        self.PALETTE = {role: ((193, 151, 111, 255) if warm else (201, 193, 174, 255))
                        if kind == 'wall' else (84, 57, 36, 255) for role, kind in KINDS.items()}
        self.PALETTE['tile'] = (70, 79, 93, 255) if warm else (160, 74, 48, 255)
        self.slab('paving', -self.w/2+.14, self.w/2-.14, -self.d/2+.14, self.d/2-.14,
                  0, FLOOR, module=.68)
        half = POST/2
        for i, t in enumerate(frames):
            for side in (-1, 1):
                a = side*x
                self.member('plinth', a-.21, a+.21, FLOOR, PLINTH, t-.21, t+.21)
                self.member('post', a-half, a+half, PLINTH, plate-.22, t-half, t+half,
                            frame=i, side=side)
            self.member('tie', -x-half, x+half, plate-.22, plate-.04, t-half, t+half, frame=i)

        profile = verse(self.request)['brace-profile']
        sections = 8 if profile == BRACES[1] else 1

        def knees(axis, cross, a, b, run):
            y = plate-.20
            reach = min(.77, (b-a-.90)/2)
            # Two parallel curved edges approximate a sawn sweep on a single oak member.
            sweep = [(reach*i/sections, -.72+.72*(i/sections)**.64) for i in range(sections+1)]
            for end, origin, direction in [(0, a, 1), (1, b, -1)]:
                outline = [(origin+direction*q, y+dy+band) for band, points in
                           [(0, sweep), (-.16, reversed(sweep))] for q, dy in points]
                self.mesh('brace', oriented_profile(outline, .13, axis, 0, cross),
                          axis=axis, run=run, end=end)

        for side in (-1, 1):
            a = side*x
            self.member('plate', a-half, a+half, plate-.22, plate+.04,
                        frames[0]-half, frames[-1]+half)
            for i, (lo, hi) in enumerate(zip(frames, frames[1:])):
                knees('z', a, lo, hi, f'{side}:{i}')
        for i, t in enumerate(frames):
            knees('x', t, -x, x, str(i))

        w, d = self.w/2, self.d/2
        ridge = d-w
        self.member('ridge', -.065, .065, self.h-.20, self.h-.055, -ridge, ridge)
        corners = [(-w, eave, -d), (w, eave, -d), (w, eave, d), (-w, eave, d)]
        tops = [(0, self.h, -ridge), (0, self.h, -ridge), (0, self.h, ridge), (0, self.h, ridge)]
        for i, a in enumerate(corners):
            j = (i+1)%4
            polygon = [a, corners[j], tops[j]]
            if tops[i] != tops[j]:
                polygon.append(tops[i])
            self.roof_plane('tile', polygon, thickness=.038, course=.28, piece=.37, rafter='rafter',
                            spacing=.62, section=(.10, .12), roof_face=i)
            # Hip timbers start just inside the fascia and receive the cut jack rafters.
            b = tops[i]
            start = tuple(u+.09*(v-u) for u, v in zip(a, b))
            self.mesh('hip', hull([(p[0]+dx, p[1]+dy, p[2]+dz) for p in (start, b)
                                   for dx in (-.07, .07) for dz in (-.07, .07)
                                   for dy in (-.20, -.045)]), corner=i)
        return self.document(dict(transverse_frames=len(frames), longitudinal_bays=len(frames)-1,
                                  brace_profile=profile))


def build_document(request):
    return MarketHall(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'oak', 'limestone', 'sandstone', 'slate', 'terracotta'}


def rule_checks(document, form):
    model = MarketHall(document.request)
    _, frames, _, _ = model.layout()
    expected = Counter(('x', str(i), end) for i in range(len(frames)) for end in range(2))
    expected.update(('z', f'{side}:{i}', end) for side in (-1, 1)
                    for i in range(len(frames)-1) for end in range(2))
    braces = [p for p in document.placements if p.role == 'brace']
    actual = Counter(tuple(p.parameters.get(k) for k in ('axis', 'run', 'end')) for p in braces)
    yield ('braced_bays', actual == expected, 'All frame and arcade bays have paired knees.',
           'A knee is missing or duplicated.', [p.id for p in braces])
    blocked = []
    mid_bays = [(a+b)/2 for a, b in zip(frames, frames[1:])]
    for p in document.placements:
        (a, y, b), (w, h, d) = p.position, p.dimensions
        if y+h/2 <= FLOOR+2e-6 or y-h/2 >= FLOOR+1.88:
            continue
        if abs(a) < w/2+.5-2e-6 or (abs(a) < model.w/2+w/2 and
                                     any(abs(b-t) < d/2+.42 for t in mid_bays)):
            blocked.append(p.id)
    yield ('open_arcade', not blocked, 'A central aisle and cross aisles remain open.',
           'A member obstructs a market aisle.', blocked)
