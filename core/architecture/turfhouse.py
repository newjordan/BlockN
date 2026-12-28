"""Icelandic burstabær: a row of joined turf-roofed, timber-fronted houses."""
import math
import sys
from collections import Counter

from core.architectural_geometry import extrude_profile
from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('turfhouse', '1.0.0', 'Icelandic Turf Farm Architect')
PRODUCT = STYLE = 'icelandic-turf-farm'
SIZE = {'width': (8, 36), 'height': (3.8, 5.4), 'depth': (6, 16)}
VARIANTS = ('tarred-board', 'red-board')
MAX_SPAN = 5.2
MAX_FRAME_SPACING = 2.2
KINDS = {'footing': 'foundation', 'wall': 'wall', 'portal_head': 'beam', 'sill': 'beam',
         'tie': 'beam', 'rafter': 'beam', 'boarding': 'wall', 'glass': 'window',
         'trim': 'beam', 'deck': 'roof', 'sod': 'roof'}
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = {'footing': 'basalt', 'wall': 'basalt', 'boarding': 'softwood', 'portal_head': 'basalt',
              'sod': 'earth-fill', 'glass': 'window-glass'}
FORMS = {PRODUCT: form(PRODUCT, 'Joined Icelandic turf houses with repeated timber gables.',
                       (16, 4.5, 9), VARIANTS, KINDS, lines={}, size=SIZE,
                       max_gable_span=MAX_SPAN, max_frame_spacing=MAX_FRAME_SPACING)}


class TurfFarm(Composer):
    module = sys.modules[__name__]
    SIZE = (3.8, 36)

    def layout(self):
        w, h, d = (number(value, name, *SIZE[name]) for name, value in
                   zip(SIZE, (self.w, self.h, self.d)))
        bays = math.ceil(w/MAX_SPAN)
        span = w/bays
        cuts = [-w/2+i*span for i in range(bays+1)]
        end = d/2-.28
        frames = math.ceil(2*(end-.09)/MAX_FRAME_SPACING)
        stations = [(-end+.09)+2*(end-.09)*i/frames for i in range(frames+1)]
        eave = h-min(span*.33*self.vary('pitch', .12), h-2.50)
        return h, d/2, end, cuts, stations, eave

    def profile(self, role, points, z0, z1, **tags):
        mesh = extrude_profile(points, z1-z0)
        mesh.apply_translation((0, 0, (z0+z1)/2))
        self.mesh(role, mesh, **tags)

    def compose(self):
        h, roof_end, end, cuts, stations, eave = self.layout()
        boards = (112, 47, 35, 255) if self.variant == 'red-board' else (50, 44, 36, 255)
        self.PALETTE = {'footing': (71, 69, 63, 255), 'wall': (88, 82, 70, 255),
                        'portal_head': (74, 72, 66, 255), 'sill': boards, 'tie': boards,
                        'rafter': boards, 'boarding': boards, 'glass': (93, 127, 136, 255),
                        'trim': (206, 193, 159, 255), 'deck': (82, 62, 43, 255)}
        wall_top = eave-.48
        thickness = .48
        portal = -end+1.45
        passage_half = .52
        passage_top = min(1.88, wall_top-.14)

        def stone(role, x0, x1, y0, y1, z0, z1, axis):
            self.ashlar(role, ((x0+x1)/2, (y0+y1)/2, (z0+z1)/2),
                        (x1-x0, y1-y0, z1-z0), axis=axis)

        # Shared dividing walls save material and support the roof valleys.
        for i, x in enumerate(cuts):
            cx = min(cuts[-1]-thickness/2, max(cuts[0]+thickness/2, x))
            a, b = cx-thickness/2, cx+thickness/2
            internal = 0 < i < len(cuts)-1
            runs = ((-end, portal-passage_half), (portal+passage_half, end)) if internal else ((-end, end),)
            for z0, z1 in runs:
                stone('footing', a, b, 0, .28, z0, z1, 'z')
                stone('wall', a, b, .28, wall_top, z0, z1, 'z')
            if internal:
                self.member('portal_head', a, b, passage_top, wall_top,
                            portal-passage_half-.10, portal+passage_half+.10)
            breaks = [-end, *stations[1:-1], end]
            for z0, z1 in zip(breaks, breaks[1:]):
                self.member('sill', a, b, wall_top, eave-.36, z0, z1)

        entry = self.pick('entry_gable', tuple(range(len(cuts)-1)))
        for bay, (a, b) in enumerate(zip(cuts, cuts[1:])):
            mid = (a+b)/2
            left = a+(thickness if bay == 0 else thickness/2)
            right = b-(thickness if bay == len(cuts)-2 else thickness/2)
            stone('footing', left, right, 0, .28, end-thickness, end, 'x')
            stone('wall', left, right, .28, wall_top, end-thickness, end, 'x')

            def roof(x):
                return h-(h-eave)*abs(x-mid)/(mid-a)

            def slope(role, lo, hi, top, thick, z0, z1, **tags):
                y0, y1 = roof(lo)-top, roof(hi)-top
                self.profile(role, [(lo, y0-thick), (hi, y1-thick), (hi, y1), (lo, y0)],
                             z0, z1, bay=bay, **tags)

            for z in stations:
                self.member('tie', left-.06, right+.06, wall_top, wall_top+.13, z-.09, z+.09, bay=bay)
                for lo, hi in ((a, mid), (mid, b)):
                    slope('rafter', lo, hi, .34, .14, z-.09, z+.09)

            for face, z in (('front', -end), ('rear', end-.12)):
                # Front boards surround a true opening, not a dark patch on a wall.
                door = face == 'front' and bay == entry
                half = .51 if door else .44
                low, high = (0., 1.94) if door else (.93, 1.64)
                segments = (a, mid-half, mid, mid+half, b) if face == 'front' else (a, mid, b)
                if face == 'front' and not door:
                    stone('footing', left, right, 0, .28, z, z+.34, 'x')
                    self.member('glass', mid-half, mid+half, low, high, z+.06, z+.10)
                elif door:
                    for lo, hi in ((left, mid-half), (mid+half, right)):
                        stone('footing', lo, hi, 0, .28, z, z+.34, 'x')
                if face == 'front':
                    for x in (mid-half, mid+half):
                        self.member('trim', x-.045, x+.045, low, high+.05, z-.035, z+.12)
                    self.member('trim', mid-half, mid+half, high, high+.08, z-.035, z+.12)
                base = wall_top if face == 'rear' else .28
                for i, (lo, hi) in enumerate(zip(segments, segments[1:])):
                    opening = face == 'front' and i in (1, 2)
                    count = math.ceil((hi-lo)/.19)
                    for j in range(count):
                        x0 = lo+(hi-lo)*j/count
                        x1 = lo+(hi-lo)*(j+.98)/count
                        if opening and not door:
                            self.member('boarding', x0, x1, base, low, z, z+.12)
                        bottom = high if opening else base
                        self.profile('boarding', [(x0, bottom), (x1, bottom),
                                                  (x1, roof(x1)-.34), (x0, roof(x0)-.34)], z, z+.12)

            for side, (lo, hi) in enumerate(((a, mid), (mid, b))):
                # Deck planks span rafter stations; end joints land on the frames.
                breaks = [-roof_end, *stations[1:-1], roof_end]
                planks = math.ceil((hi-lo)/.34)
                for k in range(planks):
                    x0, x1 = (lo+(hi-lo)*j/planks for j in (k, k+1))
                    for z0, z1 in zip(breaks, breaks[1:]):
                        slope('deck', x0, x1, .24, .10, z0, z1, side=side)
                # Short rolls of turf, laid across the roof with staggered end joints.
                for course in range(3):
                    x0, x1 = (lo+(hi-lo)*k/3 for k in (course, course+1))
                    n = math.ceil(2*roof_end/1.45)
                    joints = [-roof_end, *(2*roof_end*((i+(.5 if course%2 else 0))/n-.5)
                                          for i in range(0 if course%2 else 1, n)), roof_end]
                    for j, (z0, z1) in enumerate(zip(joints, joints[1:])):
                        value = self.vary(f'turf-{bay}-{side}-{course}-{j}', .11)
                        self.PALETTE['sod'] = tuple(round(c*value) for c in (91, 111, 53))+(255,)
                        slope('sod', x0, x1, 0, .24, z0, z1, side=side, course=course)
        return self.document({'gables': len(cuts)-1, 'gable_span': cuts[1]-cuts[0],
                              'eave_height': eave, 'entry_gable': entry,
                              'frame_spacing': stations[1]-stations[0]})


def build_document(request):
    return TurfFarm(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, _, end, cuts, stations, _ = TurfFarm(document.request).layout()
    expected = Counter((round((3*lo+hi)/4, 6), round(z, 6))
                       for a, b in zip(cuts, cuts[1:])
                       for lo, hi in ((a, b), (b, a)) for z in stations)
    rafters = [p for p in document.placements if p.role == 'rafter']
    actual = Counter((round(p.position[0], 6), round(p.position[2], 6)) for p in rafters)
    yield ('rafter_pairs', actual == expected, 'Each gable has a repeatable paired rafter frame.',
           'The gable framing has missing or displaced rafters.', [p.id for p in rafters])
    blockers = [p.id for p in document.placements if p.role in {'wall', 'footing', 'portal_head'}
                and p.position[1]-p.dimensions[1]/2 < 1.72
                and abs(p.position[2]-(-end+1.45)) < p.dimensions[2]/2+.39
                and any(abs(p.position[0]-x) < p.dimensions[0]/2 for x in cuts[1:-1])]
    yield ('cross_passage', not blockers, 'The shared walls leave an open cross passage.',
           'A dividing wall obstructs the cross passage.', blockers)
