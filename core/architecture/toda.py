"""Nilgiri Toda-inspired barrel-roof house with a low stone-framed entry."""
from collections import Counter
from math import ceil, cos, pi, sin
import sys

from .historic import Composer, _bond, number, oriented_profile
from .masonry import _clip_horizontal_band, _clip_vertical_band
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('toda', '1.0.0', 'Nilgiri Toda Barrel House Architect')
PRODUCT = STYLE = 'nilgiri-toda-barrel-house'
SIZE = dict(width=(3.2, 5.4), height=(2.5, 3.9), depth=(4.2, 8.4))
VARIANTS = ('gold-thatch-and-grey-granite', 'aged-thatch-and-dark-granite')
PROFILES = ('round-vault', 'full-shoulder-vault')
KINDS = dict(plinth='foundation', gable_stone='wall', lintel='beam', rib='beam',
             purlin='beam', thatch='roof')
DEFAULT_SUBSTANCE = 'hardwood'
SUBSTANCES = dict(plinth='granite', gable_stone='granite', lintel='granite', thatch='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'Low-entry granite ends under a ground-sprung thatched barrel.',
                       (4.4, 3.2, 6.2), VARIANTS, KINDS, size=SIZE,
                       lines={'vault': PROFILES})}
FLOOR, PORTAL_WIDTH, PORTAL_HEIGHT = .15, .58, .78
END_DEPTH = .24


class Toda(Composer):
    module = sys.modules[__name__]
    SIZE = (2.5, 8.4)

    def layout(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        exponent = (.68 if verse(self.request)['vault'] == PROFILES[1] else 1.)
        exponent *= self.vary('shoulder', .055)
        bays = ceil((d-.62)/(.78*self.vary('frame-pitch', .10)))
        stations = [-d/2+.31+(d-.62)*i/bays for i in range(bays+1)]
        return w/2, h, d/2, exponent, stations

    def compose(self):
        half, height, end, exponent, stations = self.layout()
        aged = self.variant == VARIANTS[1]
        stone = (91, 85, 79) if aged else (142, 135, 119)
        grass = (119, 105, 74) if aged else (169, 131, 73)
        self.PALETTE = dict(plinth=stone+(255,), lintel=tuple(c+16 for c in stone)+(255,),
                            rib=(85, 62, 43, 255), purlin=(98, 76, 51, 255))
        for z0, z1 in _bond(-end+.18, end-.18, ceil(2*end/.54), False):
            for x0, x1 in _bond(-half, half, ceil(2*half/.62), False):
                self.member('plinth', x0, x1, 0, FLOOR, z0, z1)

        # Preserve exact spring and ridge vertices. Both skins share the same
        # angles so each narrow ring segment has a closed, non-overlapping section.
        steps = 2*ceil(height/.29)
        angles = [pi*i/steps for i in range(steps+1)]

        def ring(inset):
            return [((half-inset)*(0 if i == steps//2 else cos(t)),
                     FLOOR+(height-FLOOR-inset)*(0 if i in (0, steps) else sin(t)**exponent))
                    for i, t in enumerate(angles)]

        outer, inner, ribs = ring(0), ring(.20), ring(.32)

        def prism(role, poly, z0, z1, **tags):
            self.mesh(role, oriented_profile(poly, z1-z0, 'x', 0, (z0+z1)/2), **tags)

        def wedge(outside, inside, i):
            return [outside[i], outside[i+1], inside[i+1], inside[i]]

        for station, z in enumerate(stations):
            for i in range(steps):
                prism('rib', wedge(inner, ribs, i), z-.048, z+.048, station=station, segment=i)
        for a, b in zip(stations, stations[1:]):
            for x, y in ribs[2:-1:3]:
                self.member('purlin', x-.035, x+.035, y-.035, y+.035, a, b)
        panels = ceil(2*end/.56)
        for i in range(steps):
            for j, (a, b) in enumerate(_bond(-end, end, panels, bool(i % 2))):
                tone = self.pick(f'grass-{i}-{j}', (0, 7, -8, 3, -4)) - 4*(i % 2)
                self.PALETTE['thatch'] = tuple(c+tone for c in grass)+(255,)
                prism('thatch', wedge(outer, inner, i), a, b, course=i)

        # Clip the running bond to the soffit. The front bond stops at the
        # two jambs below the lintel; the back bond runs uninterrupted.
        spring, head = PORTAL_WIDTH/2, FLOOR+PORTAL_HEIGHT
        lintel_width = spring+.19
        gable = ring(.26)
        top = height-.26
        bands = [(FLOOR, head), (head, head+.18), (head+.18, top)]
        for face, z in (('front', stations[0]), ('back', stations[-1])):
            a, b = z-END_DEPTH/2, z+END_DEPTH/2
            row = 0
            for low, high in bands:
                for y0, y1 in _bond(low, high, ceil((high-low)/.23), False):
                    clipped = _clip_horizontal_band(gable, y0, y1)
                    cut = (spring if y0 < head else lintel_width if y0 < head+.18 else 0)
                    spans = [(-half, -cut), (cut, half)] if face == 'front' and cut else [(-half, half)]
                    for l, r in spans:
                        for x0, x1 in _bond(l, r, ceil((r-l)/.48), bool(row % 2)):
                            piece = _clip_vertical_band(clipped, x0, x1)
                            if len(piece) >= 3:
                                tone = self.pick(f'{face}-stone-{row}-{x0:.4f}', (0, 10, -7, 4, -4))
                                self.PALETTE['gable_stone'] = tuple(c+tone for c in stone)+(255,)
                                prism('gable_stone', piece, a, b, face=face, course=row)
                    row += 1
            if face == 'front':
                self.member('lintel', -lintel_width, lintel_width, head, head+.18, a-.035, b)
        return self.document(dict(vault=verse(self.request)['vault'], rib_frames=len(stations),
                                  entry_width=PORTAL_WIDTH, entry_height=PORTAL_HEIGHT))


def build_document(request):
    return Toda(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, height, _, _, stations = Toda(document.request).layout()
    ribs = [p for p in document.placements if p.role == 'rib']
    counts = Counter(round(p.position[2], 6) for p in ribs)
    segments = 2*ceil(height/.29)
    yield ('rib_frames', counts == {round(z, 6): segments for z in stations},
           'Every roof station has a full set of curved rib segments.',
           'A roof station has incomplete or misplaced rib segments.', [p.id for p in ribs])
    blocked = []
    for p in document.placements:
        if p.role not in ('gable_stone', 'lintel'):
            continue
        x, y, z = p.position
        dx, dy, dz = (v/2 for v in p.dimensions)
        if (abs(z-stations[0]) < dz+END_DEPTH/2 and abs(x) < dx+PORTAL_WIDTH/2-1e-8
                and y-dy < FLOOR+PORTAL_HEIGHT-1e-8 and y+dy > FLOOR+1e-8):
            blocked.append(p.id)
    yield ('clear_entry', not blocked, 'The low entry is clear below the granite lintel.',
           'Stone obstructs the entry.', blocked)
