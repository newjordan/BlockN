"""Battered masonry lighthouse with an internal spiral and glazed lantern."""
import math
import sys
from collections import Counter

import trimesh

from .historic import Composer, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('lighthouse', '1.0.0', 'Masonry Lighthouse Architect')
PRODUCT = STYLE = 'masonry-coastal-lighthouse'
SIZE = {'width': (5.5, 8), 'height': (12, 32), 'depth': (5.5, 8)}
VARIANTS = ('granite-and-copper', 'whitewash-and-iron')
KINDS = dict(plinth='foundation', ashlar='wall', lintel='beam', shaft='column', tread='stair',
             corbel='beam', platform='floor', curb='wall', mullion='column', glazing='window',
             guard='railing', cap='roof', finial='roof')
DEFAULT_SUBSTANCE = 'granite'
SUBSTANCES = dict(plinth='cast-concrete', shaft='wrought-iron', tread='wrought-iron',
                  mullion='wrought-iron', glazing='window-glass', guard='wrought-iron',
                  cap='copper-sheet', finial='copper-sheet')
FORMS = {PRODUCT: form(PRODUCT, 'A battered coastal tower with bonded masonry and a lantern gallery.',
                       (6.4, 19, 6.4), VARIANTS, KINDS, lines={}, size=SIZE)}
TAU = math.tau


class Lighthouse(Composer):
    module = sys.modules[__name__]
    SIZE = (5.5, 32)
    base = .28

    def substance(self, role, kind):
        if self.variant == VARIANTS[1] and role in {'cap', 'finial'}:
            return 'wrought-iron'
        return super().substance(role, kind)

    def layout(self):
        w, h, d = (number(value, key, *SIZE[key]) for key, value in
                   zip(SIZE, (self.w, self.h, self.d)))
        span = min(w, d)
        tower = h-3.55
        neck = .71*self.vary('batter', .075)
        # Start with a common door head; keep the remaining beds evenly spaced.
        levels = []
        for lo, hi in ((self.base, self.base+2.05), (self.base+2.05, tower)):
            n = math.ceil((hi-lo)/(.39*self.vary('stone-bed', .10)))
            levels.extend((lo+(hi-lo)*i/n, lo+(hi-lo)*(i+1)/n) for i in range(n))
        return span, tower, neck, levels

    def masonry(self):
        span, tower, neck, levels = self.layout()
        perimeter = math.pi*span
        count = math.ceil(perimeter/1.08)
        step = TAU/count
        door = 1.06/span
        slit = .36/(span*neck)
        face = self.pick('slit-stack', (math.pi, math.pi/2, 3*math.pi/2))
        for course, (lo, hi) in enumerate(levels):
            cuts = [0, TAU] + [(i+.5*(course%2))*step for i in range(1-course%2, count)]
            opening = None
            if hi <= self.base+2.05+1e-8:
                opening = (0, door)
            elif lo >= self.base+3 and (lo-self.base-3)%3.6 < .76:
                opening = (face, slit)
            lintel = lo == self.base+2.05
            if lintel:
                # A single oversized stone spans the doorway, with bearing at both jambs.
                bearing = door+.12
                cuts = [a for a in cuts if bearing < a < TAU-bearing] + [bearing, TAU-bearing]
                cuts.append(TAU+bearing)
            elif opening:
                center, half = opening
                edges = ((center-half)%TAU, (center+half)%TAU)
                cuts = [a for a in cuts if a in (0, TAU) or all(abs(a-e) > .037 for e in edges)]
                cuts.extend(edges)
            cuts = sorted(set(cuts))
            for a, b in zip(cuts, cuts[1:]):
                if opening and abs(math.remainder((a+b)/2-opening[0], TAU)) < opening[1]:
                    continue
                yield ('lintel' if lintel and b > TAU else 'ashlar', course, a, b, lo, hi)

    def compose(self):
        span, tower, neck, beds = self.layout()
        radius = span/2
        self.PALETTE = dict(plinth=(94, 91, 86, 255), ashlar=(158, 146, 131, 255),
                            lintel=(151, 139, 125, 255), platform=(127, 122, 113, 255),
                            glazing=(152, 194, 197, 100), window=(152, 194, 197, 100),
                            column=(56, 61, 60, 255), guard=(56, 61, 60, 255),
                            tread=(75, 76, 74, 255), cap=(67, 111, 101, 255), finial=(67, 111, 101, 255))
        if self.variant == VARIANTS[1]:
            self.PALETTE.update(ashlar=(224, 219, 201, 255), lintel=(205, 199, 183, 255),
                                cap=(50, 55, 60, 255), finial=(50, 55, 60, 255))

        def drum(y):
            return radius*(.93+(neck-.93)*(y-self.base)/(tower-self.base))

        def mesh(role, geometry, **tags):
            geometry.apply_scale((self.w/span, 1, self.d/span))
            self.mesh(role, geometry, **tags)

        def disk(role, r, lo, hi):
            geometry = trimesh.creation.cylinder(radius=r, height=hi-lo, sections=48)
            geometry.apply_transform(trimesh.transformations.rotation_matrix(math.pi/2, (1, 0, 0)))
            geometry.apply_translation((0, (lo+hi)/2, 0))
            mesh(role, geometry)

        def sector(role, a, b, lo, hi, inner, outer, it=None, ot=None, **tags):
            mesh(role, sector_mesh(0, 0, inner, outer, a, b, lo, hi, it, ot,
                                   segments=max(1, math.ceil((b-a)/(TAU/96)))), **tags)

        disk('plinth', radius, 0, self.base)
        for role, course, a, b, lo, hi in self.masonry():
            sector(role, a+.0006, b-.0006, lo, hi, drum(lo)-.38, drum(lo),
                   drum(hi)-.38, drum(hi), course=course, start=a, stop=b)

        platform = tower+.27
        n = math.ceil((platform-self.base)/.175)
        rise = (platform-self.base)/n
        turn = TAU/19
        sections = math.ceil((platform-self.base)/3)
        for i in range(sections):
            disk('shaft', .17, self.base+(platform-self.base)*i/sections,
                 self.base+(platform-self.base)*(i+1)/sections)
        for i in range(1, n):
            top = self.base+i*rise
            a = (i-1)*turn
            sector('tread', a, a+turn+.014, top-.055, top, .155, drum(min(top,tower))-.41, step=i)

        # Radial stone brackets carry the overhanging gallery; the last stair enters via a hatch.
        gallery = radius*.89
        lantern = radius*.43
        exit_angle = (n-.5)*turn
        hatch = (n-12)*turn
        landing = (n-1)*turn
        for i in range(12):
            a = i*TAU/12
            sector('corbel', a-.048, a+.048, tower-.43, tower+.09, drum(tower)-.26,
                   drum(tower)+.025, drum(tower)-.26, gallery)
        for a, b, inner in ((landing, hatch+TAU, .16), (hatch, landing, drum(tower)-.39)):
            panels = math.ceil((b-a)/(TAU/16))
            mid = (inner+gallery)/2
            for i in range(panels):
                for r0, r1 in ((inner, mid), (mid, gallery)):
                    sector('platform', a+(b-a)*i/panels, a+(b-a)*(i+1)/panels,
                           tower+.09, platform, r0, r1)
        disk('platform', .162, tower+.09, platform)
        curb_top, cornice = platform+.41, self.h-.97
        for i in range(12):
            a = exit_angle+(i-.5)*TAU/12
            b = a+TAU/12
            if i:
                sector('curb', a, b, platform, curb_top, lantern-.14, lantern)
            sector('mullion', a-.018, a+.018, curb_top, cornice, lantern-.075, lantern+.023)
            # The open panel and interrupted curb form a threshold to the gallery.
            if i:
                sector('glazing', a+.016, b-.016, curb_top, cornice-.06, lantern-.036, lantern-.021)
            sector('guard', a-.012, a+.012, platform, platform+1.04, gallery-.065, gallery-.022)
            for y in (platform+.52, platform+1):
                sector('guard', a, b, y, y+.035, gallery-.063, gallery-.026)
            sector('cap', a, b, cornice-.06, self.h-.25, lantern, lantern+.18, .042, .092)
        disk('finial', .09, self.h-.26, self.h)
        return self.document({'courses': len(beds), 'stair_rise': rise,
                              'stair_steps': n-1, 'neck_to_base': neck/.93})


def build_document(request):
    return Lighthouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    tower = Lighthouse(document.request)
    expected = Counter((role, course, round(a, 8), round(b, 8))
                       for role, course, a, b, *_ in tower.masonry())
    parts = [p for p in document.placements if p.role in {'ashlar', 'lintel'}]
    actual = Counter((p.role, p.parameters.get('course'), round(p.parameters.get('start', -1), 8),
                      round(p.parameters.get('stop', -1), 8)) for p in parts)
    yield ('bonded_opening_courses', expected == actual, 'Bonded courses preserve all planned openings.',
           'A bonded course has missing, duplicate, or unexpected stones.', [p.id for p in parts])
    _, shoulder, _, _ = tower.layout()
    rise_count = math.ceil((shoulder+.27-tower.base)/.175)
    treads = [p for p in document.placements if p.role == 'tread']
    rise = (shoulder+.27-tower.base)/rise_count
    levels = sorted(round(p.position[1]+p.dimensions[1]/2, 6) for p in treads)
    yield ('spiral_rise', levels == [round(tower.base+i*rise, 6) for i in range(1, rise_count)],
           'The spiral rises in uninterrupted equal steps.', 'The spiral has a missing or displaced tread.',
           [p.id for p in treads])
