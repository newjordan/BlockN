"""Maltese girna: a battered dry-stone field shelter with a corbelled chamber."""
from collections import Counter
from math import asin, ceil, pi, tau
import sys

import trimesh

from .historic import Composer, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('girna', '1.0.0', 'Maltese Dry-Stone Girna Architect')
PRODUCT = STYLE = 'maltese-dry-stone-girna'
SIZE = dict(width=(3.8, 6.), height=(2.7, 4.2), depth=(3.8, 6.))
VARIANTS = ('honey-limestone', 'silver-limestone')
PROFILES = ('low-shoulder', 'high-shoulder')
KINDS = dict(wall='wall', lintel='wall', corbel='roof', closure='roof')
DEFAULT_SUBSTANCE = 'limestone'
FORMS = {PRODUCT: form(PRODUCT, 'Battered Maltese field hut with a flat-capped corbelled chamber.',
                       (4.8, 3.25, 4.8), VARIANTS, KINDS, size=SIZE,
                       lines={'shoulder': PROFILES})}
ENTRY, LINTEL, CAP = 1.42, 1.62, .14
FRONT = -pi/2


class Girna(Composer):
    module = sys.modules[__name__]
    SIZE = (2.7, 6.)

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        high = verse(self.request)['shoulder'] == PROFILES[1]
        shoulder = max(1.94 if high else 1.78, h * (.62 if high else .52))
        # Work in a round reference plan, allowing ovals without scaling stone height.
        radius = max(w, d)/2
        batter = shoulder*.15*self.vary('batter', .14)
        spring = radius-batter
        top = h-CAP
        rows = ceil(max((top-shoulder)/.22, (spring-.47)/.125))
        return radius, shoulder, batter, spring, top, rows

    def courses(self):
        radius, shoulder, batter, spring, top, rows = self.layout()
        levels = [ENTRY*i/ceil(ENTRY/.22) for i in range(ceil(ENTRY/.22)+1)]
        n = ceil((shoulder-LINTEL)/.22)
        levels += [LINTEL+(shoulder-LINTEL)*i/n for i in range(n+1)]
        for i, (lo, hi) in enumerate(zip(levels, levels[1:])):
            outer = radius-batter*lo/shoulder
            yield 'wall', i, lo, hi, radius-.87, outer, radius-batter*hi/shoulder
        for i in range(rows):
            outer = spring-(spring-.47)*i/rows
            yield ('corbel', i, shoulder+(top-shoulder)*i/rows,
                   shoulder+(top-shoulder)*(i+1)/rows, max(.18, outer-.49), outer, outer)

    def stone_layout(self):
        pitch = .48*self.vary('stone-pitch', .13)
        scale_x = self.w/max(self.w, self.d)
        for role, row, lo, hi, inner, outer, outer_top in self.courses():
            # Keep a fixed clear throat at the inner face, irrespective of plan size.
            entry = role == 'wall' and lo <= ENTRY
            half = asin(.40/(inner*scale_x)) if entry else 0
            start, end = FRONT+half, FRONT+tau-half
            if not entry and row % 2:
                start += .10
                end += .10
            count = max(8, 4*ceil((end-start)*outer/(4*pitch)))
            cuts = [start]+[start+(end-start)*(i+.35*(row%2))/count for i in range(1,count)]+[end]
            for i, (a,b) in enumerate(zip(cuts,cuts[1:])):
                yield role, row, i, lo, hi, inner, outer, outer_top, a, b
            if entry and lo == ENTRY:
                yield 'lintel', row, 0, lo, hi, inner, outer, outer_top, FRONT-half, FRONT+half
        _, _, _, _, top, _ = self.layout()
        yield 'closure', 0, 0, top, self.h, 0, .46, .44, 0, tau

    def compose(self):
        base = (177, 154, 117) if self.variant == VARIANTS[0] else (141, 143, 133)
        self.PALETTE = {}
        diameter = max(self.w, self.d)
        for role, row, i, lo, hi, inner, outer, edge, a, b in self.stone_layout():
            tone = self.pick(f'{role}-{row}-{i}', (-9, 0, 6, 13, -16))
            self.PALETTE[role] = tuple(c+tone for c in base)+(255,)
            if role == 'closure':
                mesh = trimesh.creation.cylinder(radius=outer, sections=32,
                                                segment=((0, lo, 0), (0, hi, 0)))
            else:
                mesh = sector_mesh(0, 0, inner, outer, a, b, lo, hi, outer_top=edge,
                                   segments=max(2, ceil((b-a)/.10)))
            mesh.apply_scale((self.w/diameter, 1, self.d/diameter))
            self.mesh(role, mesh, course=row, stone=i, construction='dry-stone corbelling'
                      if role in ('corbel', 'closure') else 'dry-stone masonry')
        _, shoulder, _, _, _, rows = self.layout()
        return self.document(dict(shoulder=verse(self.request)['shoulder'],
                                  spring_height=shoulder, corbel_courses=rows))


def build_document(request):
    return Girna(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    hut = Girna(document.request)
    expected = Counter((role,row,stone) for role,row,stone,*_ in hut.stone_layout())
    got = Counter((p.role,p.parameters.get('course'),p.parameters.get('stone'))
                  for p in document.placements)
    for code, roles in [('complete_battered_wall', {'wall','lintel'}),
                        ('complete_corbelled_chamber', {'corbel','closure'})]:
        yield (code, all(expected[k] == got[k] for k in expected.keys() | got.keys() if k[0] in roles),
               'Every stone in the designed courses is present.', 'Missing or duplicate stone.', [])
    blocked = [p.id for p in document.placements
               if p.position[1]-p.dimensions[1]/2 < ENTRY-1e-7
               and p.position[2]-p.dimensions[2]/2 < 0
               and abs(p.position[0])-p.dimensions[0]/2 < .39]
    yield ('clear_lintelled_entry', not blocked, 'The low entry remains open.',
           'Stone blocks the entry.', blocked)
