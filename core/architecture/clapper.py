"""Dartmoor clapper bridge: unarched granite lintels on dry-laid stone piers."""
from collections import Counter
from math import ceil
import sys

from core.architectural_geometry import extrude_profile
from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form, verse

ARCHITECT = ArchitectInfo('clapper', '1.0.0', 'Dartmoor Granite Clapper Bridge Architect')
PRODUCT = STYLE = 'dartmoor-granite-clapper-bridge'
SIZE = dict(width=(1.2, 2.4), height=(1., 2.2), depth=(5., 18.))
VARIANTS = ('silver-granite', 'lichen-granite')
PROFILES = ('square-piers', 'pointed-cutwaters')
KINDS = dict(pier='wall', bearing='wall', clapper='floor')
DEFAULT_SUBSTANCE = 'granite'
FORMS = {PRODUCT: form(PRODUCT, 'Unrailed granite slab crossing with open water bays.',
                       (1.8, 1.5, 11.), VARIANTS, KINDS, size=SIZE,
                       lines={'pier_plan': PROFILES},
                       reroll_precision=dict.fromkeys(SIZE, 2))}


def horizontal_stone(plan, bottom, top):
    mesh = extrude_profile(plan, top-bottom)
    mesh.vertices = mesh.vertices[:, [0, 2, 1]]
    mesh.vertices[:, 1] += (bottom+top)/2
    mesh.invert()
    return mesh


class Clapper(Composer):
    module = sys.modules[__name__]
    SIZE = (1., 18.)

    def layout(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        spans = ceil(d/(3.1*self.vary('lintel-length', .09)))
        return w, h, d, [-d/2+d*i/spans for i in range(spans+1)]

    def compose(self):
        w, h, d, seats = self.layout()
        profile = verse(self.request)['pier_plan']
        pointed = profile == PROFILES[1]
        stone = (131, 135, 137) if self.variant == VARIANTS[0] else (131, 129, 101)
        self.PALETTE = {role: (*stone, 255) for role in KINDS}
        soffit = h-.27
        cap_base = soffit-.19
        courses = ceil(cap_base/.31)
        for i, z in enumerate(seats):
            end = i in (0, len(seats)-1)
            for j in range(courses+1):
                cap = j == courses
                lo, hi = ((cap_base, soffit) if cap else
                          (cap_base*j/courses, cap_base*(j+1)/courses))
                x = w*(.46 if cap else .38)
                half = .40 if cap else .32
                a, b = max(-d/2, z-half), min(d/2, z+half)
                if pointed and not end and not cap:
                    shoulder = x-.24
                    plan = [(-x, z), (-shoulder, a), (shoulder, a),
                            (x, z), (shoulder, b), (-shoulder, b)]
                else:
                    plan = [(-x, a), (x, a), (x, b), (-x, b)]
                self.mesh('bearing' if cap else 'pier', horizontal_stone(plan, lo, hi),
                          seat=i, course=j, construction='dry-laid monolith')

        for i, (a, b) in enumerate(zip(seats, seats[1:])):
            # Chamfer the corners without cutting into the usable tread at the joints.
            x = w/2
            c = .035*self.vary(f'slab-corner-{i}', .45)
            plan = [(-x+c, a), (x-c, a), (x, a+c), (x, b-c),
                    (x-c, b), (-x+c, b), (-x, b-c), (-x, a+c)]
            self.mesh('clapper', horizontal_stone(plan, soffit, h), span=i,
                      construction='granite monolith lintel')
        return self.document(dict(pier_plan=profile, spans=len(seats)-1,
                                  courses=courses, clear_deck_width=w-.11))


def build_document(request):
    return Clapper(request).compose()


def random_controls(product, rng):
    return {axis: rng.uniform(*SIZE[axis]) for axis in SIZE}


def rule_checks(document, form):
    expected = Clapper(document.request).compose().placements
    for code, roles in [('continuous_slab_crossing', {'clapper'}),
                        ('complete_dry_stone_seats', {'pier', 'bearing'})]:
        def signature(parts):
            return Counter((p.role, tuple(round(v, 7) for v in (*p.position, *p.dimensions)),
                            tuple(tuple(round(v, 7) for v in point)
                                  for point in p.parameters.get('vertices', ())))
                           for p in parts if p.role in roles)
        yield (code, signature(document.placements) == signature(expected),
               'Stone units occupy every designed seat.', 'A stone is missing or misplaced.', [])
    extra = [p.id for p in document.placements if p.role not in KINDS]
    yield ('unobstructed_water_bays', not extra, 'No infill closes the water bays.',
           'Unexpected infill or structure.', extra)
