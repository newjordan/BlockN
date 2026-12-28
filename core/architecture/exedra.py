"""Open-air Roman schola bench, built in radial masonry courses."""
from collections import Counter
from math import ceil, pi
import sys

import numpy as np

from .historic import Composer, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('exedra', '1.0.0', 'Roman Schola Exedra Architect')
PRODUCT = STYLE = 'roman-schola-exedra'
SIZE = {'width': (3.6, 8.4), 'height': (1.05, 2.1), 'depth': (2.7, 6.4)}
VARIANTS = ('limestone-and-tuff', 'marble-and-travertine')
PROFILES = ('shallow-seat', 'deep-seat')
KINDS = dict.fromkeys(('paving', 'plinth', 'seat', 'back', 'coping'), 'wall')
FORMS = {PRODUCT: form(PRODUCT, 'Pompeian-style semicircular stone bench on a paved forecourt.',
                       (5.6, 1.38, 4.2), VARIANTS, KINDS, size=SIZE,
                       lines={'seat-profile': PROFILES})}
PAVING_TOP = .13


class Exedra(Composer):
    module = sys.modules[__name__]
    SIZE = (1.05, 8.4)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        limit = min(self.w/2-.18, self.d-1.20)
        radius = limit*min(1.0, .94*self.vary('sweep-radius', .055))
        seat_depth = .42 if verse(self.request)['seat-profile'] == 'shallow-seat' else .54
        return radius, self.d/2-radius-.14, seat_depth, 2*ceil(pi*radius/1.04)

    def courses(self):
        r, _, depth, _ = self.layout()
        back_bottom, back_top = .59, self.h-.12
        count = ceil((back_top-back_bottom)/.23)
        yield 'plinth', r-.24-depth+.025, r-.02, PAVING_TOP, .49
        yield 'seat', r-.24-depth, r, .49, back_bottom
        for i in range(count):
            yield ('back', r-.24, r-.02, back_bottom+(back_top-back_bottom)*i/count,
                   back_bottom+(back_top-back_bottom)*(i+1)/count)
        yield 'coping', r-.28, r, back_top, self.h

    def radial_members(self):
        _, cz, _, joints = self.layout()
        for course, (role, inner, outer, low, high) in enumerate(self.courses()):
            # Shared angular grid keeps beds fitted; staggered courses terminate
            # at the open ends with half stones rather than wrapping across them.
            cuts = [0, *range(1 if course % 2 else 2, 2*joints, 2), 2*joints]
            for joint, (a, b) in enumerate(zip(cuts, cuts[1:])):
                yield role, course, joint, sector_mesh(
                    0, cz, inner, outer, pi*a/(2*joints), pi*b/(2*joints),
                    low, high, segments=3*(b-a))

    def substance(self, role, kind):
        facing = role in ('seat', 'coping')
        if self.variant == VARIANTS[0]:
            return 'limestone' if facing else 'tuff'
        return 'marble' if facing else 'travertine'

    def paving_grid(self):
        return ceil(self.w/.59), ceil(self.d/.51)

    def compose(self):
        colors = ((154, 135, 109, 255), (215, 205, 180, 255)) if self.variant == VARIANTS[0] else (
            (192, 158, 126, 255), (239, 229, 214, 255))
        self.PALETTE = {role: colors[role in ('seat', 'coping')] for role in KINDS}
        nx, nz = self.paving_grid()
        for j in range(nz):
            # Half-flag offsets break the cross joints, with fitted end flags.
            cuts = [0, *range(1 if j % 2 else 2, 2*nx, 2), 2*nx]
            for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
                self.member('paving', self.w*(a/(2*nx)-.5), self.w*(b/(2*nx)-.5),
                            0, PAVING_TOP, self.d*(j/nz-.5), self.d*((j+1)/nz-.5),
                            course=j, joint=i)
        for role, course, joint, mesh in self.radial_members():
            self.mesh(role, mesh, unit='radial_ashlar', course=course, joint=joint)
        r, cz, depth, joints = self.layout()
        return self.document({'outer_radius': r, 'bench_center_z': cz, 'seat_depth': depth,
                              'seat_height_above_paving': .46, 'nominal_joints': joints})


def build_document(request):
    return Exedra(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'tuff', 'marble', 'travertine'}


def rule_checks(document, form):
    model = Exedra(document.request)
    nx, nz = model.paving_grid()
    paving = [p for p in document.placements if p.role == 'paving']
    counts = Counter((p.parameters.get('course'), p.parameters.get('joint')) for p in paving)
    expected = Counter((j, i) for j in range(nz) for i in range(nx+j%2))
    yield ('exedra_paving_bond', counts == expected, 'The entrance apron has all its flags.',
           'An apron flag is missing or duplicated.', [p.id for p in paving])
    expected_bounds = {(role, course, joint): mesh.bounds
                       for role, course, joint, mesh in model.radial_members()}
    stones = [p for p in document.placements if p.role != 'paving']
    actual = Counter((p.role, p.parameters.get('course'), p.parameters.get('joint')) for p in stones)
    yield ('exedra_radial_bond', actual == Counter(expected_bounds.keys()), 'Radial courses are complete.',
           'A radial stone is missing or duplicated.', [p.id for p in stones])
    misplaced = []
    for p in stones:
        key = (p.role, p.parameters.get('course'), p.parameters.get('joint'))
        center, half = np.asarray(p.position), np.asarray(p.dimensions)/2
        if key not in expected_bounds or not np.allclose(
                (center-half, center+half), expected_bounds[key], rtol=0, atol=1e-6):
            misplaced.append(p.id)
    misplaced.extend(p.id for p in paving if p.position[1]+p.dimensions[1]/2 > PAVING_TOP+1e-6)
    yield ('exedra_open_forecourt', not misplaced, 'Bench stones stay on their beds behind the paved entrance.',
           'A member leaves its radial bed or projects above the apron.', misplaced)
