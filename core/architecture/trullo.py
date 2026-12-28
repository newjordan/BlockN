"""Circular-plan Apulian trullo with a corbelled limestone cone."""
import math
import sys
from collections import Counter

import trimesh

from .historic import Composer, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('trullo', '1.0.0', 'Apulian Trullo Architect')
PRODUCT = STYLE = 'apulian-stone-trullo'
SIZE = {'width': (4, 7), 'height': (4.2, 6.7), 'depth': (4, 7)}
VARIANTS = ('limewashed-limestone', 'exposed-limestone')
KINDS = dict(wall='wall', lintel='wall', corbel='roof', roof_slab='roof',
             capstone='roof', pinnacle='roof')
DEFAULT_SUBSTANCE = 'limestone'
FORMS = {PRODUCT: form(PRODUCT, 'Apulian limestone dwelling with a corbelled cone and stone pinnacle.',
                      (5.2, 5.1, 5.2), VARIANTS, KINDS, lines={}, size=SIZE)}
TAU = math.tau
FRONT = -math.pi / 2
DOOR_HEIGHT = 1.87
LINTEL_TOP = 2.09
CAP_DEPTH = .13
PINNACLE_HEIGHT = .27


class Trullo(Composer):
    module = sys.modules[__name__]
    SIZE = (4, 7)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        radius = max(self.w, self.d) / 2
        eave = min(self.h - 1.65, 2.48 * self.vary('wall-height', .045))
        roof_top = self.h - PINNACLE_HEIGHT - CAP_DEPTH
        # Limit both course rise and inward advance. More height or span
        # requires more courses rather than longer cantilevers.
        courses = math.ceil(max((roof_top - eave) / .20, (radius - .34) / .105))
        return radius, eave, roof_top, courses

    def ring_stone(self, role, inner, outer, a, b, low, high, **params):
        top = params.pop('outer_top', outer)
        mesh = sector_mesh(0, 0, inner, outer, a, b, low, high, outer_top=top,
                           segments=max(2, math.ceil((b-a)/.12)))
        radius = max(self.w, self.d)
        mesh.apply_scale((self.w / radius, 1, self.d / radius))
        self.mesh(role, mesh, **params)

    def roof_units(self, radius):
        return max(8, 4 * math.ceil(TAU * radius / (4 * .58)))

    def compose(self):
        radius, eave, roof_top, courses = self.layout()
        thickness = .64
        wall = (225, 220, 205, 255) if self.variant == VARIANTS[0] else (178, 162, 139, 255)
        self.PALETTE = dict(wall=wall, lintel=wall, corbel=(164, 151, 133, 255),
                            roof_slab=(113, 105, 97, 255), capstone=(127, 117, 102, 255),
                            pinnacle=(224, 217, 197, 255))
        door = math.asin(.47 / (radius - thickness))
        rows = math.ceil(DOOR_HEIGHT / .25)
        for row in range(rows + 1):
            low = DOOR_HEIGHT * row / rows
            high = DOOR_HEIGHT * (row + 1) / rows if row < rows else LINTEL_TOP
            half = door if row < rows else door + .10
            start, end = FRONT + half, FRONT + TAU - half
            count = math.ceil((end-start) * radius / .61)
            cuts = [start] + [start + (end-start)*(i + .5*(row % 2))/count
                              for i in range(1, count)] + [end]
            for a, b in zip(cuts, cuts[1:]):
                self.ring_stone('wall', radius-thickness, radius, a, b, low, high)
            if row == rows:
                self.ring_stone('lintel', radius-thickness, radius, FRONT-half, FRONT+half, low, high)
        count = self.roof_units(radius)
        for i in range(count):
            self.ring_stone('wall', radius-thickness, radius, TAU*i/count, TAU*(i+1)/count,
                            LINTEL_TOP, eave)

        for course in range(courses):
            u = course / courses
            outer = radius + (.34 - radius) * u
            step = (radius - .34) / courses
            # The core maintains bearing; the separate shallow outer wedges
            # represent the overlapping chiancarelle weather skin.
            inside = outer - min(.44, .74 * outer)
            core_edge = outer - .12
            low = eave + (roof_top - eave) * u
            high = eave + (roof_top - eave) * (course + 1) / courses
            count = self.roof_units(outer)
            for stone in range(count):
                a = TAU * (stone + .5*(course % 2)) / count
                b = a + TAU / count
                self.ring_stone('corbel', inside, core_edge, a, b, low, high,
                                course=course, stone=stone)
                self.ring_stone('roof_slab', core_edge, outer, a, b, low, high,
                                outer_top=outer-.82*step, course=course, stone=stone)
        for role, r, low, high in (
            ('capstone', .37, roof_top, roof_top + CAP_DEPTH),
            ('pinnacle', .135, roof_top + CAP_DEPTH, self.h),
        ):
            if role == 'pinnacle':
                mesh = trimesh.creation.icosphere(subdivisions=2, radius=r)
                mesh.apply_scale((1, (high-low)/(2*r), 1))
            else:
                mesh = trimesh.creation.cylinder(radius=r, height=high-low, sections=24)
                mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, (1, 0, 0)))
            mesh.apply_translation((0, (low+high)/2, 0))
            self.mesh(role, mesh)
        return self.document({'roof_courses': courses, 'eave_height': eave,
                              'plan': 'circular' if self.w == self.d else 'oval'})


def build_document(request):
    return Trullo(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    trullo = Trullo(document.request)
    radius, _, _, courses = trullo.layout()
    roof = [p for p in document.placements if p.role in ('corbel', 'roof_slab')]
    expected = Counter((role, j, i) for j in range(courses)
                       for i in range(trullo.roof_units(radius + (.34 - radius)*j/courses))
                       for role in ('corbel', 'roof_slab'))
    actual = Counter((p.role, p.parameters.get('course'), p.parameters.get('stone')) for p in roof)
    yield ('complete_cone', actual == expected, 'Every roof course has its core and weather stones.',
           'A roof stone is missing or duplicated.', [p.id for p in roof])
    # The front wall is radially split. Use a narrow central walking prism
    # that only crosses that wall, not the outer corners of its oval plan.
    blocked = [p.id for p in document.placements
               if abs(p.position[0]) - p.dimensions[0]/2 < .24
               and p.position[1] - p.dimensions[1]/2 < DOOR_HEIGHT - 1e-6
               and p.position[2] - p.dimensions[2]/2 < -trullo.d/2 + .5
               and p.position[2] + p.dimensions[2]/2 > -trullo.d/2]
    yield ('clear_entry', not blocked, 'The lintelled entry is unobstructed.',
           'A member intrudes into the entry.', blocked)
