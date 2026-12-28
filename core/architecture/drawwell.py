"""Castle courtyard draw-well with staggered masonry and an oak windlass."""
from collections import Counter
from math import atan2, ceil, cos, sin, tau
import sys

import numpy as np
import trimesh

from .historic import Composer, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('drawwell', '1.0.0', 'Medieval Castle Draw-Well Architect')
PRODUCT = STYLE = 'medieval-castle-draw-well'
SIZE = {'width': (2.8, 4.8), 'height': (2.2, 3.2), 'depth': (2.5, 4.4)}
VARIANTS = ('limestone-and-oak', 'sandstone-and-oak')
BORES = ('compact', 'broad')
KINDS = dict(apron='wall', footing='wall', curb='wall', coping='wall',
             post='beam', head='beam', drum='beam', bearing='beam', handle='beam')
FORMS = {PRODUCT: form(PRODUCT, 'Coursed castle wellhead with open bore and hand-cranked windlass.',
                       (3.4, 2.65, 3.1), VARIANTS, KINDS, size=SIZE,
                       lines={'bore-profile': BORES})}
COURSES = ((.14, .34), (.34, .54), (.54, .74), (.74, .89))


class DrawWell(Composer):
    module = sys.modules[__name__]
    SIZE = (2.2, 4.8)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        bore = (.44 if verse(self.request)['bore-profile'] == 'compact' else .57)
        bore *= self.vary('shaft-gauge', .045)
        return bore, ceil(tau*(bore+.23)/.34)

    def substance(self, role, kind):
        if role in ('bearing', 'handle'):
            return 'wrought-iron'
        if kind == 'beam':
            return 'oak'
        return 'limestone' if self.variant == VARIANTS[0] else 'sandstone'

    def compose(self):
        bore, joints = self.layout()
        stone = (186, 181, 159, 255) if self.variant == VARIANTS[0] else (182, 136, 98, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(dict(post=(102, 73, 48, 255), head=(102, 73, 48, 255),
                                 drum=(119, 87, 54, 255), bearing=(59, 57, 53, 255),
                                 handle=(59, 57, 53, 255), coping=tuple(min(255, v+19) for v in stone[:3])+(255,)))
        x, z = self.w/2, self.d/2
        square = .86
        for a, b, c, d in ((-x, -square, -z, z), (square, x, -z, z),
                           (-square, square, -z, -square), (-square, square, square, z)):
            nx, nz = ceil((b-a)/.50), ceil((d-c)/.46)
            for i in range(nx):
                for j in range(nz):
                    self.member('apron', a+(b-a)*i/nx, a+(b-a)*(i+1)/nx,
                                0, .14, c+(d-c)*j/nz, c+(d-c)*(j+1)/nz)
        # Include every square corner in the partition so the footing fits the paving.
        angles = [tau*f for f in sorted({k/(2*joints) for k in range(2*joints+1)} |
                                       {k/8 for k in (1, 3, 5, 7)})]
        for a, b in zip(angles, angles[1:]):
            piece = sector_mesh(0, 0, bore, square, a, b, 0, .14, segments=1)
            for i, angle in zip((0, 2, 4, 6), (a, b, a, b)):
                r = square/max(abs(cos(angle)), abs(sin(angle)))
                piece.vertices[i, [0, 2]] = (r*cos(angle), r*sin(angle))
            self.mesh('footing', piece)
        for course, (bottom, top) in enumerate(COURSES):
            coping = course == len(COURSES)-1
            for j in range(joints):
                a = tau*(j+.5*(course%2))/joints
                self.mesh('coping' if coping else 'curb', sector_mesh(
                    0, 0, bore, bore+(.27 if coping else .23), a, a+tau/joints, bottom, top),
                    unit='radial_ashlar', course=course, joint=j)

        axle = self.h-.49
        post = .99
        for side in (-1, 1):
            u = side*post
            self.member('post', u-.092, u+.092, .14, self.h-.15, -.092, .092, side=side)
            self.member('bearing', u-.11, u+.11, axle-.09, axle+.09, -.101, .101, side=side)
        self.member('head', -1.16, 1.16, self.h-.17, self.h, -.115, .115)

        def shaft(role, start, end, radius):
            self.mesh(role, trimesh.creation.cylinder(radius=radius, segment=(start, end), sections=20))

        shaft('drum', (-1.14, axle, 0), (1.17, axle, 0), .072)
        shaft('handle', (1.16, axle, 0), (1.16, axle-.22, 0), .026)
        shaft('handle', (1.15, axle-.22, 0), (1.35, axle-.22, 0), .029)
        return self.document({'bore_diameter': 2*bore, 'stones_per_course': joints,
                              'shaft_scope': 'wellhead only; no underground shaft or water'})


def build_document(request):
    return DrawWell(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'sandstone', 'oak', 'wrought-iron'}


def rule_checks(document, form):
    bore, joints = DrawWell(document.request).layout()
    rings = [p for p in document.placements if p.role in ('curb', 'coping')]
    actual = Counter((p.role, p.parameters.get('course'), p.parameters.get('joint')) for p in rings)
    expected = Counter(('coping' if i == len(COURSES)-1 else 'curb', i, j)
                       for i in range(len(COURSES)) for j in range(joints))
    yield ('drawwell_stone_bond', actual == expected, 'All staggered rings and coping are complete.',
           'A ring stone is missing or duplicated.', [p.id for p in rings])
    parts = [p for p in document.placements if p.role in ('post', 'bearing', 'head', 'drum', 'handle')]
    counts = Counter((p.role, p.parameters.get('side')) for p in parts)
    complete = counts == Counter([('head', None), ('drum', None), ('handle', None), ('handle', None),
                                  ('post', -1), ('post', 1), ('bearing', -1), ('bearing', 1)])
    yield ('drawwell_windlass', complete, 'The windlass and its supports are complete.',
           'A windlass member is missing or duplicated.', [p.id for p in parts])
    blocked = []
    clearance = bore*cos(tau/(4*joints))-.004
    for p in document.placements:
        (x, y, z), (w, h, d) = p.position, p.dimensions
        if y-h/2 >= .89-1e-8 or y+h/2 <= 0:
            continue
        if max(abs(x)-w/2, 0)**2 + max(abs(z)-d/2, 0)**2 >= clearance**2:
            continue
        if 'vertices' in p.parameters:
            # Test the projected faces, not the box around a curved ring stone.
            vertices = np.asarray(p.parameters['vertices'])*p.dimensions + p.position
            vertices[:, 1] = 0
            triangles = vertices[np.asarray(p.parameters['faces'])]
            a, b, c = triangles.transpose(1, 0, 2)
            valid = np.linalg.norm(np.cross(b-a, c-a), axis=1) > 1e-10
            if not valid.any():
                blocked.append(p.id)
                continue
            nearest = trimesh.triangles.closest_point(triangles[valid], np.zeros((valid.sum(), 3)))
            if not np.any(np.linalg.norm(nearest, axis=1) < clearance):
                continue
        blocked.append(p.id)
    yield ('drawwell_clear_bore', not blocked, 'No apron or timber member obstructs the bore.',
           'A member obstructs the bore.', blocked)
