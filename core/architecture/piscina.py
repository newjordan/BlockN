"""Gothic sanctuary piscina: a pointed wall recess with a drained stone bowl."""
from collections import Counter
from math import acos, ceil, cos, pi, sin
import sys

import trimesh

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('piscina', '1.0.0', 'Gothic Sanctuary Piscina Architect')
PRODUCT = STYLE = 'gothic-recessed-piscina'
SIZE = {'width': (1.15, 2.4), 'height': (1.95, 3.2), 'depth': (.65, 1.05)}
VARIANTS = ('pale-limestone', 'honey-sandstone')
PROFILES = ('drop', 'lancet')
KINDS = dict.fromkeys(('backing', 'jamb', 'sill', 'corbel', 'basin', 'voussoir', 'spandrel'), 'wall')
FORMS = {PRODUCT: form(PRODUCT, 'Pointed sanctuary recess with a carved, drained stone bowl.',
                       (1.55, 2.45, .77), VARIANTS, KINDS, size=SIZE,
                       lines={'arch-profile': PROFILES})}
RING, BOWL_Y, DRAIN = .12, .86, .026


class Piscina(Composer):
    module = sys.modules[__name__]
    SIZE = (.65, 3.2)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        half = min(.39, self.w/2-.20)*self.vary('recess-gauge', .04)
        offset = half*(.75 if verse(self.request)['arch-profile'] == 'lancet' else .26)
        radius = half+offset
        joints = ceil((radius+RING)*acos(offset/(radius+RING))/.135)
        return half, offset, joints

    def bowl(self):
        r = .23
        # Revolve the section of a single carved stone, leaving the bore open.
        profile = [(DRAIN, 0), (r-.035, 0), (r, .07), (r, .13),
                   (r-.028, .13), (.13, .068), (DRAIN, .037), (DRAIN, 0)]
        mesh = trimesh.creation.revolve(profile, sections=48)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-pi/2, (1, 0, 0)))
        mesh.apply_translation((0, BOWL_Y, -self.d/2+r))
        return mesh

    def substance(self, role, kind):
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        half, offset, joints = self.layout()
        radius, spring = half+offset, 1.12
        x, z = self.w/2, self.d/2
        center = -z+.23
        front, rear = center+.10, z-.14
        honey = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (177, 143, 100, 255) if honey else (181, 177, 165, 255))
        self.PALETTE.update(dict.fromkeys(('basin', 'corbel', 'voussoir'),
                                          (213, 177, 124, 255) if honey else (224, 217, 193, 255)))

        def wall(role, a, b, lo, hi, c=front, d=rear):
            self.ashlar(role, ((a+b)/2, (lo+hi)/2, (c+d)/2), (b-a, hi-lo, d-c), axis='x')

        def cut(role, polygon, **tags):
            self.mesh(role, oriented_profile(polygon, rear-front, 'x', 0, (front+rear)/2), **tags)

        wall('backing', -x, x, 0, self.h, rear, z)
        wall('sill', -half, half, 0, BOWL_Y)
        self.member('corbel', -.155, .155, .69, BOWL_Y, center+.051, front)
        self.mesh('basin', self.bowl(), unit='carved drain basin')
        for side in (-1, 1):
            wall('jamb', *sorted((side*half, side*x)), 0, spring)
            wall('spandrel', *sorted((side*(half+RING), side*x)), spring, self.h)

            def arc(r, k):
                a = acos(offset/r)*k/joints
                return (0 if k == joints else side*(r*cos(a)-offset), spring+r*sin(a))

            for k in range(joints):
                outer = [arc(radius+RING, j) for j in (k, k+1)]
                cut('voussoir', outer+[arc(radius, j) for j in (k+1, k)],
                    unit='voussoir', side=side, joint=k)
                (a, ya), (b, yb) = outer
                split = max(ya, yb)+.025
                cut('spandrel', outer+[(b, split), (a, split)])
                wall('spandrel', min(a, b), max(a, b), split, self.h)
        return self.document({'drain_diameter': 2*DRAIN, 'bowl_rim_elevation': BOWL_Y+.13})


def build_document(request):
    return Piscina(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'sandstone'}


def rule_checks(document, form):
    arch = Piscina(document.request)
    _, _, joints = arch.layout()
    stones = [p for p in document.placements if p.role == 'voussoir']
    actual = Counter((p.parameters.get('side'), p.parameters.get('joint')) for p in stones)
    expected = Counter((s, k) for s in (-1, 1) for k in range(joints))
    yield ('piscina_arch_ring', actual == expected, 'The pointed ring has all its voussoirs.',
           'A voussoir is missing or duplicated.', [p.id for p in stones])
    bowls = [p for p in document.placements if p.role == 'basin']
    reference = arch.bowl()
    fitted = len(bowls) == 1 and all(abs(v-e) < 1e-6 for v, e in zip(
        (*bowls[0].position, *bowls[0].dimensions), (*reference.bounds.mean(axis=0), *reference.extents)))
    yield ('piscina_basin_fit', fitted, 'One carved bowl fits the corbel.',
           'The carved bowl is missing, duplicated or displaced.', [p.id for p in bowls])
    center = -arch.d/2+.23
    blocked = []
    for p in document.placements:
        if p.role == 'basin':
            continue
        (x, y, z), (w, h, d) = p.position, p.dimensions
        if (abs(x) < w/2+DRAIN and abs(z-center) < d/2+DRAIN
                and y-h/2 < BOWL_Y+.13 and y+h/2 > BOWL_Y-.065):
            blocked.append(p.id)
    yield ('piscina_clear_outlet', not blocked, 'The bowl outlet opens below the corbel.',
           'A member obstructs the bowl outlet.', blocked)
