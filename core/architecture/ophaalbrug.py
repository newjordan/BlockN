"""Dutch ophaalbrug: a counterbalanced timber drawbridge with a parallel linkage."""
from collections import Counter
from math import ceil, cos, degrees, radians, sin
import sys

import trimesh

from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('ophaalbrug', '1.0.0', 'Dutch Timber Drawbridge Architect')
PRODUCT = STYLE = 'dutch-timber-ophaalbrug'
SIZE = dict(width=(2.6, 4.4), height=(3.2, 5.), depth=(6., 10.))
VARIANTS = ('white-oak-and-red-brick', 'green-oak-and-buff-brick')
PROFILES = ('road-open', 'canal-open')
KINDS = dict(abutment='wall', portal='beam', brace='beam', balance='beam',
             ballast='beam', rod='beam', pin='beam', stringer='beam',
             plank='floor', kerb='beam', approach='floor')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(abutment='fired-clay-brick', ballast='cast-iron', rod='wrought-iron', pin='wrought-iron')
FORMS = {PRODUCT: form(PRODUCT, 'Dutch single-leaf bridge with twin counterbalanced beams.',
                       (3.4, 4., 8.), VARIANTS, KINDS, size=SIZE, lines={'pose': PROFILES})}


class Ophaalbrug(Composer):
    module = sys.modules[__name__]
    SIZE = (2.6, 10.)

    def compose(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        pose = verse(self.request)['pose']
        angle = radians(54*self.vary('lift-angle', .08)) if pose == 'canal-open' else 0.
        a, b = -d/2+1.42, d/2-.92
        span = b-a
        deck, pivot = .68, h-.23
        xpost = w/2-.16
        green = self.variant == VARIANTS[1]
        painted = (48, 85, 63, 255) if green else (222, 222, 205, 255)
        self.PALETTE = dict.fromkeys(KINDS, painted)
        self.PALETTE.update(abutment=(173, 141, 97, 255) if green else (147, 74, 59, 255),
                            plank=(144, 111, 75, 255), approach=(131, 124, 109, 255),
                            ballast=(48, 49, 48, 255), pin=(50, 51, 50, 255), rod=(50, 51, 50, 255))

        def fixed(role, x0, x1, y0, y1, z0, z1, **params):
            self.member(role, x0, x1, y0, y1, z0, z1, **params)

        def rotating(role, x, y, u, dx, dy, dz, offset=0., **params):
            mesh = trimesh.creation.box(extents=(dx, dy, dz))
            mesh.apply_translation((x, offset, u))
            mesh.apply_transform(trimesh.transformations.rotation_matrix(-angle, (1, 0, 0)))
            mesh.apply_translation((0, y, a))
            self.mesh(role, mesh, **params)

        for start, end in ((-d/2, a), (b, d/2)):
            self.ashlar('abutment', (0, .36, (start+end)/2), (w, .72, end-start))
            fixed('approach', -w/2, w/2, .72, .76, start, end)
        fixed('portal', -w/2, w/2, h-.56, h-.40, a-.57, a-.33)
        boards = ceil(span/.23)
        for i in range(boards):
            rotating('plank', 0, deck, (i+.5)*span/boards,
                     w-.47, .08, span/boards-.005, offset=.04, course=i)
        count = ceil((w-.42)/.72)
        for i in range(count+1):
            rotating('stringer', (w-.42)*(i/count-.5), deck, span/2,
                     .13, .16, span, offset=-.08, joist=i)
        for side in (-1, 1):
            x = side*xpost
            fixed('portal', x-.13, x+.13, .76, h, a-.58, a-.32, side=side)
            self.mesh('brace', trimesh.creation.cylinder(radius=.063, sections=4,
                      segment=((x, .77, a-1.30), (x, 2.08, a-.44))), side=side)
            # The upper bearing projects from the portal to the deck hinge axis.
            fixed('portal', x-.14, x+.14, pivot-.14, pivot+.14, a-.56, a+.10, side=side)
            reach = span*.86
            rotating('balance', x, pivot, (reach-1.17)/2, .20, .25, reach+1.25, side=side)
            rotating('ballast', x, pivot, -1.04, .26, .29, .29, side=side)
            rotating('kerb', x, deck, span/2, .16, .26, span, offset=.07, side=side)
            # Equal crank radii and vertically aligned hinge axes keep the links vertical.
            tip_z, rise = a+reach*cos(angle), reach*sin(angle)
            self.mesh('rod', trimesh.creation.cylinder(radius=.024, sections=12,
                      segment=((x, deck+rise, tip_z), (x, pivot+rise, tip_z))), side=side)
            for y, z in ((deck, a), (pivot, a), (deck+rise, tip_z), (pivot+rise, tip_z)):
                self.mesh('pin', trimesh.creation.cylinder(radius=.057, sections=12,
                          segment=((x-.16, y, z), (x+.16, y, z))), side=side)
        return self.document(dict(pose=pose, lift_degrees=degrees(angle),
                                  canal_span=span, deck_boards=boards, portal_height=h))


def build_document(request):
    return Ophaalbrug(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    expected = Ophaalbrug(document.request).compose().placements
    for code, roles in [('complete_parallel_linkage', {'portal', 'balance', 'ballast', 'brace', 'pin', 'rod'}),
                        ('complete_bridge_leaf', {'plank', 'kerb', 'stringer', 'approach', 'abutment'})]:
        def signatures(parts):
            return Counter((p.role, p.position, p.dimensions) for p in parts if p.role in roles)
        yield code, signatures(document.placements) == signatures(expected), 'Members occupy their designed seats.', (
            'Members are missing, duplicated, or displaced.'), []
