"""Irish monastic round tower: a battered drum with a raised door and stone cone."""
from math import ceil, pi
import sys

import numpy as np

from .historic import Composer, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('roundtower', '1.0.0', 'Irish Monastic Round Tower Architect')
PRODUCT = STYLE = 'irish-monastic-round-tower'
SIZE = dict(width=(4, 6), height=(16, 28), depth=(4, 6))
PROFILES = ('low-cone', 'steep-cone')
VARIANTS = ('grey-limestone', 'warm-sandstone')
KINDS = dict(footing='wall', ashlar='wall', lintel='wall', roofing='roof', cap='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Battered Irish monastic drum with a raised doorway and four crown lights.',
                       (5, 22, 5), VARIANTS, KINDS, size=SIZE, ratios={'depth/width': (1, 1)},
                       lines={'spire-profile': PROFILES})}
PLINTH = .28
CAP = .16


class RoundTower(Composer):
    module = sys.modules[__name__]
    SIZE = (4, 28)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        self.ratio(self.d/self.w, 'depth/width', 1, 1)
        radius = self.w/2
        batter = radius * .17 * self.vary('batter', .18)
        crown = radius-batter
        pitch = 1.05 if verse(self.request)['spire-profile'] == PROFILES[0] else 1.62
        eave = self.h-crown*pitch
        sill = 2.25*self.vary('door-sill', .10)
        # Doors and lights stay approximately human-sized as the drum scales.
        openings = [(-pi/2, .47/radius, sill, sill+1.83)]
        openings.extend((i*pi/2, .23/crown, eave-1.78, eave-.67) for i in range(4))
        return radius, crown, eave, openings

    def lintels(self):
        radius, crown, eave, openings = self.layout()
        for angle, half, _, head in openings:
            top = head+.23
            # Span the aperture and seat into the adjacent masonry on each side.
            bearing = half+.13/radius
            ra = radius+(crown-radius)*(head-PLINTH)/(eave-PLINTH)
            rb = radius+(crown-radius)*(top-PLINTH)/(eave-PLINTH)
            mesh = sector_mesh(0, 0, ra-.66, ra, angle-bearing, angle+bearing,
                               head, top, rb-.66, rb, segments=4)
            yield (angle, bearing, head, top), mesh

    def substance(self, role, kind):
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        radius, crown, eave, openings = self.layout()
        lintels = list(self.lintels())
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (153, 115, 87, 255) if warm else (130, 136, 130, 255))
        self.PALETTE['lintel'] = (185, 146, 111, 255) if warm else (169, 174, 160, 255)
        self.PALETTE['roofing'] = (113, 84, 66, 255) if warm else (93, 102, 99, 255)
        count = 4*ceil(pi*radius/1.4)
        for i in range(count):
            self.mesh('footing', sector_mesh(0, 0, radius-.78, radius,
                      2*pi*i/count, 2*pi*(i+1)/count, 0, PLINTH))
        self.ring('ashlar', 0, 0, radius, .66, PLINTH, eave,
                  gaps=[*openings, *(gap for gap, _ in lintels)], top_radius=crown)
        for i, (_, mesh) in enumerate(lintels):
            self.mesh('lintel', mesh, opening=i)
        rise = self.h-CAP-eave
        rows = ceil(rise/.28)
        for row in range(rows):
            a, b = row/rows, (row+1)/rows
            ra, rb = crown+(.19-crown)*a, crown+(.19-crown)*b
            count = max(4, ceil(2*pi*ra/.53))
            step = 2*pi/count
            for i in range(count):
                theta = step*(i+.5*(row % 2))
                self.mesh('roofing', sector_mesh(0, 0, ra-.13, ra, theta, theta+step,
                          eave+a*rise, eave+b*rise, rb-.13, rb), course=row)
        self.frustum('cap', 0, 0, self.h-CAP, self.h, .19, .07, sides=12)
        return self.document(dict(eave_height=eave, doorway_sill=openings[0][2], crown_lights=4))


def build_document(request):
    return RoundTower(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'sandstone', 'limestone'}


def rule_checks(document, form):
    expected = {i: mesh.bounds for i, (_, mesh) in enumerate(RoundTower(document.request).lintels())}
    seen, misplaced = set(), []
    for p in document.placements:
        if p.role != 'lintel':
            continue
        key = p.parameters.get('opening')
        center, half = np.asarray(p.position), np.asarray(p.dimensions)/2
        if key in seen or key not in expected or not np.allclose(
                [center-half, center+half], expected[key], atol=1e-6, rtol=0):
            misplaced.append(p.id)
        seen.add(key)
    yield ('seated_lintels', seen == expected.keys() and not misplaced,
           'The raised door and four lights have seated lintels.',
           'A lintel is missing, duplicated or displaced.', misplaced)
