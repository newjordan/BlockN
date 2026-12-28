"""Open cutaway of a Roman bakery's milling floor, with Pompeian rotary mills."""
from collections import Counter
from math import ceil, floor, pi
import sys

import trimesh

from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('pistrinum', '1.0.0', 'Pompeian Rotary Mill Court Architect')
PRODUCT = STYLE = 'roman-rotary-mill-court'
SIZE = {'width': (5.5, 10), 'height': (1.25, 1.65), 'depth': (6.5, 17)}
VARIANTS = ('limestone-flags', 'terracotta-pavers')
PATTERNS = ('axial-row', 'paired-rows')
KINDS = dict(paving='floor', plinth='floor', meta='wall', catillus='wall', lever='beam')
FORMS = {PRODUCT: form(PRODUCT, 'Pompeian milling floor with hollow hourglass millstones.',
                       (7, 1.45, 10), VARIANTS, KINDS, size=SIZE, lines={'mill-layout': PATTERNS})}
PAVING, PLINTH = .14, .12
SUBSTANCES = dict(plinth='limestone', meta='basalt', catillus='basalt', lever='oak')


def turned(profile, x, z):
    """Revolve (radius, height) coordinates, then stand the stone on the Y axis."""
    mesh = trimesh.creation.revolve(profile, sections=32)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-pi/2, (1, 0, 0)))
    mesh.apply_translation((x, PAVING+PLINTH, z))
    return mesh


class Pistrinum(Composer):
    module = sys.modules[__name__]
    SIZE = (1.25, 17)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        pitch = 2.95*self.vary('station-pitch', .06)
        rows = floor(self.d/pitch)
        paired = verse(self.request)['mill-layout'] == 'paired-rows'
        columns = (-self.w/4, self.w/4) if paired else (0,)
        return [(i, j, x, (j-(rows-1)/2)*pitch)
                for i, x in enumerate(columns) for j in range(rows)]

    def substance(self, role, kind):
        if role == 'paving':
            return 'limestone' if self.variant == VARIANTS[0] else 'fired-clay-brick'
        return super().substance(role, kind)

    def stations(self):
        h = self.h-PAVING-PLINTH
        s = self.vary('stone-gauge', .08)
        # The lower bell surrounds the fixed cone; the upper bell is an open hopper.
        meta = [(0, 0), (.40, 0), (.28, .28), (.075, .60), (0, .60)]
        catillus = [(.38, .28), (.49, .28), (.21, .62), (.47, 1), (.35, 1),
                    (.065, .64), (.38, .28)]
        for i, j, x, z in self.layout():
            for role, section in (('meta', meta), ('catillus', catillus)):
                yield role, i, j, turned([(r*s, y*h) for r, y in section], x, z)

    def compose(self):
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict(paving=(167, 98, 75, 255) if warm else (181, 166, 138, 255),
                            plinth=(185, 171, 141, 255), meta=(77, 76, 70, 255),
                            catillus=(92, 91, 83, 255), lever=(112, 70, 43, 255))
        pitch = .40 if warm else .66
        rows = ceil(self.d/pitch)
        count = ceil(self.w/pitch)
        for row in range(rows):
            c = -self.d/2+row*self.d/rows
            d = -self.d/2+(row+1)*self.d/rows
            cuts = [-self.w/2, *(-self.w/2+(i+.5*(row % 2))*self.w/count
                                  for i in range(1-row % 2, count)), self.w/2]
            for a, b in zip(cuts, cuts[1:]):
                self.member('paving', a, b, 0, PAVING, c, d, course=row)
        for i, j, x, z in self.layout():
            tags = dict(column=i, station=j)
            self.member('plinth', x-.54, x+.54, PAVING, PAVING+PLINTH, z-.54, z+.54, **tags)
            waist = PAVING+PLINTH+.62*(self.h-PAVING-PLINTH)
            for side in (-1, 1):
                a, b = sorted((x+side*.18, x+side*.86))
                self.member('lever', a, b, waist-.038, waist+.038, z-.043, z+.043,
                            side=side, **tags)
        for role, i, j, mesh in self.stations():
            self.mesh(role, mesh, column=i, station=j, construction='dressed basalt monolith')
        return self.document({'stations': len(self.layout()),
                              'mill_layout': verse(self.request)['mill-layout']})


def substances_for(form):
    return {'basalt', 'limestone', 'fired-clay-brick', 'oak'}


def build_document(request):
    return Pistrinum(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    court = Pistrinum(document.request)
    layout = court.layout()
    expected = Counter((role, i, j, side) for i, j, _, _ in layout
                       for role in ('meta', 'catillus', 'plinth', 'lever')
                       for side in ((-1, 1) if role == 'lever' else (None,)))
    members = [p for p in document.placements if p.role != 'paving']
    actual = Counter((p.role, *(p.parameters.get(k) for k in ('column', 'station', 'side')))
                     for p in members)
    yield ('pistrinum_complete_stations', actual == expected, 'Each station has both stones, plinth and levers.',
           'A station member is missing or duplicated.', [p.id for p in members])
    limits = (-.5, .5) if layout[0][2] else (court.w/4-.5, court.w/4+.5)
    blocked = [p.id for p in document.placements
               if p.position[1]+p.dimensions[1]/2 > PAVING+1e-6
               and p.position[0]-p.dimensions[0]/2 < limits[1]-1e-6
               and p.position[0]+p.dimensions[0]/2 > limits[0]+1e-6]
    yield ('pistrinum_clear_aisle', not blocked, 'A continuous metre-wide aisle is clear.',
           'A member intrudes into the milling aisle.', blocked)
