"""Pompeian-style bread oven: a masonry podium and a brick baking chamber."""
from math import ceil, cos, pi, sin, sqrt, tau
import sys

import trimesh

from .historic import Composer, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('furnus', '1.0.0', 'Roman Domed Bread Oven Architect')
PRODUCT = STYLE = 'roman-domed-bread-oven'
SIZE = {'width': (2.6, 4.8), 'height': (1.6, 2.8), 'depth': (2.8, 5.2)}
VARIANTS = ('tuff-and-red-brick', 'limestone-and-buff-brick')
MOUTHS = ('narrow-mouth', 'wide-mouth')
KINDS = dict(podium='wall', hearth='floor', dome_brick='vault', mouth_lintel='vault', crown='vault')
FORMS = {PRODUCT: form(PRODUCT, 'Raised Roman bread oven with a hollow brick dome and loading mouth.',
                       (3.4, 2.1, 3.8), VARIANTS, KINDS, size=SIZE,
                       lines={'loading-mouth': MOUTHS})}
FACETS = 40
ANGLE = tau/FACETS
SHELL = .16
CROWN = .24


class Furnus(Composer):
    module = sys.modules[__name__]
    SIZE = (1.6, 5.2)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        radius = (min(self.w, self.d-.38)/2-.12)*self.vary('chamber-radius', .05)
        spring = .48+self.h*.20
        rise = self.h-spring-.09
        cut = 4 if verse(self.request)['loading-mouth'] == MOUTHS[1] else 2
        return radius, spring, rise, cut

    def substance(self, role, kind):
        if role == 'podium':
            return 'tuff' if self.variant == VARIANTS[0] else 'limestone'
        return 'fired-clay-brick'

    def shell(self, radius, spring, rise, cut):
        # Circular beds share one facet lattice, including where the vertical joints stagger.
        first = -pi/2-cut*ANGLE/2
        mouth = .31 if cut == 4 else .26
        shoulder = rise*sqrt(1-(CROWN/radius)**2)
        remaining = shoulder-mouth
        heights = [0, mouth/2, mouth] + [mouth+remaining*k/ceil(remaining/.13)
                                         for k in range(1, ceil(remaining/.13)+1)]
        step = 1 if radius*ANGLE > .27 else 2
        for row, (low, high) in enumerate(zip(heights, heights[1:])):
            r0, r1 = (radius*sqrt(1-(v/rise)**2) for v in (low, high))
            start = cut if row <= 2 else 0
            cuts = [start, *range(start+1+(row%step), FACETS, step), FACETS]
            if row == 2:
                cuts.insert(0, 0)
            for a, b in zip(cuts, cuts[1:]):
                role = 'mouth_lintel' if row == 2 and a == 0 else 'dome_brick'
                yield role, row, a, sector_mesh(0, 0, r0-SHELL, r0, first+a*ANGLE,
                                                first+b*ANGLE, spring+low, spring+high,
                                                r1-SHELL, r1, segments=b-a)
        cap_height = rise-shoulder+.09
        cap = trimesh.creation.cylinder(radius=CROWN, height=cap_height, sections=FACETS)
        cap.apply_transform(trimesh.transformations.rotation_matrix(first, (0, 0, 1)))
        cap.apply_transform(trimesh.transformations.rotation_matrix(pi/2, (1, 0, 0)))
        cap.apply_translation((0, self.h-cap_height/2, 0))
        yield 'crown', len(heights)-1, 0, cap

    def compose(self):
        radius, spring, rise, cut = self.layout()
        podium, brick, trim = ((168, 146, 110, 255), (159, 88, 65, 255), (187, 114, 78, 255))
        if self.variant == VARIANTS[1]:
            podium, brick, trim = ((185, 179, 160, 255), (191, 149, 107, 255), (220, 174, 119, 255))
        self.PALETTE = dict(podium=podium, hearth=trim, dome_brick=brick, mouth_lintel=trim, crown=trim)
        base = spring-.09
        self.ashlar('podium', (0, base/2, 0), (self.w, base, self.d))
        nx, nz = ceil(self.w/.42), ceil(self.d/.42)
        for j in range(nz):
            for i in range(nx):
                self.member('hearth', self.w*(i/nx-.5), self.w*((i+1)/nx-.5), base, spring,
                            self.d*(j/nz-.5), self.d*((j+1)/nz-.5), tile=(i, j))
        for role, row, start, mesh in self.shell(radius, spring, rise, cut):
            self.mesh(role, mesh, construction='radial oven brickwork', unit='voussoir',
                      course=row, start_facet=start)
        return self.document({'chamber_radius': radius-SHELL, 'hearth_elevation': spring,
                              'dome_rise': rise, 'shell_thickness': SHELL})


def build_document(request):
    return Furnus(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'tuff', 'limestone', 'fired-clay-brick'}


def rule_checks(document, form):
    oven = Furnus(document.request)
    radius, spring, rise, cut = oven.layout()
    expected = {(role, row, start): mesh.bounds.ravel()
                for role, row, start, mesh in oven.shell(radius, spring, rise, cut)}
    count = len(expected)
    pieces = [p for p in document.placements if p.role in ('dome_brick', 'mouth_lintel', 'crown')]

    def bounds(p):
        return tuple(v+sign*s/2 for sign in (-1, 1) for v, s in zip(p.position, p.dimensions))

    eps = 1e-6
    for p in pieces:
        key = (p.role, p.parameters.get('course'), p.parameters.get('start_facet'))
        target = expected.get(key)
        if target is not None and all(abs(a-b) < eps for a, b in zip(bounds(p), target)):
            del expected[key]
    yield ('furnus_shell', not expected and len(pieces) == count,
           'Radial bricks, lintel and crown occupy their fitted beds.',
           'A shell member is missing, repeated or displaced.', [p.id for p in pieces])
    # Inspect a guaranteed clear strip from the apron through the mouth into the chamber.
    half = (radius-SHELL)*sin(cut*ANGLE/2)*.7
    back = (radius-SHELL)*cos(cut*ANGLE/2)*.25
    blocked = []
    for p in document.placements:
        x0, y0, z0, x1, y1, z1 = bounds(p)
        if x0 < half and x1 > -half and y1 > spring+eps and y0 < spring+.22 and z0 < back and z1 > -oven.d/2:
            blocked.append(p.id)
    yield ('furnus_loading_path', not blocked, 'The loading mouth connects apron and baking chamber.',
           'A member blocks the loading path.', blocked)
