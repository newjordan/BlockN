"""Quonset-derived utility huts: corrugated steel arches spring from concrete curbs."""
from collections import Counter
from math import ceil, cos, pi, sin
import sys

import trimesh

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('quonset', '1.0.0', 'Quonset Shell Architect')
PRODUCT = STYLE = 'quonset-corrugated-hut'
SIZE = dict(width=(6., 14.), height=(3.6, 7.), depth=(6., 27.))
VARIANTS = ('galvanized-silver', 'oxide-red')
PROFILES = ('single-access', 'drive-through')
KINDS = dict(shell='roof', curb='foundation', closure='wall', jamb='column', header='beam')
DEFAULT_SUBSTANCE = 'wrought-iron'  # Closest existing sheet-metal substance in the catalog.
SUBSTANCES = dict(curb='cast-concrete')
FORMS = {PRODUCT: form(PRODUCT, 'A floor-clear corrugated arch with fitted end closures.',
                       (9., 5., 15.), VARIANTS, KINDS, size=SIZE, lines={'access': PROFILES})}
SPRING, PORTAL_HALF, HEAD = .24, 1.2, 2.35
THICKNESS, PANEL_SEGMENTS = .006, 6


def sheet(arc, start, stop):
    """One closed sheet swept along the arch, with a rolled trapezoidal corrugation."""
    wave = ((0., .034), (.16, .034), (.34, 0.), (.66, 0.), (.84, .034), (1., .034))
    section = [(t, r) for t, r in wave] + [(t, r+THICKNESS) for t, r in reversed(wave)]
    ring = len(section)
    vertices = [(x*(1-r/half), y-r*(y-SPRING)/rise, start+t*(stop-start))
                for x, y, half, rise in arc for t, r in section]
    faces = []
    for i in range(len(arc)-1):
        for j in range(ring):
            a, b = i*ring+j, i*ring+(j+1)%ring
            faces.extend(((a, b, b+ring), (a, b+ring, a+ring)))
    for offset in (0, (len(arc)-1)*ring):
        for j in range(len(wave)-1):
            a, b = offset+j, offset+j+1
            c, d = offset+ring-2-j, offset+ring-1-j
            faces.extend(((a, b, c), (a, c, d)))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.fix_normals()
    return mesh


class Quonset(Composer):
    module = sys.modules[__name__]
    SIZE = (3.6, 27.)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        half, rise = self.w/2, self.h-SPRING
        segments = 2*ceil(self.w*2)
        arc = [(half*sin(i*pi/segments), SPRING+rise*cos(i*pi/segments), half, rise)
               for i in range(-segments//2, segments//2+1)]
        bays = ceil(self.d/(.66*self.vary('corrugation-pitch', .11)))
        ends = ('front', 'rear') if verse(self.request)['access'] == PROFILES[1] else ('front',)
        return arc, bays, ends

    def compose(self):
        arc, bays, entrances = self.layout()
        self.PALETTE = (dict(shell=(153, 170, 176, 255), closure=(118, 137, 145, 255))
                        if self.variant == VARIANTS[0] else
                        dict(shell=(145, 66, 52, 255), closure=(110, 53, 43, 255)))
        self.PALETTE.update(jamb=(65, 70, 70, 255), header=(65, 70, 70, 255),
                            curb=(163, 156, 139, 255))
        half, end = self.w/2, self.d/2
        panels = [arc[j:j+PANEL_SEGMENTS+1] for j in range(0, len(arc)-1, PANEL_SEGMENTS)]
        for i in range(bays):
            a, b = (self.d*j/bays-end for j in (i, i+1))
            for j, panel in enumerate(panels):
                self.mesh('shell', sheet(panel, a, b), bay=i, panel=j)
            for l, r in ((-half, -half+.18), (half-.18, half)):
                self.member('curb', l, r, 0, SPRING, a, b)

        inset = self.d/(2*bays)
        for face, z in [('front', end-inset), ('rear', inset-end)]:
            opening = face in entrances
            # Interpolate the same faceted arch used by the sheets; fit the closure to its inner skin.
            stations = [(x*(1-THICKNESS/half), y-THICKNESS*(y-SPRING)/rise)
                        for x, y, _, rise in arc]
            for (x, y), (u, v) in zip(stations, stations[1:]):
                cuts = [x, *(c for c in (-PORTAL_HALF, PORTAL_HALF) if x < c < u), u] if opening else [x, u]
                for a, b in zip(cuts, cuts[1:]):
                    base = HEAD if opening and -PORTAL_HALF < (a+b)/2 < PORTAL_HALF else 0.
                    ya, yb = (y+(v-y)*(c-x)/(u-x) for c in (a, b))
                    self.mesh('closure', oriented_profile([(a, base), (b, base), (b, yb), (a, ya)],
                                                          .038, 'x', 0, z), face=face)
            if opening:
                for a, b in ((-PORTAL_HALF-.11, -PORTAL_HALF), (PORTAL_HALF, PORTAL_HALF+.11)):
                    self.member('jamb', a, b, 0, HEAD+.12, z-.085, z+.085, face=face)
                self.member('header', -PORTAL_HALF, PORTAL_HALF, HEAD, HEAD+.12,
                            z-.085, z+.085, face=face)
        return self.document({'corrugation_bays': bays, 'entrances': list(entrances),
                              'portal_size': [2*PORTAL_HALF, HEAD]})


def build_document(request):
    return Quonset(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    arc, bays, entrances = Quonset(document.request).layout()
    shell = [p for p in document.placements if p.role == 'shell']
    panels = ceil((len(arc)-1)/PANEL_SEGMENTS)
    expected = {(i, j): 1 for i in range(bays) for j in range(panels)}
    yield ('continuous_corrugation', Counter((p.parameters['bay'], p.parameters['panel'])
                                            for p in shell) == expected,
           'Every corrugation bay has a complete arch.', 'An arch panel is missing or duplicated.', [])
    blocked = [p.id for p in document.placements if p.parameters.get('face') in entrances
               and abs(p.position[0])-p.dimensions[0]/2 < PORTAL_HALF-1e-7
               and p.position[1]-p.dimensions[1]/2 < HEAD-1e-7]
    yield ('open_portals', not blocked, 'Selected end portals are clear.', 'A member blocks a portal.', blocked)
