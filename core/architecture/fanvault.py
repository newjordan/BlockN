"""Late English Gothic aisle: equal-curvature fans with level crown infill."""
from math import atan2, ceil, cos, pi, sin, sqrt
import sys

import trimesh

from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('fanvault', '1.0.0', 'English Perpendicular Fan Vault Architect')
PRODUCT = STYLE = 'gothic-perpendicular-fan-vault'
SIZE = dict(width=(4.8, 8.0), height=(5.4, 10.0), depth=(6.0, 19.0))
VARIANTS = ('pale-limestone', 'honey-sandstone')
PROFILES = ('six-ribs', 'ten-ribs')
KINDS = dict(foot='wall', shaft='column', impost='wall', fan='roof', rib='arch', crown='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Late English Gothic aisle with conoidal fan vaults.',
                       (6, 7, 12), VARIANTS, KINDS, size=SIZE,
                       lines={'fan-pattern': PROFILES})}


class FanVault(Composer):
    module = sys.modules[__name__]
    SIZE = (4.8, 19)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        x = self.w/2-.45
        length = self.d-.90
        bays = ceil(length/(2*x*self.vary('bay-length', .10)))
        pitch = length/bays
        stations = [-length/2 + i*pitch for i in range(bays+1)]
        radius = .94*min(x, pitch/2)
        rise = .74*radius
        ribs = 10 if verse(self.request)['fan-pattern'] == PROFILES[1] else 6
        return x, stations, pitch, radius, rise, ribs

    def substance(self, role, kind):
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        x, stations, pitch, radius, rise, ribs = self.layout()
        crown = self.h-.18
        spring = crown-rise
        warm = self.variant == VARIANTS[1]
        stone = (183, 148, 109, 255) if warm else (196, 188, 166, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(fan=(209, 175, 132, 255) if warm else (223, 215, 194, 255),
                            crown=(199, 162, 120, 255) if warm else (210, 201, 179, 255))
        for at in stations:
            for side in (-1, 1):
                cx = side*x
                self.ashlar('foot', (cx, .16, at), (.90, .32, .90), axis='x')
                self.ashlar('shaft', (cx, (spring+.14)/2, at), (.48, spring-.50, .48), axis='x')
                self.ashlar('impost', (cx, spring-.09, at), (.68, .18, .68), axis='x')

        fan_courses(self.mesh, x, stations, pitch, radius, rise, ribs, crown)
        return self.document(dict(vault_bays=len(stations)-1, ribs_per_fan=ribs,
                                  spring_height=spring, fan_radius=radius))


def fan_courses(emit, x, stations, pitch, radius, rise, ribs, crown, *, split_heel=False):
    """Emit individual voussoirs through a local-to-building placement callback."""
    # The same circular meridian is rotated about each pier. Its tangent
    # levels out at the rim, where the curved fan meets the crown web.
    circle = (radius**2+rise**2)/(2*rise)
    def y(r):
        return crown-circle+sqrt(circle**2-(radius-r)**2)

    rings = ceil(radius/.32)
    cuts = [i*radius/rings for i in range(rings+1)]
    if split_heel:
        cuts.insert(1, .14)
    angles = [(i+.5)*pi/(2*ribs) for i in range(ribs)]
    borders = sorted({0, pi/2, atan2(pitch/2, x), *angles})

    for bay, (a, b) in enumerate(zip(stations, stations[1:])):
        for side in (-1, 1):
            for end, at in enumerate((a, b)):
                def panel(role, polar, drop, thickness, **tags):
                    footprint = [(side*(x-r*cos(t)), y(min(r, radius)),
                                  at+(1-2*end)*r*sin(t)) for r, t in polar]
                    n = len(footprint)
                    vertices = [(u, v+offset, w) for offset in (-drop, thickness)
                                for u, v, w in footprint]
                    faces = [(0, j+1, j) for j in range(1, n-1)]
                    faces += [(n, n+j, n+j+1) for j in range(1, n-1)]
                    for j in range(n):
                        k = (j+1) % n
                        faces.extend(((j, k, k+n), (j, k+n, j+n)))
                    mesh = trimesh.Trimesh(vertices, faces, process=False)
                    if mesh.volume < 0:
                        mesh.invert()
                    emit(role, mesh, bay=bay, side=side, end=end, **tags)

                def wedge(role, lo, hi, a0, a1, drop, thickness, **tags):
                    polar = [(lo, a0), (hi, a0), (hi, a1)]
                    if lo > 0:
                        polar.append((lo, a1))
                    panel(role, polar, drop, thickness, **tags)

                def limit(t):
                    return min(x/max(cos(t), 1e-12), pitch/2/max(sin(t), 1e-12))

                for sector, (s, t) in enumerate(zip(borders, borders[1:])):
                    for ring, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
                        wedge('fan', lo, hi, s, t, 0, .18, sector=sector, ring=ring)
                    panel('crown', [(radius, s), (limit(s), s), (limit(t), t), (radius, t)],
                          0, .18, sector=sector)
                for rib, t in enumerate(angles):
                    for ring, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
                        # Split the moulding at its centreline: that edge is
                        # also a web joint, so both follow the same meridian.
                        for flank, (s, u) in enumerate(((t-.031, t), (t, t+.031))):
                            wedge('rib', lo, hi, s, u, .105, .055,
                                  rib=rib, ring=ring, flank=flank)


def build_document(request):
    return FanVault(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'sandstone'}


def rule_checks(document, form):
    architect = FanVault(document.request)
    x, stations, _, radius, rise, ribs = architect.layout()
    rings = ceil(radius/.32)
    keys = ('bay', 'side', 'end', 'rib', 'ring', 'flank')
    expected = {(b, s, e, r, i, f) for b in range(len(stations)-1) for s in (-1, 1)
                for e in range(2) for r in range(ribs) for i in range(rings) for f in range(2)}
    members = [p for p in document.placements if p.role == 'rib']
    actual = {tuple(p.parameters.get(k) for k in keys) for p in members}
    yield ('complete_fan_ribs', actual == expected and len(members) == len(expected),
           'Each fan contains every moulded rib segment.', 'A rib segment is missing or repeated.',
           [p.id for p in members])
    spring = architect.h-.18-rise
    blocked = [p.id for p in document.placements if abs(p.position[0])-p.dimensions[0]/2 < x-.45-1e-6
               and p.position[1]-p.dimensions[1]/2 < spring-.105-1e-6]
    yield ('open_fan_aisle', not blocked, 'The aisle is open below the fans.',
           'A member obstructs the aisle below the fans.', blocked)
