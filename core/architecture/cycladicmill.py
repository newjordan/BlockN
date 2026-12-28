"""Cycladic windmill: a whitewashed stone drum and radial triangular cloth sails."""
from collections import Counter
from math import asin, ceil, cos, pi, sin, tau
import sys

from .historic import oriented_profile, sector_mesh
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('cycladicmill', '1.0.0', 'Cycladic Sail Windmill Architect')
PRODUCT = STYLE = 'cycladic-canvas-sail-windmill'
VARIANTS = ('white-lime-and-indigo', 'warm-lime-and-ochre')
ROTORS = ('eight-sails', 'twelve-sails')
SIZE = dict(width=(8., 12.), height=(9., 14.), depth=(5., 7.))
KINDS = dict(drum='wall', lintel='beam', rafter='beam', thatch='roof', shaft='beam', spar='beam', cloth='panel')
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = dict(rafter='softwood', thatch='thatch', shaft='oak', spar='softwood', cloth='painted-linen')
FORMS = {PRODUCT: form(PRODUCT, 'A limewashed stone drum with a conical thatched cap and triangular sails.',
                       (10., 11., 6.), VARIANTS, KINDS, size=SIZE, ratios={'height/width': (1.06, 1.75)}, lines={'rotor': ROTORS})}
random_controls = controls_for(sys.modules[__name__])
DOOR, HEAD, WALL, OFFSET = 1.04, 2.04, .46, .38


class CycladicMill(Poem):
    module = sys.modules[__name__]
    SIZE = (5., 14.)

    def layout(self):
        reach = self.w/2
        axle = self.h-reach
        eave = axle-.24
        eave_radius = self.d/2-OFFSET
        wall_radius = eave_radius-.16
        rise = .87*eave_radius*self.vary('cap-pitch', .12)
        sails = 8 if self.line('rotor') == ROTORS[0] else 12
        return reach, axle, eave, eave_radius, wall_radius, rise, sails

    def compose(self):
        reach, axle, eave, radius, wall, rise, sails = self.layout()
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict(drum=(219, 202, 172, 255) if warm else (237, 233, 218, 255),
                            lintel=(164, 133, 100, 255) if warm else (116, 130, 141, 255),
                            thatch=(159, 122, 70, 255) if warm else (138, 111, 77, 255),
                            shaft=(120, 76, 47, 255) if warm else (42, 81, 108, 255),
                            rafter=(102, 78, 52, 255),
                            spar=(103, 76, 54, 255) if warm else (85, 78, 64, 255),
                            cloth=(222, 178, 105, 255) if warm else (225, 226, 215, 255))
        door = asin(DOOR/(2*(wall-WALL)))
        self.ring('drum', 0., OFFSET, wall, WALL, 0., eave,
                  gaps=((0., door, 0., HEAD+.21), (pi, .085, eave-.60, eave-.28)))
        self.mesh('lintel', sector_mesh(0., OFFSET, wall-WALL, wall,
                                       -door, door, HEAD, HEAD+.21))

        # Stagger thatch bundles up the cone; keep a cardinal seam at the eave
        # and use fewer bundles as the circumference closes toward the knot.
        rafters = 4*ceil(tau*wall/(4*.66))
        for i in range(rafters):
            a = i*tau/rafters
            # The outside face follows the inner surface of the thatch cone.
            r0, r1 = wall-.10, .10
            y0, y1 = (eave+rise*(radius-.105-r)/(radius-.14) for r in (r0, r1))
            profile = [(r0, y0-.19), (r0, y0+.012), (r1, y1+.012), (r1, y1-.16)]
            mesh = oriented_profile(profile, .10, 'x', 0., 0.)
            x, z = mesh.vertices[:, 0].copy(), mesh.vertices[:, 2].copy()
            mesh.vertices[:, 0] = x*cos(a)-z*sin(a)
            mesh.vertices[:, 2] = OFFSET+x*sin(a)+z*cos(a)
            self.mesh('rafter', mesh, rafter=i)
        courses = ceil(rise/.24)
        for row in range(courses):
            y0, y1 = (eave+rise*k/courses for k in (row, row+1))
            r0, r1 = (radius-(radius-.14)*k/courses for k in (row, row+1))
            count = 4*ceil(tau*r0/(4*.39))
            for i in range(count):
                a, b = (tau*(j+.5*(row%2))/count for j in (i, i+1))
                self.mesh('thatch', sector_mesh(0., OFFSET, r0-.105, r0, a, b, y0, y1,
                                                r1-.105, r1), course=row, bundle=i)
        self.drum('thatch', 0., OFFSET, eave+rise-.06, eave+rise+.06, .17, .09, course=courses)

        front = -self.d/2
        plane = front+.15
        shaft_profile = [(.18*cos(i*tau/12), axle+.18*sin(i*tau/12)) for i in range(12)]
        end = OFFSET-wall+.56
        self.mesh('shaft', oriented_profile(shaft_profile, end-front, 'x', 0., (end+front)/2))
        spread = tau/sails*self.vary('cloth-cut', .12)*.87
        for i in range(sails):
            a = i*tau/sails

            def point(r, angle=a, offset=0.):
                return (r*cos(angle)-offset*sin(angle), axle+r*sin(angle)+offset*cos(angle))

            spar = [point(.04, offset=-.035), point(reach, offset=-.035),
                   point(reach, offset=.035), point(.04, offset=.035)]
            self.mesh('spar', oriented_profile(spar, .085, 'x', 0., plane), sail=i)
            # The trailing corner sheets back toward the hub on the next radius.
            cloth = [point(.35), point(reach-.06), point(reach*.72, a+spread)]
            self.mesh('cloth', oriented_profile(cloth, .014, 'x', 0., plane-.041), sail=i)
        return self.document(dict(sails=sails, axle_height=axle, cap_courses=courses,
                                  entrance=[DOOR, HEAD]))


def build_document(request):
    return CycladicMill(request).compose()


def rule_checks(document, _form):
    _, _, _, _, wall, _, sails = CycladicMill(document.request).layout()
    for role in ('spar', 'cloth'):
        members = [p for p in document.placements if p.role == role]
        found = Counter(p.parameters.get('sail') for p in members)
        yield (role+'_rhythm', found == dict.fromkeys(range(sails), 1),
               f'Every radius has one {role}.', f'A {role} is missing or duplicated.', [p.id for p in members])
    # Check a walking prism in the central passage. Its footprint is just
    # inside the reveals, leaving room for the faceted inner edges of the ring.
    lo, hi = (wall-WALL-.08, .01, OFFSET-.44), (wall+.01, HEAD-.01, OFFSET+.44)
    blocked = [p.id for p in document.placements if all(
        x+d/2 > a+1e-7 and x-d/2 < b-1e-7
        for x, d, a, b in zip(p.position, p.dimensions, lo, hi))]
    yield ('side_entry', not blocked, 'The side entrance is clear.', 'The side entrance is obstructed.', blocked)
