"""Kentish roundel: brick hop kiln, raised drying floor and wind cowl."""
from dataclasses import replace
import math
import sys

import numpy as np
import trimesh

from .historic import Composer, number, oriented_profile, rotation, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('oast', '1.0.0', 'Kentish Oast Architect')
PRODUCT = STYLE = 'kentish-roundel-oast'
SIZE = {'width': (5, 9), 'height': (7, 12), 'depth': (5, 9)}
VARIANTS = ('red-brick-and-tile', 'stock-brick-and-slate')
KINDS = dict(brick='wall', lintel='beam', drying_joist='beam', drying_lath='floor',
             rafter='roof', tile='roof', throat='roof', cowl_back='roof', cowl_hood='roof')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
SUBSTANCES = dict(lintel='oak', drying_joist='oak', drying_lath='softwood',
                  rafter='softwood', tile='clay-roof-tile', throat='painted-timber',
                  cowl_back='painted-timber', cowl_hood='painted-timber')
FORMS = {PRODUCT: form(PRODUCT, 'Kentish hop drying roundel with a conical roof and wind cowl.',
                       (6, 8.5, 6), VARIANTS, KINDS, lines={}, size=SIZE)}
THROAT = .42
DOOR_TOP = 2.0


class Oast(Composer):
    module = sys.modules[__name__]
    SIZE = (5, 12)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        radius = max(self.w, self.d) / 2
        eave = self.h * .49 * self.vary('eave', .07)
        neck = self.h - 1.02
        rafters = 4 * math.ceil(math.tau * radius / (4 * .80))
        return radius, eave, neck, rafters

    def substance(self, role, kind):
        if role == 'tile' and self.variant == VARIANTS[1]:
            return 'slate'
        return super().substance(role, kind)

    def compose(self):
        radius, eave, neck, rafters = self.layout()
        wall = radius - .22
        inside = wall - .33
        sx, sz = self.w / (2 * radius), self.d / (2 * radius)
        stock = self.variant == VARIANTS[1]
        self.PALETTE = dict(brick=(176, 143, 98, 255) if stock else (152, 75, 55, 255),
                            lintel=(75, 54, 39, 255), drying_joist=(117, 82, 51, 255),
                            drying_lath=(151, 117, 77, 255), rafter=(112, 78, 48, 255),
                            throat=(223, 219, 200, 255), cowl_back=(228, 225, 208, 255),
                            cowl_hood=(244, 240, 222, 255))
        door = math.asin(.53 / (inside * sx))
        # The floor is fed from the adjoining stowage at the back; the model
        # ends at that opening rather than adding an imaginary staircase.
        floor = eave - 1.26
        hatch_top = eave - .17
        pitch = (neck - eave)/(radius - THROAT)
        wall_top = eave + .22*pitch - .085
        start = len(self.placements)
        self.ring('brick', 0, 0, wall, .33, 0, wall_top,
                  gaps=((-math.pi/2, door, 0, DOOR_TOP),
                        (math.pi/2, door, floor-.045, hatch_top)))
        # Ring geometry is laid in a common radial grid, then fitted to the
        # requested plan. Apply this same transform to every radial member.
        for i in range(start, len(self.placements)):
            p = self.placements[i]
            self.placements[i] = replace(p, position=(p.position[0]*sx, p.position[1], p.position[2]*sz),
                                         dimensions=(p.dimensions[0]*sx, p.dimensions[1], p.dimensions[2]*sz))
        for side, lo, hi in ((-1, DOOR_TOP, DOOR_TOP+.16), (1, hatch_top, hatch_top+.14)):
            self.add('lintel', (0, (lo+hi)/2, side*(wall-.20)*sz),
                     (2*wall*math.sin(door)*sx+.22, hi-lo, .26*sz))

        def drying_members(role, pitch, breadth, lo, hi, along_x):
            across = inside * (sz if along_x else sx)
            span = inside * (sx if along_x else sz)
            count = math.ceil(2*across / pitch)
            for i in range(count):
                at = across * (2*(i+.5)/count - 1)
                edge = min(.999, (abs(at)+breadth/2)/across)
                # Round-ended envelope without inserting a solid, impermeable deck.
                half = span * math.sqrt(1-edge**2) + .055
                if along_x:
                    self.member(role, -half, half, lo, hi, at-breadth/2, at+breadth/2)
                else:
                    self.member(role, at-breadth/2, at+breadth/2, lo, hi, -half, half)

        drying_members('drying_joist', .68, .13, floor-.19, floor-.045, True)
        drying_members('drying_lath', .115, .086, floor-.045, floor, False)

        def radial(role, mesh, **tags):
            mesh.apply_scale((sx, 1, sz))
            self.mesh(role, mesh, **tags)

        for i in range(rafters):
            angle = math.tau*i/rafters
            span = wall-.07-THROAT
            rafter = trimesh.creation.box((span, .16, .10))
            v = rafter.vertices
            v[:, 1] += eave + pitch*(radius-THROAT-span/2-v[:, 0]) - .13
            v[:, 0] += THROAT + span/2
            rafter.vertices = rotation(angle)(v)
            radial('rafter', rafter, station=i)

        courses = math.ceil(math.hypot(radius-THROAT, neck-eave) / .34)
        tile = (72, 80, 89) if stock else (133, 69, 48)
        for j in range(courses):
            u, v = j/courses, (j+1)/courses
            r, top = radius+(THROAT-radius)*u, radius+(THROAT-radius)*v
            y, high = eave+(neck-eave)*u, eave+(neck-eave)*v
            count = 4 * math.ceil(math.tau*r / (4*.43))
            for i in range(count):
                a, b = (math.tau*(i+k+.5*(j%2))/count for k in (0, 1))
                delta = (-7, 1, 6, -2)[(i+3*j)%4]
                self.PALETTE['tile'] = (*[c+delta for c in tile], 255)
                radial('tile', sector_mesh(0, 0, r-.085, r, a, b, y, high,
                                           top-.085, top), course=j, tile=i)
        # A complete curb; above it the back shields the chimney and the
        # projecting hood leaves the leeward half open for the exhaust.
        for i in range(8):
            a, b = i*math.tau/8, (i+1)*math.tau/8
            radial('throat', sector_mesh(0, 0, .31, THROAT, a, b, neck, neck+.23))
        angle = self.pick('wind', (0, math.pi/2, math.pi, 3*math.pi/2))
        for i in range(6):
            a, b = (angle + math.pi*(.5+(i+k)/6) for k in (0, 1))
            radial('cowl_back', sector_mesh(0, 0, .32, THROAT, a, b,
                                            neck+.23, neck+.61, .32, THROAT, segments=4))
        hood = oriented_profile([(-.44, neck+.61), (.62, self.h-.18),
                                 (.62, self.h), (.20, self.h), (-.44, neck+.75)],
                                .88, 'x', 0, 0)
        hood.vertices = rotation(angle)(np.asarray(hood.vertices))
        radial('cowl_hood', hood)
        return self.document({'rafter_stations': rafters, 'tile_courses': courses,
                              'drying_floor_height': floor, 'cowl_angle': angle})


def build_document(request):
    return Oast(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    kiln = Oast(document.request)
    _, _, neck, count = kiln.layout()
    rafters = [p for p in document.placements if p.role == 'rafter']
    stations = [p.parameters.get('station') for p in rafters]
    yield ('radial_roof_frame', len(stations) == count and set(stations) == set(range(count)),
           'Every radial roof station has a rafter.', 'A rafter is missing or duplicated.',
           [p.id for p in rafters])
    blocked = [p.id for p in document.placements
               if abs(p.position[0]) < p.dimensions[0]/2 + .10
               and abs(p.position[2]) < p.dimensions[2]/2 + .10
               and p.position[1] - p.dimensions[1]/2 < neck+.21
               and p.position[1] + p.dimensions[1]/2 > neck+.025]
    yield ('open_exhaust', not blocked, 'The cowl throat is open.',
           'A member blocks the cowl throat.', blocked)
