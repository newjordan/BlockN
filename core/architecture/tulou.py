"""Fujian-inspired circular tulou: earthen enclosure and timber galleries."""
from math import ceil, cos, pi, sin, tau
import sys

import numpy as np

from .historic import Composer, hull, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('tulou', '1.0.0', 'Fujian Ring Tulou Architect')
PRODUCT = STYLE = 'fujian-ring-tulou'
SIZE = dict(width=(16., 28.), height=(9., 12.), depth=(16., 28.))
PROFILES = ('two-galleries', 'three-galleries')
VARIANTS = ('ochre-earth-and-charcoal', 'red-earth-and-grey')
KINDS = dict(plinth='wall', earth='wall', gate_head='beam', post='column',
             divider='wall', joist='beam', decking='floor', rail='railing',
             rafter='beam', purlin='beam', tile='roof', ridge='roof')
SUBSTANCES = dict.fromkeys(('gate_head', 'post', 'divider', 'joist', 'decking', 'rail', 'rafter', 'purlin'), 'cedar')
SUBSTANCES.update(plinth='granite', earth='earth-fill', tile='terracotta', ridge='terracotta')
FORMS = {PRODUCT: form(PRODUCT, 'Circular earthen enclosure with timber galleries around an open courtyard.',
                       (20, 10, 20), VARIANTS, KINDS, size=SIZE,
                       ratios={'depth/width': (1, 1)}, lines={'gallery-plan': PROFILES})}
GATE_Y = 2.32
GATE_ANGLE = -pi/2


class Tulou(Composer):
    module = sys.modules[__name__]
    SIZE = (9., 28.)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        self.ratio(self.d/self.w, 'depth/width', 1, 1)
        r = self.w/2
        n = 4*ceil(tau*(r-.55)/(4*3.05*self.vary('room-module', .08)))
        step = tau/n
        bays = [GATE_ANGLE+(i-.5)*step for i in range(n+1)]
        floors = 2 if verse(self.request)['gallery-plan'] == PROFILES[0] else 3
        peak = r-1.02
        court = r-4.65
        top = self.h-1.82
        return r, court, peak, top, floors, bays

    def wedge(self, role, ri, ro, a, b, y, y1, **data):
        self.mesh(role, sector_mesh(0, 0, ri, ro, a, b, y, y1), **data)

    def radial(self, role, a, ri, ro, y, y1, width, rise=0, **data):
        c, s = cos(a), sin(a)
        self.mesh(role, hull([(r*c-t*s, h, r*s+t*c)
                              for r, dy in ((ri, 0), (ro, rise))
                              for t in (-width/2, width/2)
                              for h in (y+dy, y1+dy)]), **data)

    def compose(self):
        r, court, peak, top, floors, bays = self.layout()
        red = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(SUBSTANCES, (97, 61, 43, 255) if red else (79, 53, 38, 255))
        self.PALETTE.update(plinth=(113, 110, 101, 255), tile=(99, 101, 101, 255) if red else (61, 61, 62, 255),
                            ridge=(119, 116, 109, 255) if red else (76, 74, 72, 255), decking=(133, 94, 60, 255))
        wall = r-.42
        inside = r-1.36
        half_gate = .86/inside
        step = bays[1]-bays[0]
        wall_head = self.h-.13-1.25*(wall-peak)/(r-peak)-.23
        # Cast lifts onto a stone footing. Gate void is carried through both.
        cuts = [0, .38, *[GATE_Y*i/5 for i in range(1, 6)], GATE_Y+.23]
        cuts += [GATE_Y+.23+(top-GATE_Y-.23)*i/ceil((top-GATE_Y-.23)/.48)
                 for i in range(1, ceil((top-GATE_Y-.23)/.48)+1)]
        cuts += [top+(wall_head-top)*i/2 for i in (1,2)]
        for row, (y, y1) in enumerate(zip(cuts, cuts[1:])):
            role = 'plinth' if row == 0 else 'earth'
            base = (166, 101, 70) if red else (195, 154, 100)
            shade = [0, 3, -2, 1][row % 4]
            self.PALETTE['earth'] = tuple(c+shade for c in base)+(255,)
            for i, (a, b) in enumerate(zip(bays, bays[1:])):
                m = (a+b)/2
                if i == 0 and y < GATE_Y+.20:
                    gap = half_gate if y < GATE_Y-1e-9 else half_gate+.013
                    spans = ((a,m-gap), (m+gap,b))
                else:
                    spans = ((a,m),(m,b))
                for u,v in spans:
                    self.wedge(role, inside, wall, u,v,y,y1, lift=row)
        self.wedge('gate_head', inside, wall, GATE_ANGLE-half_gate-.013,
                   GATE_ANGLE+half_gate+.013, GATE_Y, GATE_Y+.23)

        for level in range(floors):
            y, upper = level*top/floors, (level+1)*top/floors
            for i, (a,b) in enumerate(zip(bays,bays[1:])):
                self.radial('post', a, court, court+.21, y, upper if level+1 < floors else self.h-1.42, .20, level=level, bay=i)
                boards = ceil((upper-.18-y)/.34)
                for k in range(boards):
                    height = (upper-.18-y)/boards
                    self.radial('divider', a, court+1.17, inside, y+k*height, y+(k+1)*height,
                                .10, level=level, bay=i)
                if level:
                    for j in range(4):
                        mark = a+j*step/4
                        self.radial('joist', mark, court, inside, y-.23, y-.07, .15, level=level, bay=i)
                        self.wedge('decking', court, inside, mark, mark+step/4, y-.07,y, level=level, bay=i)
                    self.wedge('rail', court, court+.09, a,b,y+.88,y+1., level=level, bay=i)
                    for j in range(1, 5):
                        self.radial('rail', a+j*step/5, court, court+.07, y,y+.90,.08, level=level, bay=i)

        # The ridge sits just inside the outer wall. Each slope has radial rafters and tile courses.
        def roof(radius):
            t = (peak-radius)/(peak-court+.36) if radius < peak else (radius-peak)/(r-peak)
            return self.h-.13-1.25*t

        inner_eave = court-.36
        for a in bays[:-1]:
            for j in range(4):
                ang = a+j*step/4
                for u,v in ((inner_eave,peak),(peak,r)):
                    self.radial('rafter', ang, u,v,roof(u)-.24,roof(u)-.07,.12,roof(v)-roof(u))
        # Curved purlin chords pick up the tile courses at their lower edge.
        for a in bays[:-1]:
            for j in range(4):
                u,v = a+j*step/4,a+(j+1)*step/4
                for start,end in ((inner_eave,peak),(peak,r)):
                    rows = ceil((end-start)/.36)
                    for k in range(rows):
                        ri,ro = start+(end-start)*k/rows,start+(end-start)*(k+1)/rows
                        self.wedge('purlin', ri, ri+.065, u,v,roof(ri)-.15,roof(ri)-.061)
                        mesh = sector_mesh(0,0,ri,ro,u,v,-.07,0)
                        for parity,rad in enumerate((ro,ri)):
                            mesh.vertices[parity::2,1] += roof(rad)
                        self.mesh('tile', mesh, course=k)
                self.wedge('ridge',peak-.09,peak+.09,u,v,self.h-.18,self.h)
        return self.document(dict(room_bays=len(bays)-1, storeys=floors, courtyard_radius=inner_eave))


def build_document(request):
    return Tulou(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return set(SUBSTANCES.values())


def rule_checks(document, form):
    _, court, _, top, floors, bays = Tulou(document.request).layout()
    posts = [p for p in document.placements if p.role == 'post']
    expected = {(level, i) for level in range(floors) for i in range(len(bays)-1)}
    keys = [(p.parameters.get('level'),p.parameters.get('bay')) for p in posts]
    seated = all((level, bay) in expected and
                 abs(p.position[0]-(court+.105)*cos(bays[bay])) < 1e-6 and
                 abs(p.position[2]-(court+.105)*sin(bays[bay])) < 1e-6 and
                 abs(p.position[1]-p.dimensions[1]/2-level*top/floors) < 1e-6
                 for p, (level, bay) in zip(posts, keys))
    yield 'complete_gallery_frames', len(keys) == len(expected) and set(keys) == expected and seated, \
        'Each gallery bay has a post at each storey.', 'A gallery post is missing, duplicated or displaced.', [p.id for p in posts]
    # A radial supporting plane proves clearance even for diagonal rail AABBs.
    # Fall back to the central box for members that cannot be separated that way.
    radius = court-.48
    half = radius/2**.5
    blocked = []
    for p in document.placements:
        if not all(abs(p.position[i]) < half+p.dimensions[i]/2-1e-6 for i in (0,2)):
            continue
        center = np.asarray(p.position)[[0,2]]
        length = np.linalg.norm(center)
        vertices = p.parameters.get('vertices')
        if length and vertices is not None:
            points = center + np.asarray(vertices)[:,[0,2]]*np.asarray(p.dimensions)[[0,2]]
            if min(points @ (center/length)) >= radius:
                continue
        blocked.append(p.id)
    yield 'open_courtyard', not blocked, 'The courtyard is open to the sky.', 'A member obstructs the courtyard.', blocked
