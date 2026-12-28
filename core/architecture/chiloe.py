"""Chiloé timber church: longitudinal nave, recessed porch and axial bell tower."""
from math import ceil, cos, pi, sin
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('chiloe', '1.0.0', 'Chiloé Timber Church Architect')
PRODUCT = STYLE = 'chiloe-timber-church'
SIZE = dict(width=(8., 13.), height=(14., 21.), depth=(17., 32.))
VARIANTS = ('silver-and-indigo', 'ochre-and-oxblood')
SPIRES = ('faceted-spire', 'bell-skirt-spire')
DOOR, HEAD = 1.45, 2.30
KINDS = dict(sill='foundation', board='wall', post='column', plate='beam',
             shingle='roof', glazing='window', louvre='trim', spire='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(sill='granite', glazing='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'Shingled island church with a recessed portico and octagonal belfry.',
                       (10., 16., 22.), VARIANTS, KINDS, lines={'spire-profile': SPIRES}, size=SIZE)}
random_controls = controls_for(sys.modules[__name__])


class Chiloe(Poem):
    module = sys.modules[__name__]
    SIZE = (8., 32.)

    def compose(self):
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict(sill=(116, 113, 103, 255), board=(197, 146, 74, 255) if warm else (168, 178, 177, 255),
                            post=(119, 48, 41, 255) if warm else (62, 87, 109, 255),
                            plate=(117, 55, 44, 255) if warm else (73, 100, 122, 255),
                            shingle=(102, 71, 58, 255) if warm else (96, 111, 120, 255),
                            glazing=(49, 72, 81, 255), louvre=(63, 50, 42, 255),
                            spire=(126, 57, 48, 255) if warm else (65, 87, 115, 255))
        a, b = self.w/2, self.d/2
        x, front, back = a-.24, -b+.22, b-.22
        porch, floor = front+2.20, .22
        eave = 4.55*self.vary('plate-height', .06)
        ridge = eave+.48*a
        bays = ceil((back-porch)/(2.9*self.vary('bay-length', .09)))
        self.slab('sill', -x, x, front, back, 0, floor, module=1.8)

        def skin(axis, l, r, y0, y1, cross):
            rows = ceil((y1-y0)/.23)
            for j in range(rows):
                lo, hi = y0+(y1-y0)*j/rows, y0+(y1-y0)*(j+1)/rows
                for u, v in _bond(l, r, ceil((r-l)/1.12), bool(j%2)):
                    if axis == 'x':
                        self.member('board', u, v, lo, hi, cross-.08, cross+.08)
                    else:
                        self.member('board', cross-.08, cross+.08, lo, hi, u, v)

        for l, r in ((-x, -DOOR/2), (DOOR/2, x)):
            skin('x', l, r, floor, floor+HEAD, porch)
        skin('x', -x, x, floor+HEAD, eave, porch)
        skin('x', -x, x, floor, eave, back)
        for side in (-1, 1):
            cross = side*(x-.08)
            for i, (l, r) in enumerate(_bond(porch+.08, back-.08, bays, False)):
                m = (l+r)/2
                skin('z', l, r, floor, 1.48, cross)
                skin('z', l, r, 3.29, eave, cross)
                for u, v in ((l, m-.43), (m+.43, r)):
                    skin('z', u, v, 1.48, 3.29, cross)
                self.member('glazing', cross-.04, cross+.04, 1.48, 3.29, m-.43, m+.43, bay=i)
                self.member('post', cross-.16, cross+.16, floor, eave, l-.08, l+.08)
            for l, r in _bond(front, back, ceil((back-front)/4.5), False):
                self.member('plate', cross-.17, cross+.17, eave-.23, eave, l, r)
        for u in (-x+.18, -.95, .95, x-.18):
            self.member('post', u-.15, u+.15, floor, eave, front, front+.30, porch=True)
        cuts = (-x, -.95, .95, x)
        for l, r in zip(cuts, cuts[1:]):
            self.member('plate', l, r, eave-.29, eave, front, front+.30)

        # Staggered cedar-like shingles follow the same pitch as the gable infill.
        rows = ceil(a/.34)
        for j in range(rows):
            r0, r1 = j*a/rows, (j+1)*a/rows
            for side in (-1, 1):
                for l, r in _bond(-b, b, ceil(2*b/.52), bool(j%2)):
                    self.mesh('shingle', hull([(side*u, ridge-.48*u+t, z)
                                               for u in (r0, r1) for z in (l, r) for t in (-.09, 0)]))
            if j < rows-1:
                y0, y1 = eave+j*(ridge-eave)/rows, eave+(j+1)*(ridge-eave)/rows
                g = min(x, a*(1-(j+1)/rows))
                for z in (front+.09, back):
                    skin('x', -g, g, y0, y1, z)
        for l, r in _bond(-b, b, ceil(2*b/4.5), False):
            self.member('plate', -.12, .12, ridge-.16, ridge, l, r)

        # A square timber stage straddles the front transverse frame; an
        # octagonal belfry above it carries the faceted shingled crown.
        t, cz = min(1.65, a*.42), front+1.72
        shoulder, bell = ridge+1.1, self.h-3.6
        for side in (-1, 1):
            skin('x', -t, t, eave-.18, shoulder, cz+side*(t-.08))
            skin('z', cz-t+.16, cz+t-.16, eave-.18, shoulder, side*(t-.08))
        for l, r in _bond(-t, t, ceil(2*t/.28), False):
            self.member('plate', l, r, shoulder-.12, shoulder+.06, cz-t, cz+t)
        radius = t*.87
        ring = [(cos((i+.5)*pi/4), sin((i+.5)*pi/4)) for i in range(8)]

        def point(index, r, y):
            u, v = ring[index % 8]
            return (u*r, y, cz+v*r)

        def course(role, face, bottom, top, r0, r1, **params):
            self.mesh(role, hull([point(index, r-offset, y) for index in (face, face+1)
                                  for r, y in ((r0, bottom), (r1, top)) for offset in (0, .075)]),
                      face=face, **params)

        skirt = self.line('spire-profile') == SPIRES[1]
        profile = [(bell, radius*1.12), (bell+.72, radius*.65)] if skirt else [(bell, radius*1.12)]
        profile.append((self.h, .015))
        for face in range(8):
            course('plate', face, shoulder, shoulder+.25, radius, radius)
            course('plate', face, bell-.22, bell+.04, radius, radius*1.12)
            u, v = ring[face]
            self.member('post', u*radius-.09, u*radius+.09, shoulder, bell, cz+v*radius-.09, cz+v*radius+.09)
            for j in range(5):
                y = shoulder+.27+j*(bell-shoulder-.5)/5
                course('louvre', face, y, y+.095, radius, radius-.07)
            for segment, ((y0, r0), (y1, r1)) in enumerate(zip(profile, profile[1:])):
                n = ceil((y1-y0)/.28)
                for j in range(n):
                    lo, hi = j/n, (j+1)/n
                    # Keep the radial shell entirely on its own side of the axis at the tip.
                    ra, rb = r0+(r1-r0)*lo, r0+(r1-r0)*hi
                    self.mesh('spire', hull([point(i, r*k, y) for i in (face, face+1)
                                             for r, y in ((ra, y0+(y1-y0)*lo), (rb, y0+(y1-y0)*hi))
                                             for k in (1., .90)]), face=face, segment=segment)
        return self.document(dict(nave_bays=bays, doorway_width=DOOR, doorway_height=HEAD))


def build_document(request):
    return Chiloe(request).compose()


def rule_checks(document, form):
    design = Chiloe(document.request)
    porch = -design.d/2+2.42
    blocked = [p.id for p in document.placements if p.role == 'board'
               and abs(p.position[2]-porch) < .09
               and abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-8
               and p.position[1]-p.dimensions[1]/2 < .22+HEAD-1e-8]
    yield ('clear_portal', not blocked, 'The recessed nave entrance is clear.', 'Boards obstruct the entrance.', blocked)
    faces = {p.parameters['face'] for p in document.placements if p.role == 'louvre'}
    segments = {(p.parameters['face'], p.parameters['segment']) for p in document.placements if p.role == 'spire'}
    n = 2 if design.line('spire-profile') == SPIRES[1] else 1
    yield ('octagonal_crown', faces == set(range(8)) and segments == {(i, j) for i in range(8) for j in range(n)},
           'All eight louvred belfry faces have the chosen crown profile.', 'Belfry or crown faces are missing.', [])
