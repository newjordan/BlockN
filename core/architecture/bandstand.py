"""Victorian park bandstand: an open octagonal iron frame and sheet-metal canopy."""
from collections import Counter
from functools import cached_property
from math import ceil, cos, pi, sin
import sys

import numpy as np

from .historic import hull
from .schema import ArchitectInfo
from .sonnet import Poem, form, roll

ARCHITECT = ArchitectInfo('bandstand', '1.0.0', 'Victorian Park Bandstand Architect')
PRODUCT = STYLE = 'victorian-octagonal-bandstand'
VARIANTS = ('park-green-and-verdigris', 'cream-and-brown-copper')
ACCESS = ('single-stair', 'opposed-stairs')
SIZE = dict(width=(6., 12.), height=(5., 9.), depth=(6., 12.))
KINDS = dict(pier='foundation', tread='stair', joist='beam', boards='floor', column='column',
             collar='column', frieze='beam', brace='beam', rail='beam', baluster='column',
             hip='beam', sheet='roof', seam='roof', finial='roof')
DEFAULT_SUBSTANCE = 'cast-iron'
SUBSTANCES = dict(pier='granite', tread='granite', joist='oak', boards='softwood', hip='oak',
                  sheet='copper-sheet', seam='copper-sheet')
FORMS = {PRODUCT: form(PRODUCT, 'Open-sided octagonal iron pavilion with a bell-profile copper roof.',
                       (8., 6., 8.), VARIANTS, KINDS, size=SIZE, ratios={'depth/width': (.85, 1.18)},
                       lines={'access': ACCESS})}
DECK, STAIR = .64, 1.36
INNER = .67


def xyz(p, y):
    return np.array((p[0], y, p[1]))


class Bandstand(Poem):
    module = sys.modules[__name__]
    SIZE = (5., 12.)

    @cached_property
    def corners(self):
        return np.array([((self.w/2)*cos(a)/cos(pi/8), (self.d/2)*sin(a)/cos(pi/8))
                         for a in (-5*pi/8+i*pi/4 for i in range(8))])

    @cached_property
    def entries(self):
        return (0, 4) if self.line('access') == ACCESS[1] else (0,)

    @cached_property
    def roof(self):
        # The shallow outer skirt steepens toward the peak.
        y = DECK+2.42*self.vary('iron-column-datum', .05)
        top = self.h-.37
        return ((1., y), (.72, y+.18), (.46, y+.18+(top-y-.18)*.27), (.047, top))

    def bar(self, role, p, q, width, **tags):
        vec = q-p
        up = np.array((0., 1., 0.)) if abs(vec[1]) < np.linalg.norm(vec)*.99 else np.array((1., 0., 0.))
        u = np.cross(vec, up)
        u *= width/(2*np.linalg.norm(u))
        v = np.cross(vec, u)
        v *= width/(2*np.linalg.norm(v))
        self.mesh(role, hull([t+i*u+j*v for t in (p, q) for i in (-1, 1) for j in (-1, 1)]), **tags)

    def prism(self, role, bottom, top, **tags):
        self.mesh(role, hull([*bottom, *top]), **tags)

    def compose(self):
        green = self.variant == VARIANTS[0]
        iron = (39, 76, 62, 255) if green else (217, 201, 161, 255)
        copper = (74, 126, 107) if green else (131, 77, 52)
        self.PALETTE = dict.fromkeys(KINDS, iron) | dict(
            pier=(121, 122, 113, 255), tread=(142, 142, 133, 255), joist=(94, 71, 49, 255),
            boards=(150, 118, 78, 255), hip=(89, 63, 44, 255), seam=tuple(c-15 for c in copper)+(255,))
        ring = self.corners*INNER
        deck_ring = self.corners*(INNER+.032)
        eave = self.roof[1][1]
        panels = 0
        self.member('pier', -.32, .32, 0., .47, -.32, .32)
        for i, a in enumerate(ring):
            x, z = a
            self.member('pier', x-.23, x+.23, 0, .48, z-.23, z+.23, corner=i)
            self.member('column', x-.066, x+.066, DECK, eave-.09, z-.066, z+.066, corner=i)
            for y, radius in ((DECK, .122), (DECK+.16, .085), (eave-.23, .098)):
                self.member('collar', x-radius, x+radius, y, y+.09, z-radius, z+radius, corner=i)

        for i, a in enumerate(ring):
            j = (i+1) % 8
            b = ring[j]
            edge = b-a
            length = np.linalg.norm(edge)
            unit = edge/length
            mid = (a+b)/2
            self.bar('joist', xyz(a, .47), xyz(b, .47), .19, face=i)
            self.bar('joist', xyz(a, .47), xyz(a*.045, .47), .19, face=i)
            # Fan of boards parallel to each edge, subdivided to stock lengths.
            n = ceil(np.linalg.norm(mid)/.20)
            for k in range(1, n+1):
                ra, rb = (k-1)/n, k/n
                p, q = deck_ring[i], deck_ring[j]
                splits = ceil(np.linalg.norm(q-p)*rb/2.1)
                for m in range(splits):
                    u, v = p+(q-p)*m/splits, p+(q-p)*(m+1)/splits
                    footprint = (u*ra, v*ra, v*rb, u*rb)
                    self.prism('boards', [xyz(t, DECK-.075) for t in footprint],
                               [xyz(t, DECK) for t in footprint], face=i, row=k)
            self.bar('frieze', xyz(a, eave-.09), xyz(b, eave-.09), .18, face=i)
            for p, sign in ((a, 1), (b, -1)):
                self.bar('brace', xyz(p, eave-.69), xyz(p+sign*.60*unit, eave-.12), .054, face=i)
            if i in self.entries:
                # Entry faces are the two parallel flats normal to Z.
                direction = 1 if mid[1] > 0 else -1
                edge_z = (deck_ring[i][1]+deck_ring[j][1])/2
                for k in range(4):
                    za, zb = sorted((edge_z+direction*(3-k)*.22, edge_z+direction*(4-k)*.22))
                    self.member('tread', -STAIR/2, STAIR/2, 0, DECK*(k+1)/4, za, zb, face=i, step=k)
                spans = [(0., (length-STAIR)/2), ((length+STAIR)/2, length)]
            else:
                spans = [(0., length)]
            for lo, hi in spans:
                for y in (DECK+.19, DECK+.96):
                    self.bar('rail', xyz(a+unit*lo, y), xyz(a+unit*hi, y), .056, face=i)
                count = ceil((hi-lo)/.145)
                for k in range(count):
                    p = a+unit*(lo+(hi-lo)*(k+.5)/count)
                    self.bar('baluster', xyz(p, DECK+.19), xyz(p, DECK+.96), .022, face=i)

            p, q = self.corners[i], self.corners[j]
            for band, ((ro, yo), (ri, yi)) in enumerate(zip(self.roof, self.roof[1:])):
                start_r = ro-.026 if band == 0 else ro
                start_y = yo+(yi-yo)*(ro-start_r)/(ro-ri)
                self.bar('hip', xyz(p*start_r, start_y-.105), xyz(p*ri, yi-.105), .105, face=i, band=band)
                count = ceil(np.linalg.norm(q-p)*ro/.52)
                panels += count
                for k in range(count):
                    u, v = p+(q-p)*k/count, p+(q-p)*(k+1)/count
                    surface = [xyz(u*ro, yo), xyz(v*ro, yo), xyz(v*ri, yi), xyz(u*ri, yi)]
                    shade = self.pick(f'copper:{i}:{band}:{k}', (-7, -3, 0, 4, 7))
                    self.PALETTE['sheet'] = tuple(c+shade for c in copper)+(255,)
                    self.prism('sheet', [t-(0, .037, 0) for t in surface], surface, face=i, band=band, panel=k)
                    # Ribs are set in from both ends so the canopy retains its exact eave envelope.
                    if k:
                        start = surface[0]*.985+surface[3]*.015
                        end = surface[3]*.985+surface[0]*.015
                        self.bar('seam', start, end, .018, face=i, band=band)
        r, top = self.roof[-1]
        self.mesh('finial', hull([xyz(p*r, top-.04) for p in self.corners]+[(0., self.h, 0.)]))
        return self.document({'access': self.line('access'), 'deck_height': DECK, 'stair_width': STAIR,
                              'canopy_panels': panels, 'column_datum': eave})


def build_document(request):
    return Bandstand(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    house = Bandstand(document.request)
    pieces = document.placements
    for role, key, expected in (
        ('column', ('corner',), Counter((i,) for i in range(8))),
        ('tread', ('face', 'step'), Counter((i, k) for i in house.entries for k in range(4))),
        ('sheet', ('face', 'band', 'panel'), Counter(
            (i, band, k) for i, p in enumerate(house.corners)
            for band, (radius, _) in enumerate(house.roof[:-1])
            for k in range(ceil(np.linalg.norm(house.corners[(i+1) % 8]-p)*radius/.52)))),
    ):
        actual = Counter(tuple(p.parameters.get(tag) for tag in key) for p in pieces if p.role == role)
        yield (f'complete_{role}', actual == expected, f'The layout has every required {role}.',
               f'A {role} is missing, duplicated, or on the wrong face.', [])
