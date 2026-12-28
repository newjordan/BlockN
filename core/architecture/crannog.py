"""Reconstruction-inspired Scottish loch dwelling on a timber pile platform."""
from math import acos, ceil, cos, hypot, pi, sin, sqrt, tau
import sys

import numpy as np
import trimesh

from .historic import Composer, hull, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('crannog', '1.0.0', 'Scottish Loch Crannog Architect')
PRODUCT = STYLE = 'scottish-loch-crannog'
SIZE = dict(width=(6., 9.), height=(5.8, 8.5), depth=(13., 22.))
PROFILES = ('low-deck', 'high-deck')
VARIANTS = ('silver-oak-and-reed', 'dark-oak-and-straw')
KINDS = dict(pile='column', joist='beam', brace='beam', decking='floor',
             upright='column', wattle='wall', header='beam', ring_beam='beam',
             rafter='beam', thatch='roof', bridge_board='floor', rail='beam')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(thatch='thatch', wattle='softwood')
FORMS = {PRODUCT: form(PRODUCT, 'Pile-built roundhouse approached by a timber causeway.',
                       (7.5, 7., 16.), VARIANTS, KINDS, size=SIZE, lines={'deck': PROFILES})}


def spans(a, b, pitch):
    n = ceil((b-a)/pitch)
    return [(a+(b-a)*i/n, a+(b-a)*(i+1)/n) for i in range(n)]


class Crannog(Composer):
    module = sys.modules[__name__]
    SIZE = (5.8, 22.)

    def compose(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        r, end = w/2, d/2
        cz = r-end
        floor = 1.25 if verse(self.request)['deck'] == PROFILES[0] else 1.95
        eave = max(floor+2.25, h-.73*r*self.vary('roof-rise', .08))
        wall, drip, crown = r-.57, r-.18, .11
        half = self.passage(1.20)/2
        if half > .92 or (self.player and self.player.clearances().door_height > 2.03):
            raise ValueError('crannog player clearance exceeds the supported doorway')
        dark = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (91, 64, 46, 255) if dark else (135, 128, 113, 255))
        self.PALETTE.update(thatch=(177, 144, 88, 255) if dark else (128, 110, 76, 255),
                            wattle=(137, 101, 64, 255) if dark else (158, 139, 104, 255))

        def stick(role, a, b, section, **tags):
            a, b = np.asarray(a), np.asarray(b)
            pose = trimesh.geometry.align_vectors((0, 0, 1), b-a)
            pose[:3, 3] = (a+b)/2
            self.mesh(role, trimesh.creation.box(extents=(*section, np.linalg.norm(b-a)), transform=pose), **tags)

        def pile(x, z, top, **tags):
            self.member('pile', x-.11, x+.11, 0, top, z-.11, z+.11, **tags)

        # Longitudinal joists bear on driven piles; transverse split-log decking
        # follows the circular edge in short strips with fitted outside ends.
        joists = 2*ceil(r/1.05)
        for i in range(joists+1):
            x = (i/joists-.5)*2*(r-.24)
            reach = sqrt((r-.12)**2-x*x)
            self.member('joist', x-.085, x+.085, floor-.35, floor-.13, cz-reach, cz+reach)
            bays = spans(cz-reach+.16, cz+reach-.16, 2.1)
            for z in [bays[0][0], *(b for _, b in bays)]:
                pile(x, z, floor-.35, deck='roundhouse')
        for a, b in spans(-r, 0., .28)+spans(0., r, .28):
            xa, xb = (sqrt(max(0., r*r-z*z)) for z in (a, b))
            # At a cardinal tip the section is triangular, not a zero-width box.
            outline = [(-xa, a), (xa, a), (xb, b), (-xb, b)]
            if max(xa, xb) < 3.8:
                self.mesh('decking', hull([(x, y, cz+z) for x, z in outline
                                          for y in (floor-.13, floor)]))
            else:
                for sign in (-1, 1):
                    self.mesh('decking', hull([(x, y, cz+z) for x, z in
                              [(0., a), (sign*xa, a), (sign*xb, b), (0., b)]
                              for y in (floor-.13, floor)]))

        # The causeway overlaps the curved deck only at its narrow throat.
        bridge_start = cz+r-.30
        path_half = half+.10
        pitch = 1.9*self.vary('causeway-bent-spacing', .09)
        bridge = spans(bridge_start, end, pitch)
        for sign in (-1, 1):
            pile(sign*(path_half-.09), bridge_start+.12, floor-.34, deck='causeway-throat')
        for i, (a, b) in enumerate(bridge):
            for sign in (-1, 1):
                x = sign*(path_half-.09)
                pile(x, b-.12, floor-.13, deck='causeway', bay=i)
                self.member('joist', x-.08, x+.08, floor-.34, floor-.13, a, b)
                self.member('rail', sign*(path_half+.04)-.055, sign*(path_half+.04)+.055,
                            floor, floor+.89, b-.16, b-.06)
                self.member('rail', sign*(path_half+.04)-.042, sign*(path_half+.04)+.042,
                            floor+.80, floor+.89, a, b)
            stick('brace', (-path_half+.09, .18, b-.12),
                  (path_half-.09, floor-.20, b-.12), (.095, .11), bay=i)
            for lo, hi in spans(a, b, .23):
                self.member('bridge_board', -path_half-.01, path_half+.01, floor-.13, floor, lo, hi)

        # The door breaks the wall bays; the eaves ring stays closed above it.
        gap = acos((half+.095)/wall)
        head = floor+2.04
        cuts = [0., gap, pi/2, pi-gap, pi, 1.5*pi, tau]
        bays = [s for a,b in zip(cuts, cuts[1:]) for s in spans(a,b,.50/wall)]
        for i, (a, b) in enumerate(bays):
            door = gap <= (a+b)/2 <= pi-gap
            if not door:
                self.weave(a, b, cz, wall, floor, eave-.15, i)
                x, z = (wall-.09)*cos(a), cz+(wall-.09)*sin(a)
                self.member('upright', x-.045, x+.045, floor, eave-.02, z-.045, z+.045, bay=i)
            else:
                self.weave(a, b, cz, wall, head, eave-.15, i)
            self.mesh('ring_beam', sector_mesh(0, cz, wall-.17, wall+.025, a, b, eave-.16, eave), bay=i)
        door_z = cz+wall*sin(gap)
        for sign in (-1, 1):
            self.member('upright', sign*(half+.065)-.065, sign*(half+.065)+.065,
                        floor, head, door_z-.09, door_z+.09)
        self.member('header', -half-.13, half+.13, head, head+.09, door_z-.09, door_z+.09)

        def point(t, radius, y):
            return radius*cos(t), y, cz+radius*sin(t)

        for i, (a, _) in enumerate(bays):
            stick('rafter', point(a, drip-.10, eave-.12), point(a, crown, h-.28), (.087, .13), bay=i)
        # Each narrowing ring gets its own bundle count, rather than tapering
        # all the bundles to needles near the apex.
        for row, (a, b) in enumerate(spans(0., 1., .68/hypot(drip-crown, h-eave))):
            def profile(t):
                return drip+(crown-drip)*t, eave+(h-eave)*t
            ra, ya = profile(max(0., a-.11/hypot(drip-crown, h-eave)))
            rb, yb = profile(b)
            n = max(8, 4*ceil(tau*ra/(4*.62)))
            for i in range(n):
                t = tau*(i+.5*(row%2))/n
                self.mesh('thatch', sector_mesh(0, cz, ra-.085, ra, t, t+tau/n,
                                               ya, yb, rb-.085, rb), course=row, bundle=i)
        self.mesh('thatch', trimesh.creation.cylinder(radius=crown+.025, height=.17,
                   transform=trimesh.transformations.translation_matrix((0, h-.085, cz)) @
                   trimesh.transformations.rotation_matrix(pi/2, (1, 0, 0))), cap=True)
        return self.document(dict(deck_height=floor, half_passage=half, door_z=door_z,
                                  bridge_start=bridge_start, bridge_end=end, causeway_bays=len(bridge),
                                  wall_bays=len(bays), thatch_courses=row+1))

    def weave(self, a, b, cz, wall, sill, head, bay):
        # Model the wattle as bands of bundled rods; alternate the bulge at
        # each upright so the elevations read as woven rather than boarded.
        for row, (lo, hi) in enumerate(spans(sill, head, .13)):
            outer = wall if (row+bay) % 2 else wall-.016
            self.mesh('wattle', sector_mesh(0, cz, wall-.075, outer, a, b, lo, hi),
                      bay=bay, row=row)


def build_document(request):
    return Crannog(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    r = document.metadata['crannog_rules']
    floor, half = r['deck_height'], r['half_passage']
    lo, hi = (-half, floor+.015, r['door_z']-.12), (half, floor+2.03, r['bridge_end'])
    blocked = [p.id for p in document.placements if all(
        c+s/2 > a+1e-6 and c-s/2 < b-1e-6
        for c,s,a,b in zip(p.position,p.dimensions,lo,hi))]
    yield ('clear_causeway', not blocked, 'The causeway leads through an unobstructed doorway.',
           'A member blocks the raised approach.', blocked)
    boards = sorted((p.position[2]-p.dimensions[2]/2, p.position[2]+p.dimensions[2]/2)
                    for p in document.placements if p.role == 'bridge_board'
                    and abs(p.position[1]+p.dimensions[1]/2-floor) < 1e-6
                    and p.dimensions[0]/2-abs(p.position[0]) >= half)
    continuous = (bool(boards) and abs(boards[0][0]-r['bridge_start']) < 1e-6
                  and abs(boards[-1][1]-hi[2]) < 1e-6 and
                  all(abs(b-c) < 1e-6 for (_,b),(c,_) in zip(boards, boards[1:])))
    yield ('continuous_causeway', continuous, 'Deck boards span the full causeway without gaps.',
           'A causeway board is missing, displaced or duplicated.', [])
