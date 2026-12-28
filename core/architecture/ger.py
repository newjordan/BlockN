"""Mongolian ger with a folding wall lattice, radial roof poles and a smoke crown."""
from math import asin, ceil, cos, pi, sin
import sys

import numpy as np
import trimesh

from .historic import Composer, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('ger', '1.0.0', 'Mongolian Felt Ger Architect')
PRODUCT = STYLE = 'mongolian-felt-ger'
SIZE = dict(width=(4.5, 8.), height=(2.8, 4.4), depth=(4.5, 8.))
VARIANTS = ('ivory-felt-vermilion', 'oat-felt-blue')
PROFILES = ('narrow-crown', 'wide-crown')
KINDS = dict(lattice='beam', jamb='column', lintel='beam', pole='beam',
             crown='beam', crown_post='column', wall_felt='wall', roof_felt='roof',
             belt='detail')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(wall_felt='wool-felt', roof_felt='wool-felt', belt='hemp-rope')
FORMS = {PRODUCT: form(PRODUCT, 'Felt-covered lattice dwelling with a timber smoke crown.',
                       (6., 3.4, 6.), VARIANTS, KINDS, lines={'crown': PROFILES}, size=SIZE,
                       ratios={'depth/width': (.8, 1.25)})}


class Ger(Composer):
    module = sys.modules[__name__]
    SIZE = (2.8, 8.)
    TIMBER_KINDS = frozenset({'beam', 'column'})

    def compose(self):
        w, h, d = (number(value, key, *SIZE[key])
                   for key, value in zip(SIZE, (self.w, self.h, self.d)))
        self.ratio(d/w, 'depth/width', .8, 1.25)
        a, b = w/2, d/2
        eave = min(2.35, h-.68, max(1.95, .62*h))
        head = eave-.18
        k = (.17 if verse(self.request)['crown'] == PROFILES[0] else .25) * self.vary('crown', .06)
        door = self.passage(.94)
        if door > 1.5 or (self.player and self.player.clearances().door_height > head):
            raise ValueError('ger player clearance exceeds the supported door; increase height for a taller door')
        jamb = .105
        gap = asin((door/2+jamb)/a)
        # Start at the right jamb, split each quadrant separately so the extrema
        # survive subdivision. Close only the roof and the upper wall at the door.
        breaks = (gap, pi/2, pi, 3*pi/2, 2*pi-gap)
        cuts = []
        for lo, hi in zip(breaks, breaks[1:]):
            count = ceil((hi-lo)*max(a,b)/(.48*self.vary('lattice-spacing', .07)))
            cuts.extend(lo+(hi-lo)*i/count for i in range(count))
        cuts.append(breaks[-1])
        bays = list(zip(cuts, cuts[1:]))
        roof_bays = bays + [(cuts[-1], 2*pi), (2*pi, cuts[0]+2*pi)]
        wood, felt, trim, belt = (((168,107,59,255),(233,221,191,255),(156,55,30,255),(124,77,51,255))
                                  if self.variant == VARIANTS[0] else
                                  ((115,79,49,255),(182,158,119,255),(44,92,132,255),(73,61,48,255)))
        self.PALETTE = dict.fromkeys(KINDS, wood)
        self.PALETTE.update(jamb=trim, lintel=trim, crown=trim, wall_felt=felt, roof_felt=felt, belt=belt)

        def point(t, y, scale):
            return (scale*a*sin(t), y, -scale*b*cos(t))

        def board(role, start, end, width, thick, **data):
            start, end = np.asarray(start), np.asarray(end)
            direction = end-start
            pose = trimesh.geometry.align_vectors((0,0,1), direction)
            pose[:3, 3] = (start+end)/2
            self.mesh(role, trimesh.creation.box(extents=(width, thick, np.linalg.norm(direction)),
                                                 transform=pose), **data)

        def strip(role, lo, hi, bottom, top, **data):
            # Two rings of vertices, each with an outer and inner edge.
            self.mesh(role, hull([point(t, y, r) for t in (lo, hi)
                                  for y, outer, inner in (bottom, top)
                                  for r in (outer, inner)]), **data)

        z = point(gap, 0, 1)[2]
        for sign in (-1, 1):
            x0, x1 = sorted((sign*door/2, sign*(door/2+jamb)))
            self.member('jamb', x0, x1, 0, head, z, z+.18, side=sign)
        self.member('lintel', -door/2-jamb, door/2+jamb, head, eave, z, z+.18)
        for i, (lo, hi) in enumerate(bays):
            strip('wall_felt', lo, hi, (0,1,.983), (eave,1,.983), bay=i)
            for row in range(3):
                bottom = .035 + (eave-.09)*row/3
                top = .035 + (eave-.09)*(row+1)/3
                for x, y, offset in ((lo,hi,.959), (hi,lo,.945)):
                    board('lattice', point(x,bottom,offset), point(y,top,offset), .042,.028,
                          bay=i, row=row)
            for y in (.35,.72):
                strip('belt', lo, hi, (eave*y,1,.998), (eave*y+.036,1,.998), bay=i)

        # The door header closes the hoop above the opening. The crown is
        # assembled from short ring timbers and remains open to the sky.
        for i, (lo, hi) in enumerate(roof_bays):
            if i >= len(bays):
                strip("wall_felt", lo, hi, (head,1,.983), (eave,1,.983), bay=i)
            strip('belt', lo, hi, (eave-.039,1,.995), (eave-.008,1,.995), bay=i)
            strip('roof_felt', lo, hi, (eave,1,.974), (h,k,k-.012), bay=i)
            strip('crown', lo, hi, (h-.19,k,k-.053), (h,k,k-.053), bay=i)
            board('pole', point(lo,eave-.055,.953), point(lo,h-.125,k-.013), .07,.07, bay=i)
        for sign in (-1, 1):
            x = sign*(k-.026)*a*cos((cuts[1]-cuts[0])/2)
            self.member('crown_post', x-.055,x+.055,0,h-.18,-.055,.055, side=sign)
        return self.document(dict(wall_bays=len(bays), roof_bays=len(roof_bays),
                                  eave_height=eave, door_width=door, door_height=head,
                                  crown_scale=k))


def build_document(request):
    return Ger(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    def members(doc):
        return {p.id: p for p in doc.placements}
    expected, actual = members(build_document(document.request)), members(document)
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('ger_lattice_and_crown', not bad, 'Lattice, tension belts, poles and open crown are in place.',
           'A member is missing, displaced or blocks a designed opening.', bad)
