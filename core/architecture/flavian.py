"""Flavian bowl: stepped radial barrels behind a double order of arches."""
from math import cos, sin, pi, ceil
import sys

import numpy as np

import trimesh
from .schema import ArchitectInfo
from .sonnet import Poem, form, roll

ARCHITECT = ArchitectInfo('flavian', '1.0.0', 'Flavian Cavea')
PRODUCT = STYLE = 'flavian-arena'
BAYS, ROWS = 32, 16
HALF = pi/BAYS
KINDS = dict(band='wall', pier='wall', wedge='wall', key='wall', haunch='wall', cornice='wall',
             bench='floor', tread='stair', apron='floor', parapet='wall')
SIZE = dict(width=(74, 82), height=(11, 12), depth=(92, 102))
FORMS = {PRODUCT: form(PRODUCT, 'Elliptical stadium on ascending keyed vaults.',
                       (78, 11, 96), ('travertine', 'brick'), KINDS.keys() - {'band'}, size=SIZE,
                       lines={'order': ('plain', 'striped')})}


class Arena(Poem):
    module = sys.modules[__name__]
    SIZE = (11, 102)

    def substance(self, role, kind):
        if self.variant == 'brick' and role in ('pier', 'haunch'):
            return 'fired-clay-brick'
        return 'limestone'

    def compose(self):
        self.PALETTE = dict(wall=(192,164,128,255), wedge=(233,213,175,255),
                            band=(158,71,47,255), key=(158,71,47,255), bench=(222,201,164,255),
                            tread=(175,143,103,255), cornice=(243,224,189,255),
                            apron=(196,177,146,255))
        if self.variant == 'brick':
            self.PALETTE['wall'] = (165,88,59,255)
        for bay in range(BAYS):
            self.sector(bay)
        return self.document(dict(bays=BAYS, rows=ROWS, entrances=24))

    def sector(self, bay):
        # Homothetic chords: shared arrises even at the narrow arena mouths.
        a = 2*HALF*bay
        dx, dz = -sin(a)*sin(HALF)/cos(HALF), cos(a)*sin(HALF)/cos(HALF)

        def stone(role, outline, r, s, **tags):
            # Each cut is a convex quadrilateral. Chord/y/r is left handed.
            points = [(self.w/2*t*(cos(a)+x*dx), y, self.d/2*t*(sin(a)+x*dz))
                      for t in (r,s) for x,y in outline]
            faces = [(0,1,2),(0,2,3),(4,6,5),(4,7,6)]
            for i in range(4):
                j = (i+1)%4
                faces.extend([(j,i,i+4),(j,i+4,j+4)])
            if sum(x*v-y*u for (x,y),(u,v) in zip(outline,outline[1:]+outline[:1])) < 0:
                faces = [f[::-1] for f in faces]
            self.mesh(role, trimesh.Trimesh(points, faces, process=False), bay=bay, **tags)

        def block(role, r, s, bottom, top, u=-1, v=1, **tags):
            if abs(v-u)*s > .50:
                n = ceil(abs(v-u)*s/.50)
                for k in range(n):
                    block(role,r,s,bottom,top,u+(v-u)*k/n,u+(v-u)*(k+1)/n,**tags)
            elif top-bottom > 1.35:
                mid = (bottom+top)/2
                block(role,r,s,bottom,mid,u,v,**tags)
                block(role,r,s,mid,top,u,v,**tags)
            else:
                stone(role, [(u,bottom),(v,bottom),(v,top),(u,top)], r, s, **tags)

        def arch(row, r, s, base, spring, rise, top):
            lifts = ceil((spring-base)/1.3)
            for side in (-1, 1):
                for k in range(lifts):
                    lo = base+(spring-base)*k/lifts
                    block('pier', r, s, lo, lo+(spring-base)/lifts,
                          side*.56, side, row=row)
                block('haunch', r, s, spring, top, side*.72, side, row=row)
            for j in range(9):
                ends = [pi*k/9 for k in (j,j+1)]
                p, q = [(.72*cos(t), spring+rise*sin(t)) for t in ends]
                inner = [(.56*cos(t), spring+(rise-.29)*sin(t)) for t in ends[::-1]]
                role = 'key' if j == 4 else 'wedge'
                if row < 0 and self.line('order') == 'striped' and j%2:
                    role = 'band'
                stone(role, [p,q]+inner, r,s, row=row, joint=j)
                stone('haunch', [p,q,(q[0],top),(p[0],top)], r,s, row=row)

        aisle = bay%4 == 2
        if aisle:
            for i in range(20):
                block('tread', .36+.009*i, .36+.009*(i+1), 0, .18*(i+1), step=i)
        for row in range(ROWS):
            r = .54+.025*row
            y = 3.6+.36*row
            arch(row, r, r+.025, 0, y-1.6, 1.26, y-.16)
            if aisle:
                for j in range(2):
                    block('tread', r+.0125*j, r+.0125*(j+1), y-.16,
                          y+.18*(j+1), step=20+2*row+j)
            else:
                for j in range(4):
                    block('bench', r, r+.025, y-.16, y+.36, j/2-1, (j+1)/2-1, row=row)
        for level in range(2):
            base = level*4.68
            for r in (.94, .96, .98):
                arch(-1-level, r, r+.02, base, base+2.26, 1.94, base+4.42)
                block('cornice', r, r+.02, base+4.42, base+4.68)
        for r in (.94, .9625):
            block('apron', r, r+.0225, 9.36, 9.48)
        for j in range(3):
            block('parapet', .985, 1, 9.36, self.h-.24, 2*j/3-1, 2*(j+1)/3-1)
        block('cornice', .98, 1, self.h-.24, self.h)


def passages(c, triangles):
    """Test a continuous 1.9 m high strip along each ground-level entrance."""
    low = triangles[triangles[:,:,1].min(axis=1) < 1.9]
    x, _, z = (low / [c.w/2, 1, c.d/2]).transpose(2,0,1)
    for bay in range(BAYS):
        if bay%4 == 2:
            continue
        a = 2*HALF*bay
        along = x*cos(a)+z*sin(a)
        across = z*cos(a)-x*sin(a)
        if np.any((along.max(1)>.53) & (along.min(1)<1.01) &
                  (across.min(1)<.022) & (across.max(1)>-.022)):
            return False
    return True


def build_document(request):
    return Arena(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'fired-clay-brick'}


def rule_checks(document, form):
    expected = {p.id: p for p in Arena(document.request).compose().placements}
    actual = {p.id: p for p in document.placements}
    damaged = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('cavea', not damaged and len(actual)==len(document.placements),
           'Barrels and stairs intact.', 'Altered radial fabric.', damaged)
