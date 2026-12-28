"""English Gothic octagonal chapter house with a central timber roof support."""
from collections import Counter
from functools import cached_property
import math
import sys

import numpy as np

from core.architectural_geometry import extrude_profile
from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('chapterhouse', '1.0.0', 'Gothic Chapter House Architect')
PRODUCT = STYLE = 'gothic-octagonal-chapter-house'
SIZE = {'width': (8, 14), 'height': (8, 13), 'depth': (8, 14)}
VARIANTS = ('limestone-and-slate', 'sandstone-and-clay')
KINDS = dict(paving='floor', ashlar='wall', voussoir='wall', sill='wall',
             buttress='wall', bench='floor', pier='column', cap='column',
             principal='beam', common='beam', plate='beam', tile='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Eight-sided Gothic chapter house with pointed lights, perimeter seating and a timber roof.',
                       (10, 10, 10), VARIANTS, KINDS, lines={}, size=SIZE)}


class ChapterHouse(Composer):
    module = sys.modules[__name__]
    SIZE = (8, 14)

    @cached_property
    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        k = math.sqrt(2)-1
        points = np.array([(1,-k),(1,k),(k,1),(-k,1),(-1,k),(-1,-k),(-k,-1),(k,-1)])
        points *= (self.w/2, self.d/2)
        eave = self.h - min(self.h*.39, min(self.w,self.d)*.29*self.vary('roof-rise', .14))
        return points, eave

    def opening(self, face):
        half = (.68 if face == 0 else .59)*self.vary('light-span', .12)
        return half, .16 if face == 0 else 1.05, 2.34 if face == 0 else 2.95

    def substance(self, role, kind):
        warm = self.variant == VARIANTS[1]
        if kind == 'beam':
            return 'oak'
        if role == 'tile':
            return 'clay-roof-tile' if warm else 'slate'
        return 'sandstone' if warm else 'limestone'

    def compose(self):
        points, eave = self.layout
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (180,134,98,255) if warm else (206,194,169,255))
        self.PALETTE.update(voussoir=(215,173,130,255) if warm else (226,216,192,255),
                            tile=(151,69,46,255) if warm else (62,77,91,255),
                            **dict.fromkeys(('principal','common','plate'), (106,70,42,255)))
        for i, a in enumerate(points):
            b = points[(i+1)%8]
            center = (a+b)/2
            length = float(np.linalg.norm(b-a))
            tangent = (b-a)/length
            wall_top = eave-.20

            def world(x, y, scale):
                xx, zz = (center+x*tangent)*scale
                return float(xx), y, float(zz)

            def block(role, x0, x1, y0, y1, inner=.82, outer=.90, **tags):
                self.mesh(role, hull([world(x,y,r) for x in (x0,x1) for y in (y0,y1)
                                     for r in (inner,outer)]), **tags)

            def bond(x0, x1, y0, y1, role='ashlar'):
                rows = math.ceil((y1-y0)/.32)
                for j in range(rows):
                    low, high = (y0+(y1-y0)*k/rows for k in (j,j+1))
                    for lo,hi in _bond(x0,x1,math.ceil((x1-x0)/.63),j%2):
                        block(role,lo,hi,low,high)

            def cut(role, polygon, **tags):
                mesh = extrude_profile(polygon, .08)
                mesh.vertices = [world(x,y,.86+z) for x,y,z in mesh.vertices]
                if mesh.volume < 0:
                    mesh.invert()
                self.mesh(role, mesh, **tags)

            half, sill, spring = self.opening(i)
            ring = .19
            edge = half+ring
            bound = length/2
            bond(-bound,-edge,.16,wall_top)
            bond(edge,bound,.16,wall_top)
            if i:
                bond(-edge,edge,.16,sill-.13)
                block('sill',-edge,edge,sill-.13,sill,.79,.92)
                for lo,hi in ((-bound+.12,-.37),(.37,bound-.12)):
                    block('bench',lo,hi,.16,.40,.75,.82)
            bond(-edge,-half,sill,spring)
            bond(half,edge,sill,spring)
            offset = .65*half
            radius = half+offset
            head = spring+math.sqrt((radius+ring)**2-offset**2)+.12
            bond(-edge,edge,head,wall_top)
            for side in (-1,1):
                def arc(r, j):
                    angle = math.acos(offset/r)*j/5
                    return side*(r*math.cos(angle)-offset), spring+r*math.sin(angle)

                for j in range(5):
                    outer = [arc(radius+ring,k) for k in (j,j+.5,j+1)]
                    inner = [arc(radius,k) for k in (j+1,j+.5,j)]
                    cut('voussoir',outer+inner, face=i, side=side, stone=j)
                    cut('ashlar',outer+[(outer[-1][0],head),(outer[0][0],head)])

            # The corner buttress is formed by one half on each adjoining face.
            for lo,hi in ((-bound,-bound+.22),(bound-.22,bound)):
                for low,high,projection in ((.16,.72,.985),(.72,wall_top*.58,.967),
                                            (wall_top*.58,wall_top-.24,.942)):
                    rows = math.ceil((high-low)/.32)
                    for j in range(rows):
                        block('buttress',lo,hi,low+(high-low)*j/rows,
                              low+(high-low)*(j+1)/rows,.90,projection)

            rows = math.ceil(bound/.55)
            for j in range(rows):
                lo,hi = .90*j/rows,.90*(j+1)/rows
                for x,xx in _bond(-bound,bound,max(1,math.ceil(length*hi/.65)),j%2):
                    block('paving',x,xx,0,.16,lo,hi)
            for lo,hi in _bond(-bound,bound,math.ceil(length/3),False):
                self.mesh('plate', hull([world(x,y,r) for x in (lo,hi) for r in (.86,.90)
                                         for y in (wall_top,self.h+r*(eave-self.h)-.21)]))

            def roof(t, u, inset):
                x,z = t*(a+u*(b-a))
                return float(x), self.h+t*(eave-self.h)-inset, float(z)

            def rafter(role, u, first):
                self.mesh(role,hull([(x+q*tangent[0],y,z+q*tangent[1])
                                     for t in (first,.98) for yoff in (.065,.21)
                                     for x,y,z in (roof(t,u,yoff),) for q in (-.046,.046)]), face=i)

            rafter('principal',0,.025)
            commons = math.ceil(length/.66)
            for j in range(1,commons):
                rafter('common',j/commons,.025)
            rows = math.ceil((self.h-eave+np.linalg.norm(center))/.67)
            for j in range(rows):
                lo,hi = j/rows,(j+1)/rows
                for u,v in _bond(0,1,math.ceil(length*hi/.39),j%2):
                    self.mesh('tile',hull([roof(t,s,inset) for t in (lo,hi) for s in (u,v)
                                           for inset in (0,.065)]))

        rows = math.ceil((eave-.18)/.42)
        for j in range(rows):
            low,high = (.16+(eave-.18)*k/rows for k in (j,j+1))
            self.member('pier',-.24,.24,low,high,-.24,.24,'CYLINDER')
        self.member('cap',-.34,.34,eave-.02,eave+.18,-.34,.34,'CYLINDER')
        self.member('principal',-.15,.15,eave+.18,self.h-.21,-.15,.15,face='king-post')
        return self.document({'faces':8, 'roof_eave':eave})


def substances_for(form):
    return {'limestone','sandstone','oak','slate','clay-roof-tile'}


def build_document(request):
    return ChapterHouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    ribs = [p for p in document.placements if p.role == 'principal']
    expected = Counter([*range(8), 'king-post'])
    yield ('chapterhouse_roof_frame', Counter(p.parameters.get('face') for p in ribs) == expected,
           'Eight principal rafters meet above the central king post.',
           'A principal rafter or the king post is missing or repeated.', [p.id for p in ribs])
    stones = [p for p in document.placements if p.role == 'voussoir']
    expected = Counter((i,s,j) for i in range(8) for s in (-1,1) for j in range(5))
    yield ('chapterhouse_arches', Counter(tuple(p.parameters.get(k) for k in ('face','side','stone')) for p in stones) == expected,
           'Every light and the entrance have two complete cut-stone arch halves.',
           'An arch stone is missing or repeated.', [p.id for p in stones])
    architect = ChapterHouse(document.request)
    _, eave = architect.layout
    drums = [p for p in document.placements if p.role == 'pier']
    yield ('chapterhouse_central_pier', len(drums) == math.ceil((eave-.18)/.42),
           'The central roof support has its full stack of stone drums.',
           'A central pier drum is missing or repeated.', [p.id for p in drums])
    # Cardinal entry: an AABB probe, kept below springing and clear of the jambs.
    probe = ((architect.w*.43,1.12,0),(.32,.90,.30))
    blocked = [p.id for p in document.placements if all(
        abs(x-c) < r+d/2-1e-6 for x,c,r,d in zip(p.position,*probe,p.dimensions))]
    yield ('chapterhouse_entry', not blocked, 'The entrance is open at walking height.',
           'A member obstructs the entrance.', blocked)
