"""Shaker-inspired round barn: a stone ring and radial timber framing."""
import math
import sys
from collections import Counter

import numpy as np
import trimesh

from .historic import Composer, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('roundbarn', '1.0.0', 'Shaker Round Stone Barn Architect')
PRODUCT = STYLE = 'shaker-round-stone-barn'
SIZE = {'width': (16, 32), 'height': (8, 15), 'depth': (16, 32)}
VARIANTS = ('grey-limestone-and-cedar', 'warm-sandstone-and-red-trim')
KINDS = dict(foundation='foundation', stone='wall', lintel='beam', door_jamb='column',
             window='window', post='column', plate='beam', loft_joist='beam', loft_board='floor', loft_post='column',
             stall_rail='beam', principal='beam', shingle='roof', curb='beam', louver='window',
             vent_post='column', vent_roof='roof')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(stone='limestone', foundation='limestone', lintel='limestone',
                  window='window-glass', shingle='cedar', vent_roof='cedar')
FORMS = {PRODUCT: form(PRODUCT, 'A stone livestock ring around a central hay well, under a radial roof.',
                       (24, 11, 24), VARIANTS, KINDS, lines={}, size=SIZE)}

BASE = .18
DOOR_HEAD = 2.55
FRONT = -math.pi/2


class RoundBarn(Composer):
    module = sys.modules[__name__]
    SIZE = (8, 32)

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        radius = max(w, d)/2
        # Multiple of four keeps cardinal eave points exact and windows paired.
        bays = 4*math.ceil(math.tau*radius/(4*4.6))
        eave = h*(.60*self.vary('wall-to-roof', .055))
        well = max(1.25, radius*.16*self.vary('hay-well', .09))
        vent = max(.95, well*.73)
        return radius, bays, eave, well, vent

    def substance(self, role, kind):
        if self.variant == VARIANTS[1] and role in {'stone', 'foundation', 'lintel'}:
            return 'sandstone'
        return super().substance(role, kind)

    def compose(self):
        r, bays, eave, well, vent = self.layout()
        step = math.tau/bays
        wall = r-.48
        inner = wall-.48
        posts = inner-3.05
        upper = self.h-1.15
        self.PALETTE = dict(foundation=(103, 99, 92, 255), stone=(153, 151, 141, 255),
                            lintel=(172, 168, 155, 255), window=(92, 125, 132, 255),
                            shingle=(106, 93, 79, 255), vent_roof=(106, 93, 79, 255))
        self.PALETTE.update({role: (104, 80, 57, 255) for role in KINDS if role not in self.PALETTE})
        if self.variant == VARIANTS[1]:
            self.PALETTE.update(stone=(167, 137, 108, 255), lintel=(187, 155, 120, 255),
                                door_jamb=(130, 54, 43, 255), louver=(130, 54, 43, 255),
                                vent_post=(130, 54, 43, 255))

        def mesh(role, geometry, **tags):
            geometry.apply_scale((self.w/(2*r), 1, self.d/(2*r)))
            self.mesh(role, geometry, **tags)

        def disk(role, radius, low, high):
            solid = trimesh.creation.cylinder(radius, height=high-low, sections=64)
            solid.apply_transform(trimesh.transformations.rotation_matrix(math.pi/2, (1, 0, 0)))
            solid.apply_translation((0, (low+high)/2, 0))
            mesh(role, solid)

        def sector(role, a, b, ri, ro, low, high, slope=0, **tags):
            solid = sector_mesh(0, 0, ri, ro, a, b, low, high,
                                segments=max(1, math.ceil((b-a)/(math.tau/96))))
            if slope:
                v = solid.vertices.copy()
                v[:, 1] += slope*(ro-np.hypot(v[:, 0], v[:, 2]))
                solid.vertices = v
            mesh(role, solid, **tags)

        for i in range(4*bays):
            a, b = i*step/4, (i+1)*step/4
            sector('foundation', a, b, inner-.07, wall+.05, 0, BASE)
        course = 0
        # Insert aperture edges into the running bond rather than placing trim on a solid wall.
        door = math.asin(1.28/inner)
        window = .32/wall
        for band, (low, high) in enumerate(zip((BASE, 1.35, 2.07, DOOR_HEAD),
                                               (1.35, 2.07, DOOR_HEAD, eave))):
            beds = math.ceil((high-low)/(.44*self.vary('stone-bed', .09)))
            for bed in range(beds):
                y0, y1 = low+(high-low)*bed/beds, low+(high-low)*(bed+1)/beds
                for i in range(bays):
                    c = FRONT+i*step
                    a, b = c-step/2, c+step/2
                    cut = door if i == 0 and (band < 3 or bed == 0) else (
                        window if i != 0 and band == 1 else 0)
                    bearing = i == 0 and band == 3 and bed == 0
                    cut += .18/inner if bearing else 0
                    runs = ((a, c-cut), (c+cut, b)) if cut else ((a, b),)
                    for start, end in runs:
                        n = math.ceil((end-start)*wall/1.0)
                        if n <= 0:
                            continue
                        off = .5*(course % 2)
                        cuts = [start, *(start+(end-start)*(j+off)/n for j in range(n)
                                         if j+off > 0), end]
                        for u, v in zip(cuts, cuts[1:]):
                            sector('stone', u+.0004, v-.0004, inner, wall, y0, y1,
                                   unit='radial_ashlar', course=course)
                    if bearing:
                        sector('lintel', c-cut, c+cut, inner-.015, wall+.03, y0, y1)
                course += 1
        for side in (-1, 1):
            a, b = sorted((FRONT+side*door, FRONT+side*(door+.12/inner)))
            sector('door_jamb', a, b, inner-.035, wall+.035, BASE, DOOR_HEAD)

        slope = (upper-eave)/(r-vent)
        loft = 3.05
        # Intermediate bearing rings keep the loft joists within timber stock lengths.
        span_count = math.ceil((posts-well)/3.6)
        supports = [well+(posts-well)*i/span_count for i in range(span_count)]
        for i in range(bays):
            c = FRONT+i*step
            a, b = c-step/2, c+step/2
            angle = a
            if i:
                sector('window', c-window, c+window, wall-.24, wall-.20, 1.35, 2.07)
            # Inner posts frame the feeding ring; stall partitions stop short of the outer aisle.
            half = .105/posts
            sector('foundation', angle-2*half, angle+2*half, posts-.22, posts+.22, 0, BASE)
            sector('post', angle-half, angle+half, posts-.105, posts+.105, BASE,
                   eave+slope*(r-posts)-.40, bay=i)
            sector('plate', a, b, posts-.13, posts+.13, eave+slope*(r-posts)-.44,
                   eave+slope*(r-posts)-.28, slope)
            sector('plate', a, b, posts-.13, posts+.13, loft-.32, loft-.18)
            sector('plate', a, b, inner, wall, eave-.10, eave+.035)
            for y in (.57, 1.03):
                sector('stall_rail', angle-.038/posts, angle+.038/posts, posts, inner-1.17, y, y+.08)
            for ring in supports:
                sector('foundation', angle-.21/ring, angle+.21/ring, ring-.22, ring+.22, 0, BASE)
                sector('loft_post', angle-.10/ring, angle+.10/ring, ring-.10, ring+.10, BASE, loft-.27)
                sector('plate', a, b, ring-.095, ring+.095, loft-.27, loft-.16)
            for j in range(4):
                f = a+j*step/4
                edges = [*supports, posts, inner+.12]
                for start, end in zip(edges, edges[1:]):
                    sector('loft_joist', f-.045/inner, f+.045/inner, start, end, loft-.18, loft)
                    sector('loft_board', f, f+step/4, start, end, loft, loft+.055)
            # Principals run from the wall plate to the vent curb, beneath the shingle plane.
            sector('principal', angle-.075/r, angle+.075/r, vent, wall+.06,
                   eave+slope*(r-wall-.06)-.30, eave+slope*(r-wall-.06), slope, bay=i)

        courses = math.ceil((r-vent)/.52)
        for course in range(courses):
            ri = r-(course+1)*(r-vent)/courses
            ro = r-course*(r-vent)/courses
            count = 4*math.ceil(math.tau*ro/(4*.94))
            for j in range(count):
                # Keep the outer drip edge on all four cardinal points.
                a = math.tau*(j+.5*(course % 2))/count
                roof = eave+slope*(r-ro)
                sector('shingle', a, a+math.tau/count, max(vent, ri-.035), ro, roof, roof+.055, slope,
                       course=course, tile=j)

        for i in range(12):
            a, b = i*math.tau/12, (i+1)*math.tau/12
            sector('curb', a, b, vent-.18, vent+.035, upper-.23, upper+.12)
            sector('vent_post', a-.055, a+.055, vent-.14, vent+.035, upper+.12, self.h-.30)
            for j in range(4):
                y = upper+.19+j*.145
                sector('louver', a+.055, b-.055, vent-.11, vent, y, y+.057)
            sector('vent_roof', a, b, .17, vent+.16, self.h-.33, self.h-.27,
                   .27/(vent-.01))
        disk('vent_roof', .18, self.h-.065, self.h)
        return self.document({'radial_bays': bays, 'shingle_courses': courses,
                              'hay_well_radius': well, 'eave_height': eave})


def build_document(request):
    return RoundBarn(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    r, bays, _, _, _ = RoundBarn(document.request).layout()
    frames = [p for p in document.placements if p.role in {'post', 'principal'}]
    actual = Counter((p.role, p.parameters.get('bay')) for p in frames)
    expected = Counter((role, i) for role in ('post', 'principal') for i in range(bays))
    yield ('radial_frames', actual == expected, 'Each radial bay has a post and principal.',
           'A radial post or principal is missing or duplicated.', [p.id for p in frames])

    sx, sz = document.request.width/(2*r), document.request.depth/(2*r)
    blockers = [p.id for p in document.placements
                if p.position[1]-p.dimensions[1]/2 < DOOR_HEAD-1e-6
                and p.position[1]+p.dimensions[1]/2 > BASE+1e-6
                and abs(p.position[0]) < p.dimensions[0]/2+1.19*sx
                and p.position[2]-p.dimensions[2]/2 < -(r-.99)*sz
                and p.position[2]+p.dimensions[2]/2 > -(r-.37)*sz]
    yield ('stock_entry', not blockers, 'The stock entry clears the masonry ring.',
           'A member obstructs the stock entry.', blockers)
