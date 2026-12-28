"""A Hebridean Iron Age wheelhouse, with an interpretive timber-and-thatch roof."""
from collections import Counter
from functools import cached_property
from math import asin, ceil, hypot, pi, tau
import sys

from .historic import Composer, _bond, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('wheelhouse', '1.0.0', 'Hebridean Wheelhouse Architect')
PRODUCT = STYLE = 'hebridean-radial-wheelhouse'
SIZE = dict(width=(8., 13.), depth=(8., 13.), height=(4., 6.3))
VARIANTS = ('grey-stone-and-golden-thatch', 'russet-stone-and-weathered-thatch')
PLANS = ('aisled', 'wall-linked')
KINDS = dict(wall='wall', lintel='beam', pier='wall', ring='beam', rafter='beam', thatch='roof')
DEFAULT_SUBSTANCE = 'sandstone'
SUBSTANCES = dict(ring='oak', rafter='oak', thatch='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'Stone roundhouse with a radial pier plan and a conical thatched roof.',
                      (10., 5.2, 10.), VARIANTS, KINDS, size=SIZE, lines={'plan': PLANS})}
DOOR, HEAD, FRONT = .94, 1.72, -pi/2
THROAT, LAYER = .19, .18


class Wheelhouse(Composer):
    module = sys.modules[__name__]
    SIZE = (4., 13.)

    @cached_property
    def layout(self):
        for name, value in (('width', self.w), ('depth', self.d), ('height', self.h)):
            number(value, name, *SIZE[name])
        r = min(self.w, self.d)/2
        wall = r-.22
        eave = 2.12*self.vary('stone-wall-datum', .045)
        count = max(6, ceil(tau*(wall-.64)/2.9))
        aisle = .62 if verse(self.request)['plan'] == PLANS[0] else 0.
        return r, wall, eave, count, aisle

    def piece(self, role, ri, ro, a, b, low, high, rise=0., *, bed_rise=None, **tags):
        r = self.layout[0]
        segments = max(2, ceil((b-a)/.08))
        mesh = sector_mesh(0, 0, ri, ro, a, b, low, high, segments=segments)
        # Each pair in a sector is outer/inner; lift the inner nosing of a roof piece.
        mid = len(mesh.vertices)//2
        mesh.vertices[1:mid:2, 1] += rise if bed_rise is None else bed_rise
        mesh.vertices[mid+1::2, 1] += rise
        mesh.apply_scale((self.w/(2*r), 1., self.d/(2*r)))
        self.mesh(role, mesh, **tags)

    def roof_y(self, radius):
        r, _, eave, _, _ = self.layout
        return eave + (self.h-LAYER-eave)*(r-radius)/(r-THROAT)

    @cached_property
    def pier_top(self):
        return self.roof_y(.47*self.layout[0])-.22

    @cached_property
    def roof_courses(self):
        r, _, eave, _, _ = self.layout
        courses = ceil(hypot(r-THROAT, self.h-eave)/.33)
        return tuple(r - (r-THROAT)*i/courses for i in range(courses)) + (THROAT,)

    @staticmethod
    def bundle_count(radius):
        return max(8, 4*ceil(tau*radius/(4*.58)))

    def compose(self):
        r, wall, eave, count, aisle = self.layout
        inner = wall-.64
        door = asin(DOOR*r/(self.w*inner))
        light = self.variant == VARIANTS[0]
        stone = (133, 137, 130, 255) if light else (131, 102, 83, 255)
        self.PALETTE = dict(wall=stone, pier=stone, lintel=stone,
                            ring=(90, 63, 43, 255), rafter=(90, 63, 43, 255),
                            thatch=(168, 135, 82, 255) if light else (105, 100, 82, 255))
        rows = ceil(HEAD/.24)
        cuts = [HEAD*j/rows for j in range(rows+1)] + [HEAD+.22, eave]
        for row, (low, high) in enumerate(zip(cuts, cuts[1:])):
            half = door if row < rows else door+.027 if row == rows else 0.
            a, b = FRONT+half, FRONT+tau-half
            for u, v in _bond(a, b, ceil((b-a)*wall/.72), row % 2):
                self.piece('wall', inner, wall, u, v, low, high, course=row)
            if row == rows:
                self.piece('lintel', inner, wall, FRONT-half, FRONT+half, low, high)

        # Leave one spoke-free sector centered on the entry. Pier tips bear the inner roof ring.
        tip = .47*r
        roof_y = self.roof_y
        pier_top = self.pier_top
        pier_rows = ceil(pier_top/.25)
        outer_top = roof_y(inner-aisle)-.22
        rise = pier_top-outer_top
        for bay in range(count):
            a = FRONT + (bay+.5)*tau/count
            half = .19/tip
            for row in range(pier_rows):
                u, v = row/pier_rows, (row+1)/pier_rows
                ri, ro = tip-.09, inner-aisle
                joint = ri + (ro-ri)*(.4 if row % 2 else .6)
                for unit, (left, right) in enumerate(((ri, joint), (joint, ro))):
                    outer = outer_top + rise*(ro-right)/(ro-ri)
                    delta = rise*(right-left)/(ro-ri)
                    self.piece('pier', left, right, a-half, a+half, outer*u, outer*v,
                               delta*v, bed_rise=delta*u, bay=bay, course=row, unit_index=unit)

        for i in range(4*count):
            a = FRONT + tau*i/(4*count)
            b = a + tau/(4*count)
            self.piece('ring', tip-.09, tip+.09, a, b, pier_top, roof_y(tip)-.09, segment=i)
            self.piece('ring', THROAT, THROAT+.10, a, b,
                       roof_y(THROAT+.10)-.18, roof_y(THROAT+.10)-.09,
                       roof_y(THROAT)-roof_y(THROAT+.10), segment=i, crown=True)
            half = .065/r
            for j, (ri, ro) in enumerate(((THROAT, tip), (tip, r))):
                y = roof_y(ro)
                self.piece('rafter', ri, ro, a-half, a+half, y-.09, y,
                           roof_y(ri)-y, spoke=i, span=j)

        radii = self.roof_courses
        for row, (ro, ri) in enumerate(zip(radii, radii[1:])):
            n = self.bundle_count(ro)
            # Break bond, with a small radial lap under the next course.
            lap = .035 if ri > THROAT else 0.
            ri -= lap
            start = tau/(2*n) if row % 2 else 0.
            y = roof_y(ro)
            for j in range(n):
                a, b = (start+tau*k/n for k in (j, j+1))
                self.piece('thatch', ri, ro, a, b, y, y+LAYER,
                           roof_y(ri+lap)-y, course=row, bundle=j)
        return self.document({'plan': verse(self.request)['plan'], 'aisle_clearance_min': aisle,
                              'radial_bays': count, 'entrance': [DOOR, HEAD], 'thatch_courses': len(radii)-1})


def build_document(request):
    return Wheelhouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    house = Wheelhouse(document.request)
    r, wall, _, count, _ = house.layout
    expected = Counter((row, j) for row, ro in enumerate(house.roof_courses[:-1])
                       for j in range(house.bundle_count(ro)))
    actual = Counter((p.parameters.get('course'), p.parameters.get('bundle'))
                     for p in document.placements if p.role == 'thatch')
    yield ('complete_thatch', expected == actual, 'Every thatch course closes around the smoke opening.',
           'A thatch bundle is missing or duplicated.', [])
    actual = Counter((p.parameters.get('bay'), p.parameters.get('course'), p.parameters.get('unit_index'))
                     for p in document.placements if p.role == 'pier')
    rows = ceil(house.pier_top/.25)
    expected = Counter((i, row, unit) for i in range(count) for row in range(rows) for unit in range(2))
    yield ('radial_bond', actual == expected,
           'Each radial pier is fully coursed.', 'A radial pier is incomplete.', [])
    blocked = [p.id for p in document.placements if p.role in ('wall', 'pier', 'lintel')
               and p.position[1]-p.dimensions[1]/2 < HEAD-1e-7
               and abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-7
               and p.position[2]-p.dimensions[2]/2 < -(wall-.83)*house.d/(2*r)]
    yield ('clear_passage', not blocked, 'The entry through the outer wall is clear.',
           'A stone obstructs the entry.', blocked)
