"""Bosphorus yalı: timber waterfront residence with projecting window rooms."""
from math import ceil
import sys

from .historic import oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('yali', '1.0.0', 'Bosphorus Timber Yalı Architect')
PRODUCT = STYLE = 'bosphorus-timber-yali'
ORIELS = ('central-oriel', 'paired-oriels')
VARIANTS = ('oxblood-and-clay', 'ivory-and-grey-tile')
SIZE = dict(width=(10, 20), height=(7, 9), depth=(6, 9))
KINDS = dict(quay='foundation', floor='floor', board='wall', sash='window', trim='beam',
             bracket='beam', joist='beam', rafter='beam', tile='roof')
DEFAULT_SUBSTANCE = 'painted-timber'
SUBSTANCES = dict(quay='limestone', floor='softwood', sash='window-glass', tile='terracotta')
FORMS = {PRODUCT: form(PRODUCT, 'Timber waterfront house with bracketed upper window rooms.',
                       (13, 7.8, 8), VARIANTS, KINDS, lines={'oriels': ORIELS}, size=SIZE)}
random_controls = controls_for(sys.modules[__name__])
BASE, UPPER, JETTY, DOOR = .40, 3.40, .63, 1.16


class Yali(Poem):
    module = sys.modules[__name__]
    SIZE = (6, 20)

    def layout(self):
        x, z = self.w/2-.40, self.d/2-.98
        wings = max(2, ceil((x-1.23)/(2.45*self.vary('bay-spacing', .065))))
        step = (x-1.23)/wings
        edges = [-x+i*step for i in range(wings)] + [-1.23, 1.23] + [
            1.23+i*step for i in range(1, wings+1)]
        projected = {wings} if self.line('oriels') == ORIELS[0] else {1, 2*wings-1}
        return z, edges, projected

    def compose(self):
        z, edges, projected = self.layout()
        x = edges[-1]
        red = self.variant == VARIANTS[0]
        self.PALETTE = dict(board=(129, 47, 38, 255) if red else (219, 211, 184, 255),
                            trim=(237, 212, 170, 255) if red else (80, 107, 100, 255),
                            bracket=(78, 54, 42, 255), joist=(91, 63, 45, 255),
                            quay=(145, 139, 125, 255), sash=(52, 84, 95, 255),
                            rafter=(92, 67, 49, 255), floor=(145, 107, 77, 255),
                            tile=(171, 92, 63, 255) if red else (98, 104, 109, 255))
        a, b = self.w/2, self.d/2
        rise = min(self.h-5.83, b*.42*self.vary('hip-rise', .14))
        eave = self.h-rise
        roof_base = eave-.11
        self.ashlar('quay', (0, BASE/2, 0), (2*x, BASE, 2*z+.33))

        def face(axis, cross, sign, left, right, bottom, top, opening=None, **tags):
            def part(role, l, r, lo, hi, inset, thick):
                p, q = cross+sign*inset, cross+sign*(inset-thick)
                if axis == 'x':
                    self.member(role, l, r, lo, hi, p, q, **tags)
                else:
                    self.member(role, p, q, lo, hi, l, r, **tags)

            cuts = {bottom, top}
            if opening:
                l, r, low, head, glazed = opening
                cuts.update((low, head))
            levels = sorted(cuts)
            for lo, hi in zip(levels, levels[1:]):
                spans = ((left, l), (r, right)) if opening and lo >= low and hi <= head else ((left, right),)
                courses = ceil((hi-lo)/.194)
                for j in range(courses):
                    y = lo+(hi-lo)*j/courses
                    end = lo+(hi-lo)*(j+1)/courses
                    for p, q in spans:
                        part('board', p, q, y, end, .008*(j%2), .17)
            if opening:
                for p, q in ((l-.059, l), (r, r+.059)):
                    part('trim', p, q, low, head, .036, .12)
                part('trim', l-.059, r+.059, head, head+.068, .037, .12)
                if glazed:
                    part('sash', l, r, low, head, -.066, .025)
                    part('trim', l-.065, r+.065, low-.064, low, .055, .16)
                    for y in (low+(head-low)/2, head-.035):
                        part('trim', l, r, y-.018, y+.018, -.024, .06)
                    for u in (l+(r-l)/3, l+2*(r-l)/3):
                        part('trim', u-.022, u+.022, low, head, -.023, .062)

        for i, (left, right) in enumerate(zip(edges, edges[1:])):
            c = (left+right)/2
            jet = JETTY if i in projected else 0
            for side in (-1, 1):
                entry = side == -1 and abs(c) < 1e-6
                lower = (c-DOOR/2, c+DOOR/2, BASE, BASE+2.12, False) if entry else (
                    c-.43, c+.43, BASE+.87, BASE+2.22, True)
                face('x', side*z, side, left, right, BASE, UPPER, lower, bay=i, level=0, face=side)
                half = .65 if side == -1 and jet else .47
                face('x', side*z-(jet if side == -1 else 0), side, left, right, UPPER, roof_base,
                     (c-half, c+half, UPPER+.49, UPPER+1.94, True), bay=i, level=1, face=side)
            boards = ceil((right-left)/.22)
            for k in range(boards):
                p, q = (left+(right-left)*j/boards for j in (k, k+1))
                self.member('floor', p, q, UPPER-.085, UPPER, -z-jet, z, bay=i)
            if jet:
                for side, u in ((-1, left+.13), (1, right-.13)):
                    face('z', left if side < 0 else right, side, -z-JETTY, -z,
                         UPPER, roof_base, (-z-.45, -z-.18, UPPER+.49, UPPER+1.94, True),
                         bay=i, level=1, face='return')
                    self.member('joist', u-.069, u+.069, UPPER-.235, UPPER-.085, -z-JETTY, -z+.75, bay=i)
                    profile = [(-z-.02, UPPER-.94), (-z-.61, UPPER-.235),
                               (-z-.41, UPPER-.235), (-z+.11, UPPER-.76), (-z+.11, UPPER-.94)]
                    self.mesh('bracket', oriented_profile(profile, .14, 'z', 0, u), bay=i)
        for side in (-1, 1):
            count = ceil((2*z-.3)/2.55)
            for j in range(count):
                l, r = (-z+.16+(2*z-.32)*k/count for k in (j, j+1))
                c = (l+r)/2
                for level, bottom, top in ((0, BASE, UPPER), (1, UPPER, roof_base)):
                    face('z', side*x, side, l, r, bottom, top,
                         (c-.42, c+.42, bottom+.70, bottom+2.04, True), level=level, face='end')

        l, r = (-(a-b*.9), self.h, 0), (a-b*.9, self.h, 0)
        fl, fr, bl, br = (-a, eave, -b), (a, eave, -b), (-a, eave, b), (a, eave, b)
        for slope, corners in enumerate(((fl, fr, r, l), (br, bl, l, r), (bl, fl, l), (fr, br, r))):
            self.roof_plane('tile', corners, thickness=.072, course=.36, piece=.27,
                            rafter='rafter', spacing=.64, section=(.085, .15), slope=slope)
        return self.document(dict(waterfront_bays=len(edges)-1, projecting_bays=sorted(projected),
                                  projection=JETTY, entry=[DOOR, 2.12], roof_rise=rise))


def build_document(request):
    return Yali(request).compose()


def rule_checks(document, _form):
    z, edges, projected = Yali(document.request).layout()
    parts = document.placements
    front = [p for p in parts if p.role == 'sash'
             and p.parameters.get('face') == -1 and p.parameters.get('level') == 1]
    by_bay = {p.parameters.get('bay'): p for p in front}
    valid = len(front) == len(edges)-1 and set(by_bay) == set(range(len(edges)-1)) and all(
        abs(p.position[2]+z-.0785+(JETTY if i in projected else 0)) < 1e-6 for i, p in by_bay.items())
    yield ('oriel_projection', valid, 'Upper sashes follow the intended facade steps.',
           'The upper sash line does not match the oriel plan.', [p.id for p in front])
    for role in ('bracket', 'joist'):
        members = [p for p in parts if p.role == role]
        valid = len(members) == 2*len(projected) and all(
            sum(p.parameters.get('bay') == i for p in members) == 2 for i in projected)
        yield (f'oriel_{role}s', valid, 'Each oriel has a support pair.',
               'An oriel support pair is missing or duplicated.', [p.id for p in members])
    blockers = [p.id for p in parts if p.parameters.get('face') == -1 and p.role == 'board'
                and abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-6
                and p.position[1]-p.dimensions[1]/2 < BASE+2.12-1e-6]
    yield ('clear_entry', not blockers, 'The centered waterside threshold is clear.',
           'Cladding crosses the entry opening.', blockers)
    yield ('hip_roof', {p.parameters.get('slope') for p in parts if p.role == 'tile'} == set(range(4)),
           'The tiled hip has four slopes.', 'The tiled hip is incomplete.', [])
