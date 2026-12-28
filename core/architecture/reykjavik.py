"""Reykjavík timber townhouse with folded corrugated iron skins."""
from itertools import pairwise
from math import ceil
import sys

import numpy as np

from ..architectural_geometry import extrude_profile
from .historic import oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('reykjavik', '1.0.0', 'Reykjavík Corrugated House Architect')
PRODUCT = STYLE = 'reykjavik-corrugated-house'
SIZE = dict(width=(6.5, 16), height=(6.8, 10), depth=(5.5, 10))
VARIANTS = ('oxide-red-and-cream', 'sea-green-and-charcoal')
ROOFS = ('low-gable', 'steep-gable')
KINDS = dict(plinth='foundation', step='foundation', siding='wall', casing='beam',
             glass='window', roofing='roof', ridge='roof', frame='beam')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(plinth='basalt', step='basalt', siding='wrought-iron',
                  roofing='wrought-iron', ridge='wrought-iron', glass='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'Painted folded-iron skins over two floors of timber framing.',
                       (9, 7.8, 7), VARIANTS, KINDS, size=SIZE, lines={'roof': ROOFS})}
BASE, DOOR, HEAD, PITCH = .28, 1.05, 2.44, .12


def folded_sheet(a, b, origin, bottom, top, place):
    """Clip a continuous corrugation at the cut edges, not by stretching its pitch."""
    step = PITCH/4
    start = int(np.floor((a-origin)/step))
    end = int(np.ceil((b-origin)/step))
    stations = [a, *(u for i in range(start, end+1)
                    if a+1e-7 < (u := origin+i*step) < b-1e-7), b]
    wave = (0, .010, .020, .010, 0)

    def rise(u):
        return float(np.interp(((u-origin)/step) % 4, range(5), wave))

    edge = [(u, rise(u)) for u in stations]
    mesh = extrude_profile([(u, v-.004) for u, v in edge] + edge[::-1], 1)
    vertices = []
    for u, v, t in mesh.vertices:
        lo = bottom(u)
        y = lo + (top(u)-lo)*(t+.5)
        vertices.append(place(u, v, y))
    mesh.vertices = vertices
    if mesh.volume < 0:
        mesh.invert()
    return mesh


class Townhouse(Poem):
    module = sys.modules[__name__]
    SIZE = (5.5, 16)

    def layout(self):
        x, z = self.w/2-.22, self.d/2-.18
        pitch_limit = (self.h-.055-5.0)/x
        slope = min(.67, pitch_limit)*self.vary('pitch', .04)
        slope *= .69 if self.line('roof') == ROOFS[0] else .95
        eave = self.h-.055-x*slope
        bays = max(3, 2*ceil((2*x/2.75-1)/2)+1)
        centers = tuple(2*x*i/bays for i in range(-(bays//2), bays//2+1))
        return x, z, eave, slope, centers

    def compose(self):
        x, z, eave, slope, centers = self.layout()
        green = self.variant == VARIANTS[1]
        wall = (66, 124, 113) if green else (148, 63, 48)
        roof = (64, 69, 75, 255) if green else (87, 97, 109, 255)
        trim = (212, 217, 197, 255) if green else (236, 225, 198, 255)
        self.PALETTE = dict(plinth=(83, 86, 91, 255), step=(104, 104, 104, 255),
                            roofing=roof, ridge=roof, casing=trim, frame=(123, 99, 74, 255),
                            glass=(52, 80, 97, 255))
        self.slab('plinth', -x, x, -z, z, 0, BASE, module=1.05)

        def elevation(name, half, cross, outward, axis, openings, gable=False):
            def place(u, relief, y):
                v = cross+outward*relief
                return (u, y, v) if axis == 'x' else (v, y, u)

            def box(role, a, b, lo, hi, inner, outer):
                p, q = place(a, inner, lo), place(b, outer, hi)
                self.member(role, *(v for i in range(3) for v in sorted((p[i], q[i]))))

            def skin(a, b, bottom, top):
                # Sheet breaks occur at troughs; openings cut the same field independently.
                seams = [a, *(-half+i*.72 for i in range(1, ceil(2*half/.72))
                              if a+1e-6 < -half+i*.72 < b-1e-6), b]
                for left, right in pairwise(seams):
                    tint = self.pick(f'{name}:{int((left+half+1e-7)/.72)}', (0, -4, 3, -2))
                    self.PALETTE['siding'] = tuple(c+tint for c in wall)+(255,)
                    courses = ceil(max(top(left)-bottom, top(right)-bottom)/2.6)
                    for j in range(courses):
                        def level(u, i):
                            return bottom+(top(u)-bottom)*i/courses

                        self.mesh('siding', folded_sheet(left, right, -half,
                                  lambda u: level(u, j), lambda u: level(u, j+1), place),
                                  elevation=name, pitch=PITCH)

            marks = sorted({BASE, eave, *(y for _, _, lo, hi, _ in openings for y in (lo, hi))})
            for lo, hi in pairwise(marks):
                cuts = sorted((a,b) for a,b,low,high,_ in openings if low <= lo and hi <= high)
                for a,b in zip([-half, *(b for _,b in cuts)], [*(a for a,_ in cuts), half]):
                    skin(a, b, lo, lambda u: hi)
            if gable:
                for a,b in ((-half, 0), (0, half)):
                    skin(a, b, eave-.008, lambda u: eave+(x-abs(u))*slope)
            for a,b,lo,hi,door in openings:
                for l,r in ((a-.087,a), (b,b+.087)):
                    box('casing', l, r, lo, hi+.087, -.08, .065)
                box('casing', a, b, hi, hi+.087, -.08, .065)
                if not door:
                    box('casing', a-.10, b+.10, lo-.07, lo, -.08, .09)
                    box('glass', a, b, lo, hi, -.028, -.014)
                    m = (a+b)/2
                    box('casing', m-.022, m+.022, lo, hi, -.035, .035)
                    m = lo+.64*(hi-lo)
                    box('casing', a, b, m-.022, m+.022, -.035, .035)
            for at in sorted({-half+.13, half-.13,
                              *((b+c)/2 for b,c in pairwise(sorted({(a+b)/2 for a,b,_,_,_ in openings})))}):
                box('frame', at-.06, at+.06, BASE, eave, -.245, -.08)
            for edge in (-half, half):
                box('casing', edge-.048, edge+.048, BASE, eave, -.10, .049)

        def light(c, y):
            return c-.45, c+.45, y, y+1.07, False

        for sign in (-1, 1):
            front = sign == -1
            openings = [light(c, 3.49) for c in centers]
            openings += [light(c, 1.05) for c in centers if not front or c != 0]
            if front:
                openings += [(-DOOR/2, DOOR/2, BASE, HEAD, True)]
                self.member('step', -.69, .69, 0, .14, -z-.55, -z)
                self.member('step', -.65, .65, .14, BASE, -z-.28, -z)
            elevation('front' if front else 'back', x, sign*z, sign, 'x', openings, True)
            side_centers = (-z*.49, z*.49)
            elevation('side-left' if front else 'side-right', z-.04, sign*x, sign, 'z',
                      [light(c, y) for c in side_centers for y in (1.05, 3.49)])
            edge = self.d/2
            seams = [-edge, *(-edge+i*.72 for i in range(1, ceil(self.d/.72))
                              if -edge+i*.72 < edge-.025), edge]
            for a,b in pairwise(seams):
                run = self.w/2-.022
                courses = ceil(run/2.45)
                for j in range(courses):
                    lo, hi = .022+j*run/courses, .022+(j+1)*run/courses
                    lap = .08 if j < courses-1 else 0
                    self.mesh('roofing', folded_sheet(a, b, -edge, lambda u: lo, lambda u: hi+lap,
                              lambda u,v,t: (sign*t, eave+(x-t)*slope+v-.004*j, u)),
                              slope_side=sign, course=j)
            for i in range(ceil(2*z/.85)+1):
                u = -z+2*z*i/ceil(2*z/.85)
                ya, yb = self.h-.09, eave-.035
                self.mesh('frame', oriented_profile(
                    [(0,ya-.14), (sign*x,yb-.14), (sign*x,yb), (0,ya)], .075, 'x', 0, u))
        # A folded ridge cover bridges the two downslope sheet runs.
        ridge_y = self.h-.055
        profile = [(-.15,ridge_y-.15*slope+.012), (0,ridge_y+.022),
                   (.15,ridge_y-.15*slope+.012), (.15,ridge_y-.15*slope+.032),
                   (0,self.h), (-.15,ridge_y-.15*slope+.032)]
        caps = ceil(self.d/2)
        for i in range(caps):
            length = self.d/caps
            self.mesh('ridge', oriented_profile(profile, length, 'x', 0, (i+.5)*length-self.d/2))
        return self.document(dict(facade_bays=len(centers), corrugation_pitch=PITCH,
                                  entrance_width=DOOR, entrance_height=HEAD-BASE))


def build_document(request):
    return Townhouse(request).compose()


random_controls = controls_for(sys.modules[__name__])


def rule_checks(document, form):
    house = Townhouse(document.request)
    _, z, _, _, _ = house.layout()
    bounds = ((-DOOR/2, DOOR/2), (BASE, HEAD), (-z-.06, -z+.10))
    blocked = [p.id for p in document.placements if all(
        min(c+d/2, hi)-max(c-d/2, lo) > 1e-6
        for c,d,(lo,hi) in zip(p.position, p.dimensions, bounds))]
    yield ('reykjavik_clear_entry', not blocked, 'Central entry remains open.',
           'A member obstructs the central entry.', blocked)
    sides = {p.parameters.get('slope_side') for p in document.placements if p.role == 'roofing'}
    ridge = [p for p in document.placements if p.role == 'ridge']
    yield ('reykjavik_roof_skins', sides == {-1, 1} and len(ridge) == ceil(house.d/2),
           'Both sheet runs and their folded ridge cover are present.',
           'A roof sheet run or its ridge cover is missing.', [])
