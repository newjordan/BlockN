"""Bermudian cottage with a stepped, limewashed limestone catchment roof."""
from math import ceil
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('bermuda', '1.0.0', 'Bermudian Stepped-Roof Cottage Architect')
PRODUCT = STYLE = 'bermudian-stepped-roof-cottage'
SIZE = dict(width=(6., 10.), height=(4.8, 7.), depth=(9., 18.))
VARIANTS = ('coral-and-teal', 'butter-and-green')
ENDS = ('hipped', 'gabled')
KINDS = dict(plinth='foundation', wall='wall', glass='window', shutter='trim',
             rafter='beam', step_stone='roof', ridge='roof')
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = dict(glass='window-glass', shutter='softwood', rafter='softwood')
FORMS = {PRODUCT: form(PRODUCT, 'Pastel masonry cottage with a limewashed stepped limestone roof.',
                       (7.4, 5.6, 12.), VARIANTS, KINDS, size=SIZE, lines={'roof-ends': ENDS})}
random_controls = controls_for(sys.modules[__name__])
DOOR, HEAD = 1.04, 2.12


class Bermuda(Poem):
    module = sys.modules[__name__]
    SIZE = (4.8, 18.)

    def compose(self):
        yellow = self.variant == VARIANTS[1]
        hipped = self.line('roof-ends') == 'hipped'
        self.PALETTE = dict(plinth=(190, 177, 157, 255),
                            wall=(235, 205, 131, 255) if yellow else (222, 146, 130, 255),
                            glass=(57, 83, 89, 255),
                            shutter=(46, 82, 57, 255) if yellow else (37, 103, 105, 255),
                            rafter=(109, 81, 59, 255), step_stone=(244, 240, 225, 255),
                            ridge=(250, 246, 232, 255))
        a, b = self.w/2, self.d/2
        x, z = a-.27, b-.27
        floor = .20
        eave = 2.94*self.vary('wall-plate', .05)
        bays = ceil(2*(z-.20)/(2.62*self.vary('bay-spacing', .07)))
        self.slab('plinth', -x, x, -z, z, 0, floor)

        def masonry(axis, l, r, low, high, cross, thickness=.25):
            n = ceil((high-low)/.23)
            for j in range(n):
                y0, y1 = low+(high-low)*j/n, low+(high-low)*(j+1)/n
                for u, v in _bond(l, r, ceil((r-l)/.65), bool(j%2)):
                    strip('wall', axis, u, v, y0, y1, cross, thickness)

        def strip(role, axis, u, v, y0, y1, cross, thickness):
            c0, c1 = cross-thickness/2, cross+thickness/2
            if axis == 'x':
                self.member(role, u, v, y0, y1, c0, c1)
            else:
                self.member(role, c0, c1, y0, y1, u, v)

        for side in (-1, 1):
            end = side*(z-.125)
            if side == -1:
                for l, r in ((-x, -DOOR/2), (DOOR/2, x)):
                    masonry('x', l, r, floor, floor+HEAD, end)
                masonry('x', -x, x, floor+HEAD, eave, end)
            else:
                masonry('x', -x, x, floor, eave, end)
            cross = side*(x-.125)
            for l, r in _bond(-z+.25, z-.25, bays, False):
                mid = (l+r)/2
                left, right = mid-.44, mid+.44
                masonry('z', l, r, floor, 1.08, cross)
                masonry('z', l, r, 2.16, eave, cross)
                for u, v in ((l, left), (right, r)):
                    masonry('z', u, v, 1.08, 2.16, cross)
                strip('glass', 'z', left, right, 1.08, 2.16, cross, .04)
                for u, v in ((left-.39, left), (right, right+.39)):
                    strip('shutter', 'z', u, v, 1.08, 2.16, side*x, .05)

        # Short overlapping limestone slates form courses, not one solid roof.
        # On a hip, each rise also retreats in Z to close both ends.
        cap = .13
        n = ceil((a-cap)/.38)
        run, rise = (a-cap)/n, (self.h-eave)/n
        for j in range(n):
            outer = a-j*run
            inner = outer-run-.055
            front = b-j*run if hipped else b
            rear = front-run-.055 if hipped else front
            y0, y1 = eave+j*rise-.05, eave+(j+1)*rise
            for l, r in ((-outer, -inner), (inner, outer)):
                for u, v in _bond(-front, front, ceil(2*front/.70), bool(j%2)):
                    self.member('step_stone', l, r, y0, y1, u, v, course=j, face='side')
            if hipped:
                for u, v in ((-front, -rear), (rear, front)):
                    for l, r in _bond(-inner, inner, ceil(2*inner/.70), bool(j%2)):
                        self.member('step_stone', l, r, y0, y1, u, v, course=j, face='hip')
            else:
                for side in (-1, 1):
                    masonry('x', -outer+run, outer-run, eave+j*rise, y1, side*(z-.125))
        ridge_end = b-(a-cap) if hipped else b
        self.slab('ridge', -cap, cap, -ridge_end, ridge_end, self.h-.10, self.h, module=.65)

        def timber(start, tip, axis):
            self.mesh('rafter', hull([(u+(k if axis=='x' else 0), y+t, v+(k if axis=='z' else 0))
                                      for u, y, v in (start, tip) for k in (-.055, .055)
                                      for t in (-.15, 0.)]))

        span = min(z-.15, ridge_end-.08)
        frames = ceil(2*span/.83)
        for i in range(frames+1):
            v = span*(2*i/frames-1)
            for side in (-1, 1):
                timber((side*a, eave-.045, v), (0., self.h-.085, v), 'z')
        if hipped:
            for side in (-1, 1):
                for u in (-a+.21, -a/2, 0., a/2, a-.21):
                    timber((u, eave-.045, side*(b-.06)), (0., self.h-.085, side*(ridge_end-.08)), 'x')
        return self.document(dict(bays=bays, roof_courses=n, door_width=DOOR, door_height=HEAD))


def build_document(request):
    return Bermuda(request).compose()


def rule_checks(document, form):
    design = Bermuda(document.request)
    crossing = [p.id for p in document.placements if p.role == 'wall'
                and p.position[2]-p.dimensions[2]/2 < -design.d/2+.53
                and abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-8
                and p.position[1]-p.dimensions[1]/2 < .20+HEAD-1e-8]
    yield ('open_entry', not crossing, 'The front door opening is clear.', 'Masonry blocks the entry.', crossing)
    courses = {}
    for p in document.placements:
        if p.role == 'step_stone':
            courses.setdefault(p.parameters['course'], []).append(p)
    ordered = sorted(courses)
    edges = [max(abs(p.position[0])+p.dimensions[0]/2 for p in courses[j]) for j in ordered]
    hips = design.line('roof-ends') == 'hipped'
    valid = len(edges) > 1 and all(a > b for a, b in zip(edges, edges[1:])) and all(
        any(p.parameters['face'] == 'hip' for p in row) == hips for row in courses.values())
    yield ('stepped_roof', valid, 'Roof courses retreat toward the ridge with the selected ends.',
           'The roof courses do not form the selected stepped profile.', [])
