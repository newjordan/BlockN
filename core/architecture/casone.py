"""Po Delta casone: a low reed-walled room dominated by a steep reed hip."""
from math import ceil, hypot
import sys

from .historic import extent, hull, oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('casone', '1.0.0', 'Po Delta Reed Casone Architect')
PRODUCT = STYLE = 'po-delta-reed-casone'
VARIANTS = ('gold-reed-and-red-brick', 'silver-reed-and-buff-brick')
HIPS = ('long-ridge', 'short-ridge')
KINDS = dict(plinth='foundation', floor='floor', post='column', plate='beam',
             lintel='beam', screen='wall', rafter='beam', ridge='beam', reed='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(plinth='fired-clay-brick', floor='earth-fill', screen='thatch', reed='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'Low reed walls and a high hipped roof on the Po Delta.',
                       (5., 6., 9.), VARIANTS, KINDS, lines={'hip': HIPS},
                       size=dict(width=(4., 6.), height=(5., 7.), depth=(7., 14.)),
                       ratios={'depth/width': (1.4, 2.6), 'height/width': (1., 1.55)})}
random_controls = controls_for(sys.modules[__name__])
DOOR, SILL, HEAD, EAVE = 1.10, .24, 2., 2.34


class Casone(Poem):
    module = sys.modules[__name__]
    SIZE = (4., 14.)

    def compose(self):
        silver = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (88, 64, 44, 255))
        self.PALETTE.update(plinth=(172, 147, 110, 255) if silver else (141, 75, 53, 255),
                            floor=(132, 108, 81, 255),
                            screen=(148, 140, 116, 255) if silver else (181, 147, 87, 255),
                            reed=(125, 123, 107, 255) if silver else (160, 126, 67, 255))
        a, b = self.w/2, self.d/2
        x, z = a-.42, b-.42
        cap = .08
        inset = a * (.97 if self.line('hip') == HIPS[0] else 1.28) * self.vary('hip-run', .045)
        ridge = b-inset
        corners = [(-a, -b), (a, -b), (a, b), (-a, b)]
        crest = [(-cap, -ridge), (cap, -ridge), (cap, ridge), (-cap, ridge)]
        self.slab('floor', -x, x, -z, z, 0, SILL, module=1.)
        for face in range(4):
            end = face % 2 == 0
            negative = face in (0, 3)
            u = (-1 if negative else 1)*(z if end else x)
            span = x if end else z
            roof_run = inset if end else a-cap
            bearing = EAVE + .42/roof_run*(self.h-EAVE) - .19

            def wall(role, l, r, low, high, thick):
                if end:
                    self.member(role, l, r, low, high, u-thick/2, u+thick/2, face=face)
                else:
                    self.member(role, u-thick/2, u+thick/2, low, high, l, r, face=face)

            def screen(l, r, low, high):
                # Narrow, bevel-edged bundles leave vertical seams in the reed infill.
                n = ceil((r-l)/.23)
                axis = 'x' if end else 'z'
                for i in range(n):
                    p, q = l+(r-l)*i/n, l+(r-l)*(i+1)/n
                    self.mesh('screen', oriented_profile(
                        [(p+.008, low), (q-.008, low), (q, low+min(.035, (high-low)/2)),
                         (q, high), (p, high), (p, low+min(.035, (high-low)/2))], .072, axis, 0, u), face=face)

            spans = [(-span, -DOOR/2), (DOOR/2, span)] if face == 0 else [(-span, span)]
            for l, r in spans:
                bays = ceil((r-l)/1.12)
                for i in range(bays):
                    p, q = l+(r-l)*i/bays, l+(r-l)*(i+1)/bays
                    bricks = ceil((q-p)/.28)
                    for course in range(3):
                        cuts = [p] + [p+(q-p)*(j+.5*(course%2))/bricks
                                      for j in range(1, bricks)] + [q]
                        for c, d in zip(cuts,cuts[1:]):
                            wall('plinth', c, d, SILL*course/3, SILL*(course+1)/3, .23)
                    screen(p, q, SILL, bearing-.09)
                    # Jambs sit outside the opening, not on its centreline.
                    wall('post', p, p+.10, SILL, bearing, .12)
                wall('post', r-.10, r, SILL, bearing, .12)
            if face == 0:
                wall('lintel', -DOOR/2, DOOR/2, SILL+HEAD, SILL+HEAD+.09, .14)
                if bearing-.09 > SILL+HEAD+.09:
                    screen(-DOOR/2, DOOR/2, SILL+HEAD+.09, bearing-.09)
            n = ceil(2*span/1.7)
            for i in range(n):
                wall('plate', -span+2*span*i/n, -span+2*span*(i+1)/n,
                     max(SILL+HEAD, bearing-.09), bearing+.04, .14)

            if face == 1:
                for i in range(1, n):
                    t = -span+2*span*i/n
                    self.member('plate', -x, x, bearing-.17, bearing-.06, t-.055, t+.055)

            j = (face+1)%4

            def point(s, t, drop):
                return (
                    (1-t)*((1-s)*corners[face][0]+s*corners[j][0])+t*((1-s)*crest[face][0]+s*crest[j][0]),
                    EAVE+t*(self.h-EAVE)-drop,
                    (1-t)*((1-s)*corners[face][1]+s*corners[j][1])+t*((1-s)*crest[face][1]+s*crest[j][1]))

            def strip(role, l, r, t0, t1, top, bottom, **tags):
                self.mesh(role, hull([point(s,t,d) for s in (l,r) for t in (t0,t1)
                                      for d in (top,bottom)]), face=face, **tags)

            length = self.w if end else self.d
            rafters = ceil(length/.85)
            for i in range(rafters+1):
                s = i/rafters
                ds = .075/length
                strip('rafter', max(0,s-ds), min(1,s+ds), 0, 1, .145, .27)
            courses = ceil(hypot(self.h-EAVE, inset if end else a-cap)/.39)
            for k in range(courses):
                t0, t1 = k/courses, (k+1)/courses
                top_width = 2*(cap if end else ridge)
                count = ceil(((1-t0)*length+t0*top_width)/1.1)
                cuts = [0.] + [(i-.5*(k%2))/count for i in range(1,count+(k%2))] + [1.]
                for l, r in zip(cuts,cuts[1:]):
                    strip('reed', l, r, t0, t1, 0, .16, course=k)
        self.slab('ridge', -cap, cap, -ridge, ridge, self.h-.23, self.h-.1, module=1.4)
        self.slab('reed', -cap, cap, -ridge, ridge, self.h-.16, self.h, module=1., course='cap')
        return self.document(dict(doorway=[DOOR, HEAD], ridge_length=2*ridge))


def build_document(request):
    return Casone(request).compose()


def rule_checks(document, _form):
    frontage = [p for p in document.placements if p.parameters.get('face') == 0
                and p.role in ('post', 'plinth', 'screen', 'lintel', 'plate')]
    blocked = [p.id for p in frontage
               if abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-7
               and p.position[1]-p.dimensions[1]/2 < SILL+HEAD-1e-7]
    yield ('clear_entry', not blocked, 'Reed walls frame a clear entry.',
           'A front member blocks the fixed entry.', blocked)
    roof = [p for p in document.placements if p.role == 'reed']
    lo, hi = extent(roof)
    yield ('dominant_hip', {p.parameters.get('face') for p in roof} >= set(range(4))
           and hi[1]-lo[1] > EAVE, 'Four steep roof faces dominate the low walls.',
           'The roof lacks a hip face or is too shallow.', [])
