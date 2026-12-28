"""Welsh bank limekiln: an open draw arch below a top-charged stone pot."""
from collections import Counter
from math import ceil, cos, hypot, pi, sin
import sys

from .clapper import horizontal_stone
from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('limekiln', '1.0.0', 'Welsh Bank Limekiln Architect')
PRODUCT = STYLE = 'welsh-bank-limekiln'
SIZE = dict(width=(4.4, 8.), height=(3.6, 7.), depth=(4., 7.))
VARIANTS = ('grey-limestone', 'rust-sandstone')
PROFILES = ('straight-pot', 'flared-pot')
KINDS = dict(hearth='floor', cheek='wall', jamb='wall', voussoir='wall',
             spandrel='wall', pot='wall', mantle='wall', coping='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Coursed bank kiln with a draw arch and open charging mouth.',
                       (5.8, 4.8, 5.2), VARIANTS, KINDS, size=SIZE,
                       lines={'pot': PROFILES}, reroll_precision=dict.fromkeys(SIZE, 2))}


class Limekiln(Composer):
    module = sys.modules[__name__]
    SIZE = (3.6, 8.)

    def substance(self, role, kind):
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        x, z = w/2, d/2
        profile = verse(self.request)['pot']
        r = .74*self.vary('draw-span', .09)
        floor, spring, band = .18, 1.27, .26
        outer = r+band
        shoulder = spring+outer+.13
        rear = .96
        throat = .60
        body, trim, lining = ((119, 124, 125), (155, 157, 150), (78, 76, 70)) if self.variant == VARIANTS[0] else (
            (148, 101, 77), (184, 137, 105), (104, 73, 61))
        self.PALETTE = {role: (*body, 255) for role in KINDS}
        self.PALETTE.update(voussoir=(*trim, 255), coping=(*trim, 255), pot=(*lining, 255))

        def bond(role, a, b, lo, hi, c, e, axis='x'):
            self.ashlar(role, ((a+b)/2, (lo+hi)/2, (c+e)/2), (b-a, hi-lo, e-c), axis=axis)

        self.slab('hearth', -x, x, -z, z, 0, floor, module=.65, unit='paving')

        def strips(a, b):
            n = ceil((b-a)/.55)
            return ((a+(b-a)*i/n, a+(b-a)*(i+1)/n) for i in range(n))
        for a, b in [(-x, -outer), (outer, x)]:
            for u, v in strips(a, b):
                bond('cheek', u, v, floor, shoulder, -z, z, axis='z')
        for u, v in strips(rear, z):
            bond('cheek', -outer, outer, floor, shoulder, u, v)
        for a, b in [(-outer, -r), (r, outer)]:
            bond('jamb', a, b, floor, spring, -z, -z+throat, axis='z')

        def arc(radius, j):
            theta = pi*j/11
            return radius*cos(theta), spring+radius*sin(theta)

        def face(role, points, **tags):
            self.mesh(role, oriented_profile(points, throat, 'x', 0, -z+throat/2), **tags)

        for j in range(11):
            skin = [arc(outer, k) for k in (j, j+.5, j+1)]
            inner = [arc(r, k) for k in (j+1, j+.5, j)]
            face('voussoir', skin+inner, unit='voussoir', arch_index=j)
            face('spandrel', skin+[(skin[-1][0], shoulder), (skin[0][0], shoulder)], arch_index=j)

        # Each side stays planar while the inner face follows the radius.
        # Alternating half-bays break vertical joints without clipping corners.
        corners = [(-x,-z), (x,-z), (x,z), (-x,z), (-x,-z)]
        courses = ceil((h-.16-shoulder)/.28)
        for j in range(courses+1):
            lo = shoulder+(h-.16-shoulder)*j/courses
            cap = j == courses
            hi = h if cap else shoulder+(h-.16-shoulder)*(j+1)/courses
            radius = r*.77+(0 if profile == PROFILES[0] else .63*j/courses)
            for side, ((a,b), (c,e)) in enumerate(zip(corners, corners[1:])):
                n = ceil(hypot(c-a, e-b)/.68)
                ts = [0., *((i+.5)/n for i in range(n)), 1.] if j % 2 else [i/n for i in range(n+1)]
                for k, (t0, t1) in enumerate(zip(ts, ts[1:])):
                    p, q = [(a+(c-a)*t, b+(e-b)*t) for t in (t0, t1)]

                    def inset(point, distance):
                        px, pz = point
                        scale = distance/hypot(px, pz)
                        return px*scale, pz*scale

                    inner_p, inner_q = inset(p, radius), inset(q, radius)
                    tags = dict(course=j, side=side, unit='radial_ashlar', stone_index=k)
                    start = radius if cap else radius+.22
                    mid_p, mid_q = inset(p, start), inset(q, start)
                    if not cap:
                        self.mesh('pot', horizontal_stone([mid_p, mid_q, inner_q, inner_p], lo, hi), **tags)
                    nrad = ceil((hypot(x, z)-start)/.45)
                    def edge(t):
                        return tuple(tuple(u+(v-u)*t for u, v in zip(a, b))
                                     for a, b in ((mid_p, p), (mid_q, q)))
                    for layer in range(nrad):
                        p0, q0 = edge(layer/nrad)
                        p1, q1 = edge((layer+1)/nrad)
                        self.mesh('coping' if cap else 'mantle',
                                  horizontal_stone([p1, q1, q0, p0], lo, hi), layer=layer, **tags)
        return self.document(dict(pot=profile, pot_courses=courses,
                                  draw_span=2*r, draw_head=spring+r-floor,
                                  charging_diameter=2*radius, terrain_included=False))


def build_document(request):
    return Limekiln(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    expected = build_document(document.request).placements
    for code, roles in [('open_draw_arch', {'hearth', 'cheek', 'jamb', 'voussoir', 'spandrel'}),
                        ('open_charging_pot', {'pot', 'mantle', 'coping'})]:
        def signature(parts):
            return Counter((p.role, p.position, p.dimensions,
                            tuple(map(tuple, p.parameters.get('vertices', ()))),
                            tuple(map(tuple, p.parameters.get('faces', ()))))
                           for p in parts if p.role in roles)
        yield (code, signature(document.placements) == signature(expected),
               'All stones occupy their open kiln layout.', 'A kiln stone is missing or misplaced.', [])
    extra = [p.id for p in document.placements if p.role not in KINDS]
    yield ('no_kiln_infill', not extra, 'No added members block the kiln.', 'Unexpected kiln infill.', extra)
