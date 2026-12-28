"""Ottoman courtyard han: a single street gate and inward-facing lodging cells."""
import math
import sys
from collections import Counter

from .historic import Composer, Voids, number
from .schema import ArchitectInfo
from .sonnet import form

ARCHITECT = ArchitectInfo('caravanserai', '1.0.0', 'Ottoman Courtyard Han Architect')
PRODUCT = STYLE = 'ottoman-courtyard-han'
SIZE = {'width': (18, 62), 'height': (5.2, 8), 'depth': (18, 62)}
VARIANTS = ('limestone', 'brick-and-stone')
KINDS = {'paving': 'slab', 'enclosure': 'wall', 'partition': 'wall',
         'arcade': 'wall', 'arch': 'arch', 'gate': 'arch', 'roof': 'roof', 'joist': 'beam'}
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = {'joist': 'softwood'}
FORMS = {PRODUCT: form(PRODUCT, 'Ottoman road inn with a gated open court and repeated lodging cells.',
                       (28, 6, 34), VARIANTS, KINDS, lines={}, size=SIZE)}
WALL = .55


def stations(span, *, odd=False, target=4.1):
    count = math.ceil(span / target)
    if odd:
        count |= 1
    return [span * (i / count - .5) for i in range(count + 1)]


def wings(w, d, wing):
    x, z = w / 2 - wing, d / 2 - wing
    return [('front', 'x', -z, -d/2, stations(2*x, odd=True)),
            ('rear', 'x', z, d/2, stations(2*x)),
            ('left', 'z', -x, -w/2, stations(2*z)),
            ('right', 'z', x, w/2, stations(2*z))]


class Han(Composer):
    module = sys.modules[__name__]
    SIZE = (5.2, 62)
    PALETTE = {'paving': (169, 151, 126, 255), 'roof': (131, 105, 85, 255),
               'gate': (219, 193, 151, 255), 'arch': (209, 182, 146, 255)}

    def substance(self, role, kind):
        if self.variant == 'brick-and-stone' and role in ('arcade', 'enclosure', 'partition'):
            return 'fired-clay-brick'
        return super().substance(role, kind)

    def compose(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        wing = 3.65 * self.vary('wing_depth', .09)
        roof = h - .65
        if self.variant == 'brick-and-stone':
            self.PALETTE = {**self.PALETTE, 'arcade': (163, 94, 72, 255),
                            'enclosure': (163, 94, 72, 255)}
        xs, zs = stations(w, target=2.4), stations(d, target=2.4)
        for a, b in zip(xs, xs[1:]):
            for c, e in zip(zs, zs[1:]):
                self.member('paving', a, b, 0, .15, c, e)
        gate = Voids(.15)
        gate.arch(0, 1.22, .15, 2.65, .27, 'street-gate', 'gate')
        for axis, span, cross, voids in (('x', w, -d/2+WALL/2, gate), ('x', w, d/2-WALL/2, None),
                                         ('z', d-2*WALL, -w/2+WALL/2, None),
                                         ('z', d-2*WALL, w/2-WALL/2, None)):
            self.run('enclosure', axis, 0, cross, span, .15, h, WALL, voids)
        counts = {}
        for name, axis, inner, outer, cuts in wings(w, d, wing):
            counts[name] = len(cuts) - 1
            sign = math.copysign(1, outer)
            facade = inner + sign*WALL/2
            voids = Voids(.15)
            for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
                half = min(.96, (b-a)*.32)
                voids.arch((a+b)/2, half, .15, 2.5, .22, f'{name}-{i}', 'arch')
            self.run('arcade', axis, 0, facade, cuts[-1]-cuts[0], .15, roof-.36, WALL, voids)
            mid = (inner+outer)/2
            for cut in (cuts if axis == 'x' else cuts[1:-1]):
                # Corner rooms connect to the end cells of the side wings.
                self.run('partition', 'z' if axis == 'x' else 'x', mid, cut,
                         wing-2*WALL, .15, roof-.24, WALL/2)
            # Front and rear roof strips extend over the corner rooms.
            end = w/2 if axis == 'x' else d/2-wing
            edges = [-end, *cuts, end] if axis == 'x' else cuts
            def member(role, a, b, lo, hi, y0, y1):
                x0, x1, z0, z1 = (a, b, lo, hi) if axis == 'x' else (lo, hi, a, b)
                self.member(role, x0, x1, y0, y1, z0, z1, wing=name)

            lo, hi = sorted((inner, outer))
            for a, b in zip(edges, edges[1:]):
                count = math.ceil((b-a)/.55)
                for i in range(count):
                    start, stop = (a+(b-a)*k/count for k in (i, i+1))
                    center = (start+stop)/2
                    member('joist', center-.08, center+.08, lo, hi, roof-.48, roof-.24)
                    for low, high in ((lo, mid), (mid, hi)):
                        member('roof', start, stop, low, high, roof-.24, roof)
        return self.document({'cells': counts, 'wing_depth': wing, 'court_open_to_sky': True})


def build_document(request):
    return Han(request).compose()


def random_controls(product, rng):
    return {key: round(rng.uniform(*limits), 2) for key, limits in SIZE.items()}


def rule_checks(document, form):
    design = Han(document.request)
    wing = 3.65 * design.vary('wing_depth', .09)
    expected = Counter({'street-gate': max(5, math.ceil(math.pi*1.22/.42) | 1)})
    for name, _, _, _, cuts in wings(design.w, design.d, wing):
        for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
            expected[f'{name}-{i}'] = max(5, math.ceil(math.pi*min(.96, (b-a)*.32)/.42) | 1)
    arches = [p for p in document.placements if p.role in ('gate', 'arch')]
    actual = Counter(p.parameters.get('opening_id') for p in arches)
    yield ('complete_court_arcades', actual == expected, 'Every lodging bay and the street gate have complete arches.',
           'A bay or gate arch is incomplete.', [])
    x, z = design.w/2-wing, design.d/2-wing
    roofs = [p for p in document.placements if p.role == 'roof']
    intrusions = [p.id for p in document.placements if p.position[1]+p.dimensions[1]/2 > .16
                  and abs(p.position[0])-p.dimensions[0]/2 < x-1e-6
                  and abs(p.position[2])-p.dimensions[2]/2 < z-1e-6]
    yield ('open_court', bool(roofs) and not intrusions, 'The court remains open to the sky.',
           'The courtyard is obstructed or the lodging roofs are missing.', intrusions)
