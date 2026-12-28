"""English polygonal market cross: open oak arcade under an eight-sided roof."""
from collections import Counter
from math import ceil, hypot
import sys

from .historic import Composer, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('marketcross', '1.0.0', 'English Octagonal Market Cross Architect')
PRODUCT = STYLE = 'english-octagonal-market-cross'
SIZE = dict(width=(5, 8), height=(4.8, 7), depth=(5, 8))
VARIANTS = ('limestone-and-slate', 'sandstone-and-clay')
PROFILES = ('straight-hips', 'bell-cast')
KINDS = dict(paving='wall', plinth='wall', post='beam', plate='beam', brace='beam',
             hip='beam', rafter='beam', tile='roof', finial='beam')
FORMS = {PRODUCT: form(PRODUCT, 'Eight open market bays below a polygonal tiled roof.',
                       (6, 5.6, 6), VARIANTS, KINDS, lines={'roof-profile': PROFILES}, size=SIZE)}
FLOOR = .18


def ring(w, d):
    x, z = w / 2, d / 2
    cut = min(x, z) * (2 - 2**.5)
    return [(-x+cut, -z), (x-cut, -z), (x, -z+cut), (x, z-cut),
            (x-cut, z), (-x+cut, z), (-x, z-cut), (-x, -z+cut)]


def edges(points):
    return zip(points, points[1:] + points[:1])


class MarketCross(Composer):
    module = sys.modules[__name__]
    SIZE = (4.8, 8)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        rim = ring(self.w, self.d)
        posts = ring(self.w-.84, self.d-.84)
        peak = self.h-.38
        eave = max(2.96, peak-min(self.w, self.d)*.32*self.vary('roof-rise', .10))
        return rim, posts, peak, eave

    def substance(self, role, kind):
        return ({'wall': 'sandstone', 'beam': 'oak', 'roof': 'terracotta'} if self.variant == VARIANTS[1]
                else {'wall': 'limestone', 'beam': 'oak', 'roof': 'slate'})[kind]

    def compose(self):
        rim, posts, peak, eave = self.layout()
        profile = verse(self.request)['roof-profile']
        plate = eave-.06
        warm = self.variant == VARIANTS[1]
        colors = dict(wall=(188, 156, 112, 255) if warm else (200, 193, 171, 255),
                      beam=(91, 61, 39, 255), roof=(159, 70, 45, 255) if warm else (78, 87, 103, 255))
        self.PALETTE = {role: colors[kind] for role, kind in KINDS.items()}
        # Radial paving flags: concentric courses are cut to each facet, not stretched across it.
        pavement = ring(self.w-.32, self.d-.32)
        courses = ceil(max(self.w, self.d)/1.3)
        for bay, (a, b) in enumerate(edges(pavement)):
            for j in range(courses):
                lo, hi = j/courses, (j+1)/courses
                pieces = ceil(hi*hypot(b[0]-a[0], b[1]-a[1])/.66)
                for i in range(pieces):
                    self.mesh('paving', hull([((a[0]+(b[0]-a[0])*t)*s, y,
                                               (a[1]+(b[1]-a[1])*t)*s)
                                              for t in (i/pieces, (i+1)/pieces) for s in (lo, hi)
                                              for y in (0, FLOOR)]), bay=bay, course=j)
        for i, (x, z) in enumerate(posts):
            for role, half, low, high in [('plinth', .19, FLOOR, .48), ('post', .115, .48, plate-.18)]:
                self.member(role, x-half, x+half, low, high, z-half, z+half, bay=i)
        for i, (a, b) in enumerate(edges(posts)):
            length = hypot(b[0]-a[0], b[1]-a[1])
            dx, dz = (b[0]-a[0])/length, (b[1]-a[1])/length
            def cut(role, outline, half, **params):
                self.mesh(role, hull([(a[0]+u*dx-v*dz, y, a[1]+u*dz+v*dx)
                                      for u, y in outline for v in (-half, half)]), bay=i, **params)
            cut('plate', [(u, y) for u in (-.08, length+.08) for y in (plate-.18, plate+.05)], .105)
            reach = min(.62, length*.29)
            for end in range(2):
                cut('brace', [(u if end == 0 else length-u, plate+y)
                              for u, y in [(0, -.73), (0, -.54), (reach, -.13), (reach, -.32)]],
                    .068, end=end)

        roof = [[(x, eave, z) for x, z in rim]]
        if profile == 'bell-cast':
            roof.append([(x*.74, eave+(peak-eave)*.17, z*.74) for x, z in rim])
        tip = (0, peak, 0)
        for step, points in enumerate(roof):
            upper = roof[step+1] if step+1 < len(roof) else None
            for i, (a, b) in enumerate(edges(points)):
                c = upper[i] if upper else tip
                corners = [a, b, upper[(i+1)%8], c] if upper else [a, b, c]
                self.roof_plane('tile', corners, thickness=.038, course=.28, piece=.36,
                                rafter='rafter', spacing=.56, section=(.09, .11), facet=i, tier=step)
                # The hip follows each segment of the fold and receives the cut jack rafters.
                start = tuple(u+.10*(v-u) for u, v in zip(a, c)) if step == 0 else a
                self.mesh('hip', hull([(x+dx, y+dy, z+dz) for x, y, z in (start, c)
                                       for dx in (-.062, .062) for dz in (-.062, .062)
                                       for dy in (-.15, -.045)]), facet=i, tier=step)
        self.mesh('finial', hull([(x, y, z) for y, r in [(peak-.14, .10), (peak+.12, .11)]
                                  for x in (-r, r) for z in (-r, r)] + [(0, self.h, 0)]))
        return self.document(dict(open_bays=8, roof_profile=profile, roof_tiers=len(roof)))


def build_document(request):
    return MarketCross(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'oak', 'limestone', 'sandstone', 'slate', 'terracotta'}


def rule_checks(document, form):
    model = MarketCross(document.request)
    _, posts, _, _ = model.layout()
    parts = [p for p in document.placements if p.role in ('post', 'plate', 'brace', 'plinth')]
    expected = Counter((role, bay, end) for bay in range(8) for role in ('post', 'plate', 'brace', 'plinth')
                       for end in ((0, 1) if role == 'brace' else (None,)))
    actual = Counter((p.role, p.parameters.get('bay'), p.parameters.get('end')) for p in parts)
    yield ('oak_arcade', actual == expected, 'Eight complete braced bays.',
           'An arcade member is missing or duplicated.', [p.id for p in parts])
    tiers = 2 if verse(document.request)['roof-profile'] == 'bell-cast' else 1
    tiles = [p for p in document.placements if p.role == 'tile']
    hips = [p for p in document.placements if p.role == 'hip']
    expected_roof = {(i, j) for i in range(8) for j in range(tiers)}
    def facets(parts):
        return [(p.parameters.get('facet'), p.parameters.get('tier')) for p in parts]
    yield ('polygonal_roof', set(facets(tiles)) == expected_roof and
           Counter(facets(hips)) == Counter(expected_roof), 'Every roof facet and hip is present.',
           'A facet or hip is missing or a hip is duplicated.', [p.id for p in tiles+hips])
    probes = [(0., 0.)] + [((a[0]+b[0])/2, (a[1]+b[1])/2) for a, b in edges(posts)]
    blocked = []
    for p in document.placements:
        (x, y, z), (w, h, d) = p.position, p.dimensions
        if y+h/2 > FLOOR+2e-6 and y-h/2 < FLOOR+1.9 and any(
                abs(x-a) < w/2+.36 and abs(z-b) < d/2+.36 for a, b in probes):
            blocked.append(p.id)
    yield ('open_bays', not blocked, 'The center and all eight entrances stay clear.',
           'A member obstructs an entrance or the center.', blocked)
