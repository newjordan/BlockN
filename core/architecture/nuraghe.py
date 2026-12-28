"""Sardinian single-tower nuraghe, with a corbelled chamber inside a battered drum."""
from math import asin, ceil, pi
import sys

from .historic import Composer, _bond, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('nuraghe', '1.0.0', 'Sardinian Nuraghe Architect')
PRODUCT = STYLE = 'sardinian-single-tower-nuraghe'
SIZE = dict(width=(8, 12), height=(6, 10), depth=(8, 12))
PROFILES = ('low-tholos', 'high-tholos')
VARIANTS = ('grey-basalt', 'honey-limestone')
KINDS = dict(base='wall', drum='wall', lintel='beam', corbel='wall', closure='roof')
FORMS = {PRODUCT: form(PRODUCT, 'A battered Bronze Age stone tower with a corbelled tholos.',
                       (9, 7, 9), VARIANTS, KINDS, size=SIZE,
                       ratios={'depth/width': (1, 1)}, lines={'chamber': PROFILES})}
DOOR_HEAD, LINTEL_TOP, PLINTH = 1.73, 2.13, .22


class Nuraghe(Composer):
    module = sys.modules[__name__]
    SIZE = (6, 12)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        self.ratio(self.d/self.w, 'depth/width', 1, 1)
        spring = 2.24 if verse(self.request)['chamber'] == PROFILES[1] else LINTEL_TOP
        apex = self.h*(.90 if spring > LINTEL_TOP else .76)
        return spring, apex, self.w*.255

    def outer(self, y):
        return self.w/2*(1-.26*max(0, y-PLINTH)/(self.h-PLINTH))

    def substance(self, role, kind):
        return 'basalt' if self.variant == VARIANTS[0] else 'limestone'

    def compose(self):
        spring, apex, chamber = self.layout()
        stone = (95, 100, 96) if self.variant == VARIANTS[0] else (171, 146, 107)
        self.PALETTE = dict.fromkeys(KINDS, (*stone, 255))
        angle = 3*pi/2
        # The timber-free entrance cuts right through the thick drum. Size it
        # at the inner jamb rather than stretching it with the outer radius.
        half = asin(.49/chamber)
        seat = half+.065
        bands = sorted({PLINTH, DOOR_HEAD, LINTEL_TOP, spring, apex})
        edges = [0, PLINTH]
        for a, b in zip(bands, bands[1:]):
            rows = 1 if a == DOOR_HEAD else ceil((b-a)/.40)
            edges.extend(a+(b-a)*j/rows for j in range(1, rows))
            edges.append(b)
        for row, (a, b) in enumerate(zip(edges, edges[1:])):
            inner = chamber if a < spring else chamber-(chamber-.27)*(a-spring)/(apex-spring)
            ra, rb = self.outer(a), self.outer(b)
            role = 'base' if row == 0 else ('corbel' if a >= spring else 'drum')
            cut = seat if DOOR_HEAD <= a < LINTEL_TOP else half if PLINTH <= a < DOOR_HEAD else 0
            runs = [(0, angle-cut), (angle+cut, 2*pi)] if cut else [(0, 2*pi)]
            for l, r in runs:
                count = max(1, ceil((r-l)*ra/self.pick('block-length', (.72, .82, .93))))
                if row == 0:
                    count = 4*ceil(count/4)
                for u, v in _bond(l, r, count, bool(row%2)):
                    shade = self.pick(f'{role}-{self.counts[role]}', (-13, -6, 0, 7, 12))
                    self.PALETTE[role] = tuple(c+shade for c in stone)+(255,)
                    # Each radial joint meets the same battered face on the next stone.
                    rings = ceil((ra-inner)/1.45)
                    for j in range(rings):
                        lo, hi = j/rings, (j+1)/rings
                        self.mesh(role, sector_mesh(0, 0, inner+(ra-inner)*lo, inner+(ra-inner)*hi,
                                  u, v, a, b, inner+(rb-inner)*lo, inner+(rb-inner)*hi),
                                  course=row, inner_radius=inner, ring=j)
        self.mesh('lintel', sector_mesh(0, 0, chamber, self.outer(DOOR_HEAD), angle-seat,
                  angle+seat, DOOR_HEAD, LINTEL_TOP, chamber, self.outer(LINTEL_TOP), segments=6))
        # Close the chamber with a small solid core and concentric rings of
        # short stones, not full-radius wedges.
        count = 8*ceil(2*pi*self.outer(apex)/(.92*8))
        self.frustum("closure", 0, 0, apex, self.h, .52, .52, sides=count, rise=.34)
        rows = ceil((self.h-apex)/.34)
        rings = ceil((self.outer(apex)-.52)/.85)
        def radius(y, edge):
            return .52+(self.outer(y)-.52)*edge/rings

        for row in range(rows):
            a = apex+(self.h-apex)*row/rows
            b = apex+(self.h-apex)*(row+1)/rows
            for ring in range(rings):
                for u, v in _bond(0, 2*pi, count, False):
                    self.mesh("closure", sector_mesh(0, 0, radius(a, ring), radius(a, ring+1),
                              u, v, a, b, radius(b, ring), radius(b, ring+1), segments=1), course=row)
        return self.document(dict(chamber=verse(self.request)['chamber'], spring=spring,
                                  chamber_apex=apex, door_clear_width=.98))


def build_document(request):
    return Nuraghe(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {"basalt", "limestone"}


def rule_checks(document, form):
    courses = {}
    for p in document.placements:
        if p.role == 'corbel':
            courses.setdefault(p.parameters['course'], set()).add(p.parameters['inner_radius'])
    radii = [courses[k] for k in sorted(courses)]
    ok = (len(radii) >= 2 and all(len(r) == 1 for r in radii)
          and all(min(a) > max(b) for a, b in zip(radii, radii[1:])))
    yield ('nuraghe_corbel', ok, 'Successive stone courses step inward over the chamber.',
           'The tholos lacks inward-stepping courses.', [])
