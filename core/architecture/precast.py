"""Modular precast concrete market halls with structural roof planks."""
import math
import sys

from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form

ARCHITECT = ArchitectInfo('precast', '1.0.0', 'Precast Market Hall Architect')
STYLE = 'precast-market-grid'
PRODUCT = 'precast-market-hall'
VARIANTS = ('single-aisle', 'double-aisle')
KINDS = {'pad': 'foundation', 'pier': 'column', 'girder': 'beam', 'plank': 'roof'}
DEFAULT_SUBSTANCE = 'cast-concrete'
SIZE = {'width': (6, 18), 'height': (4, 6), 'depth': (5, 8)}
MAX_BAY = 4.5
MAX_AISLE = 5.6
PLANK_WIDTH = 1.2
PLANK_THICKNESS = .20
GIRDER_WIDTH = .40
GIRDER_DEPTH = .45
MIN_SEAT = .12
EPS = 1e-6
FORMS = {PRODUCT: form(PRODUCT, 'Open market under precast roof planks on a regular concrete grid.',
                       (12, 5, 6), VARIANTS, KINDS, lines={}, size=SIZE,
                       max_bay_span=MAX_BAY, max_plank_width=PLANK_WIDTH)}


def plank_count(bay_span):
    # Coordinate arithmetic can put an exact stock multiple just above it.
    return max(1, math.ceil((bay_span - EPS) / PLANK_WIDTH))


class Market(Composer):
    module = sys.modules[__name__]
    SIZE = (4., 18.)
    PALETTE = {'pad': (129, 124, 111, 255), 'pier': (198, 183, 151, 255),
               'girder': (168, 148, 117, 255), 'plank': (209, 199, 176, 255)}

    def compose(self):
        w, h, d = (number(value, name, *SIZE[name]) for name, value in
                   zip(SIZE, (self.w, self.h, self.d)))
        aisle_count = 1 if self.variant == 'single-aisle' else 2
        # Widen the twin-aisle grid but cap the single-aisle clear span.
        depth = min(d, MAX_AISLE + .8) if aisle_count == 1 else d
        run = w - .8
        bays = math.ceil(run / MAX_BAY)
        if run / (bays + 1) >= 2.5:
            bays += self.pick('extra_bay', (0, 1))
        xs = [-run/2 + run*i/bays for i in range(bays+1)]
        zs = [-depth/2+.4 + (depth-.8)*i/aisle_count for i in range(aisle_count+1)]
        for z in zs:
            for x in xs:
                self.member('pad', x-.5, x+.5, 0, .35, z-.5, z+.5)
                self.member('pier', x-.225, x+.225, .35, h-.65, z-.225, z+.225)
            for a, b in zip(xs, xs[1:]):
                top = h - PLANK_THICKNESS
                self.member('girder', a, b, top-GIRDER_DEPTH, top,
                            z-GIRDER_WIDTH/2, z+GIRDER_WIDTH/2)
        for row, (a, b) in enumerate(zip(zs, zs[1:])):
            start = a-.20 if row == 0 else a
            end = b+.20 if row == aisle_count-1 else b
            for x0, x1 in zip(xs, xs[1:]):
                count = plank_count(x1-x0)
                cuts = [x0+(x1-x0)*i/count for i in range(count+1)]
                for left, right in zip(cuts, cuts[1:]):
                    self.member('plank', left, right, h-PLANK_THICKNESS, h, start, end)
        return self.document({'bays': bays, 'aisles': aisle_count, 'bay_span': run/bays})


def build_document(request):
    return Market(request).compose()


def random_controls(product, rng):
    return dict(width=rng.randint(6, 18), height=rng.randint(4, 6), depth=rng.randint(5, 8))


def rule_checks(document, form):
    roles = {role: [p for p in document.placements if p.role == role] for role in KINDS}

    def edge(part, axis, sign):
        return part.position[axis] + sign*part.dimensions[axis]/2

    def overlap(a, b, axis):
        return min(edge(a, axis, 1), edge(b, axis, 1)) - max(edge(a, axis, -1), edge(b, axis, -1))

    def seats(part, supports):
        return [s for s in supports if abs(edge(s, 1, 1)-edge(part, 1, -1)) < EPS
                and all(overlap(part, s, axis) >= MIN_SEAT-EPS for axis in (0, 2))]

    bad = [p.id for p in roles['pier']
           if not any(all(overlap(p, pad, axis) >= p.dimensions[axis]-EPS
                          for axis in (0, 2))
                      for pad in seats(p, roles['pad']))]
    yield ('pier_seats', not bad, 'Each pier footprint bears fully on one pad.',
           'A pier lacks full-footprint bearing on a single pad.', bad)

    bad = []
    for role, support, axis, depth in (('girder', 'pier', 0, .225), ('plank', 'girder', 2, .4)):
        for part in roles[role]:
            contacts = seats(part, roles[support])
            if role == 'girder':
                # A narrow strip of contact is not a seat for the full beam width.
                contacts = [s for s in contacts
                            if overlap(part, s, 2) >= part.dimensions[2]-EPS]
            left, right = ([s.id for s in contacts
                            if abs(edge(part, axis, sign)-s.position[axis]) <= depth+EPS]
                           for sign in (-1, 1))
            if not any(a != b for a in left for b in right):
                bad.append(part.id)
    yield ('end_bearings', not bad, 'Girders and planks bear near both ends.',
           'A girder or plank lacks an end bearing.', bad)

    # Each aisle is tiled by whole planks. Their inner ends meet on the
    # centerline of a shared girder row; perimeter ends finish at its face.
    rows = {}
    for girder in roles['girder']:
        rows.setdefault(girder.position[2], []).append(girder)
    zs = sorted(rows)
    unassigned = {p.id for p in roles['plank']}
    bad = set()
    off_module = set()
    for i, (a, b) in enumerate(zip(zs, zs[1:])):
        start = min(edge(g, 2, -1) for g in rows[a]) if i == 0 else a
        end = max(edge(g, 2, 1) for g in rows[b]) if i == len(zs)-2 else b
        strip = sorted((p for p in roles['plank']
                        if abs(edge(p, 2, -1)-start) <= EPS
                        and abs(edge(p, 2, 1)-end) <= EPS),
                       key=lambda p: edge(p, 0, -1))
        unassigned.difference_update(p.id for p in strip)
        for g in rows[a] + rows[b]:
            lo, hi = edge(g, 0, -1), edge(g, 0, 1)
            pieces = [p for p in strip if overlap(p, g, 0) > EPS]
            cursor = lo
            tiled = True
            for p in pieces:
                if abs(edge(p, 0, -1)-cursor) > EPS or edge(p, 0, 1) > hi+EPS:
                    bad.update((g.id, p.id))
                    tiled = False
                cursor = edge(p, 0, 1)
            if abs(cursor-hi) > EPS:
                bad.add(g.id)
            elif tiled and hi > lo:
                # Check widths independently once coverage establishes the bay.
                width = (hi-lo) / plank_count(hi-lo)
                off_module.update(p.id for p in pieces if abs(p.dimensions[0]-width) > EPS)
    bad.update(unassigned)
    yield ('plank_layout', len(zs) >= 2 and not bad,
           'Roof planks tile each girder bay and meet at shared centerlines.',
           'A roof plank bay has a gap, overlap, or misplaced end.', sorted(bad))

    yield ('plank_module', not off_module, 'Roof planks match the equal-width module of their bay.',
           'A roof plank does not match its bay module width.', sorted(off_module))

    bad = [p.id for p in roles['plank'] if abs(p.dimensions[1]-PLANK_THICKNESS) > EPS]
    yield ('plank_thickness', not bad, 'Roof planks match the 200 mm stock thickness.',
           'A roof plank does not match the 200 mm stock thickness.', bad)

    bad = [p.id for p in roles['girder'] if p.dimensions[0] > MAX_BAY+EPS
           or abs(p.dimensions[1]-GIRDER_DEPTH) > EPS
           or abs(p.dimensions[2]-GIRDER_WIDTH) > EPS]
    bad += [p.id for p in roles['plank'] if p.dimensions[0] > PLANK_WIDTH+1e-6
            or p.dimensions[2] > MAX_AISLE+.4+1e-6]
    yield ('stock', not bad, 'Girders and planks fit the precast modules.',
           'A precast member does not match its stock dimensions or exceeds its span limit.', bad)
