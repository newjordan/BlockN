"""Municipal industrial brickwork: English bond and a timber deck."""
import sys
from dataclasses import replace

from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form

ARCHITECT = ArchitectInfo('pumphouse', '1.0.0', 'Municipal Brick Pump House Architect')
STYLE = 'municipal-industrial-brick'
PRODUCT = 'brick-pump-house'
VARIANTS = ('service-door', 'equipment-door')
KINDS = {'footing': 'foundation', 'brick': 'wall', 'lintel': 'beam',
         'plate': 'beam', 'joist': 'beam', 'deck': 'roof'}
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = {'footing': 'cast-concrete', 'brick': 'fired-clay-brick'}
SIZE = {'width': (4, 8), 'height': (4, 5), 'depth': (3, 5)}
# Nominal set-out dimensions include a 10 mm mortar allowance. Render the
# mortared unit (not bare clay), keeping shared bed faces in contact.
HALF, COURSE = .1125, .075
PLATE_STOCK_MODULES = 24
LINTEL_BEARING = 2 * HALF
STOCK = (2 * HALF, COURSE, 2 * HALF)
FORMS = {PRODUCT: form(PRODUCT, 'English-bond utility hall with a timber roof deck.',
                       (6, 4, 4), VARIANTS, KINDS, lines={}, size=SIZE,
                       nominal_brick_module=[2*HALF, HALF, COURSE], max_joist_span=4.5)}


def runs(a, b, step, stagger=False):
    first = a + (1 if stagger else step)
    cuts = [a, *range(first, b, step), b]
    return zip(cuts, cuts[1:])


class PumpHouse(Composer):
    module = sys.modules[__name__]
    SIZE = (3., 8.)
    TIMBER_KINDS = frozenset({'beam', 'roof'})
    PALETTE = {'brick': (143, 66, 49, 255), 'footing': (144, 140, 131, 255),
               'beam': (67, 60, 51, 255), 'deck': (96, 83, 66, 255)}

    def masonry_setout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in
                   zip(SIZE, (self.w, self.h, self.d)))
        # Snap down to an even number of half-bricks. Opposing wall plates
        # are never farther apart than the advertised clear timber span.
        # A decimal dimension on the module can divide to just below an
        # integer in binary floating point (e.g. 4.725 / .225).
        nx, nz = (2 * int(v / (2 * HALF) + 1e-9) for v in (w, d))
        courses = int((h - .63) / COURSE)
        jamb = 4 if self.variant == 'service-door' else 8
        a, b = nz//2-jamb, nz//2+jamb
        head = 28 if jamb == 4 else 31
        base = .28
        return nx, nz, courses, jamb, a, b, head, base

    @staticmethod
    def brick_boxes(nx, nz, courses, a, b, head, base):
        for c in range(courses):
            y = base + c*COURSE
            # Alternate the through-wall direction at each corner to tie
            # the end walls into the long walls rather than just butt them.
            side_start, side_end = (0, nx) if c % 2 == 0 else (2, nx-2)
            end_start, end_end = (2, nz-2) if c % 2 == 0 else (0, nz)

            def bond(start, stop, cross, end_wall):
                if c % 2 == 0:
                    pieces = ((i, i+1, cross, cross+2) for i in range(start, stop))
                else:
                    pieces = ((i, j, k, k+1) for k in (cross, cross+1)
                              for i, j in runs(start, stop, 2, stagger=True))
                for i, j, k, l in pieces:
                    coords = (k, l, i, j) if end_wall else (i, j, k, l)
                    yield (*coords, y, y+COURSE)

            for z in (0, nz-2):
                yield from bond(side_start, side_end, z, False)
            yield from bond(end_start, end_end, nx-2, True)
            if c < head+2:
                # At lintel courses leave the end bearings in the brickwork.
                left, right = (a-2, b+2) if c >= head else (a, b)
                yield from bond(end_start, left, 0, True)
                yield from bond(right, end_end, 0, True)
            else:
                yield from bond(end_start, end_end, 0, True)

    def compose(self):
        nx, nz, courses, jamb, a, b, head, base = self.masonry_setout()
        top = base + courses * COURSE

        def wall(role, i, j, k, l, y0, y1):
            self.member(role, (i-nx/2)*HALF, (j-nx/2)*HALF, y0, y1,
                        (k-nz/2)*HALF, (l-nz/2)*HALF)

        for i, j, k, l in ((-1, nx+1, -1, 3), (-1, nx+1, nz-3, nz+1),
                            (-1, 3, 3, nz-3), (nx-3, nx+1, 3, nz-3)):
            wall('footing', i, j, k, l, 0, base)
        for box in self.brick_boxes(nx, nz, courses, a, b, head, base):
            wall('brick', *box)
        wall('lintel', 0, 2, a-2, b+2, base+head*COURSE, base+(head+2)*COURSE)

        for z in (0, nz-2):
            for i, j in runs(0, nx, PLATE_STOCK_MODULES):
                wall('plate', i, j, z, z+2, top, top+.075)
        spacing = self.pick('joist_spacing', (4, 3, 5))
        stations = sorted({0, nx, *range(spacing, nx, spacing), *range(PLATE_STOCK_MODULES, nx, PLATE_STOCK_MODULES)})
        for i in stations:
            wall('joist', i-.25, i+.25, 0, nz, top+.075, top+.315)
        for k in range(0, nz, 2):
            for start in range(0, len(stations)-1, 4):
                i = stations[start] - (.25 if start == 0 else 0)
                end = min(start+4, len(stations)-1)
                j = stations[end] + (.25 if end == len(stations)-1 else 0)
                wall('deck', i, j, k, min(k+2, nz), top+.315, top+.35)
        return self.document({'courses': courses, 'doorway': [2*jamb*HALF, head*COURSE],
                              'clear_joist_span': (nz-4)*HALF})


def build_document(request):
    return PumpHouse(request).compose()


def random_controls(product, rng):
    return dict(width=rng.randint(4, 8), height=rng.randint(4, 5), depth=rng.randint(3, 4))


def fully_seated(member, masonry, tol=1e-6):
    """Cover the member footprint with the union of coplanar masonry tops."""
    def bounds(part, axis):
        center, half = part.position[axis], part.dimensions[axis]/2
        return center-half, center+half

    x0, x1 = bounds(member, 0)
    z0, z1 = bounds(member, 2)
    bottom = bounds(member, 1)[0]
    patches = []
    for part in masonry:
        if abs(bounds(part, 1)[1] - bottom) > tol:
            continue
        a, b = bounds(part, 0)
        c, d = bounds(part, 2)
        a, b, c, d = max(a, x0), min(b, x1), max(c, z0), min(d, z1)
        if b-a > tol and d-c > tol:
            patches.append((a, b, c, d))

    edges = sorted({x0, x1, *(x for a, b, _, _ in patches for x in (a, b))})
    for left, right in zip(edges, edges[1:]):
        if right-left <= tol:
            continue
        mid = (left+right)/2
        covered = z0
        for start, end in sorted((c, d) for a, b, c, d in patches if a <= mid <= b):
            if start > covered + tol:
                break
            covered = max(covered, end)
        if covered < z1-tol:
            return False
    return True


def lintel_seated(lintel, masonry):
    x, y, z = lintel.position
    width, height, length = lintel.dimensions
    if length <= 2 * LINTEL_BEARING:
        return False
    offset = (length - LINTEL_BEARING) / 2
    return all(fully_seated(replace(lintel, position=(x, y, z + sign * offset),
                                    dimensions=(width, height, LINTEL_BEARING)), masonry)
               for sign in (-1, 1))


def brick_bond(document, bricks, tol=1e-6):
    """Compare individual brick faces with the request's English-bond set-out."""
    nx, nz, courses, _, a, b, head, base = PumpHouse(document.request).masonry_setout()
    scales = (HALF, COURSE, HALF)
    origins = (-nx/2 * HALF, base, -nz/2 * HALF)
    expected = {(i, j, round((y0-base)/COURSE), round((y1-base)/COURSE), k, l)
                for i, j, k, l, y0, y1 in PumpHouse.brick_boxes(nx, nz, courses, a, b, head, base)}
    seen = set()
    bad = []
    for brick in bricks:
        edges = [(center + sign*size/2 - origin)/scale
                 for center, size, origin, scale in zip(brick.position, brick.dimensions, origins, scales)
                 for sign in (-1, 1)]
        key = tuple(round(edge) for edge in edges)
        if (any(abs(edge - index)*scales[n//2] > tol for n, (edge, index) in enumerate(zip(edges, key)))
                or key not in expected or key in seen):
            bad.append(brick.id)
        else:
            seen.add(key)
    return seen == expected and not bad, bad


def rule_checks(document, form):
    by_role = {role: [p for p in document.placements if p.role == role] for role in KINDS}
    bad = [p.id for p in by_role['brick'] if any(
        size > cap + 1e-6 for size, cap in zip(p.dimensions, STOCK))
        or min(p.dimensions[0], p.dimensions[2]) > HALF + 1e-6]
    yield ('brick_stock', not bad, 'Brickwork uses nominal individual units.',
           'An oversized brick unit was found.', bad)

    bonded, misplaced = brick_bond(document, by_role['brick'])
    yield ('brick_bond', bonded, 'Brick courses match the English-bond set-out.',
           'Brick courses contain missing, duplicated or misplaced units.', misplaced)

    def seats(member, parts):
        return [p for p in parts
                if abs(member.position[1]-member.dimensions[1]/2 - p.position[1]-p.dimensions[1]/2) < 1e-6
                and all(abs(p.position[axis]-member.position[axis]) <
                        (p.dimensions[axis]+member.dimensions[axis])/2 - .01 for axis in (0, 2))]

    unsupported = []
    for role, below, axis in (('lintel', 'brick', 2), ('joist', 'plate', 2), ('deck', 'joist', 0)):
        for member in by_role[role]:
            contacts = seats(member, by_role[below])
            if not contacts or not min(p.position[axis] for p in contacts) < member.position[axis] < max(
                    p.position[axis] for p in contacts):
                unsupported.append(member.id)
    yield ('span_bearings', not unsupported, 'Lintel, joists and boards bear on both sides.',
           'A spanning member is missing one or both bearings.', unsupported)

    lintels = by_role['lintel']
    _, _, _, _, a, b, _, _ = PumpHouse(document.request).masonry_setout()
    lintel_stock = (2 * HALF, 2 * COURSE, (b - a + 4) * HALF)
    off_size = [p.id for p in lintels if any(
        abs(size - nominal) > 1e-6 for size, nominal in zip(p.dimensions, lintel_stock))]
    yield ('lintel_stock', not off_size,
           'The lintel matches the modular section and length for the doorway.',
           'A lintel does not match the doorway’s modular stock dimensions.', off_size)

    unsupported_lintels = [p.id for p in lintels if not lintel_seated(p, by_role['brick'])]
    yield ('lintel_bearings', len(lintels) == 1 and not unsupported_lintels,
           'The lintel has 225 mm of full-width masonry bearing at both ends.',
           'Expected one lintel with 225 mm of full-width masonry bearing at both ends.',
           unsupported_lintels if len(lintels) == 1 else [p.id for p in lintels])

    unsupported_plates = [p.id for p in by_role['plate'] if not fully_seated(p, by_role['brick'])]
    yield ('plate_bearings', bool(by_role['plate']) and not unsupported_plates,
           'Wall plates are fully seated on the top masonry course.',
           'A wall plate is missing or its underside is not fully seated on masonry.', unsupported_plates)

    continuous, bad_splices = plate_splices(document, by_role['plate'])
    yield ('plate_splices', continuous,
           'Both wall-plate runs have aligned stock sections and meet without gaps or overlaps.',
           'A wall-plate run is missing, misaligned, has an incorrect section, or has a gap or overlap.', bad_splices)


def plate_splices(document, plates, tol=1e-6):
    """Check stock sections and longitudinal continuity, including terminal faces."""
    nx, nz, *_ = PumpHouse(document.request).masonry_setout()
    end = nx * HALF / 2
    row_offset = (nz / 2 - 1) * HALF
    rows = {-row_offset: [], row_offset: []}
    bad = set()
    for plate in plates:
        x, _, z = plate.position
        length, height, width = plate.dimensions
        row = next((key for key in rows if abs(z - key) <= tol), None)
        if row is None or length <= tol:
            bad.add(plate.id)
        else:
            rows[row].append((x - length / 2, x + length / 2, plate.id))
            # Full pieces and terminal cuts both use the masonry module.
            modules = round(length / HALF)
            if (abs(width - 2 * HALF) > tol or abs(height - .075) > tol
                    or not 1 <= modules <= PLATE_STOCK_MODULES
                    or abs(length - modules * HALF) > tol):
                bad.add(plate.id)
    for row in rows.values():
        if not row:
            continue
        row.sort()
        if abs(row[0][0] + end) > tol:
            bad.add(row[0][2])
        for (_, right, left_id), (left, _, right_id) in zip(row, row[1:]):
            if abs(right - left) > tol:
                bad.update((left_id, right_id))
        if abs(row[-1][1] - end) > tol:
            bad.add(row[-1][2])
    return all(rows.values()) and not bad, sorted(bad)
