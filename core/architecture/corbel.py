"""Open-ended fantasy road shelters built as corbelled stone galleries."""
import math
import sys

from .historic import Composer, number, _bond
from .schema import ArchitectInfo
from .sonnet import form

ARCHITECT = ArchitectInfo('corbel', '1.0.0', 'Corbelled Waystation Architect')
STYLE = 'corbelled-waystation-gallery'
PRODUCT = 'corbelled-waystation'
VARIANTS = ('low-gallery', 'high-gallery')
KINDS = {'footing': 'foundation', 'wall': 'wall', 'corbel': 'wall', 'cap': 'roof'}
DEFAULT_SUBSTANCE = 'granite'
SIZE = {'width': (2.4, 3), 'height': (2.4, 3.6), 'depth': (3.6, 8.4)}
STONE, COURSE, STEP = .45, .24, .10
CAP_SPAN = 1.1
CAP_THICKNESS = .20
STONE_PITCH = .60
FOOTING_MARGIN = .08
# Maximum width (transverse), height and length (along the gallery), in metres.
STOCK_LIMITS = {
    'footing': (STONE + 2*FOOTING_MARGIN, .20, .66),
    'wall': (STONE, COURSE, .66),
    'corbel': (STONE, COURSE, .66),
    'cap': (CAP_SPAN + .40, CAP_THICKNESS, .66),
}
MIN_LAP = .15
EPS = 1e-6
FORMS = {PRODUCT: form(PRODUCT, 'Open-ended waystation with stepped stone courses and capstones.',
                       (2.7, 3, 6), VARIANTS, KINDS, lines={}, size=SIZE)}


def _stone_count(length):
    # At a half-pitch tie, prefer more, shorter stones. Use the same
    # metre tolerance for input depths and mesh-derived run lengths.
    return math.floor((length + EPS) / STONE_PITCH + .5)


class Waystation(Composer):
    module = sys.modules[__name__]
    SIZE = (2.4, 8.4)
    PALETTE = {'footing': (91, 88, 86, 255), 'wall': (151, 143, 137, 255),
               'corbel': (133, 126, 121, 255), 'cap': (103, 99, 96, 255)}

    def compose(self):
        w, h, d = (number(value, name, *SIZE[name]) for name, value in
                   zip(SIZE, (self.w, self.h, self.d)))
        count = _stone_count(d)
        spring = max(5, round(h / COURSE) - 8) + (2 if self.variant == 'high-gallery' else 0)
        corbels = max(3, math.ceil((w - 2*STONE - CAP_SPAN - EPS) / (2*STEP))) + self.pick('extra_corbel', (0, 1))
        wall_outer = w/2
        courses = spring + corbels
        y_base = .20
        for i in range(-1, courses):
            offset = max(0, i-spring+1)*STEP
            outer = wall_outer-offset
            role = 'footing' if i < 0 else 'wall' if i < spring else 'corbel'
            inner = outer-STONE
            a, b = (inner-FOOTING_MARGIN, outer+FOOTING_MARGIN) if i < 0 else (inner, outer)
            y = y_base + i*COURSE if i >= 0 else 0
            top = y+COURSE if i >= 0 else y_base
            for z0, z1 in _bond(-d/2, d/2, count, i % 2 == 1):
                self.member(role, a, b, y, top, z0, z1)
                self.member(role, -b, -a, y, top, z0, z1)
        y = y_base + courses*COURSE
        inner = wall_outer-corbels*STEP-STONE
        for z0, z1 in _bond(-d/2, d/2, count, courses % 2 == 1):
            self.member('cap', -inner-.20, inner+.20, y, y+CAP_THICKNESS, z0, z1)
        return self.document({'straight_courses': spring, 'corbel_courses': corbels,
                              'clear_cap_span': 2*inner})


def build_document(request):
    return Waystation(request).compose()


def random_controls(product, rng):
    return dict(width=3, height=3, depth=rng.randint(4, 8))


def rule_checks(document, form):
    def ends(p, axis):
        return (p.position[axis]-p.dimensions[axis]/2, p.position[axis]+p.dimensions[axis]/2)

    def covered(p, candidates, minimum, side):
        x0, x1 = ends(p, 0)
        z0, z1 = ends(p, 2)
        intervals = []
        for q in candidates:
            if q.position[0]*side <= 0:
                continue
            a, b = ends(q, 0)
            if min(b, x1)-max(a, x0) >= minimum-EPS:
                intervals.append(ends(q, 2))
        cursor = z0
        for a, b in sorted(intervals):
            if a > cursor+EPS:
                break
            cursor = max(cursor, b)
        return cursor >= z1-EPS

    bad = []
    stock = []
    aligned = []
    wrong_step = []
    for p in document.placements:
        limits = STOCK_LIMITS.get(p.role)
        if limits and any(size > limit+EPS for size, limit in zip(p.dimensions, limits)):
            stock.append(p.id)
        if p.role == 'footing':
            continue
        candidates = [q for q in document.placements if q.role in ('footing', 'wall', 'corbel')
                      and abs(ends(q, 1)[1]-ends(p, 1)[0]) < EPS]
        sides = (-1, 1) if p.role == 'cap' else (1 if p.position[0] > 0 else -1,)
        minimum = .20 if p.role == 'cap' else STONE-STEP
        if not all(covered(p, candidates, minimum, side) for side in sides):
            bad.append(p.id)
            continue
        if p.role == 'corbel':
            # Equal bearing is possible with an outward step. Compare signed
            # outer faces, then require the correct step along the whole stone.
            side, = sides
            outer_face = 1 if side > 0 else 0
            outer = ends(p, 0)[outer_face]
            stepped = [q for q in candidates if q.role in ('wall', 'corbel')
                       and abs(side*(ends(q, 0)[outer_face]-outer)-STEP) < EPS]
            if not covered(p, stepped, minimum, side):
                wrong_step.append(p.id)
        # At an internal end, a single stone below must cross the joint.
        # Continuous seating alone allows two courses with identical joints.
        # Check both supporting runs independently under the capstones.
        z0, z1 = ends(p, 2)
        for side in sides:
            x0, x1 = ends(p, 0)
            run = []
            for q in candidates:
                a, b = ends(q, 0)
                if q.position[0]*side > 0 and min(b, x1)-max(a, x0) >= minimum-EPS:
                    run.append(ends(q, 2))
            lo, hi = min(a for a, _ in run), max(b for _, b in run)
            if any(lo+EPS < z < hi-EPS and not any(
                    a <= z-MIN_LAP+EPS and b >= z+MIN_LAP-EPS for a, b in run)
                   for z in (z0, z1)):
                aligned.append(p.id)
                break
    # Seating checks each cap in isolation. Check the complete run against
    # the top corbel course so missing end caps cannot shorten the datum.
    corbels = [p for p in document.placements if p.role == 'corbel']
    caps = sorted((p for p in document.placements if p.role == 'cap'),
                  key=lambda p: (*ends(p, 2), p.id))
    off_gauge = [p.id for p in caps if abs(p.dimensions[1]-CAP_THICKNESS) > EPS]
    yield ('cap_thickness', not off_gauge, 'Capstones use 200 mm stock thickness.',
           'A capstone does not match the 200 mm stock thickness.', off_gauge)
    roof_issues = set()
    if corbels and caps:
        top = max(ends(p, 1)[1] for p in corbels)
        seats = [p for p in corbels if abs(ends(p, 1)[1]-top) <= EPS]
        if abs(ends(caps[0], 2)[0]-min(ends(p, 2)[0] for p in seats)) > EPS:
            roof_issues.add(caps[0].id)
        if abs(ends(caps[-1], 2)[1]-max(ends(p, 2)[1] for p in seats)) > EPS:
            roof_issues.add(caps[-1].id)
        for left, right in zip(caps, caps[1:]):
            if abs(ends(left, 2)[1]-ends(right, 2)[0]) > EPS:
                roof_issues.update((left.id, right.id))
    yield ('cap_run', bool(corbels and caps) and not roof_issues,
           'Capstones form a continuous end-to-end roof run.',
           'The capstone run is missing or has a gap, overlap, or misaligned end.',
           sorted(roof_issues))
    off_module = []
    if corbels and caps and not roof_issues:
        lo = min(ends(p, 2)[0] for p in seats)
        hi = max(ends(p, 2)[1] for p in seats)
        count = _stone_count(hi-lo)
        if count >= 2:
            # The cap course alternates with the supporting course. Infer
            # the phase from the first supporting stone, not from the caps.
            first_length = min(p.dimensions[2] for p in seats if abs(ends(p, 2)[0]-lo) <= EPS)
            shifted = first_length > (hi-lo) / count * .75
            expected = _bond(lo, hi, count, shifted)
            off_module = [p.id for p in caps if not any(
                abs(a-start) <= EPS and abs(b-stop) <= EPS
                for a, b in expected for start, stop in (ends(p, 2),))]
    yield ('cap_module', not off_module, 'Capstones follow the alternating full- and half-stone module.',
           'A capstone does not match its longitudinal stone module.', off_module)
    yield ('course_seats', not bad, 'Every stone has continuous longitudinal seating.',
           'A stone lacks continuous seating on the required side or sides.', bad)
    yield ('stone_stock', not stock, 'Stone modules fit the stock envelope.',
           'A stone exceeds the stock envelope.', stock)
    yield ('course_bond', not aligned, 'Internal joints have at least 150 mm lap on each side.',
           'An internal joint aligns with or falls too close to a joint below.', aligned)
    yield ('corbel_inward_step', not wrong_step, 'Corbels step 100 mm inward from their supporting course.',
           'A seated corbel does not step 100 mm inward along its full length.', wrong_step)
