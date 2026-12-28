"""New England saltbox: a two-storey house and a one-storey rear lean-to."""
import math
import sys
from collections import Counter

from .historic import Composer, number, oriented_profile
from .masonry import _clip_horizontal_band, _clip_vertical_band
from .schema import ArchitectInfo
from .sonnet import form

ARCHITECT = ArchitectInfo('saltbox', '1.0.0', 'New England Saltbox Architect')
PRODUCT = STYLE = 'new-england-saltbox'
SIZE = {'width': (7, 20), 'height': (7.4, 9.2), 'depth': (6.5, 10)}
VARIANTS = ('ochre-clapboard', 'red-clapboard')
FRONT, REAR, PLINTH, OVERHANG = 5.3, 2.85, .32, .18
MAX_BAY, LAP = 2.8, .20
CHIMNEY_HALF, CHIMNEY_RUN = .38, .29
KINDS = {'plinth': 'foundation', 'clapboard': 'wall', 'gable': 'wall', 'roof': 'roof',
         'sash': 'window', 'trim': 'beam', 'chimney': 'wall', 'floor': 'floor'}
DEFAULT_SUBSTANCE = 'painted-timber'
SUBSTANCES = {'plinth': 'cast-concrete', 'roof': 'cedar', 'chimney': 'fired-clay-brick',
              'sash': 'window-glass', 'floor': 'softwood'}
FORMS = {PRODUCT: form(PRODUCT, 'Colonial timber house with a continuous rear catslide roof.',
                       (11, 8, 8), VARIANTS, KINDS, lines={}, size=SIZE, front_bay_limit=MAX_BAY)}


def grid(w, h, d, stack):
    x, z = w/2-OVERHANG, d/2-OVERHANG
    # A single pitch continues down the rear extension, not a second roof attached below the ridge.
    peak = h-stack
    pitch = (2*peak-FRONT-REAR)/(2*z)
    ridge = -z+(peak-FRONT)/pitch
    bays = math.ceil(2*x/MAX_BAY) | 1
    return x, z, peak, pitch, ridge, bays


class Saltbox(Composer):
    module = sys.modules[__name__]
    SIZE = (6.5, 20)
    PALETTE = {'plinth': (118, 114, 105, 255), 'roof': (91, 80, 71, 255),
               'trim': (235, 225, 196, 255), 'sash': (65, 96, 108, 255),
               'chimney': (138, 65, 49, 255), 'floor': (149, 105, 70, 255)}

    def compose(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        stack = .74*self.vary('stack', .12)
        x, z, peak, pitch, ridge, bays = grid(w, h, d, stack)
        color = (188, 141, 66, 255) if self.variant == VARIANTS[0] else (136, 62, 51, 255)
        self.PALETTE = {**self.PALETTE, 'clapboard': color, 'gable': color}
        self.member('plinth', -x, x, 0, PLINTH, -z, z)
        spacing = 2*x/bays
        for side, eave in ((-1, FRONT), (1, REAR)):
            def piece(role, a, b, lo, hi, inset, thickness, **tags):
                self.member(role, a, b, lo, hi, side*(z-inset), side*(z-inset-thickness), **tags)

            for i in range(bays):
                a, b = -x+i*spacing, -x+(i+1)*spacing
                center = (a+b)/2
                half = min(.46, spacing*.28)
                door = side == -1 and i == bays//2
                openings = [(PLINTH, 2.48)] if door else [(1.07, 2.37)]
                if side == -1:
                    openings.append((3.57, 4.87))
                cuts = sorted({PLINTH, eave, *(v for opening in openings for v in opening),
                               *(PLINTH+j*LAP for j in range(1, math.ceil((eave-PLINTH)/LAP)))})
                for lo, hi in zip(cuts, cuts[1:]):
                    if hi-lo < 1e-8:
                        continue
                    spans = ((a, center-half), (center+half, b)) if any(
                        v <= (lo+hi)/2 <= u for v, u in openings) else ((a, b),)
                    for left, right in spans:
                        piece('clapboard', left, right, lo, hi, .008 if round((lo-PLINTH)/LAP) % 2 else 0, .16)
                for lo, hi in openings:
                    if not (door and lo == PLINTH):
                        piece('sash', center-half, center+half, lo, hi, .095, .035, side=side, bay=i)
                        for dx in (-half/3, half/3):
                            piece('trim', center+dx-.014, center+dx+.014, lo, hi, .063, .041)
                        for fraction in (.25, .50, .75):
                            y = lo+(hi-lo)*fraction
                            piece('trim', center-half, center+half, y-.017, y+.017, .058, .046)
                        piece('trim', center-half-.065, center+half+.065, lo-.048, lo, -.045, .15)
                    for edge, sign in ((center-half, -1), (center+half, 1)):
                        left, right = sorted((edge, edge+sign*.075))
                        piece('trim', left, right, lo, hi, -.025, .105)
                    piece('trim', center-half-.075, center+half+.075, hi, hi+.078, -.031, .12)

        def top(at):
            return peak-pitch*abs(at-ridge)

        outline = [(-z+.16, PLINTH), (z-.16, PLINTH), (z-.16, top(z-.16)-.12),
                   (ridge, peak-.12), (-z+.16, top(-z+.16)-.12)]
        board_count = math.ceil((2*z-.32)/3)
        stations = [-z+.16+(2*z-.32)*i/board_count for i in range(board_count+1)]
        for a, b in zip(stations, stations[1:]):
            panel = _clip_vertical_band(outline, a, b)
            for course in range(math.ceil((peak-.12-PLINTH)/LAP)):
                lo = PLINTH+course*LAP
                board = _clip_horizontal_band(panel, lo, lo+LAP)
                if len(board) >= 3:
                    for cx in (-x+.085, x-.085):
                        self.mesh('gable', oriented_profile(board, .17-.008*(course % 2), 'z', 0, cx))
        # The upper floor stops where the rear eave would cut into its headroom.
        for i in range(math.ceil((2*x-.34)/.5)):
            a = -x+.17+i*.5
            self.member('floor', a, min(a+.5, x-.17), 2.92, 3.12, -z+.16, ridge+.5)
        chimney_half, chimney_run = CHIMNEY_HALF, CHIMNEY_RUN
        base = peak-.12-pitch*chimney_run
        courses = math.ceil((h-.14-base)/.16)
        for i in range(courses):
            lo, hi = (base+(h-.14-base)*k/courses for k in (i, i+1))
            self.member('chimney', -chimney_half, chimney_half, lo, hi, ridge-chimney_run, ridge+chimney_run)
        self.member('chimney', -.46, .46, h-.14, h, ridge-.37, ridge+.37)
        # Cedar courses are cut around the stack, not buried through it.
        for start, stop in ((-d/2, ridge-chimney_run), (ridge-chimney_run, ridge),
                            (ridge, ridge+chimney_run), (ridge+chimney_run, d/2)):
            near = max(abs(start-ridge), abs(stop-ridge)) <= chimney_run+1e-8
            lanes = ((-w/2, -chimney_half), (chimney_half, w/2)) if near else ((-w/2, w/2),)
            count = math.ceil((stop-start)/.32)
            for j in range(count):
                a, b = (start+(stop-start)*k/count for k in (j, j+1))
                profile = [(a, top(a)-.12), (b, top(b)-.12), (b, top(b)), (a, top(a))]
                for left, right in lanes:
                    panels = math.ceil((right-left)/1.5)
                    for k in range(panels):
                        span = (right-left)/panels
                        self.mesh('roof', oriented_profile(profile, span, 'z', 0, left+(k+.5)*span))
        return self.document({'front_bays': bays, 'ridge_z': ridge, 'roof_pitch': pitch})


def build_document(request):
    return Saltbox(request).compose()


def random_controls(product, rng):
    return {key: round(rng.uniform(*limits), 2) for key, limits in SIZE.items()}


def rule_checks(document, form):
    parts = document.placements
    front = [p for p in parts if p.role == 'sash' and p.position[2] < 0]
    stacks = Counter(round(p.position[0], 6) for p in front)
    plinth = next((p for p in parts if p.role == 'plinth'), None)
    bay_count = math.ceil(plinth.dimensions[0]/MAX_BAY) | 1 if plinth else 0
    yield ('ordered_front', len(stacks) == bay_count and stacks.get(0) == 1
           and all(n == (1 if x == 0 else 2) and -x in stacks for x, n in stacks.items()),
           'Front sashes stack around a centered entrance.', 'The ordered front sash grid is incomplete.', [])

    # Recover the slopes from the roof solids, independent of the design metadata.
    courses = [p for p in parts if p.role == 'roof']
    rows = {}
    bad = []
    for p in courses:
        ends = []
        for side in (-1, 1):
            ys = [y for _, y, z in p.parameters.get('vertices', ()) if abs(z-side*.5) < 1e-6]
            if ys:
                ends.append(round(p.position[1]+max(ys)*p.dimensions[1], 7))
        if len(ends) != 2:
            bad.append(p.id)
            continue
        z0, z1 = (round(p.position[2]+k*p.dimensions[2]/2, 7) for k in (-1, 1))
        x0, x1 = (round(p.position[0]+k*p.dimensions[0]/2, 7) for k in (-1, 1))
        rows.setdefault((z0, z1, *ends), []).append((x0, x1))
    ordered = sorted(rows)
    good = bool(ordered) and not bad and plinth is not None
    if good:
        pitch = [(y1-y0)/(b-a) for a, b, y0, y1 in ordered]
        ridge = next((i for i, slope in enumerate(pitch) if slope < 0), 0)
        width = round(plinth.dimensions[0]/2+OVERHANG, 7)
        depth = round(plinth.dimensions[2]/2+OVERHANG, 7)
        good = (0 < ridge < len(ordered) and ordered[0][0] == -depth and ordered[-1][1] == depth
                and ordered[ridge][0] < 0 and all(abs(s-abs(pitch[0])) < 2e-5 for s in map(abs, pitch))
                and all(s < 0 for s in pitch[ridge:])
                and all(a[1] == b[0] and a[3] == b[2] for a, b in zip(ordered, ordered[1:])))
        stack = next((p for p in parts if p.role == 'chimney' and p.dimensions[0] < .8), None)
        good = good and stack is not None and abs(stack.position[2]-ordered[ridge][0]) < 1e-6
        for row, intervals in rows.items():
            stations = sorted(intervals)
            gaps = [(a[1], b[0]) for a, b in zip(stations, stations[1:]) if a[1] != b[0]]
            if (stations[0][0] != -width or stations[-1][1] != width or gaps != (
                    [(-CHIMNEY_HALF, CHIMNEY_HALF)] if stack and abs((row[0]+row[1])/2-stack.position[2]) < stack.dimensions[2]/2 else [])):
                good = False
    yield ('catslide_roof', good, 'Continuous equal-pitch slopes with a longer rear run.',
           'The saltbox roof has a gap, reversed slope, or misplaced ridge.', bad)
