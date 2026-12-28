"""Industrial brick weaving sheds, laid out around north-light roof bays."""
import math
import sys

from .historic import Composer, Voids, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form

ARCHITECT = ArchitectInfo('northlight', '1.0.0', 'North-light Weaving Shed Architect')
STYLE = 'industrial-northlight'
DEFAULT_SUBSTANCE = 'fired-clay-brick'
PRODUCT = 'north-light-weaving-shed'
SIZE = {'width': (8, 60), 'height': (5, 9), 'depth': (8, 48)}
MAX_BAY = 4.
MAX_TOOTH = 6.
SKIN = .14
KINDS = {'floor': 'foundation', 'brickwork': 'wall', 'window': 'window',
         'beam': 'beam', 'column': 'column', 'roof': 'roof',
         'north_light': 'window', 'end_closure': 'wall', 'transom': 'beam'}
SUBSTANCES = {'floor': 'cast-concrete', 'brickwork': 'fired-clay-brick', 'window': 'window-glass',
              'beam': 'wrought-iron', 'column': 'wrought-iron', 'roof': 'slate',
              'north_light': 'window-glass', 'end_closure': 'fired-clay-brick', 'transom': 'wrought-iron'}
FORMS = {PRODUCT: form(PRODUCT, 'Brick weaving shed with repeated north-facing daylight monitors.',
                       (20, 6, 18), ('weaving-hall',), KINDS.keys()-{'transom'}, lines={}, size=SIZE,
                       max_beam_bay=MAX_BAY, max_roof_pitch_run=MAX_TOOTH, north_axis='-Z')}


class Shed(Composer):
    module = sys.modules[__name__]
    SIZE = (5, 60)
    PALETTE = {'brickwork': (154, 84, 65, 255), 'end_closure': (154, 84, 65, 255),
               'roof': (61, 72, 79, 255), 'window': (116, 158, 168, 255),
               'north_light': (153, 196, 202, 255), 'beam': (53, 61, 59, 255),
               'column': (53, 61, 59, 255), 'transom': (53, 61, 59, 255), 'floor': (165, 156, 143, 255)}

    def compose(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        bays = math.ceil(w / MAX_BAY)
        teeth = math.ceil(d / MAX_TOOTH)
        if d / (teeth + 1) >= 3.0:
            teeth += self.pick('extra_monitor', (0, 1))
        xs = [-w/2 + w*i/bays for i in range(bays+1)]
        zs = [-d/2 + d*i/teeth for i in range(teeth+1)]
        eave = h - (h * .25 * self.vary('monitor_rise', .14))
        t = .34
        self.member('floor', xs[0], xs[-1], 0, .2, zs[0], zs[-1])
        openings = Voids(.2)
        for i, (a, b) in enumerate(zip(xs, xs[1:])):
            x, half = (a+b)/2, (b-a)*.31
            if i == bays//2:
                openings.rect(x, 2*half, .2, 2.45, 'entry')
            else:
                head = eave - .55
                openings.rect(x, 2*half, 1., head-1., f'window-{i}')
                count = math.ceil((head-1.)/2.4)
                for j in range(count):
                    lo, hi = (1.+(head-1.)*k/count for k in (j, j+1))
                    if j:
                        self.member('transom', x-half, x+half, lo-.025, lo+.025, zs[0]+.13, zs[0]+.23)
                    self.member('window', x-half, x+half, lo+(.025 if j else 0),
                                hi-(.025 if j < count-1 else 0), zs[0]+.16, zs[0]+.20)
        self.shell('brickwork', xs[0], xs[-1], zs[0], zs[-1], .2, eave, t,
                   openings={'f': openings.specs})
        for a, b in zip(zs, zs[1:]):
            for x in xs[1:-1]:
                z = a+.09
                self.member('column', x-.09, x+.09, .2, eave-.24, z-.09, z+.09)
            for left, right in zip(xs, xs[1:]):
                self.member('beam', left, right, eave-.24, eave, a, a+.18)
                self.member('north_light', left, right, eave, h-SKIN, a, a+.045)
                # Lay separate bounded slate courses, from ridge down to valley.
                count = math.ceil(math.hypot(b-a, h-eave) / 1.2)
                for j in range(count):
                    z0, z1 = (a+(b-a)*k/count for k in (j, j+1))
                    y0, y1 = (h-(h-eave)*k/count for k in (j, j+1))
                    profile = [(z0, y0-SKIN), (z1, y1-SKIN), (z1, y1), (z0, y0)]
                    self.mesh('roof', oriented_profile(profile, right-left, 'z', 0, (left+right)/2))
            # Triangular end infill, panelized under the sloping roof soffit.
            end = b-SKIN*(b-a)/(h-eave)
            count = math.ceil((end-a)/1.8)
            for j in range(count):
                left, right = (a+(end-a)*k/count for k in (j, j+1))
                top = lambda z: h-SKIN-(h-eave)*(z-a)/(b-a)
                panel = [(left, eave), (right, eave)]
                if j < count-1:
                    panel.append((right, top(right)))
                panel.append((left, top(left)))
                for x in (xs[0]+t/2, xs[-1]-t/2):
                    self.mesh('end_closure', oriented_profile(panel, t, 'z', 0, x))
        return self.document({'bays': bays, 'roof_teeth': teeth, 'north_axis': '-Z'})


def build_document(request):
    return Shed(request).compose()


def random_controls(product, rng):
    return {key: rng.randint(*limits) for key, limits in SIZE.items()}


def rule_checks(document, form):
    def bounds(p, axis):
        return tuple(round(p.position[axis] + sign*p.dimensions[axis]/2, 7) for sign in (-1, 1))

    def key(p):
        return (*bounds(p, 0), bounds(p, 2)[0])

    roofs = [p for p in document.placements if p.role == 'roof']
    lights = [p for p in document.placements if p.role == 'north_light']
    beams = [p for p in document.placements if p.role == 'beam']
    floor = next((p for p in document.placements if p.role == 'floor'), None)
    def tiles(intervals, span):
        intervals = sorted(intervals)
        return (bool(intervals) and (intervals[0][0], intervals[-1][1]) == span
                and all(a[1] == b[0] for a, b in zip(intervals, intervals[1:])))

    bad_pitch = []
    columns = {}
    for roof in roofs:
        vertices = roof.parameters.get('vertices', ())
        if (not vertices or any(v[2] > -.499999 for v in vertices if v[1] > .499999)
                or roof.dimensions[0] > MAX_BAY+1e-6):
            bad_pitch.append(roof.id)
        columns.setdefault(bounds(roof, 0), []).append(roof)
    yield ('north_pitch', bool(roofs) and not bad_pitch, 'Slate courses fall away from the north light.',
           'A slate course is reversed or exceeds the structural bay.', bad_pitch)

    # Recover the monitor rows from the openings, not the emitted metadata.
    light_keys = {key(p): p for p in lights}
    beam_keys = {key(p): p for p in beams}
    rows = sorted({bounds(p, 2)[0] for p in lights})
    if floor is not None:
        rows.append(bounds(floor, 2)[1])
    seen = set()
    bad = []
    for band, panels in columns.items():
        panels.sort(key=lambda p: bounds(p, 2))
        if floor is None or not tiles([bounds(p, 2) for p in panels], bounds(floor, 2)):
            bad.extend(p.id for p in panels)
        by_start = {bounds(p, 2)[0]: p for p in panels}
        for start, end in zip(rows, rows[1:]):
            k = (*band, start)
            seen.add(k)
            roof, light, beam = by_start.get(start), light_keys.get(k), beam_keys.get(k)
            tooth = [p for p in panels if start <= bounds(p, 2)[0] < end]
            if (not roof or not light or not beam or not tiles([bounds(p, 2) for p in tooth], (start, end))
                    or abs(bounds(light, 1)[1] - (bounds(roof, 1)[1]-SKIN)) > 1e-6
                    or bounds(light, 1)[0] != bounds(beam, 1)[1]
                    or abs(bounds(tooth[-1], 1)[0] + SKIN - bounds(beam, 1)[1]) > 1e-6
                    or any(abs(bounds(a, 1)[0]+SKIN-bounds(b, 1)[1]) > 1e-6 for a, b in zip(tooth, tooth[1:]))):
                bad.extend(p.id for p in tooth)
                if light:
                    bad.append(light.id)
    ok = (floor is not None and len(rows) >= 2 and rows[0] == bounds(floor, 2)[0]
          and all(0 < b-a <= MAX_TOOTH+1e-6 for a, b in zip(rows, rows[1:]))
          and tiles(columns, bounds(floor, 0)) and len(light_keys) == len(lights) == len(beams)
          and seen == light_keys.keys() == beam_keys.keys() and not bad)
    yield ('daylight_grid', ok, 'Roof courses tile the plan with beam-supported clerestories.',
           'A roof course, clerestory or beam is missing or misaligned.', sorted(set(bad)))
