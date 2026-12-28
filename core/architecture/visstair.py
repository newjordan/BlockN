"""Late-medieval vice stair: integral tread and newel stones in a cutaway turret."""
import math
import sys

from core.architectural_geometry import extrude_profile
from .historic import Composer, _bond, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('visstair', '1.0.0', 'Gothic Vice Stair Turret Architect')
PRODUCT = STYLE = 'gothic-vice-stair-turret'
SIZE = {'width': (3.4, 4.6), 'height': (3.8, 8.0), 'depth': (3.4, 4.6)}
VARIANTS = ('pale-limestone', 'red-sandstone')
KINDS = dict(plinth='floor', tread='floor', shell='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Cutaway turret with a helix of integral tread-and-newel stones.',
                       (3.8, 5.4, 3.8), VARIANTS, KINDS, size=SIZE,
                       lines={'hand': ('clockwise', 'counterclockwise')})}
PLINTH = .18
NEWEL = .21


def tread_mesh(radius, start, turn, bottom, rise):
    """One concave plan, with the full spindle and the going cut from one stone."""
    def arc(r, a, span, n):
        return [(r*math.cos(a+span*i/n), r*math.sin(a+span*i/n)) for i in range(n+1)]

    sweep = math.tau/turn
    plan = arc(radius, start, sweep, 4) + arc(NEWEL, start+sweep, math.tau-sweep, (turn-1)*4)
    mesh = extrude_profile(plan, rise)
    # Map profile XY to world XZ, reversing the extrusion axis to preserve winding.
    v = mesh.vertices.copy()
    mesh.vertices = v[:, [0, 2, 1]] * (1, -1, 1) + (0, bottom+rise/2, 0)
    return mesh


class ViceStair(Composer):
    module = sys.modules[__name__]
    SIZE = (3.4, 8)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        radius = min(self.w, self.d)/2 - .49
        count = round((self.h-PLINTH)/(.178*self.vary('riser-target', .035)))
        rise = (self.h-PLINTH)/count
        turn = 14 if self.vary('turn-density', .12) < 1 else 15
        hand = 1 if verse(self.request)['hand'] == 'clockwise' else -1
        return radius, count, rise, turn, hand

    def substance(self, role, kind):
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        radius, count, rise, turn, hand = self.layout()
        self.PALETTE = (dict(plinth=(143, 104, 86, 255), shell=(167, 105, 78, 255), tread=(190, 131, 101, 255))
                        if self.variant == VARIANTS[1] else
                        dict(plinth=(164, 155, 133, 255), shell=(191, 180, 156, 255), tread=(216, 204, 177, 255)))
        for row, (za, zb) in enumerate(_bond(-self.d/2, self.d/2, math.ceil(self.d/.64), False)):
            for xa, xb in _bond(-self.w/2, self.w/2, math.ceil(self.w/.69), row%2):
                self.member('plinth', xa, xb, 0, PLINTH, za, zb)
        sweep = math.tau/turn
        for i in range(count):
            start = -math.pi/2 + hand*i*sweep - sweep/2
            self.mesh('tread', tread_mesh(radius, start, turn, PLINTH+i*rise, rise), step=i)

        # The missing front half is the section cut, not a second circulation opening.
        # Tread tips embed slightly in the surviving wall to depict their bearing.
        rows = math.ceil((self.h-PLINTH)/.29)
        # Use a common angular grid on both faces, including staggered joints.
        units = math.ceil(math.pi*(radius+.36)/.62)
        for row, (ya, yb) in enumerate(_bond(PLINTH, self.h, rows, False)):
            for a, b in _bond(0, math.pi, units, row%2):
                self.mesh('shell', sector_mesh(0, 0, radius-.025, radius+.36, a, b, ya, yb,
                                               segments=round((b-a)*units/math.pi*8)), course=row)
        return self.document({'riser': rise, 'steps': count, 'steps_per_turn': turn,
                              'same_angle_headroom': (turn-1)*rise, 'hand': verse(self.request)['hand']})


def random_controls(product, rng):
    controls = roll(FORMS[product], rng)
    controls['depth'] = controls['width']
    return controls


def substances_for(form):
    return {'limestone', 'sandstone'}


def build_document(request):
    return ViceStair(request).compose()


def rule_checks(document, form):
    _, count, rise, turn, _ = ViceStair(document.request).layout()
    treads = [p for p in document.placements if p.role == 'tread']
    ordered = sorted(treads, key=lambda p: p.position[1])
    correct = len(treads) == count and all(
        p.parameters.get("step") == i and math.isclose(p.position[1], PLINTH+(i+.5)*rise, abs_tol=1e-8)
        for i, p in enumerate(ordered))
    yield ('continuous_stair', correct, 'One integral stone at every riser.',
           'The stair has a missing, duplicated, or displaced tread.', [p.id for p in treads])
    yield ('turn_headroom', (turn-1)*rise >= 2, 'Same-angle vertical clearance is at least 2 m.',
           'The next turn is too close overhead.', [])
