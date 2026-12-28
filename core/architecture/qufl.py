"""Musandam bayt al-qufl: a low stone store with a sunken chamber."""
from math import ceil
import sys

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('qufl', '1.0.0', 'Musandam Bayt al-Qufl Architect')
PRODUCT = STYLE = 'musandam-bayt-al-qufl'
SIZE = dict(width=(3.2, 4.6), height=(2.3, 3.1), depth=(4.0, 9.0))
PROFILES = ('shallow-cellar', 'deep-cellar')
VARIANTS = ('pale-limestone', 'iron-stained-limestone')
KINDS = dict(floor='floor', wall='wall', lintel='beam', step='stair',
             joist='beam', decking='roof', earth='roof')
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = dict(joist='hardwood', decking='hardwood', earth='earth-fill')
FORMS = {PRODUCT: form(PRODUCT, 'A low Musandam stone store with a sunken chamber.',
                       (3.8, 2.6, 5.8), VARIANTS, KINDS, size=SIZE,
                       lines={'cellar': PROFILES})}
SKIN, FLOOR, DOOR = .55, .12, .72


class Qufl(Composer):
    module = sys.modules[__name__]
    SIZE = (2.3, 9.0)

    def compose(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        profile = verse(self.request)['cellar']
        risers = 4 if profile == PROFILES[1] else 2
        rise, tread = .17, .27
        grade = FLOOR + risers * rise
        head = grade + .91
        x, z = w/2, d/2
        roof = h-.34
        stone = (177, 164, 140) if self.variant == VARIANTS[0] else (149, 112, 87)
        self.PALETTE = dict.fromkeys(KINDS, (*stone, 255))
        self.PALETTE.update(joist=(80, 55, 34, 255), decking=(113, 82, 54, 255),
                            earth=(147, 124, 92, 255) if self.variant == VARIANTS[0]
                            else (121, 86, 62, 255))
        self.slab('floor', -x, x, -z, z, 0, FLOOR, module=.48)

        # Full-width end walls alternate corner ownership with the returns.
        course = 0
        bands = (FLOOR, grade, head, head+.17, roof)
        target = self.pick('stone-length', (.43, .49, .54))
        for low, high in zip(bands, bands[1:]):
            for a, b in _bond(low, high, ceil((high-low)/.24), False):
                end_first = course % 2 == 0
                sx, sz = (x, z-SKIN) if end_first else (x-SKIN, z)
                front_runs = [(-sx, sx)]
                if grade <= a < head+.17:
                    cut = DOOR/2 + (.19 if a >= head else 0)
                    front_runs = [(-sx, -cut), (cut, sx)]

                def stone_run(runs, transverse, start, stop):
                    for l, r in runs:
                        for u, v in _bond(l, r, ceil((r-l)/target), bool(course % 2)):
                            shade = self.pick(f'wall-{self.counts["wall"]}', (-14, -7, 0, 6, 11))
                            self.PALETTE['wall'] = tuple(c+shade for c in stone)+(255,)
                            if transverse:
                                self.member('wall', u, v, a, b, start, stop, course=course)
                            else:
                                self.member('wall', start, stop, a, b, u, v, course=course)

                stone_run(front_runs, True, -z, -z+SKIN)
                stone_run([(-sx, sx)], True, z-SKIN, z)
                for l, r in ((-x, -x+SKIN), (x-SKIN, x)):
                    stone_run([(-sz, sz)], False, l, r)
                course += 1
        self.member('lintel', -DOOR/2-.19, DOOR/2+.19, head, head+.17, -z, -z+SKIN)
        for i in range(risers-1):
            a = -z+SKIN+i*tread
            self.member('step', -DOOR/2, DOOR/2, FLOOR, grade-(i+1)*rise, a, a+tread)

        # Transverse timbers carry longitudinal decking, not one stretched roof mesh.
        bays = ceil((d-.40)/.58)
        for i in range(bays+1):
            c = -z+.20+(d-.40)*i/bays
            self.member('joist', -x+.09, x-.09, roof-.11, roof+.12, c-.073, c+.073)
        for a,b in _bond(-x, x, ceil(w/.22), False):
            self.member('decking', a, b, roof+.12, roof+.17, -z, z)
        self.member('earth', -x, x, roof+.17, h, -z, z)
        return self.document(dict(cellar=profile, exterior_grade=grade, roof_bays=bays))


def build_document(request):
    return Qufl(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    parts = document.placements
    lintels = [p for p in parts if p.role == 'lintel']
    good = False
    if len(lintels) == 1:
        lintel = lintels[0]
        head = lintel.position[1]-lintel.dimensions[1]/2
        grade = head-.91
        good = not any(p.role == 'wall' and abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-7
                       and abs(p.position[2]-lintel.position[2]) < SKIN/2
                       and p.position[1]+p.dimensions[1]/2 > grade+1e-7
                       and p.position[1]-p.dimensions[1]/2 < head-1e-7 for p in parts)
    yield ('qufl_clear_hatch', good, 'The low hatch is clear below its lintel.',
           'The hatch is blocked or lacks its lintel.', [p.id for p in lintels])
