"""Pompeian street fragment: cambered paving, raised walks and stepping stones."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, verse

ARCHITECT = ArchitectInfo('pompeianstreet', '1.0.0', 'Pompeian Street Architect')
PRODUCT = STYLE = 'pompeian-stepping-stone-street'
SIZE = {'width': (5, 9), 'height': (.4, .72), 'depth': (6, 24)}
VARIANTS = ('basalt-and-limestone', 'basalt-and-tuff')
KINDS = dict(sett='floor', curb='floor', flag='floor', stepping_stone='floor')
FORMS = {PRODUCT: form(PRODUCT, 'Cambered basalt street with raised walks and open crossing gaps.',
                       (6.4, .52, 12), VARIANTS, KINDS, size=SIZE,
                       lines={'crossings': ('central', 'paired')}, reroll_precision={'height': 2})}


class PompeianStreet(Composer):
    module = sys.modules[__name__]
    SIZE = (.4, 24)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        edge = self.w/2 - 1.05
        count = max(3, round(2*edge/1.10))
        pitch = 2*edge/(count+1)
        width = .60*pitch
        stations = (0,) if verse(self.request)['crossings'] == 'central' else (-.29*self.d, .29*self.d)
        return edge, pitch, width, count, stations

    def substance(self, role, kind):
        if role in ('sett', 'stepping_stone'):
            return 'basalt'
        return 'tuff' if self.variant == VARIANTS[1] and role == 'flag' else 'limestone'

    def compose(self):
        edge, pitch, stone_w, count, stations = self.layout()
        self.PALETTE = dict(curb=(187, 176, 151, 255), stepping_stone=(90, 91, 88, 255),
                            flag=(151, 113, 81, 255) if self.variant == VARIANTS[1] else (166, 156, 135, 255))
        length = .72*self.vary('sett-length', .16)
        crown = .07*self.vary('camber', .20)

        def elevation(x):
            return self.h-.23+crown*(1-abs(x)/edge)

        # The crown is a joint between the two pitched surfaces, not a step.
        for side in (-1, 1):
            for j, (za, zb) in enumerate(_bond(-self.d/2, self.d/2, ceil(self.d/length), False)):
                for k, (a, b) in enumerate(_bond(0, edge, ceil(edge/.50), j%2)):
                    x0, x1 = sorted((side*a, side*b))
                    shade = (j*13+k*7+side) % 19
                    self.PALETTE['sett'] = (64+shade, 65+shade, 65+shade, 255)
                    self.mesh('sett', oriented_profile(
                        [(x0, 0), (x1, 0), (x1, elevation(x1)), (x0, elevation(x0))],
                        zb-za, 'x', 0, (zb+za)/2), course=j)
            for role, a, b, bond, shifted in (
                ('curb', edge, edge+.19, .85, False),
                ('flag', edge+.19, self.w/2, .67, True),
            ):
                x0, x1 = sorted((side*a, side*b))
                for za, zb in _bond(-self.d/2, self.d/2, ceil(self.d/bond), shifted):
                    self.member(role, x0, x1, 0, self.h, za, zb)
        for row, z in enumerate(stations):
            for index in range(count):
                x = -edge+pitch*(index+1)
                a, b = x-stone_w/2, x+stone_w/2
                bottom = [(a, elevation(a))]
                if a < 0 < b:
                    bottom.append((0, elevation(0)))
                bottom.append((b, elevation(b)))
                self.mesh('stepping_stone', oriented_profile(
                    bottom+[(b, self.h), (a, self.h)], .64, 'x', 0, z), crossing=row, index=index)
        return self.document({'crossing_count': len(stations), 'stones_per_crossing': count,
                              'road_camber': crown, 'carriageway_width': 2*edge})


def substances_for(form):
    return {'basalt', 'limestone', 'tuff'}


def build_document(request):
    return PompeianStreet(request).compose()


def random_controls(product, rng):
    # The vertical envelope is deliberately sub-metre, unlike standard sonnets.
    return {key: rng.uniform(*span) for key, span in SIZE.items()}


def rule_checks(document, form):
    street = PompeianStreet(document.request)
    edge, pitch, width, count, stations = street.layout()
    stones = [p for p in document.placements if p.role == 'stepping_stone']
    expected = {(row, i) for row in range(len(stations)) for i in range(count)}
    actual = {(p.parameters.get('crossing'), p.parameters.get('index')) for p in stones}
    yield ('complete_crossings', actual == expected and len(stones) == len(expected),
           'Every crossing has its complete set of stepping stones.',
           'A stepping stone is missing or duplicated.', [p.id for p in stones])
    gaps = [-edge+(i+.5)*pitch for i in range(count+1)]
    blockers = [p.id for p in document.placements
                if p.role != 'sett' and p.position[1]+p.dimensions[1]/2 > street.h-.13
                and any(abs(p.position[2]-z) < p.dimensions[2]/2+.24 for z in stations)
                and any(abs(p.position[0]-x) < p.dimensions[0]/2+.2*(pitch-width) for x in gaps)]
    yield ('clear_crossing_gaps', not blockers, 'The gaps between stones are open.',
           'A member blocks a crossing gap.', blockers)
