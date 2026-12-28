"""Middle Byzantine Greek cloisonné: individual ashlar cells framed in brick."""
from math import ceil
import sys

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, verse

ARCHITECT = ArchitectInfo('cloisonne', '1.0.0', 'Byzantine Cloisonné Masonry Architect')
PRODUCT = STYLE = 'byzantine-cloisonne-wall'
SIZE = dict(width=(2.4, 8.), height=(1.4, 3.6), depth=(.36, .68))
VARIANTS = ('limestone-and-red-brick', 'tuff-and-umber-brick')
PROFILES = ('single-bed', 'double-bed')
KINDS = dict(ashlar='wall', head_tile='wall', bed_brick='wall', backing='wall', coping='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Staggered stone cells enclosed by upright tiles and horizontal brick beds.',
                       (5.2, 2.4, .48), VARIANTS, KINDS, size=SIZE,
                       lines={'brick-bands': PROFILES}, reroll_precision=dict.fromkeys(SIZE, 2))}
CAP, SKIN, TILE, BRICK, JOINT = .15, .11, .039, .043, .007


class Cloisonne(Composer):
    module = sys.modules[__name__]
    SIZE = (.36, 8.)

    def substance(self, role, kind):
        if role == 'backing':
            return 'lime-mortar'
        if role in ('head_tile', 'bed_brick'):
            return 'fired-clay-brick'
        return 'limestone' if self.variant == VARIANTS[0] else 'tuff'

    def compose(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        beds = 1 + (verse(self.request)['brick-bands'] == PROFILES[1])
        belt = beds * (BRICK + JOINT)
        # One extra belt below the first stone lift closes every cell at its foot.
        lifts = ceil((self.h-CAP-belt)/(.30+belt))
        stone_h = (self.h-CAP-(lifts+1)*belt)/lifts
        x, z = self.w/2, self.d/2
        a, b = -x+TILE, x-TILE
        cells = ceil((b-a)/(.55*self.vary('cell-module', .09)))
        bricks = ceil((b-a)/.27)
        pale = self.variant == VARIANTS[0]
        stone = (195, 181, 152) if pale else (159, 139, 111)
        clay = (153, 68, 45) if pale else (120, 68, 52)
        self.PALETTE = {'coping': (*stone, 255), 'backing': (146, 132, 111, 255)}

        def tint(role, base, key):
            tone = round(50*(self.vary(key, .24)-1))
            self.PALETTE[role] = tuple(c+tone for c in base)+(255,)

        def layer(role, lo, hi, row, spans):
            # A recessed backing is continuous behind the two independently laid faces.
            for u, v in _bond(a, b, ceil((b-a)/.60), row % 2):
                self.member('backing', u, v, lo, hi, -z+SKIN, z-SKIN, row=row, layer=role)
            for edge, u, v in ((-1, -x, a), (1, b, x)):
                returned = 'head_tile' if role == 'ashlar' else role
                tint(returned, clay, f'return-{role}-{row}-{edge}')
                self.member(returned, u, v, lo, hi-JOINT, -z, z, row=row, return_edge=edge)
            for face in (-1, 1):
                outer = sorted((face*(z-SKIN), face*z))
                # Recessed lime joints support the visual separation of the units.
                r0, r1 = sorted((face*(z-SKIN), face*(z-.016)))
                for i, (u, v) in enumerate(spans(face)):
                    self.member('backing', u, v, hi-JOINT, hi, r0, r1, row=row, face=face)
                    start = u+JOINT/2 if role == 'bed_brick' else u+JOINT/2+(TILE if i else 0.)
                    if role == 'ashlar' and i:
                        tint('head_tile', clay, f'head-{row}-{face}-{i}')
                        self.member('head_tile', u, u+TILE, lo, hi-JOINT, *outer,
                                    row=row, face=face, cell=i)
                    joint_start = start-JOINT/2
                    if start > u:
                        self.member('backing', joint_start, start, lo, hi-JOINT, r0, r1,
                                    row=row, face=face)
                    self.member('backing', v-JOINT/2, v, lo, hi-JOINT, r0, r1,
                                row=row, face=face)
                    tint(role, stone if role == 'ashlar' else clay, f'{role}-{row}-{face}-{i}')
                    self.member(role, start, v-JOINT/2, lo, hi-JOINT, *outer,
                                row=row, face=face, cell=i)

        for lift in range(lifts+1):
            y = lift*(stone_h+belt)
            for bed in range(beds):
                row = lift*beds+bed
                low = y+bed*(BRICK+JOINT)
                layer('bed_brick', low, low+BRICK+JOINT, row,
                      lambda face: _bond(a, b, bricks, (row+(face < 0)) % 2))
            if lift < lifts:
                layer('ashlar', y+belt, y+belt+stone_h, lift,
                      lambda face: _bond(a, b, cells, (lift+(face < 0)) % 2))
        for i, (u, v) in enumerate(_bond(-x, x, ceil(self.w/.65), False)):
            self.member('coping', u, v, self.h-CAP, self.h, -z, z, stone=i)
        return self.document(dict(stone_lifts=lifts, nominal_cells=cells, brick_beds=beds))


def build_document(request):
    return Cloisonne(request).compose()


def random_controls(product, rng):
    return {key: rng.uniform(*span) for key, span in SIZE.items()}


def substances_for(form):
    return {'limestone', 'tuff', 'fired-clay-brick', 'lime-mortar'}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    changed = sorted(key for key in expected.keys() | actual.keys() if expected.get(key) != actual.get(key))
    yield ('cloisonne_cells', not changed and len(actual) == len(document.placements),
           'Staggered stone cells retain their fitted brick frames.',
           'A brick, stone, or backing member is missing, duplicated or altered.', changed)
