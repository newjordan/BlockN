"""A corbelled castle privy with an open vertical drop, shown in cutaway."""
from collections import Counter
import sys

from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('garderobe', '1.0.0', 'Medieval Corbelled Garderobe Architect')
PRODUCT = STYLE = 'medieval-corbelled-garderobe'
SIZE = dict(width=(3.2, 6.4), height=(4.3, 8.2), depth=(3.4, 4.8))
VARIANTS = ('pale-limestone', 'red-sandstone')
PROFILES = ('three-offsets', 'four-offsets')
KINDS = dict(host_wall='wall', threshold='floor', corbel='wall', apron='wall',
             floor='floor', cheek='wall', seat='wall', front_wall='wall',
             door_lintel='wall', slit_lintel='wall', cover='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Castle wall cutaway with a corbelled privy and open vertical drop.',
                       (4.2, 5.6, 3.8), VARIANTS, KINDS, size=SIZE,
                       lines={'corbel-profile': PROFILES})}


class Garderobe(Composer):
    module = sys.modules[__name__]
    SIZE = (3.2, 8.2)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        return (.39 * self.vary('door-half-width', .08),
                3 + (verse(self.request)['corbel-profile'] == 'four-offsets'))

    def substance(self, role, kind):
        return 'sandstone' if self.variant == VARIANTS[1] else 'limestone'

    def compose(self):
        door, steps = self.layout()
        edge, rear = self.w/2, self.d/2
        front = -rear
        face = front+1.42
        floor = self.h-2.58
        head = floor+1.92
        seat = floor+.48
        half, inner = .79, .49
        shaft0, shaft1 = front+.37, front+.70
        shaft = .165
        red = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (168, 111, 87, 255) if red else (186, 176, 151, 255))
        self.PALETTE.update(dict.fromkeys(('door_lintel', 'corbel', 'cover', 'seat'),
                                         (196, 135, 107, 255) if red else (220, 210, 185, 255)))

        def course(role, a, b, y0, y1, z0, z1):
            self.ashlar(role, ((a+b)/2, (y0+y1)/2, (z0+z1)/2), (b-a, y1-y0, z1-z0))

        course('host_wall', -edge, edge, 0, floor-.19, face, rear)
        self.slab('threshold', -door, door, face, rear, floor-.19, floor, module=.8)
        bearing = door+.21
        for a, b in ((-edge, -bearing), (bearing, edge)):
            course('host_wall', a, b, floor-.19, head+.21, face, rear)
        for a, b in ((-bearing, -door), (door, bearing)):
            course('host_wall', a, b, floor-.19, head, face, rear)
        for i in range(3):
            z0 = face+(rear-face)*i/3
            z1 = face+(rear-face)*(i+1)/3
            self.member('door_lintel', -bearing, bearing, head, head+.21, z0, z1,
                        unit='dressed_lintel')
        course('host_wall', -edge, edge, head+.21, self.h, face, rear)

        # The two stepped stone stacks leave a clear discharge between them.
        for a, b in ((-half, -inner), (inner, half)):
            for i in range(steps):
                y0 = floor-.21-.24*(steps-i)
                reach = .42 + (1.42-.42)*i/(steps-1)
                # The root is represented by the adjoining host-wall masonry.
                self.member('corbel', a, b, y0, y0+.24, face-reach, face,
                            unit='dressed_corbel', step=i)
            course('cheek', a, b, floor-.21, self.h-.19, front, face)
        self.member('apron', -inner, inner, floor-.21, floor, front, front+.30,
                    unit='bearing_stone')

        def pierced(role, y0, y1, z_end):
            # Four separately fitted members surround the rectangular drop.
            for a, b, c, d in ((-inner, inner, front+.30, shaft0),
                                (-inner, -shaft, shaft0, shaft1),
                                (shaft, inner, shaft0, shaft1),
                                (-inner, inner, shaft1, z_end)):
                if role == 'floor':
                    self.slab(role, a, b, c, d, y0, y1, module=.82)
                else:
                    self.member(role, a, b, y0, y1, c, d, unit='fitted_seat_stone')

        pierced('floor', floor-.21, floor, face)
        # Build the seat's cheeks up to the cap, leaving the same drop below it.
        pierced('seat', floor, seat-.12, front+.84)
        pierced('seat', seat-.12, seat, front+.84)
        slit = .105
        course('front_wall', -inner, inner, floor, floor+1.05, front, front+.30)
        for a, b in ((-inner, -slit), (slit, inner)):
            course('front_wall', a, b, floor+1.05, floor+1.66, front, front+.30)
        self.member('slit_lintel', -inner, inner, floor+1.66, floor+1.84, front, front+.30,
                    unit='dressed_lintel')
        course('front_wall', -inner, inner, floor+1.84, self.h-.19, front, front+.30)
        for i in range(3):
            self.member('cover', -half, half, self.h-.19, self.h,
                        front+1.42*i/3, front+1.42*(i+1)/3, unit='cover_slab')
        return self.document(dict(door_width=2*door, corbel_offsets=steps, floor_height=floor,
                                  drop_width=2*shaft, drop_depth=shaft1-shaft0))


def build_document(request):
    return Garderobe(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'sandstone'}


def rule_checks(document, form):
    bay = Garderobe(document.request)
    door, _ = bay.layout()
    floor = bay.h-2.58
    front = -bay.d/2
    key = lambda p: (p.role, p.block_type, p.position, p.dimensions, p.substance)
    expected = Counter(map(key, bay.compose().placements))
    actual = Counter(key(p) for p in document.placements if p.role in KINDS)
    yield ('garderobe_fitted_members', actual == expected, 'The bonded wall and fitted privy are complete.',
           'Garderobe members are missing, duplicated or altered.', [])
    voids = (((-.155, 0, front+.38), (.155, floor+.48, front+.69)),
             ((-door+.01, floor+.01, front+.85), (door-.01, floor+1.91, -front)),
             ((-.095, floor+1.06, front), (.095, floor+1.65, front+.30)))
    blocked = [p.id for p in document.placements if any(
        all(c+s/2 > lo+1e-6 and c-s/2 < hi-1e-6 for c, s, lo, hi in
            zip(p.position, p.dimensions, low, high)) for low, high in voids)]
    yield ('garderobe_openings', not blocked, 'The door, slit and vertical drop remain open.',
           'A member obstructs a garderobe opening.', blocked)
