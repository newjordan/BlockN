"""Khorasan asbad: open wind galleries over enclosed milling rooms."""
from math import ceil, cos, sin, tau
import sys

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('asbad', '1.0.0', 'Khorasan Asbad Architect')
PRODUCT = STYLE = 'khorasan-vertical-axis-windmill'
VARIANTS = ('ochre-adobe-and-reed', 'pale-adobe-and-weathered-reed')
ROTORS = ('six-paddles', 'eight-paddles')
DOOR, HEAD, WALL = 1.12, 2.08, .48
KINDS = dict(plinth='foundation', adobe='wall', lintel='beam', joist='beam',
             deck='floor', bearing='beam', shaft='beam', arm='beam',
             reed='panel', millstone='equipment')
DEFAULT_SUBSTANCE = 'mud-brick'
SUBSTANCES = dict(plinth='limestone', lintel='oak', joist='oak', deck='softwood',
                  bearing='oak', shaft='oak', arm='oak', reed='reed-bundle', millstone='granite')
FORMS = {PRODUCT: form(PRODUCT, 'Rows of earthen wind baffles shelter vertical-axis reed rotors.',
                       (8., 7., 6.), VARIANTS, KINDS, lines={'rotor': ROTORS},
                       size=dict(width=(4.4, 17.), height=(6., 9.), depth=(4.8, 8.)))}
random_controls = controls_for(sys.modules[__name__])


class Asbad(Poem):
    module = sys.modules[__name__]
    SIZE = (4.4, 17.)

    def compose(self):
        pale = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (104, 72, 47, 255))
        self.PALETTE.update(adobe=(202, 175, 140, 255) if pale else (177, 123, 80, 255),
                            reed=(153, 146, 119, 255) if pale else (188, 153, 86, 255),
                            plinth=(122, 107, 94, 255), millstone=(105, 101, 96, 255))
        a, b = self.w/2, self.d/2
        rooms = ceil((self.w-WALL)/4.2)
        pitch = (self.w-WALL)/rooms
        floor = 2.64
        paddles = 6 if self.line('rotor') == ROTORS[0] else 8

        def masonry(direction, start, end, normal, thick, low, high, **tags):
            courses = ceil((high-low)/.22)
            for row in range(courses):
                y0, y1 = (low+(high-low)*k/courses for k in (row, row+1))
                for p, q in _bond(start, end, ceil((end-start)/.43), row % 2):
                    role = 'plinth' if y1 <= .22 else 'adobe'
                    span = (normal-thick/2, normal+thick/2)
                    if direction == 'x':
                        self.member(role, p, q, y0, y1, *span, course=row, **tags)
                    else:
                        self.member(role, *span, y0, y1, p, q, course=row, **tags)

        # Stair-step the leeward ends of the tall guide walls; the lower
        # side walls still run the full depth to enclose the milling rooms.
        for i in range(rooms+1):
            x = -a+WALL/2+i*pitch
            masonry('z', -b, b, x, WALL, 0., floor, partition=i)
            for j, (end, top) in enumerate(((b, floor+.72), (b-.70, self.h-1.03),
                                             (b-1.40, self.h))):
                low = (floor, floor+.72, self.h-1.03)[j]
                masonry('z', -b, end, x, WALL, low, top, partition=i)

        for i in range(rooms):
            x = -a+WALL/2+(i+.5)*pitch
            l, r = x-(pitch-WALL)/2, x+(pitch-WALL)/2
            radius = min((r-l)*.41, (b-1.4)*.68)
            masonry('x', l, r, -b+WALL/2, WALL, 0., floor-.08, room=i)
            left, right = x-DOOR/2, x+DOOR/2
            for p, q in ((l, left), (right, r)):
                masonry('x', p, q, b-WALL/2, WALL, 0., HEAD, room=i)
            for p, q in ((l, left-.16), (right+.16, r)):
                masonry('x', p, q, b-WALL/2, WALL, HEAD, HEAD+.18, room=i)
            masonry('x', l, r, b-WALL/2, WALL, HEAD+.18, floor-.08, room=i)
            self.member('lintel', left-.16, right+.16, HEAD, HEAD+.18, b-WALL, b, room=i)
            for start, end in ((-b, -.16), (.16, b)):
                for p, q in _bond(start, end, ceil((end-start)/.55), False):
                    z = (p+q)/2
                    self.member('joist', l-.12, r+.12, floor-.22, floor-.08,
                                z-.055, z+.055, room=i)
            for start, end in ((l, x-.14), (x-.14, x+.14), (x+.14, r)):
                for p, q in _bond(start, end, ceil((end-start)/.23), False):
                    runs = ((-b, -.16), (.16, b)) if start == x-.14 else ((-b, b),)
                    for s, t in runs:
                        self.member('deck', p, q, floor-.08, floor, s, t, room=i)

            # An offset wind inlet exposes one side of the wheel. The
            # opposite side is sheltered; the rear of the gallery is open.
            masonry('x', l, x+.08, -b+WALL/2, WALL, floor, self.h, room=i, baffle=True)
            self.member('bearing', l-.12, r+.12, self.h-.38, self.h-.22, -.13, .13, room=i)
            self.member('shaft', x-.09, x+.09, .46, self.h-.30, -.09, .09, room=i)
            self.member('plinth', x-.56, x+.56, 0., .18, -.56, .56, room=i)
            for y in (.18, .35):
                self.drum('millstone', x, 0., y, y+.17, .52, .52, 20, room=i)

            phase = self.vary('rotor-rest-angle', .22)*.45
            for j in range(paddles):
                t = phase+j*tau/paddles
                c, s = cos(t), sin(t)

                def piece(role, p, q, y0, y1, half):
                    self.mesh(role, hull([(x+c*u-s*v, y, s*u+c*v)
                                          for u in (p, q) for y in (y0, y1)
                                          for v in (-half, half)]), room=i, paddle=j)

                low, high = floor+.22, self.h-.65
                for y in (low, high-.10):
                    piece('arm', .03, radius, y, y+.10, .055)
                for p, q in _bond(radius*.40, radius, ceil(radius*.60/.075), False):
                    piece('reed', p, q, low+.045, high-.045, .024)
        return self.document(dict(mill_rooms=rooms, paddles=paddles, entrance=[DOOR, HEAD]))


def build_document(request):
    return Asbad(request).compose()


def rule_checks(document, _form):
    parts = document.placements
    shafts = [p for p in parts if p.role == 'shaft']
    rear = max(p.position[2]+p.dimensions[2]/2 for p in parts)
    blockers = [p.id for p in parts if p.position[2]+p.dimensions[2]/2 > rear-WALL+1e-7
                and p.position[1]-p.dimensions[1]/2 < HEAD-1e-7
                and any(abs(p.position[0]-s.position[0])-p.dimensions[0]/2 < DOOR/2-1e-7
                        for s in shafts)]
    yield ('clear_mill_entries', bool(shafts) and not blockers,
           'Each shaft has a clear rear service entrance.', 'A milling room entry is blocked.', blockers)
