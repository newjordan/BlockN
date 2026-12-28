"""Bornean Iban longhouse: private bilik opening onto a shared ruai."""
import math
import sys
from collections import Counter

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('iban', '1.0.0', 'Iban Longhouse Architect')
PRODUCT = STYLE = 'iban-longhouse'
SIZE = {'width': (8, 12), 'height': (5.7, 8.5), 'depth': (14, 72)}
VARIANTS = ('ironwood-and-shingle', 'silvered-timber')
KINDS = dict(stilt='foundation', bearer='beam', joist='beam', deck='floor', stair='floor',
             post='column', tie='beam', king_post='column', plate='beam', rafter='beam',
             screen='wall', jamb='beam', rail='beam', shutter='wall', shingle='roof')
DEFAULT_SUBSTANCE = 'hardwood'
SUBSTANCES = {'shingle': 'cedar'}
FORMS = {PRODUCT: form(PRODUCT, 'Raised family apartments along a continuous communal gallery.',
                       (9.6, 6.8, 30), VARIANTS, KINDS, lines={}, size=SIZE)}


class Longhouse(Composer):
    module = sys.modules[__name__]
    SIZE = (5.7, 72)
    floor = 1.05

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        edge, end = w/2-.68, d/2-1.5
        division = -edge+min(3.35, 2*edge*.40)
        eave = max(self.floor+2.63, h-w*.23*self.vary('pitch', .12))
        count = math.ceil(2*end/(3.65*self.vary('family-bay', .12)))
        return edge, division, eave, tuple(end*(2*i/count-1) for i in range(count+1))

    def compose(self):
        edge, division, eave, frames = self.layout()
        floor = self.floor
        self.PALETTE = dict(screen=(135, 94, 63, 255), shingle=(87, 71, 60, 255),
                            beam=(83, 54, 37, 255), deck=(157, 115, 76, 255),
                            shutter=(99, 60, 42, 255))
        if self.variant == VARIANTS[1]:
            self.PALETTE.update(screen=(151, 139, 120, 255), shingle=(98, 101, 95, 255),
                                beam=(100, 91, 78, 255), deck=(161, 145, 119, 255))

        def roof(x):
            return self.h-(self.h-eave)*abs(x)/(self.w/2)

        def boards(a, b, lo, hi, z, axis, **tags):
            n = math.ceil((b-a)/.29)
            for i in range(n):
                start, stop = a+(b-a)*i/n, a+(b-a)*(i+1)/n
                box = (start, stop, lo, hi, z-.035, z+.035)
                self.member('screen', *(box if axis == 'x' else (*box[4:], lo, hi, start, stop)), **tags)

        for i, z in enumerate(frames):
            for x in (-edge+.12, division, edge-.12):
                self.member('stilt', x-.12, x+.12, 0, floor-.29, z-.105, z+.105, frame=i)
                self.member('post', x-.10, x+.10, floor, eave-.11, z-.10, z+.10, frame=i)
            self.member('tie', -edge, edge, eave-.16, eave, z-.10, z+.10, frame=i)
            self.member('king_post', -.09, .09, eave, self.h-.20, z-.09, z+.09, frame=i)
            for a, b in ((-edge, 0), (0, edge)):
                profile = [(a, roof(a)-.22), (b, roof(b)-.22), (b, roof(b)-.065), (a, roof(a)-.065)]
                self.mesh('rafter', oriented_profile(profile, .13, 'x', 0, z), frame=i)
            boards(division, edge, floor, eave-.12, z, 'x')
        # One family apartment and one continuous strip of ruai per structural bay.
        for i, (a, b) in enumerate(zip(frames, frames[1:])):
            mid = (a+b)/2
            for x in (-edge+.12, division, edge-.12):
                self.member('bearer', x-.12, x+.12, floor-.29, floor-.17, a, b)
            for x in (-edge+.12, 0, edge-.12):
                top = roof(x)-.18
                self.member('plate', x-.09, x+.09, top-.15, top, a, b)
            n = math.ceil((b-a)/.55)
            for j in range(n):
                z = a+(j+.5)*(b-a)/n
                self.member('joist', -edge, edge, floor-.17, floor-.055, z-.045, z+.045)
            for x0, x1 in ((-edge, division), (division, edge)):
                n = math.ceil((x1-x0)/.25)
                for j in range(n):
                    self.member('deck', x0+(x1-x0)*j/n, x0+(x1-x0)*(j+1)/n,
                                floor-.055, floor, a, b, bay=i)
            left, right, head = mid-.50, mid+.50, floor+2.05
            for l, r, lo in ((a, left, floor), (right, b, floor), (left, right, head)):
                boards(l, r, lo, eave-.12, division, 'z', bay=i)
            for xz in (left-.035, right+.035):
                self.member('jamb', division-.060, division+.060, floor, head, xz-.035, xz+.035)
            sill, lintel = floor+.93, floor+1.95
            for l, r, lo, hi in ((a, mid-.55, floor, eave-.12), (mid+.55, b, floor, eave-.12),
                                 (mid-.55, mid+.55, floor, sill), (mid-.55, mid+.55, lintel, eave-.12)):
                boards(l, r, lo, hi, edge-.035, 'z')
            for j in range(6):
                y = sill+j*(lintel-sill)/6
                self.member('shutter', edge-.07, edge-.035, y, y+.105, mid-.55, mid+.55)
            for y in (floor+.38, floor+.92):
                self.member('rail', -edge+.04, -edge+.10, y, y+.065, a, b)
        for sign in (-1, 1):
            end = frames[-1]
            for i in range(6):
                a, b = sorted((sign*(end+i*.25), sign*(end+(i+1)*.25)))
                top = floor*(6-i)/6
                self.member('stair', -edge+.45, division-.35, top-.10, top, a, b)
            stringer = [(sign*(end-.08), floor-.25), (sign*(end+1.5), 0),
                        (sign*(end+1.5), .14), (sign*(end-.08), floor-.10)]
            for x in (-edge+.57, division-.47):
                self.mesh('stair', oriented_profile(stringer, .11, 'z', 0, x))
            n = math.ceil(edge/.28)
            for j in range(-n, n):
                a, b = j*edge/n, (j+1)*edge/n
                section = [(a, eave-.12), (b, eave-.12), (b, roof(b)-.18), (a, roof(a)-.18)]
                self.mesh('screen', oriented_profile(section, .07, 'x', 0, sign*end))
        for side in (-1, 1):
            x, z = side*self.w/2, self.d/2
            self.roof_plane('shingle', [(0, self.h, -z), (x, eave, -z), (x, eave, z), (0, self.h, z)],
                            thickness=.045, course=.36, piece=.88)
        return self.document({'family_bays': len(frames)-1, 'bay_run': frames[1]-frames[0],
                              'gallery_width': division+edge})


def build_document(request):
    return Longhouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    house = Longhouse(document.request)
    edge, division, eave, frames = house.layout()
    parts = document.placements
    for role, count in (('stilt', 3), ('rafter', 2)):
        members = [p for p in parts if p.role == role]
        expected = Counter({round(z, 6): count for z in frames})
        found = Counter(round(p.position[2], 6) for p in members)
        yield (f'{role}_grid', found == expected, 'Every frame has its paired roof or ground supports.',
               f'The {role} grid contains missing or displaced members.', [p.id for p in members])
    for code, apertures in (
        ('open_ruai', [(-edge+.25, division-.18, frames[0]-.5, frames[-1]+.5)]),
        ('open_bilik_doors', [(division-.13, division+.13, (a+b)/2-.44, (a+b)/2+.44)
                             for a, b in zip(frames, frames[1:])]),
    ):
        blockers = []
        for p in parts:
            x, y, z = p.position
            dx, dy, dz = (v/2 for v in p.dimensions)
            if y+dy > house.floor+1e-6 and y-dy < house.floor+2.0 and any(
                x+dx > lo and x-dx < hi and z+dz > a and z-dz < b for lo, hi, a, b in apertures
            ):
                blockers.append(p.id)
        yield (code, not blockers, 'The communal circulation and family entrances remain open.',
               'A member blocks the communal gallery or a family entrance.', blockers)
