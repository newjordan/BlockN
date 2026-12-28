"""Castro palafito: a narrow shingled house on a tidal timber frame."""
from math import ceil, hypot
import sys

from .historic import Composer, _bond, hull, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('palafito', '1.0.0', 'Chiloé Tidal Palafito Architect')
PRODUCT = STYLE = 'chiloe-tidal-palafito'
SIZE = dict(width=(4.8, 7.2), height=(6.4, 9.), depth=(7.5, 16.))
VARIANTS = ('ochre-and-teal', 'indigo-and-ivory')
PROFILES = ('open-gallery', 'glazed-gallery')
KINDS = dict(pile='column', girder='beam', joist='beam', brace='beam', floor='floor',
             frame='beam', shake='wall', glass='window', trim='beam', rail='beam',
             rafter='beam', roofing='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(glass='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'Castro tidal house with lapped shakes and a waterside gallery.',
                       (5.8, 7.5, 11.), VARIANTS, set(KINDS)-{'rail'}, size=SIZE,
                       lines={'gallery': PROFILES})}
DECK = 2.35


class Palafito(Composer):
    module = sys.modules[__name__]
    SIZE = (4.8, 16.)

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        x, z = w/2-.28, d/2-.25
        gallery = z-1.22
        bays = ceil((gallery+z)/(2.1*self.vary('bay-pitch', .12)))
        stations = [-z+(gallery+z)*i/bays for i in range(bays+1)]+[z]
        pitch = min(.67*self.vary('roof-pitch', .13), (h-DECK-2.45)/x)
        return w, h, d, x, z, stations, pitch

    def compose(self):
        w, h, d, x, z, stations, pitch = self.layout()
        profile = verse(self.request)['gallery']
        open_gallery = profile == PROFILES[0]
        ochre = self.variant == VARIANTS[0]
        wall, trim = ((203, 139, 58, 255), (37, 104, 101, 255)) if ochre else (
            (67, 91, 131, 255), (232, 222, 193, 255))
        self.PALETTE = dict.fromkeys(KINDS, (99, 76, 58, 255))
        self.PALETTE.update(shake=wall, trim=trim, rail=trim, glass=(71, 107, 119, 255),
                            roofing=(83, 78, 73, 255))
        eave = h-pitch*x-.18

        def diagonal(u, a, b, rising):
            y0, y1 = .43, DECK-.32
            if not rising:
                y0, y1 = y1, y0
            length = hypot(b-a, y1-y0)
            dy, dz = .056*(b-a)/length, -.056*(y1-y0)/length
            self.mesh('brace', hull([(u+s*.055, yy+t*dy, zz+t*dz)
                                     for yy, zz in ((y0, a), (y1, b))
                                     for s in (-1, 1) for t in (-1, 1)]))

        for i, a in enumerate(stations):
            self.member('joist', -x-.07, x+.07, DECK-.24, DECK-.065, a-.07, a+.07)
            for side in (-1, 1):
                u = side*(x-.20)
                self.member('pile', u-.115, u+.115, 0, DECK-.24, a-.115, a+.115,
                            bent=i, side=side)
                self.member('frame', side*x-.055, side*x+.055, DECK, eave+.04, a-.055, a+.055)
                if i:
                    b = stations[i-1]
                    self.member('girder', u-.08, u+.08, DECK-.42, DECK-.24, b, a)
                    diagonal(u, b, a, (i+side) % 3 == 0)

        for j, (a, b) in enumerate(zip(stations, stations[1:])):
            for side in (-1, 1):
                u = side*x
                self.member('frame', u-.065, u+.065, eave-.10, eave+.04, a, b)
            for lo, hi in _bond(-x-.055, x+.055, ceil((2*x+.11)/.18), False):
                self.member('floor', lo, hi-.002, DECK-.065, DECK,
                            a-.09 if j == 0 else a, b+.09 if b == z else b)

        def shakes(axis, face, a, b, bottom, top, *, gable=False):
            rows = ceil((top-bottom)/.19)
            for row in range(rows):
                y0 = bottom+(top-bottom)*row/rows
                y1 = min(top, bottom+(top-bottom)*(row+1)/rows+.035)
                for c, d_ in _bond(a, b, ceil((b-a)/.23), row % 2):
                    d_ -= .002
                    setback = (.007 if face > 0 else -.007) if row % 2 else 0
                    if gable:
                        # Each run stops at the ridge, so the rake is linear per shake.
                        head = lambda u: min(y1, h-.11-pitch*abs(u))
                        if max(head(c), head(d_)) <= y0+.003:
                            continue
                        limit = (h-.11-y0-.003)/pitch
                        c, d_ = max(c, -limit), min(d_, limit)
                        if d_-c < .005:
                            continue
                        self.mesh('shake', oriented_profile([(c,y0), (d_,y0), (d_,head(d_)),
                                                             (c,head(c))], .038, 'x', 0, face+setback))
                    elif axis == 'x':
                        self.member('shake', face-.019+setback, face+.019+setback, y0, y1, c, d_)
                    else:
                        self.member('shake', c, d_, y0, y1, face-.019+setback, face+.019+setback)

        def window(axis, face, a, b, sill, head):
            def piece(role, lo, hi, bottom, top, half):
                if axis == 'x':
                    self.member(role, face-half, face+half, bottom, top, lo, hi)
                else:
                    self.member(role, lo, hi, bottom, top, face-half, face+half)
            piece('glass', a, b, sill, head, .013)
            for m in (a, (a+b)/2, b):
                piece('trim', m-.028, m+.028, sill-.028, head+.028, .045)
            for y in (sill, (sill+head)/2, head):
                piece('trim', a-.028, b+.028, y-.028, y+.028, .045)

        sill, head = DECK+.92, DECK+1.99
        for side in (-1, 1):
            face = side*x
            for a, b in zip(stations, stations[1:]):
                if open_gallery and b == z:
                    self.member('rail', face-.055, face+.055, DECK+.94, DECK+1.04, a, b)
                    for k in range(1, 9):
                        q = a+(b-a)*k/9
                        self.member('rail', face-.027, face+.027, DECK, DECK+.94, q-.019, q+.019)
                    continue
                c, d_ = (a+b)/2-.34, (a+b)/2+.34
                for lo, hi in ((a,c), (d_,b)):
                    shakes('x', face, lo, hi, DECK, eave)
                shakes('x', face, c, d_, DECK, sill)
                shakes('x', face, c, d_, head, eave)
                window('x', face, c, d_, sill, head)

        # Street gable and the house wall behind the waterside gallery. The
        # latter has a real doorway rather than a glass panel in the opening.
        for face, rear in ((-z, False), (stations[-2], True)):
            door = .46 if rear else .49
            for a, b in ((-x, -door), (door, x)):
                c = (a+b)/2
                for lo, hi in ((a,c-.31),(c+.31,b)):
                    shakes('z', face, lo, hi, DECK, eave)
                shakes('z', face, c-.31, c+.31, DECK, sill)
                shakes('z', face, c-.31, c+.31, head, eave)
                window('z', face, c-.31, c+.31, sill, head)
            if not rear:
                self.member('trim', -door, door, DECK, DECK+2.03, face-.025, face+.025)
            for a, b in ((-door,0), (0,door)):
                shakes('z', face, a, b, DECK+2.03, eave)
            for a, b in ((-x,0), (0,x)):
                shakes('z', face, a, b, eave, h-.11, gable=True)
            for u in (-door, door):
                self.member('trim', u-.034, u+.034, DECK, DECK+2.09, face-.046, face+.046)
            self.member('trim', -door-.034, door+.034, DECK+2.03, DECK+2.09, face-.046, face+.046)

        if open_gallery:
            self.member('rail', -x, x, DECK+.94, DECK+1.04, z-.055, z+.055)
            count = ceil(2*x/.135)
            for i in range(1, count):
                u = -x+2*x*i/count
                self.member('rail', u-.019, u+.019, DECK, DECK+.94, z-.027, z+.027)
        else:
            count = ceil(2*x/1.15)
            for i in range(count):
                a, b = -x+2*x*i/count, -x+2*x*(i+1)/count
                shakes('z', z, a, b, DECK, sill)
                shakes('z', z, a, b, head, eave)
                window('z', z, a+.026, b-.026, sill, head)
        for a, b in ((-x,0), (0,x)):
            shakes('z', z, a, b, eave, h-.11, gable=True)
        for side in (-1, 1):
            self.roof_plane('roofing', [(0,h,-d/2), (0,h,d/2),
                                        (side*w/2,h-pitch*w/2,d/2), (side*w/2,h-pitch*w/2,-d/2)],
                            thickness=.045, course=.32, piece=1.35, rafter='rafter',
                            spacing=.55, section=(.075,.15))
        return self.document(dict(gallery=profile, bent_count=len(stations), deck_height=DECK,
                                  roof_pitch=pitch))


def build_document(request):
    return Palafito(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, _, _, x, z, stations, _ = Palafito(document.request).layout()
    piles = [p for p in document.placements if p.role == 'pile']
    expected = sorted((round(s*(x-.20), 6), round(DECK/2-.12, 6), round(a, 6),
                       .23, round(DECK-.24, 6), .23) for a in stations for s in (-1,1))
    actual = sorted(tuple(round(v, 6) for v in (*p.position, *p.dimensions)) for p in piles)
    yield ('paired_tidal_piles', actual == expected, 'Each bent has two intact piles.',
           'A pile is missing or displaced.', [p.id for p in piles])
    # Keep a standing-height route through the rear wall into the gallery.
    blocked = [p.id for p in document.placements if all(
        min(c+d/2, hi)-max(c-d/2, lo) > 1e-6 for c,d,(lo,hi) in zip(
            p.position, p.dimensions, ((-.42,.42), (DECK,DECK+2.02), (stations[-2]-.15,z-.07))))]
    yield ('gallery_access', not blocked, 'The waterside gallery has a clear doorway.',
           'An element blocks the gallery doorway or its approach.', blocked)
    roles = [p.role for p in document.placements if abs(p.position[2]-z)<.05 and abs(p.position[0])<x-.1]
    open_gallery = verse(document.request)['gallery'] == PROFILES[0]
    valid = ('rail' in roles and 'glass' not in roles) if open_gallery else ('glass' in roles and 'rail' not in roles)
    yield ('waterside_frontage', valid, 'The waterside frontage matches the gallery profile.',
           'The waterside frontage is missing or does not match its gallery profile.', [])
