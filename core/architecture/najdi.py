"""Najdi courtyard guesthouse: thick earthen walls, timber galleries and open light court."""
import math
import sys
from collections import Counter

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('najdi', '1.0.0', 'Najdi Courtyard Guesthouse Architect')
PRODUCT = STYLE = 'najdi-courtyard-guesthouse'
SIZE = {'width': (9, 19), 'height': (3.7, 5.4), 'depth': (10, 23)}
VARIANTS = ('ochre-earth-and-palm', 'pale-earth-and-dark-timber')
KINDS = dict(plinth='floor', wall='wall', lintel='beam', post='pillar',
             girder='beam', joist='beam', terrace='roof', merlon='wall', vent_cheek='wall')
DEFAULT_SUBSTANCE = 'mud-brick'
SUBSTANCES = dict(plinth='limestone', lintel='palm-timber', post='limestone', girder='palm-timber', joist='palm-timber')
FORMS = {PRODUCT: form(PRODUCT, 'Najdi earthen guesthouse with palm-timber galleries around an open court.',
                      (13, 4.4, 16), VARIANTS, KINDS, lines={}, size=SIZE)}
FLOOR = .22
WALL = .46
DOOR = (-.67, .67)
HEAD = 2.22
VENT_HALF = .19
VENT_RISE = .33
POST = .32


class Najdi(Composer):
    module = sys.modules[__name__]
    SIZE = (3.7, 23)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        x, z = self.w/2, self.d/2
        gallery = 2.12 * self.vary('gallery-depth', .09)
        cx, cz = x-gallery, z-gallery
        deck = self.h-.58
        pitch = 2.65 * self.vary('post-pitch', .09)
        nx, nz = math.ceil(2*cx/pitch), math.ceil(2*cz/pitch)
        gx = [-cx+2*cx*i/nx for i in range(nx+1)]
        gz = [-cz+2*cz*i/nz for i in range(nz+1)]
        return x, z, cx, cz, deck, gx, gz

    def facades(self):
        x, z, _, _, _, _, _ = self.layout()
        return [('x', -x, x, -z+WALL/2, True), ('x', -x, x, z-WALL/2, False),
                ('z', -z+WALL, z-WALL, -x+WALL/2, False),
                ('z', -z+WALL, z-WALL, x-WALL/2, False)]

    def vents(self, a, b, entry):
        # Keep the triangular openings clear of the street door and corners.
        runs = [(a+.5, -1.14), (1.14, b-.5)] if entry else [(a+.5, b-.5)]
        for lo, hi in runs:
            n = math.ceil((hi-lo)/(1.85*self.vary('vent-pitch', .12)))
            yield from (lo+(hi-lo)*(i+.5)/n for i in range(n))

    @staticmethod
    def stations(gx, gz):
        return [(u, v) for v in (gz[0], gz[-1]) for u in gx] + [
            (u, v) for u in (gx[0], gx[-1]) for v in gz[1:-1]]

    @staticmethod
    def post_courses(deck):
        return _bond(FLOOR, deck-.37, math.ceil((deck-.37-FLOOR)/.42), False)

    def compose(self):
        x, z, cx, cz, deck, gx, gz = self.layout()
        pale = self.variant == VARIANTS[1]
        self.PALETTE = dict(wall=(212, 190, 155, 255) if pale else (174, 122, 76, 255),
                            roof=(187, 158, 124, 255), floor=(164, 147, 124, 255),
                            beam=(76, 52, 41, 255) if pale else (115, 80, 49, 255),
                            pillar=(179, 161, 136, 255), merlon=(229, 214, 184, 255))
        for a, b in _bond(-x, x, math.ceil(self.w/.95), False):
            for c, d in _bond(-z, z, math.ceil(self.d/.95), False):
                self.member('plinth', a, b, 0, FLOOR, c, d, construction='ashlar')

        for axis, a, b, cross, entry in self.facades():
            c, d = cross-WALL/2, cross+WALL/2

            def block(role, lo, hi, bot, top, **params):
                bounds = (lo, hi, bot, top, c, d) if axis == 'x' else (c, d, bot, top, lo, hi)
                self.member(role, *bounds, **params)

            def brick(lo, hi, bot, top):
                for row, (y0, y1) in enumerate(_bond(bot, top, math.ceil((top-bot)/.28), False)):
                    for u, v in _bond(lo, hi, math.ceil((hi-lo)/.72), row%2):
                        block('wall', u, v, y0, y1, construction='adobe-course')

            sill = deck-.62
            if entry:
                brick(a, DOOR[0], FLOOR, HEAD+.18)
                brick(DOOR[1], b, FLOOR, HEAD+.18)
                block('lintel', *DOOR, HEAD, HEAD+.18)
                brick(a, b, HEAD+.18, sill)
            else:
                brick(a, b, FLOOR, sill)
            cursor = a
            top = sill+VENT_RISE
            for v in self.vents(a, b, entry):
                brick(cursor, v-VENT_HALF, sill, top)
                for sign in (-1, 1):
                    polygon = [(sign*VENT_HALF,sill), (sign*VENT_HALF,top), (0,top)]
                    self.mesh('vent_cheek', oriented_profile(polygon, WALL, axis, v, cross))
                cursor = v+VENT_HALF
            brick(cursor, b, sill, top)
            brick(a, b, top, deck+.21)
            for lo, hi in _bond(a, b, math.ceil((b-a)/1.05), False):
                u = (lo+hi)/2
                self.mesh('merlon', oriented_profile(
                    [(-.29,deck+.21), (.29,deck+.21), (0,self.h)], WALL, axis, u, cross))

        for u, v in self.stations(gx, gz):
            for lo, hi in self.post_courses(deck):
                self.member('post', u-POST/2, u+POST/2, lo, hi, v-POST/2, v+POST/2,
                            construction='ashlar')
        for v in (-cz, cz):
            for a, b in zip(gx, gx[1:]):
                self.member('girder', a, b, deck-.37, deck-.22, v-.13, v+.13)
        for u in (-cx, cx):
            for a, b in zip(gz, gz[1:]):
                self.member('girder', u-.13, u+.13, deck-.37, deck-.22, a, b)

        # Four disjoint deck rectangles, with spanning joists at human-scale pitch.
        for axis, a, b, c, d in [('x', -x+WALL, x-WALL, -z+WALL, -cz),
                                  ('x', -x+WALL, x-WALL, cz, z-WALL),
                                  ('z', -cz, cz, -x+WALL, -cx),
                                  ('z', -cz, cz, cx, x-WALL)]:
            def roof(role, lo, hi, bot, top):
                bounds = (lo, hi, bot, top, c, d) if axis == 'x' else (c, d, bot, top, lo, hi)
                self.member(role, *bounds)

            for lo, hi in _bond(a, b, math.ceil((b-a)/.46), False):
                m = (lo+hi)/2
                roof('joist', m-.055, m+.055, deck-.22, deck-.10)
                roof('terrace', lo, hi, deck-.10, deck)
        return self.document({'court': [2*cx, 2*cz], 'gallery_depth': x-cx,
                              'post_count': len(self.stations(gx,gz)),
                              'vent_count': sum(len(list(self.vents(a,b,e))) for _,a,b,_,e in self.facades())})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values()}


def build_document(request):
    return Najdi(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    house = Najdi(document.request)
    _, z, cx, cz, deck, gx, gz = house.layout()
    posts = [p for p in document.placements if p.role == 'post']
    placed = Counter(tuple(round(v, 6) for v in p.position) for p in posts)
    expected = Counter((round(x, 6), round((lo+hi)/2, 6), round(z, 6))
                       for x, z in house.stations(gx, gz) for lo, hi in house.post_courses(deck))
    yield ('najdi_gallery', placed == expected, 'Gallery post stations are complete.',
           'A gallery post is missing, displaced, or duplicated.', [p.id for p in posts])

    def intrusion(lo, hi):
        return [p.id for p in document.placements if all(
            v+s/2 > a+1e-6 and v-s/2 < b-1e-6
            for v,s,a,b in zip(p.position,p.dimensions,lo,hi))]

    court = intrusion((-cx+.18,FLOOR,-cz+.18), (cx-.18,house.h,cz-.18))
    yield ('najdi_open_court', not court, 'The court is open from paving to sky.',
           'A member intrudes into the open court.', court)
    # Access through the outer doorway; the shaded gallery beyond can turn left or right.
    entry = intrusion((DOOR[0],FLOOR,-z), (DOOR[1],HEAD,-z+WALL+.45))
    yield ('najdi_entry', not entry, 'The street entrance clears the wall and opens into the gallery.',
           'The street entrance is blocked.', entry)
