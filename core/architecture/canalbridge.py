"""Venetian-inspired stepped footbridge over a single open canal."""
from bisect import bisect_right
from math import acos, ceil, cos, pi, sin
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('canalbridge', '1.0.0', 'Venetian Stepped Canal Bridge Architect')
PRODUCT = STYLE = 'venetian-stepped-canal-bridge'
SIZE = dict(width=(2.4, 4.8), height=(3.4, 5.0), depth=(8., 15.))
VARIANTS = ('istrian-stone-and-brick', 'limestone-and-grey-paving')
PROFILES = ('low-segment', 'raised-segment')
KINDS = dict(abutment='foundation', voussoir='wall', spandrel='wall', tread='floor',
             parapet='wall', coping='floor')
FORMS = {PRODUCT: form(PRODUCT, 'Stepped Venetian canal crossing with a single segmental masonry barrel.',
                       (3.2, 4.1, 11.), VARIANTS, KINDS, size=SIZE,
                       lines={'arch-profile': PROFILES})}
SPRING, RING, GUARD, TREAD = .56, .28, .93, .115


def arc(radius, centre, fraction):
    opening = acos((SPRING-centre)/radius)
    angle = pi/2 + (1-2*fraction)*opening
    return radius*cos(angle), centre+radius*sin(angle)


def rim_at(rim, stations, z):
    if z <= stations[0] or z >= stations[-1]:
        return SPRING
    i = bisect_right(stations, z)-1
    a, b = rim[i:i+2]
    return a[1]+(b[1]-a[1])*(z-a[0])/(b[0]-a[0])


class CanalBridge(Composer):
    module = sys.modules[__name__]
    SIZE = (2.4, 15.)

    def substance(self, role, kind):
        if role == 'spandrel' and self.variant == VARIANTS[0]:
            return 'fired-clay-brick'
        if role == 'tread':
            return 'granite' if self.variant == VARIANTS[0] else 'basalt'
        return 'limestone'

    def compose(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        brick = self.variant == VARIANTS[0]
        self.PALETTE = dict.fromkeys(KINDS, (221, 207, 180, 255) if brick else (176, 169, 151, 255))
        self.PALETTE.update(tread=(118, 115, 106, 255), parapet=(192, 174, 147, 255))
        x, z = self.w/2, self.d/2
        half = .27*self.d*self.vary('canal-span', .08)
        deck = self.h-GUARD
        high = verse(self.request)['arch-profile'] == PROFILES[1]
        sag = min(half*.78, (deck-SPRING-RING-TREAD-.22)*(.93 if high else .69))
        radius = (half**2+sag**2)/(2*sag)
        centre = SPRING+sag-radius
        outer = radius+RING
        wedges = ceil(2*outer*acos((SPRING-centre)/outer)/.34) | 1
        rim = [arc(outer, centre, i/wedges) for i in range(wedges+1)]
        inner = [arc(radius, centre, i/wedges) for i in range(wedges+1)]
        # Snap the spring bed to a single plane on both rings and abutments.
        for line in (rim, inner):
            line[0], line[-1] = (line[0][0], SPRING), (line[-1][0], SPRING)
        stations = [p[0] for p in rim]
        for a, b in ((-z, inner[0][0]), (inner[-1][0], z)):
            self.ashlar('abutment', (0, SPRING/2, (a+b)/2), (self.w, SPRING, b-a))
        wythes = ceil(self.w/.75)
        for i in range(wedges):
            profile = [rim[i], rim[i+1], inner[i+1], inner[i]]
            for j, (a, b) in enumerate(_bond(-x, x, wythes, i%2)):
                self.mesh('voussoir', oriented_profile(profile, b-a, 'z', 0, (a+b)/2),
                          unit='voussoir', stone=i, wythe=j)

        landing = .61
        count = min(ceil((z-landing)/.46), int((deck-SPRING-.33)/.155))
        going = (z-landing)/count
        # Choose one rise for the whole flight, constrained by the actual faceted extrados.
        rise = .155
        for j in range(1, count+1):
            a, b = landing+(j-1)*going, landing+j*going
            peak = max(rim_at(rim, stations, a), rim_at(rim, stations, b),
                       *(y for u, y in rim if a < u < b))
            rise = min(rise, (deck-TREAD-.12-peak)/j)
        steps = [(-landing, landing, deck)]
        for j in range(1, count+1):
            a, b = landing+(j-1)*going, z if j == count else landing+j*going
            steps.extend(((a, b, deck-j*rise), (-b, -a, deck-j*rise)))
        for i, (a, b, y) in enumerate(sorted(steps)):
            # Course the infill from the tread down. Clip each lower stone to
            # the same piecewise-linear rim used by the barrel above the canal.
            cuts = [a, *(u for u in stations if a < u < b), b]
            for j, (l, r) in enumerate(zip(cuts, cuts[1:])):
                ya, yb = rim_at(rim, stations, l), rim_at(rim, stations, r)
                bottom = min(ya, yb)
                top = y-TREAD
                courses = ceil((top-bottom)/.26)
                for c in range(courses):
                    low = top-(top-bottom)*(c+1)/courses
                    hi = top-(top-bottom)*c/courses
                    if hi <= min(ya, yb)+1e-9:
                        break
                    if hi <= max(ya, yb)+1e-9 and abs(yb-ya) > 1e-9:
                        crossing = l+(r-l)*(hi-ya)/(yb-ya)
                        if ya < yb:
                            u, v, p, q = l, crossing, ya, hi
                        else:
                            u, v, p, q = crossing, r, hi, yb
                    else:
                        u, v, p, q = l, r, ya, yb
                    base = [(u, max(low, p)), (v, max(low, q))]
                    if min(p, q) + 1e-9 < low < max(p, q) - 1e-9:
                        base.insert(1, (l+(r-l)*(low-ya)/(yb-ya), low))
                    profile = base + ([(v, hi)] if hi-q > 1e-9 else []) + ([(u, hi)] if hi-p > 1e-9 else [])
                    self.PALETTE['spandrel'] = ((154+(c+j)%4*7, 87+(c+j)%4*5, 65+(c+j)%4*4, 255)
                                               if brick else (170+c%3*8, 153+c%3*8, 132+c%3*8, 255))
                    for k, (s, t) in enumerate(_bond(-x, x, wythes, c%2)):
                        self.mesh('spandrel', oriented_profile(profile, t-s, 'z', 0, (t+s)/2),
                                  step=i, course=c, wythe=k)
            for l, r in _bond(a, b, ceil((b-a)/.55), False):
                for s, t in _bond(-x, x, ceil(self.w/.65), i%2):
                    self.member('tread', s, t, y-TREAD, y, l, r, step=i)
                for s, t in ((-x, -x+.27), (x-.27, x)):
                    for c in range(3):
                        self.member('parapet', s, t, y+c*.27, y+(c+1)*.27, l, r, step=i, course=c)
                    self.member('coping', s, t, y+.81, y+GUARD, l, r, step=i)
        return self.document(dict(clear_span=2*half, spring_height=SPRING, arch_rise=sag,
                                  steps_per_side=count, tread_going=going, tread_rise=rise))


def build_document(request):
    return CanalBridge(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'fired-clay-brick', 'granite', 'basalt'}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('complete_barrel_and_flights', not bad and len(actual) == len(document.placements),
           'The barrel, abutments, stepped deck and parapets are intact.',
           'A bridge member is missing, duplicated or altered.', bad)
