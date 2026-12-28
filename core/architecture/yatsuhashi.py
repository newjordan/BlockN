"""Member-built zigzag footbridge inspired by Japanese garden yatsuhashi."""
from math import ceil, hypot
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('yatsuhashi', '1.0.0', 'Japanese Yatsuhashi Garden Bridge Architect')
PRODUCT = STYLE = 'japanese-yatsuhashi-garden-bridge'
SIZE = dict(width=(3.7, 5.), height=(.85, 1.5), depth=(11., 19.))
PROFILES = ('three-flight', 'five-flight')
VARIANTS = ('silver-hinoki-and-granite', 'warm-hinoki-and-basalt')
KINDS = dict(footing='foundation', pile='column', cap='beam', stringer='beam', board='floor')
FORMS = {PRODUCT: form(PRODUCT, 'Low, unrailed zigzag garden crossing on paired timber piles.',
                       (4.4, 1.15, 15.), VARIANTS, KINDS, size=SIZE,
                       lines={'crossing': PROFILES})}
DECK_WIDTH = 1.55  # measured along x at each flush joint


class Yatsuhashi(Composer):
    module = sys.modules[__name__]
    SIZE = (.85, 19.)

    def substance(self, role, kind):
        if role == 'footing':
            return 'basalt' if self.variant == VARIANTS[1] else 'granite'
        return 'cedar'

    def compose(self):
        w, h, d = (number(v, axis, *SIZE[axis]) for axis, v in zip(SIZE, (self.w, self.h, self.d)))
        warm = self.variant == VARIANTS[1]
        self.PALETTE = dict(footing=(74, 76, 72, 255) if warm else (133, 136, 131, 255),
                            board=(171, 121, 77, 255) if warm else (160, 153, 134, 255),
                            stringer=(107, 74, 49, 255) if warm else (108, 104, 91, 255),
                            cap=(104, 71, 48, 255) if warm else (105, 100, 86, 255),
                            pile=(92, 66, 50, 255) if warm else (89, 86, 76, 255))
        flights = 3 if verse(self.request)['crossing'] == PROFILES[0] else 5
        weights = [self.vary(f'flight-{i}', .12) for i in range(flights)]
        offset = (w-DECK_WIDTH)/2
        stations = [-d/2+d*sum(weights[:i])/sum(weights) for i in range(flights)] + [d/2]
        bays = 0
        min_clearance = DECK_WIDTH

        def bent(x, z):
            # At the ends, keep the bearing entirely inside the requested footprint.
            z = min(d/2-.24, max(-d/2+.24, z))
            for u in (x-.43, x+.43):
                self.member('footing', u-.18, u+.18, 0, .16, z-.24, z+.24)
                self.member('pile', u-.075, u+.075, .16, h-.36, z-.085, z+.085)
            self.member('cap', x-.59, x+.59, h-.36, h-.24, z-.12, z+.12)

        for i, (a, b) in enumerate(zip(stations, stations[1:])):
            x0 = (-1)**(i+1)*offset
            slope = -2*x0/(b-a)
            min_clearance = min(min_clearance, DECK_WIDTH/hypot(1, slope))

            def prism(role, lo, hi, u, v, bottom, top):
                self.mesh(role, hull([(x0+slope*(z-a)+x, y, z)
                                      for z in (lo, hi) for x in (u, v) for y in (bottom, top)]),
                          flight=i+1)

            count = ceil(hypot(b-a, 2*offset)/2.2)
            bays += count
            for lo, hi in _bond(a, b, count, False):
                # At the first abutment, align the bearing with the stringers
                # at its inset position, rather than with the deck edge.
                z = max(-d/2+.24, lo)
                bent(x0+slope*(z-a), z)
                for u in (-.43, .43):
                    prism('stringer', lo, hi, u-.07, u+.07, h-.24, h-.075)
            for lo, hi in _bond(a, b, ceil(hypot(b-a, 2*offset)/.25), False):
                prism('board', lo, hi, -DECK_WIDTH/2, DECK_WIDTH/2, h-.075, h)
            if i == flights-1:
                bent(x0+slope*(b-.24-a), b-.24)
        if self.player is not None and self.passage(min_clearance) > min_clearance:
            raise ValueError('yatsuhashi player clearance exceeds the clear deck width')
        return self.document(dict(flights=flights, bearing_bays=bays, clear_width=min_clearance))


def build_document(request):
    return Yatsuhashi(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'cedar', 'granite', 'basalt'}


def rule_checks(document, form):
    # Compare actual geometry with the joints and bearings dictated by the plan,
    # not metadata counters or surface colors.
    def geometry(p):
        return (p.role, p.position, p.dimensions, p.block_type,
                p.parameters.get('vertices'), p.parameters.get('faces'))

    expected = {p.id: geometry(p) for p in build_document(document.request).placements}
    actual = {p.id: geometry(p) for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('continuous_supported_crossing', not bad and len(actual) == len(document.placements),
           'The deck joints, stringers and bearing bents match the continuous crossing.',
           'A deck or bearing member is missing, duplicated or displaced.', bad)
