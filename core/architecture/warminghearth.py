"""Open medieval warming-house hearth with a masonry smoke hood."""
from collections import Counter
import sys

from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('warminghearth', '1.0.0', 'Medieval Warming-House Hearth Architect')
PRODUCT = STYLE = 'medieval-warming-house-hearth'
SIZE = dict(width=(3.6, 6), height=(3.8, 6), depth=(2, 4.8))
VARIANTS = ('limestone-and-red-brick', 'sandstone-and-buff-brick')
PROFILES = ('low-hood', 'tall-hood')
KINDS = dict(paving='floor', jamb='wall', fireback='wall', lintel='wall', hood='wall', stack='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Open warming-house fireplace with a tapered smoke hood and hollow chimney.',
                       (4.4, 4.6, 3), VARIANTS, KINDS, size=SIZE,
                       lines={'hood-profile': PROFILES})}
FLOOR, HEAD, LINTEL_HEIGHT, WALL, STACK_HALF = .18, 1.65, .25, .34, .70


class WarmingHearth(Composer):
    module = sys.modules[__name__]
    SIZE = (2, 6)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        mouth = .90*self.vary('mouth-span', .07)
        tall = verse(self.request)['hood-profile'] == PROFILES[1]
        return mouth, HEAD+LINTEL_HEIGHT+(1.30 if tall else .95)

    def substance(self, role, kind):
        if role in ('fireback', 'stack'):
            return 'fired-clay-brick'
        return 'limestone' if self.variant == VARIANTS[0] else 'sandstone'

    def compose(self):
        mouth, shoulder = self.layout()
        x, rear = self.w/2, self.d/2
        center = rear-.77
        front = center-.63
        neck = STACK_HALF
        stone, brick = ((211, 194, 163, 255), (146, 78, 58, 255)) if self.variant == VARIANTS[0] else (
            (170, 117, 88, 255), (184, 143, 101, 255))
        self.PALETTE = dict.fromkeys(('paving', 'jamb', 'lintel', 'hood'), stone)
        self.PALETTE.update(fireback=brick, stack=brick)
        self.slab('paving', -x, x, -rear, rear, 0, FLOOR, module=.65)

        def run(role, a, b, f, r, low, high, axis):
            self.ashlar(role, ((a+b)/2, (low+high)/2, (f+r)/2),
                        (b-a, high-low, r-f), axis=axis)

        for a, b, edge, bearing in ((-x, -mouth, -x, -mouth-.22),
                                    (mouth, x, x, mouth+.22)):
            run('jamb', a, b, front, rear, FLOOR, HEAD, None)
            run('jamb', a, b, front+WALL, rear, HEAD, HEAD+LINTEL_HEIGHT, None)
            run('jamb', min(edge, bearing), max(edge, bearing), front, front+WALL,
                HEAD, HEAD+LINTEL_HEIGHT, 'x')
        run('fireback', -mouth, mouth, rear-WALL, rear, FLOOR, HEAD+LINTEL_HEIGHT, 'x')
        self.member('lintel', -mouth-.22, mouth+.22, HEAD, HEAD+LINTEL_HEIGHT,
                    front-.06, front+WALL, unit='lintel', construction='monolithic lintel')

        # Map a constant-section four-sided bond onto the taper. The rear stays
        # plumb at its outer edge; the front and cheeks retreat towards the stack.
        def taper(v):
            t = (v[:, 1]-(HEAD+LINTEL_HEIGHT))/(shoulder-HEAD-LINTEL_HEIGHT)
            v[:, 0] *= 1+t*(neck/(mouth+WALL)-1)
            v[:, 2] = rear+(v[:, 2]-rear)*(1+t*(2*neck/(rear-front)-1))
            return v

        self.shell('hood', -mouth-WALL, mouth+WALL, front, rear, HEAD+LINTEL_HEIGHT,
                   shoulder, WALL, warp=taper)
        # Match both inner and outer edges exactly where stack meets the taper.
        inner_x = neck*mouth/(mouth+WALL)
        inner_z = WALL*2*neck/(rear-front)
        f = rear-2*neck
        run('stack', -neck, neck, f, f+inner_z, shoulder, self.h, 'x')
        run('stack', -neck, neck, rear-inner_z, rear, shoulder, self.h, 'x')
        for a, b in ((-neck, -inner_x), (inner_x, neck)):
            run('stack', a, b, f+inner_z, rear-inner_z, shoulder, self.h, 'z')
        return self.document(dict(mouth_width=2*mouth, hood_shoulder=shoulder,
                                  flue_width=2*inner_x, flue_depth=2*(neck-inner_z)))


def build_document(request):
    return WarmingHearth(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'sandstone', 'fired-clay-brick'}


def rule_checks(document, form):
    hearth = WarmingHearth(document.request)
    mouth, _ = hearth.layout()
    rear = hearth.d/2
    neck = STACK_HALF
    roles = {'lintel', 'hood', 'stack'}
    members = [p for p in document.placements if p.role in roles]

    def key(p):
        return p.role, p.position, p.dimensions

    intact = Counter(map(key, members)) == Counter(key(p) for p in hearth.compose().placements if p.role in roles)
    yield ('warminghearth_smoke_enclosure', intact, 'Lintel, hood and stack members are complete.',
           'A smoke enclosure member is missing, displaced or duplicated.', [p.id for p in members])
    clearances = (
        ((-mouth+.02, FLOOR+.02, -rear), (mouth-.02, HEAD-.02, rear-WALL-.02)),
        ((-.20, HEAD+LINTEL_HEIGHT+.02, rear-neck-.16), (.20, hearth.h, rear-neck+.16)),
    )
    blockers = [p.id for p in document.placements if any(
        all(c+s/2 > lo+1e-6 and c-s/2 < hi-1e-6 for c, s, lo, hi in
            zip(p.position, p.dimensions, low, high)) for low, high in clearances)]
    yield ('warminghearth_open_passages', not blockers, 'Firebox access and the vertical smoke path are clear.',
           'A member blocks the firebox or smoke path.', blockers)
