"""Japanese multi-chamber climbing kiln, assembled from refractory masonry."""
from math import ceil, cos, pi, sin
import sys

from .historic import _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('noborigama', '1.0.0', 'Japanese Noborigama Architect')
PRODUCT = STYLE = 'japanese-noborigama-kiln'
VARIANTS = ('warm-firebrick', 'smoke-darkened-firebrick')
GRADES = ('shallow-climb', 'steep-climb')
SIZE = dict(width=(3., 5.), height=(4.6, 6.), depth=(8., 18.))
KINDS = dict(bench='foundation', cheek='wall', headwall='wall', lintel='beam',
             vault='roof', stack='wall')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
FORMS = {PRODUCT: form(PRODUCT, 'A firebox, ascending barrel-vaulted firing chambers and hollow stack.',
                       (4., 5., 12.), VARIANTS, KINDS, lines={'climb': GRADES}, size=SIZE)}
random_controls = controls_for(sys.modules[__name__])


class Noborigama(Poem):
    module = sys.modules[__name__]
    SIZE = (3., 18.)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        run = self.d - 1.05
        count = ceil(run / (3.05 * self.vary('chamber-length', .05)))
        step = (.25 if self.line('climb') == GRADES[0] else .36) * self.vary('rise-per-chamber', .09)
        length = run / count
        return [(-self.d/2+i*length, -self.d/2+(i+1)*length, .22+i*step)
                for i in range(count)]

    def compose(self):
        dark = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (112, 78, 61, 255) if dark else (171, 107, 68, 255))
        self.PALETTE.update(bench=(101, 89, 76, 255), lintel=(119, 86, 64, 255))
        bays = self.layout()
        x, skin, rise = self.w/2, .24, .83
        inner = x-skin
        angles = [i*pi/18 for i in range(19)]

        def brickwork(role, x0, x1, y0, y1, z0, z1, **params):
            for i, (lo, hi) in enumerate(_bond(y0, y1, ceil((y1-y0)/.19), False)):
                for a, b in _bond(x0, x1, ceil((x1-x0)/.43), i%2):
                    for c, d in _bond(z0, z1, ceil((z1-z0)/.43), i%2):
                        self.member(role, a, b, lo, hi, c, d, **params)

        for i, (a, b, floor) in enumerate(bays):
            spring = floor + 1.18
            brickwork('bench', -x, x, 0, floor, a, b, chamber=i)
            brickwork('cheek', -x, -inner, floor, spring, a, b, chamber=i)
            if i:
                # The yard-side loading lintel bears 130 mm on each jamb.
                mid = (a+b)/2
                for lo, hi in ((a, mid-.40), (mid+.40, b)):
                    brickwork('cheek', inner, x, floor, floor+1.0, lo, hi, chamber=i)
                for lo, hi in ((a, mid-.53), (mid+.53, b)):
                    brickwork('cheek', inner, x, floor+1.0, spring, lo, hi, chamber=i)
                self.member('lintel', inner, x, floor+1.0, spring, mid-.53, mid+.53, chamber=i)
            else:
                brickwork('cheek', inner, x, floor, spring, a, b, chamber=i)

            rings = ceil((b-a)/.34)
            for j, (z0, z1) in enumerate(_bond(a, b, rings, False)):
                for k, (u, v) in enumerate(zip(angles, angles[1:])):
                    self.mesh('vault', hull([(radius*cos(t), spring+height*sin(t), z)
                                            for t in (u, v) for z in (z0, z1)
                                            for radius, height in ((x, rise+skin), (inner, rise))]),
                              chamber=i, ring=j, wedge=k)

            # Transverse diaphragms leave a low, centered flame opening. The first
            # opening is larger to form the firebox's exterior stoking mouth.
            for end, z0 in enumerate((a, b-skin)):
                z1 = z0+skin
                mouth, head = (.46, .88) if i == end == 0 else (.29, .78)
                for lo, hi in ((-inner, -mouth), (mouth, inner)):
                    brickwork('headwall', lo, hi, floor, spring, z0, z1, chamber=i)
                self.member('lintel', -mouth, mouth, floor+head, spring, z0, z1, chamber=i)
                # Vertical bricks clipped to the inside polygon of the barrel.
                for u, v in zip(angles, angles[1:]):
                    p, q = [(inner*cos(t), spring+rise*sin(t)) for t in (u, v)]
                    for lo, hi in _bond(spring, max(p[1], q[1]), ceil((max(p[1], q[1])-spring)/.19), False):
                        profile = [(xx, y) for xx, cap in (p, q) if cap >= lo
                                   for y in (lo, min(cap, hi))]
                        for y in (lo, hi):
                            if min(p[1], q[1]) < y < max(p[1], q[1]):
                                xx = p[0]+(q[0]-p[0])*(y-p[1])/(q[1]-p[1])
                                profile.append((xx, y))
                        self.mesh('headwall', hull([(xx, y, z) for xx, y in profile for z in (z0, z1)]),
                                  chamber=i)

        _, tail, floor = bays[-1]
        brickwork('bench', -.62, .62, 0, floor, tail, self.d/2)
        for lo, hi in ((-.62, -.34), (.34, .62)):
            brickwork('stack', lo, hi, floor, self.h, tail, self.d/2)
        brickwork('stack', -.34, .34, floor, self.h, self.d/2-.23, self.d/2)
        brickwork('stack', -.34, .34, floor+.78, self.h, tail, tail+.23)
        return self.document(dict(climb=self.line('climb'), firing_chambers=len(bays)-1,
                                  step=bays[1][2]-bays[0][2]))


def build_document(request):
    return Noborigama(request).compose()


def rule_checks(document, _form):
    kiln = Noborigama(document.request)
    bays = kiln.layout()
    vaults = [p for p in document.placements if p.role == 'vault']
    expected = [(floor+1.18, a, b) for a,b,floor in bays]
    actual = []
    for i in range(len(bays)):
        parts = [p for p in vaults if p.parameters.get('chamber') == i]
        if parts:
            actual.append((min(p.position[1]-p.dimensions[1]/2 for p in parts),
                           min(p.position[2]-p.dimensions[2]/2 for p in parts),
                           max(p.position[2]+p.dimensions[2]/2 for p in parts)))
    yield ('ascending_barrels', len(actual) == len(expected) and all(
        abs(a-b)<1e-6 for got, want in zip(actual, expected) for a,b in zip(got,want)),
        'The barrel vaults climb the stepped bench.', 'A barrel is missing or off its bench.', [p.id for p in vaults])
    # These narrow boxes sample the clear overlap between successive flame mouths.
    probes = [((-.27,.27), (floor+.05,previous+.76), (a-.23,a+.23))
              for (_,_,previous),(a,_,floor) in zip(bays,bays[1:])]
    probes.append(((-.27,.27), (bays[-1][2]+.05,bays[-1][2]+.76), (bays[-1][1]-.23,bays[-1][1]+.22)))
    blocked = [p.id for p in document.placements if any(all(
        min(c+s/2, hi)-max(c-s/2, lo)>1e-6 for c,s,(lo,hi) in zip(p.position,p.dimensions,probe))
        for probe in probes)]
    yield ('flame_passages', not blocked, 'Successive chambers and the stack share open flame passages.',
           'A flame passage is obstructed.', blocked)
