"""Roman provincial amphitheatre: an axial arena inside an elliptical cavea."""
from math import ceil, cos, hypot, pi, sin
import sys

from .historic import oriented_profile, sector_mesh
from .schema import ArchitectInfo
from .sonnet import Poem, form, roll

ARCHITECT = ArchitectInfo('amphitheatre', '1.0.0', 'Roman Elliptical Amphitheatre Architect')
PRODUCT = STYLE = 'roman-elliptical-amphitheatre'
VARIANTS = ('travertine-and-limestone', 'red-brick-and-limestone')
REGISTERS = ('solid-attic', 'upper-arcade')
SIZE = dict(width=(24., 38.), height=(6.6, 9.), depth=(32., 50.))
KINDS = dict(pier='wall', voussoir='wall', spandrel='wall', stringcourse='wall',
             attic='wall', underpinning='foundation', bench='floor', stair='stair', podium='wall',
             arena_step='stair')
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = {'underpinning': 'roman-concrete'}
FORMS = {PRODUCT: form(PRODUCT, 'Elliptical Roman arena with radial seating, axial gates and a perpetual arcade.',
                       (28., 7., 36.), VARIANTS, KINDS.keys() - {'attic'}, size=SIZE,
                       ratios={'depth/width': (1.15, 1.45)}, lines={'register': REGISTERS})}


class Amphitheatre(Poem):
    module = sys.modules[__name__]
    SIZE = (6.6, 50.)

    def layout(self):
        # Central bays on the long axis; joints at the ends of the short axis.
        n = 4 * ceil(pi * self.d / 12.4) + 2
        angles = tuple(pi/2 + 2*pi*(i-.5)/n for i in range(n+1))
        start = .53 * self.vary('arena-proportion', .045)
        end = .84
        rows = ceil((end-start) * self.w/2 / .76)
        return n, angles, start, end, rows

    def substance(self, role, kind):
        if role in ('pier', 'spandrel', 'attic') and self.variant == VARIANTS[1]:
            return 'fired-clay-brick'
        if role in ('pier', 'spandrel', 'attic'):
            return 'travertine'
        return super().substance(role, kind)

    def arcade(self, i, a, b, base, top, level, gate):
        # The major-axis extrema are at the end joints of the gate chords.
        rz = self.d/2/cos((b-a)/2)
        x0,z0 = self.w/2*cos(a), rz*sin(a)
        x1,z1 = self.w/2*cos(b), rz*sin(b)
        span = hypot(x1-x0,z1-z0)
        half = span * (.34 if gate else .28)
        ring = .20
        spring = base + (1.94 if level == 0 else 1.15)
        depth = .54
        inset = 1 - 2*depth/self.w

        def stone(role, polygon, **tags):
            mesh = oriented_profile(polygon, depth, 'x', 0, 0)
            for v in mesh.vertices:
                u = v[0]/span+.5
                scale = 1 - (v[2]/depth+.5)*(1-inset)
                v[0], v[2] = scale*(x0+(x1-x0)*u), scale*(z0+(z1-z0)*u)
            if mesh.volume < 0:
                mesh.invert()
            self.mesh(role, mesh, bay=i, register=level, axial=gate, **tags)

        def course(role, a, b, lo, hi):
            count = ceil((hi-lo)/.32)
            for j in range(count):
                y0,y1 = (lo+(hi-lo)*k/count for k in (j,j+1))
                stone(role, [(a,y0),(b,y0),(b,y1),(a,y1)], course=j)

        if level == 1 and self.line('register') == REGISTERS[0]:
            for j in range(2):
                course('attic', span*(j/2-.5), span*((j+1)/2-.5), base, top-.18)
        else:
            for side in (-1, 1):
                course('pier', side*half, side*span/2, base, spring)
            outer = half+ring
            crown = spring+outer+.085
            for j in range(9):
                lo,hi = pi*j/9, pi*(j+1)/9
                p,q = [(outer*cos(t), spring+outer*sin(t)) for t in (lo,hi)]
                stone('voussoir', [p,q,(half*cos(hi),spring+half*sin(hi)),
                                   (half*cos(lo),spring+half*sin(lo))],
                      course=j, keystone=j==4, clear_span=2*half)
                stone('spandrel', [p,q,(q[0],crown),(p[0],crown)], course=j)
            for side in (-1, 1):
                course('spandrel', side*outer, side*span/2, spring, crown)
                course('spandrel', 0, side*span/2, crown, top-.18)
        for side in (-1, 1):
            course('stringcourse', 0, side*span/2, top-.18, top)

    def compose(self):
        n, angles, start, end, rows = self.layout()
        red = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (202, 181, 149, 255))
        self.PALETTE.update(bench=(221,204,172,255), stair=(194,174,142,255),
                            underpinning=(147,126,101,255), podium=(185,162,126,255),
                            stringcourse=(232,213,180,255), arena_step=(194,174,142,255))
        if red:
            self.PALETTE.update(dict.fromkeys(('pier','spandrel','attic'), (157,85,62,255)))

        def sector(role, a, b, ra, rb, lo, hi, **params):
            mesh = sector_mesh(0, 0, ra, rb, a, b, lo, hi, segments=1)
            mesh.vertices[:,0] *= self.w/2
            mesh.vertices[:,2] *= self.d/2
            self.mesh(role, mesh, **params)

        split = 3.70
        gates = (0, n//2)
        stairs = tuple((2 + i*(n//2-4)//3 + h*n//2) for h in (0,1) for i in range(4))
        rise = (split-.20-1.02)/rows
        for i,(a,b) in enumerate(zip(angles,angles[1:])):
            gate = i in gates
            self.arcade(i, a, b, 0, split, 0, gate)
            self.arcade(i, a, b, split, self.h, 1, gate)
            if gate:
                continue
            if i in stairs:
                mid = (a+b)/2
                tangent = hypot(self.w/2*sin(mid),self.d/2*cos(mid))
                gap = min((b-a)*.34, .43/(tangent*start))
                cuts = [(a,mid-gap,False),(mid-gap,mid+gap,True),(mid+gap,b,False)]
            else:
                cuts = [(a,(a+b)/2,False),((a+b)/2,b,False)]
            for j,(u,v,stair) in enumerate(cuts):
                if stair:
                    for k in range(6):
                        ra, rb = (start - (6-m)*.22/(self.w/2) for m in (k,k+1))
                        sector('arena_step', u,v,ra,rb,0,(k+1)*.17,bay=i,step=k)
                else:
                    for lift in range(3):
                        sector('podium', u,v,start-.022,start, lift*.34,(lift+1)*.34,bay=i, strip=j, course=lift)
                for row in range(rows):
                    for step in range(2 if stair else 1):
                        steps = 2 if stair else 1
                        ra,rb = (start+(end-start)*(row+k/steps)/rows for k in (step,step+1))
                        top = 1.02+rise*(row+(step+1)/steps)
                        tags = dict(bay=i, strip=j, row=row, step=step)
                        loads = ceil((top-.15)/1.35)
                        for lift in range(loads):
                            sector('underpinning',u,v,ra,rb,(top-.15)*lift/loads,
                                   (top-.15)*(lift+1)/loads,unit='core',lift=lift,**tags)
                        sector('stair' if stair else 'bench',u,v,ra,rb,top-.15,top,**tags)
        return self.document({'arcade_bays': n, 'seating_rows': rows, 'radial_stairs': len(stairs),
                              'axial_gate_bays': list(gates)})


def build_document(request):
    return Amphitheatre(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    theatre = Amphitheatre(document.request)
    n, _, _, _, rows = theatre.layout()
    stones = [p for p in document.placements if p.role == 'voussoir' and p.parameters.get('keystone')]
    levels = 1 + (theatre.line('register') == REGISTERS[1])
    expected = {(i, r) for i in range(n) for r in range(levels)}
    actual = [(p.parameters['bay'], p.parameters['register']) for p in stones]
    yield ('arcade_rhythm', len(actual) == len(expected) and set(actual) == expected,
           'Every arcade bay has a crown.', 'Missing or duplicate arcade crown.', [p.id for p in stones])
    seating = [p for p in document.placements if p.role in ('underpinning','bench','stair','podium','arena_step')]
    blocked = [p.id for p in seating if p.parameters.get('bay') in (0,n//2)]
    yield ('axial_access', not blocked, 'Both arena approaches are clear.', 'An axial approach is blocked.', blocked)
    steps = [p for p in seating if p.role == 'stair']
    stairs = {(p.parameters['bay'], p.parameters['row'], p.parameters['step']) for p in steps}
    yield ('radial_access', len(stairs) == len(steps) == 8*rows*2,
           'Eight double-riser radial aisles are complete.', 'An aisle tread is missing or duplicated.',
           [p.id for p in steps])
