"""Nagayamon: a Japanese long gate with rooms flanking a central passage."""
from math import ceil
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('nagayamon', '1.0.0', 'Japanese Long Gate Architect')
PRODUCT = STYLE = 'japanese-nagayamon-gate'
SIZE = dict(width=(9., 21.), height=(4.7, 7.), depth=(3.8, 7.))
VARIANTS = ('white-plaster-and-charcoal', 'ochre-plaster-and-grey-tile')
PROFILES = ('service-gate', 'broad-gate')
KINDS = dict(sill='foundation', flag='floor', post='column', lintel='beam', plate='beam',
             stud='column', lath='wall', tie='beam', boarding='wall', plaster='wall', screen='beam',
             gable='wall', rafter='beam', tile='roof', ridge='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Japanese long gate with lattice-fronted wings under one tiled gable.',
                       (13., 5.6, 5.), VARIANTS, KINDS, size=SIZE,
                       lines={'gate-profile': PROFILES})}
DEFAULT_SUBSTANCE = 'cedar'
SUBSTANCES = dict(sill='granite', flag='granite', plaster='lime-plaster',
                  tile='clay-roof-tile', ridge='clay-roof-tile')


class Nagayamon(Composer):
    module = sys.modules[__name__]
    SIZE = (3.8, 21.)
    TIMBER_KINDS = frozenset({'column', 'beam'})

    def compose(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        white = self.variant == VARIANTS[0]
        self.PALETTE = dict.fromkeys(KINDS, (68, 49, 37, 255) if white else (99, 68, 47, 255))
        self.PALETTE.update(sill=(116, 115, 108, 255), flag=(145, 142, 130, 255),
                            plaster=(239, 229, 208, 255) if white else (212, 170, 111, 255),
                            roof=(50, 55, 62, 255) if white else (105, 108, 110, 255))
        for role in ('tile', 'ridge'):
            self.PALETTE[role] = self.PALETTE['roof']
        x, z = self.w/2, self.d/2
        end, face = x-.40, z-.58
        broad = verse(self.request)['gate-profile'] == PROFILES[1]
        gate = self.passage((3.25 if broad else 2.55)*self.vary('opening', .06))/2
        if end-gate < 1.65:
            raise ValueError('Gate clearance leaves insufficient width for the flanking rooms')
        peak = self.h-.13
        # Both the lintel and the projecting rafter tails must clear the drive.
        pitch = min(.76*self.vary('roof-pitch', .09), (peak-3.45)/face,
                    (peak-3.12)/z)
        plate = peak-face*pitch-.19
        bays = ceil((end-gate)/1.85)
        if (end-gate)/bays < 1.05:
            bays -= 1
        n = ceil(self.d/.64)
        for j in range(n):
            self.member('flag', -gate, 0, 0, .13, -z+self.d*j/n, -z+self.d*(j+1)/n)
            self.member('flag', 0, gate, 0, .13, -z+self.d*j/n, -z+self.d*(j+1)/n)
        for side in (-1, 1):
            for front in (-1, 1):
                v = front*face
                a, b = sorted((side*gate, side*end))
                self.wall_run(a, b, v, bays, plate, screened=front == -1, inner=side)
            for u in (side*(gate+.10), side*end):
                n = ceil((2*face-.22)/.8)
                for j in range(n):
                    a = -face+.11+(2*face-.22)*j/n
                    b = -face+.11+(2*face-.22)*(j+1)/n
                    self.member('sill', u-.10, u+.10, 0, .25, a, b)
                    self.member('boarding', u-.065, u+.065, .25, 1.05, a, b)
                    self.infill(a, b, 1.05, plate, u, 'z')
            for post in [p for p in self.placements if p.role == 'post' and
                         p.position[0]*side > 0 and p.position[2] < 0]:
                u = post.position[0]
                self.member('tie', u-.09, u+.09, plate, plate+.15, -face-.10, face+.10)
            # Two runs of vertical boards meet at the ridge; the sloping
            # cuts follow the gable rather than scaling a single timber panel.
            n = ceil(face/.22)
            for slope in (-1, 1):
                for j in range(n):
                    a, b = sorted((slope*face*j/n, slope*face*(j+1)/n))
                    rise = peak-.10-plate
                    top_a = plate + rise*(1-abs(a)/face)
                    top_b = plate + rise*(1-abs(b)/face)
                    section = [(a,plate),(b,plate)]
                    if top_b > plate+1e-8:
                        section.append((b,top_b))
                    if top_a > plate+1e-8:
                        section.append((a,top_a))
                    self.mesh('gable', oriented_profile(section, .12, 'z', 0, side*end))
        for front in (-1, 1):
            v = front*face
            self.member('lintel', -gate-.20, gate+.20, plate-.27, plate, v-.12, v+.12)
            # Continuous eave plate assembled from pieces aligned with the room frames.
            cuts = [-end-.11, -gate-.10, gate+.10, end+.11]
            for a, b in zip(cuts, cuts[1:]):
                n = ceil((b-a)/3.8)
                for j in range(n):
                    self.member('plate', a+(b-a)*j/n, a+(b-a)*(j+1)/n,
                                plate, plate+.14, v-.11, v+.11)
            self.roof_plane('tile', [(-x,peak,0),(x,peak,0),(x,peak-z*pitch,front*z),
                                     (-x,peak-z*pitch,front*z)], thickness=.06, course=.34,
                            piece=.30, rafter='rafter', spacing=.65, section=(.09,.17))
        n = ceil(self.w/.42)
        for j in range(n):
            self.mesh('ridge', oriented_profile([(-.16,peak-.16*pitch),(0,self.h),
                (.16,peak-.16*pitch),(.11,peak-.16*pitch-.04),(0,peak-.04),
                (-.11,peak-.16*pitch-.04)], self.w/n, 'z', 0, -x+self.w*(j+.5)/n))
        clear_top = min(p.position[1]-p.dimensions[1]/2 for p in self.placements
                        if p.role != 'flag' and abs(p.position[0])-p.dimensions[0]/2 < gate-1e-7)
        return self.document(dict(wing_bays=bays, opening_width=2*gate,
                                  opening_height=clear_top-.13, roof_pitch=pitch))

    def wall_run(self, a, b, v, bays, plate, *, screened, inner):
        step = (b-a)/bays
        stations = [a+step*i for i in range(bays+1)]
        stations[0 if inner > 0 else -1] += inner*.10
        for u in stations:
            self.member('post', u-.10, u+.10, .25, plate, v-.11, v+.11)
        for i, (left, right) in enumerate(zip(stations, stations[1:])):
            for j in range(3):
                start = left-.10+(right-left)*j/3
                end = left-.10+(right-left)*(j+1)/3 + (.20 if i == bays-1 and j == 2 else 0)
                self.member('sill', start, end, 0, .25, v-.11, v+.11)
            l, r = left+.10, right-.10
            n = ceil((r-l)/.18)
            for j in range(n):
                self.member('boarding', l+(r-l)*j/n, l+(r-l)*(j+.99)/n,
                            .25, 1.08, v-.08, v+.08)
            self.member('stud', l, l+.065, 1.08, plate, v-.075, v+.075)
            self.member('stud', r-.065, r, 1.08, plate, v-.075, v+.075)
            if screened:
                for y in (1.08, 1.92):
                    self.member('screen', l+.065, r-.065, y, y+.065, v-.075, v+.075)
                for j in range(1, n+1):
                    u = l+.065+(r-l-.13)*j/(n+1)
                    self.member('screen', u-.016, u+.016, 1.145, 1.92, v-.038, v+.038)
            self.infill(l+.065, r-.065, 1.985 if screened else 1.08, plate, v, 'x')

    def infill(self, a, b, bottom, top, cross, axis):
        # Render is a thin finish over timber lath, not a stone slab.
        n = ceil((b-a)/.17)
        for j in range(n):
            u = a+(b-a)*(j+.5)/n
            half = min(.032, (b-a)/(2*n))
            bounds = ((u-half, u+half, bottom, top, cross-.045, cross+.045)
                      if axis == 'x' else
                      (cross-.045, cross+.045, bottom, top, u-half, u+half))
            self.member('lath', *bounds)
        section = [(a,bottom),(b,bottom),(b,top),(a,top)]
        for sign in (-1, 1):
            self.mesh('plaster', oriented_profile(section, .018, axis, 0, cross+sign*.051))


def build_document(request):
    return Nagayamon(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values()}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    changed = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('gate_member_fit', not changed and len(actual) == len(document.placements),
           'Gate and room members match the fitted layout.', 'A gate or room member was altered.', changed)
