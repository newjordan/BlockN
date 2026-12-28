"""The Twin Leats: a military road slung between two gravity conduits."""
from math import pi, sin, cos
import sys

import numpy as np

from .citadel_cistern import receiving_court, court_clear
from .citadel_mill import mill, mill_clear
from .citadel_distribution import distribution, distribution_clear
from .citadel_siphon import siphon, siphon_clear
from .aqueduct import GRADE
from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('citadelbridge', '1.0.0', 'Twin Leats Bridge Citadel')
PRODUCT = STYLE = 'fortified-aqueduct'
SIZE = dict(width=(10, 11), height=(34, 38), depth=(113, 133))
KINDS = dict(foot='foundation', pier='wall', ring='wall', key='wall', haunch='wall',
             road='floor', invert='floor', cheek='wall', guard='wall', crown='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Twin gravity channels flanking a castellated bridge road.',
                       (10, 36, 123), ('travertine', 'tuff', 'castellum', 'watermill', 'distribution', 'siphon'), KINDS.copy(), size=SIZE,
                       lines={'parapet': ('square', 'split')})}
KINDS.update(liner='wall', seal='floor', tread='floor', weir='wall', cascade='floor', axle='wall', rim='wall',
             scoop='wall', spoke='wall', stringer='wall', guide='wall', leaf='wall', lift='wall')
ROAD, BED = 16, 24


class Bridge(Composer):
    module = sys.modules[__name__]
    SIZE = (10, 133)

    def substance(self, role, kind):
        return "tuff" if self.variant == "tuff" else "limestone"

    def arch(self, axis, at, cross, thickness, spring, top, radius, band, joints, rows):
        """Bond alternate barrel rings across the full thickness of the bridge."""
        for j in range(joints):
            angles = [pi*(k/joints-.5) for k in (j, j+.5, j+1)]
            inner, outer = [[(r*sin(a), spring+r*cos(a)) for a in angles]
                            for r in (radius-band, radius)]
            cap = min(top, max(y for _, y in outer)+.25)
            for a, b in _bond(-thickness/2, thickness/2, rows, j % 2):
                for role, outline in [('key' if j == joints//2 else 'ring', outer+inner[::-1]),
                                      ('haunch', outer+[(outer[-1][0], cap), (outer[0][0], cap)])]:
                    self.mesh(role, oriented_profile(outline, b-a, axis, at, cross+(a+b)/2),
                              joint=j, spring=spring)
                if cap < top:
                    center = [at+(outer[0][0]+outer[-1][0])/2, (top+cap)/2, cross+(a+b)/2]
                    size = [outer[-1][0]-outer[0][0], top-cap, b-a]
                    if axis == 'z':
                        center.reverse()
                        size.reverse()
                    self.ashlar('haunch', center, size)

    def arcade(self, x, width, n, base, top, pier, band):
        pitch = (self.d-3)/n
        radius = (pitch-pier)/2
        spring = top-radius-.42
        for i in range(n+1):
            z = (i-n/2)*pitch
            # End abutments extend flush with the approach; shoulders seat both springers.
            extra = (3-pier)/2 if i in (0, n) else 0
            shift = extra/2 if i else -extra/2
            left = band if i else 0
            right = band if i < n else 0
            self.ashlar('pier', (x, (base+spring)/2, z+shift+(right-left)/2),
                        (width, spring-base, pier+left+right+extra))
            if base == ROAD and i < n:
                self.ashlar('guard', (np.sign(x)*(self.w/2-.2), ROAD+.55, z+pitch/2),
                            (.4, 1.1, 2*(radius-band)))
            self.ashlar('pier', (x, (spring+top)/2, z+shift), (width, top-spring, pier+extra))
            if i < n:
                self.arch('z', z+pitch/2, x, width, spring, top, radius, band,
                          25 if base < ROAD else 15, 7 if base < ROAD else 2)

    def leat(self, x, width):
        for a, b in _bond(-self.d/2, self.d/2, 120, False):
            def course(role, dx, thick, lo, hi):
                profile = [(z, y-(z+self.d/2)*GRADE if y else 0) for z, y in
                           ((a, lo), (b, lo), (b, hi), (a, hi))]
                self.mesh(role, oriented_profile([(z, BED+y) for z, y in profile],
                                                 thick, 'z', 0, x+dx))
            course('invert', 0, width, 0, .55)
            for sign in (-1, 1):
                course('cheek', sign*(width+1)/4, (width-1)/2, .55, 1.65)

    def gate(self, z):
        # Transverse barrel, then an open sentry room with narrow light slits.
        for s in (-1, 1):
            self.ashlar('guard', (2.5*s, ROAD+1.5, z), (1, 3, 8))
            self.ashlar('guard', (2.8*s, ROAD+4.5, z), (.4, 3, 8))
        self.arch('x', 0, z, 8, ROAD+3, ROAD+6, 2.6, .6, 17, 8)
        for axis, length, offset in [('x', 6, 3.6), ('z', 6.4, 2.6)]:
            for s in (-1, 1):
                def wall(role, a, b, low, high):
                    center, size = [(.5*(a+b)), (low+high)/2, s*offset], [b-a, high-low, .8]
                    if axis == 'z':
                        center.reverse()
                        size.reverse()
                    center[2] += z
                    self.ashlar(role, center, size)
                l = length/2
                wall('guard', -l, l, ROAD+6, self.h-6)
                for a, b in [(-l, -1.4), (-1, 1), (1.4, l)]:
                    wall('guard', a, b, self.h-6, self.h-3.6)
                wall('guard', -l, l, self.h-3.6, self.h-1)
                for a, b in _bond(-l, l, 4, False):
                    if verse(self.request)['parapet'] == 'split':
                        wall('crown', a, a+.4, self.h-1, self.h)
                        wall('crown', a+.6, a+1, self.h-1, self.h)
                    else:
                        wall('crown', a, a+1, self.h-1, self.h)

    def compose(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        self.PALETTE = dict(wall=(186,161,124,255), ring=(234,211,174,255),
                            key=(156,76,49,255), invert=(169,95,66,255),
                            road=(141,132,119,255), crown=(224,197,151,255))
        if self.variant == 'tuff':
            self.PALETTE['wall'] = (148,123,103,255)
        for i in range(-5, 6):
            trim = .8 if abs(i) == 5 else 0
            self.ashlar('foot', (0, .45, i*(self.d-3)/10-np.sign(i)*trim/2),
                        (self.w, .9, 4.6-trim))
        self.arcade(0, self.w, 10, .9, ROAD-.5, 3, .8)
        self.ashlar('road', (0, ROAD-.25, 0), (self.w, .5, self.d))
        width = self.w/2-3
        for s in (-1, 1):
            x = s*(3+width/2)
            self.arcade(x, width, 20, ROAD, BED, 1.3, .45)
            self.leat(x, width)
            self.gate(s*.3*(self.d-3))
        terminal = self.variant in ('castellum', 'watermill', 'distribution')
        if terminal:
            self.PALETTE.update(tread=(209,180,135,255), weir=(162,82,59,255))
            receiving_court(self)
        barrels = 68 if terminal else 52
        if self.variant == 'watermill':
            self.PALETTE.update(cascade=(178,102,62,255), rim=(143,67,42,255),
                                spoke=(154,97,51,255), scoop=(220,163,89,255))
            mill(self)
            barrels += 10
        if self.variant == 'distribution':
            self.PALETTE.update(leaf=(156,65,33,255), guide=(221,166,81,255), lift=(74,64,55,255))
            distribution(self)
            barrels += 24
        if self.variant == 'siphon':
            self.PALETTE.update(liner=(181,91,57,255), seal=(113,94,83,255),
                                leaf=(145,59,34,255), guide=(208,148,68,255),
                                tread=(223,188,141,255), axle=(70,85,74,255))
            siphon(self)
            barrels += 32
        return self.document(dict(road=ROAD, grade=GRADE, barrels=barrels))


def clear(c, boxes):
    lo, hi = np.asarray(boxes).transpose(1, 0, 2)
    def free(x, half, y, top):
        return not np.any((lo[:,0]<x+half) & (hi[:,0]>x-half) & (lo[:,1]<top) &
                          (hi[:,1]>y) & (lo[:,2]<c.d/2) & (hi[:,2]>-c.d/2))
    if c.variant == 'siphon' and not siphon_clear(c, lo, hi):
        return False
    if c.variant == 'distribution' and not distribution_clear(c, lo, hi):
        return False
    if c.variant == 'watermill' and not mill_clear(c, lo, hi):
        return False
    if c.variant in ('castellum', 'watermill', 'distribution') and not court_clear(c, lo, hi):
        return False
    return free(0, 1.9, ROAD+.001, ROAD+3) and all(
        free(s*(3+c.w/2)/2, .49, BED+.56, BED+1.35) for s in (-1, 1))


def build_document(request):
    return Bridge(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'tuff'}


def rule_checks(document, form):
    c = Bridge(document.request)
    actual = {p.id: p for p in document.placements}
    missing = [p.id for p in c.compose().placements if actual.get(p.id) != p]
    yield ('bridge_bond', not missing and len(actual) == len(document.placements),
           'The barrels and conduits are intact.', 'Missing or changed stones.', missing)
    boxes = [(np.subtract(p.position, np.array(p.dimensions)/2),
              np.add(p.position, np.array(p.dimensions)/2)) for p in document.placements]
    yield ('bridge_clear', bool(boxes) and clear(c, boxes), 'Road and channels open.',
           'A passage is blocked.', [])
