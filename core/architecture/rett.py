"""Icelandic rétt: a dry-stone sorting court with radial pens."""
from math import asin, ceil, cos, floor, pi, sin
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, verse

ARCHITECT = ArchitectInfo('rett', '1.0.0', 'Icelandic Sheep-Sorting Fold Architect')
PRODUCT = STYLE = 'icelandic-rett-sheepfold'
SIZE = dict(width=(14., 30.), height=(1.15, 1.8), depth=(14., 30.))
VARIANTS = ('blue-black-basalt', 'rust-brown-volcanic-stone')
PROFILES = ('generous-pens', 'compact-pens')
KINDS = dict(perimeter='wall', sorting_ring='wall', divider='wall')
FORMS = {PRODUCT: form(PRODUCT, 'Open Icelandic dry-stone fold with a central court and wedge pens.',
                       (20., 1.45, 20.), VARIANTS, KINDS, size=SIZE,
                       ratios={'depth/width': (.8, 1.25)}, lines={'pen-layout': PROFILES},
                       reroll_precision={'height': 2})}
PEN_MOUTH = .96


class Rett(Composer):
    module = sys.modules[__name__]
    SIZE = (1., 30.)

    def substance(self, role, kind):
        return 'basalt' if self.variant == VARIANTS[0] else 'tuff'

    def compose(self):
        for axis, val in zip(SIZE, (self.w, self.h, self.d)):
            number(val, axis, *SIZE[axis])
        self.ratio(self.d/self.w, 'depth/width', .8, 1.25)
        span = min(self.w, self.d)
        dense = verse(self.request)['pen-layout'] == PROFILES[1]
        count = 4 * max(2, ceil(span/(7 if dense else 10)))
        step = 2*pi/count
        radius = span*.30
        # Use the inside face as the datum so the mouth never shrinks at the base.
        half_mouth = asin(PEN_MOUTH/(2*radius))
        half_entry = asin(.8/(span/2))
        courses = ceil(self.h/.23)
        dark = self.variant == VARIANTS[0]
        colors = ((65, 70, 76), (83, 86, 88), (103, 104, 101), (73, 76, 79)) if dark else (
            (122, 88, 68), (151, 106, 78), (166, 125, 93), (135, 98, 84))
        target = .77*self.vary('stone-length', .21)

        def stone(role, corners, row, sector, index, host):
            self.PALETTE[role] = colors[(3*row+5*sector+index) % len(colors)]+(255,)
            self.stone(role, hull(corners), host, row, sector=sector)

        def ring(role, a, b, r, s, height, sector):
            host = self.host(role)
            pieces = ceil(max(r, s)*(b-a)/target)
            for row in range(courses):
                for i, (u, v) in enumerate(_bond(a, b, pieces, row % 2)):
                    corners = []
                    for level in (row, row+1):
                        t = level/courses
                        # Both faces batter inward toward the top of each wall.
                        for offset in (.11*t, .55-.10*t):
                            for theta in (u, v):
                                corners.append(((r-offset)*cos(theta), height*t, (s-offset)*sin(theta)))
                    stone(role, corners, row, sector, i, host)

        for k in range(count):
            a, b = k*step, (k+1)*step
            mid = (a+b)/2
            # Sector zero is a through lane: a wider gap at both its ends.
            if k == 0:
                ring('perimeter', a, mid-half_entry, self.w/2, self.d/2, self.h, k)
                ring('perimeter', mid+half_entry, b, self.w/2, self.d/2, self.h, k)
            else:
                ring('perimeter', a, b, self.w/2, self.d/2, self.h, k)
            gap = asin(.8/radius) if k == 0 else half_mouth
            ring('sorting_ring', a, mid-gap, radius+.55, radius+.55, self.h*.88, k)
            ring('sorting_ring', mid+gap, b, radius+.55, radius+.55, self.h*.88, k)

            dx, dz = cos(a), sin(a)
            x0, z0 = (radius+.31)*dx, (radius+.31)*dz
            x1, z1 = (self.w/2-.30)*dx, (self.d/2-.30)*dz
            length = ((x1-x0)**2+(z1-z0)**2)**.5
            nx, nz = -(z1-z0)/length, (x1-x0)/length
            pieces = ceil(length/target)
            host = self.host('divider')
            for row in range(courses):
                for i, (u, v) in enumerate(_bond(0., 1., pieces, row % 2)):
                    corners = []
                    for level in (row, row+1):
                        t = level/courses
                        for edge in (-1, 1):
                            offset = edge*(.23-.07*t)
                            for f in (u, v):
                                corners.append((x0+f*(x1-x0)+offset*nx, self.h*.88*t,
                                                z0+f*(z1-z0)+offset*nz))
                    stone('divider', corners, row, k, i, host)
        return self.document(dict(pens=count-1, sorting_radius=radius, pen_mouth=PEN_MOUTH,
                                  stone_courses=courses))


def build_document(request):
    return Rett(request).compose()


def random_controls(product, rng):
    # A low fold has no whole-metre height within its envelope.
    width = rng.randint(*map(int, SIZE["width"]))
    lo, hi = SIZE["depth"]
    return dict(width=width, height=rng.randint(115, 180)/100,
                depth=rng.randint(ceil(max(lo, .8*width)), floor(min(hi, 1.25*width))))


def substances_for(form):
    return {'basalt', 'tuff'}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    changed = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('rett_sorting_plan', not changed and len(actual) == len(document.placements),
           'The court, pen mouths, through lane and battered stone courses match the sorting plan.',
           'A sorting-fold stone is missing, duplicated or misplaced.', changed)
