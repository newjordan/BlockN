"""Bernese Oberland-inspired chalet: masonry socle, timber courses and sheltering eaves."""
import math
import sys

import trimesh

from core.architectural_geometry import extrude_profile
from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('chalet', '1.0.0', 'Bernese Timber Chalet Architect')
PRODUCT = STYLE = 'bernese-timber-chalet'
SIZE = {'width': (8, 16), 'height': (7, 11), 'depth': (9, 22)}
VARIANTS = ('honey-timber', 'smoked-timber')
KINDS = {'socle': 'foundation', 'stair': 'foundation', 'sill': 'beam', 'post': 'column',
         'course': 'wall', 'gable': 'wall', 'sash': 'window', 'glass': 'window',
         'shutter': 'wall', 'bracket': 'beam', 'deck': 'floor', 'rail': 'beam',
         'baluster': 'column', 'ridge': 'beam', 'purlin': 'beam', 'tie': 'beam', 'strut': 'column', 'joist': 'beam', 'loft': 'floor', 'rafter': 'beam', 'slate': 'roof'}
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = {'socle': 'granite', 'stair': 'granite', 'slate': 'slate', 'glass': 'window-glass'}
FORMS = {PRODUCT: form(PRODUCT, 'Coursed timber chalet with a sheltered gallery above a granite socle.',
                       (12, 8.5, 15), VARIANTS, KINDS, lines={}, size=SIZE)}
MAX_BAY = 3.2


class Chalet(Composer):
    module = sys.modules[__name__]
    SIZE = (7, 22)

    def layout(self):
        w, h, d = (number(getattr(self, attr), name, *SIZE[name]) for name, attr in
                   (('width', 'w'), ('height', 'h'), ('depth', 'd')))
        overhang = .90*self.vary('eaves', .12)
        x, z = w/2-overhang, d/2-1.48
        rise = min(.45*w, h-5.55)*self.vary('gable_rise', .10)
        nx, nz = math.ceil(2*x/MAX_BAY) | 1, math.ceil(2*z/MAX_BAY)
        xs = [-x + 2*x*i/nx for i in range(nx+1)]
        zs = [-z + 2*z*i/nz for i in range(nz+1)]
        return w/2, h, d/2, rise, xs, zs

    def profile(self, role, points, a, b):
        mesh = extrude_profile(points, b-a)
        mesh.apply_translation((0, 0, (a+b)/2))
        self.mesh(role, mesh)

    def compose(self):
        roof_x, h, roof_z, rise, xs, zs = self.layout()
        x, z = xs[-1], zs[-1]
        plinth, gallery = .56, 3.11
        timber = (147, 104, 64, 255) if self.variant == VARIANTS[0] else (86, 61, 46, 255)
        self.PALETTE = dict.fromkeys(KINDS, timber)
        self.PALETTE.update(socle=(141, 137, 127, 255), stair=(156, 150, 139, 255),
                            slate=(62, 69, 76, 255), glass=(69, 105, 118, 255),
                            sash=(223, 210, 178, 255), shutter=(57, 88, 69, 255),
                            rail=(94, 66, 46, 255), bracket=(94, 66, 46, 255))

        def roof(at):
            return h-rise*abs(at)/roof_x

        def wall(a, b, plane, front, entrance=False, gallery_door=False):
            # Local u follows the facade; v is its normal coordinate.
            def piece(role, u0, u1, y0, y1, v0=plane-.12, v1=plane+.12):
                if front:
                    self.member(role, u0, u1, y0, y1, v0, v1)
                else:
                    self.member(role, v0, v1, y0, y1, u0, u1)

            mid = (a+b)/2
            openings = [(plinth if entrance else 1.16, 2.63 if entrance else 2.33, .91 if entrance else .90)]
            if front:
                openings.append((gallery if gallery_door else 3.63, 5.12 if gallery_door else 4.83, .88))
            top = roof(x)-.17
            courses = math.ceil((top-plinth)/.22)
            cuts = sorted({plinth, top, *(plinth+(top-plinth)*i/courses for i in range(1, courses)),
                           *(y for lo, hi, _ in openings for y in (lo, hi))})
            for y0, y1 in zip(cuts, cuts[1:]):
                opening = next((width for lo, hi, width in openings if lo <= (y0+y1)/2 <= hi), None)
                for u0, u1 in (((a, b),) if opening is None else
                               ((a, mid-opening/2), (mid+opening/2, b))):
                    piece('course', u0, u1, y0, y1)
            for i, (lo, hi, width) in enumerate(openings):
                l, r = mid-width/2, mid+width/2
                if not ((entrance and i == 0) or (gallery_door and i == 1)):
                    piece('glass', l, r, lo, hi, plane-.035, plane+.035)
                    for u in (l, mid, r):
                        piece('sash', u-.027, u+.027, lo, hi)
                    for y in (lo, (lo+hi)/2, hi):
                        piece('sash', l, r, y-.025, y+.025)
                    sign = math.copysign(1, plane)
                    v0, v1 = sorted((plane+sign*.12, plane+sign*.17))
                    shutter = min(.34, ((b-a)-width)/2-.11)
                    for u0, u1 in ((l-shutter, l-.045), (r+.045, r+shutter)):
                        piece('shutter', u0, u1, lo, hi, v0, v1)

        def base(cx, cz, w, d, axis):
            self.ashlar('socle', (cx, plinth/2, cz), (w, plinth, d), axis=axis)

        for sign in (-1, 1):
            face, side = sign*z, sign*x
            base(0, face, 2*x+.26, .31, 'x')
            base(side, 0, .31, 2*z-.31, 'z')
            for i, (a, b) in enumerate(zip(xs, xs[1:])):
                door = sign == -1 and i == (len(xs)-1)//2
                wall(a, b, face, True, entrance=door, gallery_door=door)
            for a, b in zip(zs, zs[1:]):
                wall(a, b, side, False)
            for at in xs:
                self.member('post', at-.08, at+.08, plinth, roof(x)-.17, face-.15, face+.15)
            for at in zs[1:-1]:
                self.member('post', side-.15, side+.15, plinth, roof(x)-.17, at-.08, at+.08)
            # Taper each horizontal timber course to the pitch, splitting at facade bays.
            start = roof(x)-.17
            count = math.ceil((h-.17-start)/.19)
            gable_cuts = sorted([*xs, 0.])
            for i in range(count):
                low = start+(h-.17-start)*i/count
                high = start+(h-.17-start)*(i+1)/count
                for a, b in zip(gable_cuts, gable_cuts[1:]):
                    edge = min(x, (h-.17-low)*roof_x/rise)
                    lo, hi = max(a, -edge), min(b, edge)
                    if hi-lo < 1e-8:
                        continue
                    kink = (h-.17-high)*roof_x/rise * (-1 if hi <= 0 else 1)
                    top_line = [(u, min(high, roof(u)-.17)) for u in
                                [hi, *([kink] if lo+1e-8 < kink < hi-1e-8 else []), lo]]
                    self.profile('gable', [(lo, low), (hi, low),
                                  *(p for p in top_line if p[1]-low > 1e-8)], face-.12, face+.12)

        # Three entry treads; the top tread meets the socle rather than blocking the doorway.
        for i in range(3):
            self.member('stair', -.66, .66, 0, plinth*(i+1)/3, -z-1.04+.30*i, -z-.12)
        front = -z-1.22
        for a, b in zip(xs, xs[1:]):
            self.member('sill', a, b, gallery-.28, gallery-.12, front, front+.16)
            self.member('rail', a, b, gallery+.92, gallery+1.01, front, front+.10)
        for a in xs:
            self.member('bracket', a-.085, a+.085, gallery-.33, gallery-.12, front, -z+.14)
            # A knee cut from one timber, sloping up from the wall to the gallery beam.
            mesh = extrude_profile([(-z-.12, gallery-.95), (-z-.12, gallery-.72),
                                    (front+.1, gallery-.16), (front+.1, gallery-.33)], .14)
            # Profile's horizontal axis becomes the depth axis; rotate, don't reflect.
            mesh.apply_transform(trimesh.transformations.rotation_matrix(-math.pi/2, (0, 1, 0)))
            mesh.apply_translation((a, 0, 0))
            self.mesh('bracket', mesh)
        n = math.ceil(2*x/.18)
        for i in range(n):
            a, b = -x+2*x*i/n, -x+2*x*(i+1)/n
            self.member('deck', a, b-.003, gallery-.10, gallery, front, -z-.10)
            m = (a+b)/2
            self.member('baluster', m-.023, m+.023, gallery, gallery+.93, front+.026, front+.074)
        for at in (-x, x):
            self.member('rail', at-.05, at+.05, gallery+.92, gallery+1.01, front, -z-.11)
            for i in range(6):
                p = front+(i+.5)*(-z-.11-front)/6
                self.member('baluster', at-.024, at+.024, gallery, gallery+.93, p-.024, p+.024)

        # Transverse loft joists bear on the two long timber walls.
        loft_bays = math.ceil(2*z/.58)
        for i in range(loft_bays+1):
            at = -z+2*z*i/loft_bays
            self.member('joist', -x, x, gallery-.27, gallery-.075, at-.07, at+.07)
        for i in range(n):
            a, b = -x+2*x*i/n, -x+2*x*(i+1)/n
            for lo, hi in zip(zs, zs[1:]):
                self.member('loft', a, b-.003, gallery-.075, gallery, lo, hi)

        stations = [-roof_z+.11, *zs, roof_z-.11]
        for a, b in zip(stations, stations[1:]):
            self.member('ridge', -.105, .105, h-.40, h-.17, a, b)
            for at in (-x, -x*.53, x*.53, x):
                self.member('purlin', at-.075, at+.075, roof(at)-.42, roof(at)-.29, a, b)
        # Cross frames beneath the purlins carry the ridge back to the side walls.
        tie_top = roof(x)-.37
        for station in zs:
            self.member('tie', -x, x, tie_top-.20, tie_top, station-.085, station+.085)
            for at in (-x*.53, 0, x*.53):
                bottom = roof(at)-(.40 if at == 0 else .42)
                if bottom > tie_top:
                    self.member('strut', at-.065, at+.065, tie_top, bottom,
                                station-.075, station+.075)
        for station in stations:
            for a, b in ((-roof_x+.10, 0), (0, roof_x-.10)):
                self.profile('rafter', [(a, roof(a)-.31), (b, roof(b)-.31),
                                        (b, roof(b)-.095), (a, roof(a)-.095)],
                             station-.085, station+.085)
        rows, pieces = math.ceil(roof_x/.32), math.ceil(2*roof_z/2)
        for sign in (-1, 1):
            for i in range(rows):
                a, b = sorted((sign*roof_x*i/rows, sign*roof_x*(i+1)/rows))
                cuts = [-roof_z, *[-roof_z+2*roof_z*(j-.5*(i%2))/pieces
                                   for j in range(1, pieces+i%2)], roof_z]
                for lo, hi in zip(cuts, cuts[1:]):
                    self.profile('slate', [(a, roof(a)-.10), (b, roof(b)-.10),
                                           (b, roof(b)), (a, roof(a))], lo, hi)
        return self.document({'facade_bays': len(xs)-1, 'side_bays': len(zs)-1,
                              'gable_rise': rise, 'side_overhang': roof_x-x})


def build_document(request):
    return Chalet(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, _, roof_z, _, xs, zs = Chalet(document.request).layout()
    rafters = [p for p in document.placements if p.role == 'rafter']
    actual = sorted(round(p.position[2], 6) for p in rafters)
    expected = sorted(round(z, 6) for z in [-roof_z+.11, *zs, roof_z-.11] for _ in range(2))
    yield ('rafter_grid', actual == expected, 'Paired rafters repeat along the ridge.',
           'The rafter grid is missing members or has shifted.', [p.id for p in rafters])
    deck = [p for p in document.placements if p.role == 'deck']
    covered = bool(deck) and all(p.position[2]-p.dimensions[2]/2 >= -roof_z+.20 for p in deck)
    yield ('sheltered_gallery', covered, 'The front gallery sits behind the drip line.',
           'The front gallery is missing or projects beyond its shelter.', [p.id for p in deck])
