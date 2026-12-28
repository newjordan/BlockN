"""English base-to-ridge cruck barn, without an internal arcade of posts."""
from math import ceil
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('cruckbarn', '1.0.0', 'English Full Cruck Barn Architect')
PRODUCT = STYLE = 'english-full-cruck-barn'
SIZE = dict(width=(5.5, 8.5), height=(5.2, 7.4), depth=(9., 25.))
VARIANTS = ('oak-and-clay', 'dark-oak-and-slate')
PROFILES = ('low-tie', 'raised-tie')
KINDS = dict(plinth='foundation', blade='beam', tie='beam', purlin='beam',
             boarding='wall', jamb='column', header='beam', covering='roof', ridge='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Oak barn carried by paired ground-to-ridge cruck blades.',
                       (7., 6., 14.), VARIANTS, KINDS, size=SIZE, lines={'tie-position': PROFILES})}
DEFAULT_SUBSTANCE = 'oak'
MASSIVE = {'blade': 'each full cruck blade follows a single naturally curved oak from plinth to ridge'}


class Barn(Composer):
    module = sys.modules[__name__]
    SIZE = (5.2, 25.)
    TIMBER_KINDS = frozenset({'beam', 'column'})

    def substance(self, role, kind):
        if role == 'plinth':
            return 'sandstone'
        if kind == 'roof':
            return 'clay-roof-tile' if self.variant == VARIANTS[0] else 'slate'
        return 'oak'

    def compose(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        dark = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (76, 58, 42, 255))
        self.PALETTE.update(plinth=(151, 132, 105, 255), boarding=(77, 66, 56, 255) if dark
                            else (146, 112, 76, 255))
        tiles = (74, 85, 96) if dark else (146, 78, 53)
        self.PALETTE['ridge'] = tuple(c-10 for c in tiles)+(255,)
        x, z = self.w/2, self.d/2
        wall, end = x-.30, z-.32
        eave = min(2.65, self.h-.56*x)*self.vary('eave-height', .04)
        slope = (self.h-.11-eave)/x
        roof = lambda u: self.h-.11-slope*u
        bays = ceil(2*end/3.6)
        step = 2*end/bays
        tie = 3.05 if verse(self.request)['tie-position'] == PROFILES[0] else 3.65

        def section(role, polygon, a, b, **tags):
            self.mesh(role, oriented_profile(polygon, b-a, 'x', 0, (a+b)/2), **tags)

        def box(role, a, b, ya, yb, za, zb):
            self.member(role, a, b, ya, yb, za, zb)

        def plinth(a, b, za, zb, along_x=False):
            start, stop = (a, b) if along_x else (za, zb)
            count = ceil((stop-start)/.82)
            for i in range(count):
                p = start+(stop-start)*i/count
                q = start+(stop-start)*(i+1)/count
                if along_x:
                    box('plinth', p, q, 0, .30, za, zb)
                else:
                    box('plinth', a, b, 0, .30, p, q)

        for i in range(bays+1):
            station = -end+i*step
            za, zb = station-.11, station+.11
            foot = wall-.08
            # The blade bends inward sharply above its foot, then follows the roof.
            spine = [(foot, .30), (foot-.10, eave-.43), (foot-.46, roof(foot-.46)-.19),
                     (0, roof(0)-.19)]
            inner = [(u-.26, y) for u, y in spine[:-1]]+[(0, spine[-1][1]-.31)]
            for sign in (-1, 1):
                section('blade', [(sign*u, y) for u, y in spine+inner[::-1]], za, zb, frame=i)
            # Interpolate the actual blade line to seat each tie inside both blades.
            for (a, y), (b, yy) in zip(spine, spine[1:]):
                if y <= tie <= yy:
                    half = a+(b-a)*(tie-y)/(yy-y)-.06
                    break
            box('tie', -half, half, tie-.18, tie, za, zb)

        for side in (-1, 1):
            lo, hi = sorted((side*(wall-.44), side*(wall+.08)))
            plinth(lo, hi, -end-.10, end+.10)
            for i in range(bays):
                a, b = -end+i*step, -end+(i+1)*step
                lo, hi = sorted((side*(wall-.09), side*wall))
                n = ceil((b-a)/.23)
                for j in range(n):
                    box('boarding', lo, hi, .30, roof(wall)-.08,
                        a+(b-a)*j/n, a+(b-a)*(j+.97)/n)
                for u in (.18*x, .43*x, .68*x, .90*x):
                    p, q = u-.07, u+.07
                    section('purlin', [(side*v, roof(v)+dy) for v, dy in
                                       ((p,-.23),(q,-.23),(q,-.07),(p,-.07))], a, b)

        # End boarding leaves the wagon passage open at both gables.
        door, head = 1.08, 2.62
        for sign in (-1, 1):
            a, b = sorted((sign*(end+.10), sign*(end+.19)))
            for side in (-1, 1):
                lo, hi = sorted((side*door, side*wall))
                plinth(lo, hi, a, b, along_x=True)
                lo, hi = sorted((side*door, side*(door+.13)))
                box('jamb', lo, hi, .30, head, a-.04, b+.04)
            box('header', -door-.13, door+.13, head, head+.18, a-.04, b+.04)
            for lo, hi, bottom in ((-wall,-door,.30),(-door,0,head+.18),
                                   (0,door,head+.18),(door,wall,.30)):
                n = ceil((hi-lo)/.22)
                for j in range(n):
                    p, q = lo+(hi-lo)*j/n, lo+(hi-lo)*(j+.97)/n
                    section('boarding', [(p,bottom),(q,bottom),(q,roof(abs(q))-.05),
                                         (p,roof(abs(p))-.05)], a, b)

        rows, tiles_across = ceil(x/.31), ceil(2*z/.42)
        for j in range(rows):
            p, q = max(0, x*(j-.16)/rows), x*(j+1)/rows
            for k in range(tiles_across):
                a, b = -z+2*z*k/tiles_across, -z+2*z*(k+1)/tiles_across
                shade = (j*11+k*13)%17-8
                self.PALETTE['covering'] = tuple(c+shade for c in tiles)+(255,)
                for sign in (-1, 1):
                    section('covering', [(sign*u, roof(u)+dy) for u, dy in
                                         ((p,-.075),(q,-.075),(q,0),(p,0))], a, b)
        for k in range(tiles_across):
            section('ridge', [(-.15, roof(.15)-.02), (0, self.h-.08), (.15, roof(.15)-.02),
                              (.15, roof(.15)+.04), (0, self.h), (-.15, roof(.15)+.04)],
                    -z+2*z*k/tiles_across, -z+2*z*(k+1)/tiles_across)
        return self.document(dict(bays=bays, bay_length=step, tie_height=tie, eave_height=eave))


def build_document(request):
    return Barn(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'oak', 'sandstone', 'clay-roof-tile', 'slate'}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('cruck_members', not bad and len(actual) == len(document.placements),
           'Crucks, roof and passage match the fitted bay layout.',
           'A barn member is missing, duplicated or altered.', bad)
