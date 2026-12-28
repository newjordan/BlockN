"""Baltard-inspired market pavilion: iron arcade, side aisles and raised light band."""
from collections import Counter
from math import ceil, pi, sin
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('baltard', '1.0.0', 'Paris Iron Market Pavilion Architect')
PRODUCT = STYLE = 'paris-baltard-market-pavilion'
SIZE = dict(width=(8., 16.), height=(6., 10.), depth=(8., 24.))
VARIANTS = ('green-iron-and-red-brick', 'blue-iron-and-buff-brick')
PROFILES = ('glazed', 'louvered')
KINDS = dict(plinth='wall', pier='wall', column='beam', rib='beam', eaves='beam',
             sash='beam', glass='window', louver='beam', purlin='beam', slate='roof', ridge='roof')
DEFAULT_SUBSTANCE = 'cast-iron'
SUBSTANCES = dict(plinth='limestone', pier='fired-clay-brick', glass='window-glass',
                  slate='slate', ridge='slate')
FORMS = {PRODUCT: form(PRODUCT, 'Iron market pavilion with a raised clerestory over lower side aisles.',
                       (11., 7.5, 16.), VARIANTS, KINDS.keys()-{'glass', 'louver'}, lines={'clerestory': PROFILES}, size=SIZE)}


class Pavilion(Composer):
    module = sys.modules[__name__]
    SIZE = (6., 24.)

    def compose(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        profile = verse(self.request)['clerestory']
        green = self.variant == VARIANTS[0]
        self.PALETTE = dict.fromkeys(KINDS, (52, 91, 76, 255) if green else (60, 79, 105, 255))
        self.PALETTE.update(plinth=(192, 180, 153, 255),
                            pier=(157, 80, 62, 255) if green else (190, 150, 98, 255),
                            slate=(65, 72, 87, 255), ridge=(53, 61, 73, 255), glass=(151, 190, 199, 150))
        outer, nave = w/2-.29, w*.29
        rise = min(nave*.39*self.vary('nave-pitch', .13), h-4.95)
        head = h-.12-rise
        sill = head-.91
        side_eave = sill-min(.85, (outer-nave)*.30)
        bays = ceil((d-.64)/(3.25*self.vary('frame-spacing', .12)))
        frames = [-d/2+.32+(d-.64)*i/bays for i in range(bays+1)]
        spring = sill-.29

        def profile_beam(role, a, b, y0, y1, thickness, z, depth, **tags):
            self.mesh(role, oriented_profile([(a, y0-thickness), (b, y1-thickness),
                                              (b, y1), (a, y0)], depth, 'x', 0, z), **tags)

        for i, z in enumerate(frames):
            for x in (-outer, -nave, nave, outer):
                self.member('plinth', x-.24, x+.24, 0, .17, z-.24, z+.24, frame=i)
                # Alternating brick courses with a centered iron column above.
                for course in range(5):
                    joints = [-.195, -.065, .065, .195] if course%2 else [-.195, 0, .195]
                    for a, b in zip(joints, joints[1:]):
                        self.member('pier', x+a+.002, x+b-.002, .17+.083*course,
                                    .17+.083*(course+1), z-.195, z+.195, frame=i, course=course)
                top = sill if abs(x) == nave else side_eave
                self.member('column', x-.076, x+.076, .585, top-.11, z-.076, z+.076, frame=i)
                self.member('column', x-.12, x+.12, top-.11, top, z-.12, z+.12, frame=i)
            # Small cast segments share vertical joints; paired plates bridge each joint.
            segments = ceil(2*nave/1.2)
            def arch(x):
                return spring+(.91+rise-.17)*sin(pi*(x+nave)/(2*nave))

            for j in range(segments):
                a, b = -nave+2*nave*j/segments, -nave+2*nave*(j+1)/segments
                points = [(a+(b-a)*k/4, arch(a+(b-a)*k/4)) for k in range(5)]
                self.mesh('rib', oriented_profile(points+[(x, y-.15) for x,y in reversed(points)],
                                                  .11, 'x', 0, z), frame=i, span='nave', segment=j)
                if j:
                    for side in (-1, 1):
                        profile_beam('rib', a-.10, a+.10, arch(a-.10)-.028, arch(a+.10)-.028,
                                     .09, z+side*.061, .016, frame=i, span='splice')
            for side in (-1, 1):
                a, b = sorted(((side*nave, sill), (side*w/2, side_eave-.08)))
                profile_beam('rib', a[0], b[0], a[1], b[1], .13, z, .11, frame=i, span='aisle')
                a, b = sorted(((side*nave, head), (0, h-.12)))
                profile_beam('rib', a[0], b[0], a[1], b[1], .13, z, .11, frame=i, span='nave-rafter')
                x = side*nave
                self.member('sash', x-.045, x+.045, sill, head, z-.055, z+.055, frame=i)

        for i, (a,b) in enumerate(zip(frames, frames[1:])):
            for side in (-1, 1):
                x = side*nave
                for yy in (sill, head):
                    self.member('eaves', x-.064, x+.064, yy-.085, yy, a, b, bay=i)
                x0 = side*outer
                self.member('eaves', x0-.06, x0+.06, side_eave-.09, side_eave, a, b, bay=i)
                n = ceil((b-a)/.66)
                for j in range(n):
                    u, v = a+(b-a)*j/n, a+(b-a)*(j+1)/n
                    if j:
                        self.member('sash', x-.034, x+.034, sill, head, u-.022, u+.022, bay=i)
                    if profile == 'glazed':
                        self.member('glass', x-.014, x+.014, sill, head-.085, u+.021, v-.021, bay=i)
                    else:
                        for row in range(5):
                            y = sill+.11+row*.15
                            profile_beam('louver', x-.055, x+.055, y+side*.042, y-side*.042,
                                         .026, (u+v)/2, v-u-.04, bay=i)

        for side in (-1, 1):
            for label, a, b in [('nave', (0, h-.12), (side*(nave+.10), head-.10*rise/nave)),
                                ('aisle', (side*nave, sill), (side*w/2, side_eave-.08))]:
                a,b = sorted((a,b))
                rows = ceil((b[0]-a[0])/.48)
                columns = ceil(d/.82)
                for j in range(rows):
                    u,v = j/rows,(j+1)/rows
                    x0,y0 = (s+(t-s)*u for s,t in zip(a,b))
                    x1,y1 = (s+(t-s)*v for s,t in zip(a,b))
                    for k in range(columns):
                        z0,z1 = -d/2+d*k/columns,-d/2+d*(k+1)/columns
                        profile_beam('slate', x0,x1,y0+.045,y1+.045,.045,(z0+z1)/2,z1-z0,
                                     span=label, side=side, course=j)
                    for z0,z1 in zip(frames,frames[1:]):
                        self.member('purlin', (x0+x1)/2-.027,(x0+x1)/2+.027,
                                    (y0+y1)/2-.059,(y0+y1)/2+.003,z0,z1,span=label)
        for a,b in zip([-d/2,*frames], [*frames,d/2]):
            self.mesh('ridge', oriented_profile([(-.13,h-.115),(0,h),(.13,h-.115),
                                                 (.13,h-.155),(0,h-.063),(-.13,h-.155)],
                                                b-a,'x',0,(a+b)/2))
        return self.document(dict(clerestory=profile, bays=bays, nave_width=2*nave, open_market_floor=True))


def build_document(request):
    return Pavilion(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    expected = Pavilion(document.request).compose().placements
    for code, roles in [('complete_iron_frames', {'plinth','pier','column','rib'}),
                        ('continuous_clerestory', {'eaves','sash','glass','louver'}),
                        ('complete_roof_courses', {'purlin','slate','ridge'})]:
        def signature(parts):
            return Counter((p.role, p.position, p.dimensions,
                            tuple(map(tuple, p.parameters.get('vertices', ())))) for p in parts if p.role in roles)
        yield (code, signature(document.placements) == signature(expected),
               'Members occupy their intended seats.', 'Members are missing or misplaced.', [])
