"""Shetland click mill: a stone millhouse built over a horizontal waterwheel."""
from collections import Counter
from math import ceil, cos, sin, tau
import sys

import trimesh

from .historic import Composer, hull, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('clickmill', '1.0.0', 'Shetland Click Mill Architect')
PRODUCT = STYLE = 'shetland-horizontal-click-mill'
SIZE = dict(width=(3.6, 6.), height=(4.3, 6.), depth=(6., 11.))
VARIANTS = ('grey-stone-and-slate', 'warm-stone-and-slate')
RUNNERS = ('eight-paddles', 'twelve-paddles')
KINDS = dict(abutment='wall', wall='wall', lintel='beam', joist='beam', floor='floor',
             rafter='beam', batten='beam', slate='roof', ridge='roof', bearing='wall',
             shaft='beam', hub='beam', paddle='beam', millstone='floor', launder='beam')
DEFAULT_SUBSTANCE = 'sandstone'
SUBSTANCES = dict.fromkeys(('joist', 'floor', 'rafter', 'batten', 'hub', 'paddle', 'launder'),
                           'oak')
SUBSTANCES.update(slate='slate', ridge='slate', shaft='wrought-iron', millstone='granite')
FORMS = {PRODUCT: form(PRODUCT, 'Stone grain mill with a direct-drive horizontal wheel.',
                       (4.6, 4.9, 8.), VARIANTS, KINDS, size=SIZE,
                       lines={'runner': RUNNERS})}


class ClickMill(Composer):
    module = sys.modules[__name__]
    SIZE = (3.6, 11.)

    def compose(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        runner = verse(self.request)['runner']
        count = 8 if runner == RUNNERS[0] else 12
        warm = self.variant == VARIANTS[1]
        stone = (151, 129, 106, 255) if warm else (125, 130, 124, 255)
        self.PALETTE = dict.fromkeys(KINDS, (102, 75, 51, 255))
        self.PALETTE.update(wall=stone, abutment=stone, lintel=stone, bearing=stone,
                            millstone=(125, 125, 119, 255), shaft=(49, 51, 50, 255),
                            slate=(67, 76, 83, 255), ridge=(79, 86, 88, 255))
        half = w/2
        x, front, back = half-.20, -d/2+.20, d/2-1.25
        t, deck = .42, 1.40
        # Vary inside the headroom limit, rather than clipping every steep
        # draw to the same roof when the mill is short and wide.
        max_pitch = (h-deck-1.9-.21)/x
        pitch = min(.57, max_pitch/1.12) * self.vary('roof-pitch', .12)

        def roof(u):
            return h-.09-pitch*abs(u)

        eave = roof(x)-.12
        doorway = dict(id='mill-door', center=0, width=.90, sill=0, height=1.83)

        for side in (-1, 1):
            self.ashlar('abutment', (side*(x-t/2), deck/2, (front+back)/2),
                        (t, deck, back-front), axis='z', bank=side)
        self.shell('wall', -x, x, front, back, deck, eave, t, openings={'front': [doorway]})
        self.member('lintel', -.62, .62, deck+1.83, deck+1.97, front-.035, front+t)

        gable = [(-x, eave), (x, eave), (0, roof(0)-.12)]
        for face, at in (('front', front+t/2), ('back', back-t/2)):
            self.profile_wall('wall', gable, 'x', at, t, face=face, gable=True)

        # Joists straddle the drive; the center board is cut around the spindle.
        z0, z1 = front, back
        for a, b in ((z0+.10, -.18), (.18, z1-.10)):
            n = ceil((b-a)/.62)
            for i in range(n+1):
                z = a+(b-a)*i/n
                self.member('joist', -x+.13, x-.13, deck-.22, deck-.055, z-.055, z+.055)
        n = 2*ceil((2*x-.55)/.40)+1
        for i in range(n):
            a, b = -x+.28+(2*x-.56)*i/n, -x+.28+(2*x-.56)*(i+1)/n
            spans = ((z0, -.085), (.085, z1)) if i == n//2 else ((z0, z1),)
            for lo, hi in spans:
                self.member('floor', a, b, deck-.055, deck, lo, hi, board=i)

        z0, z1 = -d/2, back+.20
        n = ceil((z1-z0-.24)/(.94*self.vary('rafter-spacing', .12)))

        def slope(role, a, b, lo, hi, drop, thickness, **tags):
            self.mesh(role, oriented_profile([(a, roof(a)-drop-thickness),
                                             (b, roof(b)-drop-thickness),
                                             (b, roof(b)-drop), (a, roof(a)-drop)],
                                            hi-lo, 'x', 0, (lo+hi)/2), **tags)

        courses = ceil(half/.28)
        for side in (-1, 1):
            for i in range(n+1):
                z = z0+.12+(z1-z0-.24)*i/n
                slope('rafter', *sorted((0, side*half)), z-.05, z+.05, .105, .115)
            for j in range(courses):
                a, b = sorted((side*half*j/courses,
                               side*half*(j+1)/courses))
                u = side*half*(j+.5)/courses
                slope('batten', u-.026, u+.026, z0+.04, z1-.04, .045, .06)
                tiles = ceil((z1-z0)/.40)
                step = (z1-z0)/tiles
                cuts = [z0, *(z0+(k-.5*(j%2))*step for k in range(1, tiles+1)
                              if k-.5*(j%2) < tiles), z1]
                for lo, hi in zip(cuts, cuts[1:]):
                    slope('slate', a, b, lo, hi-.003, 0, .045, course=j, side=side)
        for i in range(n):
            lo, hi = z0+(z1-z0)*i/n, z0+(z1-z0)*(i+1)/n
            self.mesh('ridge', oriented_profile([(-.13, roof(.13)-.022), (0, h-.071),
                                                 (.13, roof(.13)-.022), (0, h)],
                                                hi-lo, 'x', 0, (lo+hi)/2))

        def cylinder(role, r, low, high, **tags):
            self.mesh(role, trimesh.creation.cylinder(radius=r, sections=32,
                      segment=((0, low, 0), (0, high, 0))), **tags)

        self.member('bearing', -.24, .24, 0, .26, -.33, .33)
        cylinder('shaft', .050, .26, deck+.39)
        cylinder('hub', .185, .48, .70)
        for i in range(count):
            angle = tau*i/count
            c, s = cos(angle), sin(angle)
            self.mesh('paddle', hull([(r*c-v*s, y, r*s+v*c)
                                      for r, y0, thickness in ((.13,.56,.045), (.80,.48,.14), (.94,.48,.14))
                                      for y in (y0, y0+thickness) for v in (-.047,.047)]), spoke=i)
        cylinder('millstone', .57, deck, deck+.17, stone='bed')
        cylinder('millstone', .55, deck+.18, deck+.36, stone='runner')

        # Open three-board chute; off-axis outlet points into the swept paddle tips.
        for idx, (a, b, rise, thickness) in enumerate(((.65,.99,0,.055), (.65,.70,.055,.15),
                                                        (.94,.99,.055,.15))):
            self.mesh('launder', hull([(u, y+rise+dy, z) for u in (a,b)
                      for z, y in ((.45,.65), (d/2,1.03)) for dy in (0,thickness)]), board=idx)
        return self.document(dict(runner=runner, paddle_count=count, drive='direct vertical spindle',
                                  tailrace='open between abutments'))


def build_document(request):
    return ClickMill(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    def signature(p):
        return p.role, tuple(round(v, 7) for v in (*p.position, *p.dimensions))

    expected = ClickMill(document.request).compose().placements
    for code, roles in [('complete_direct_drive', {'bearing', 'hub', 'shaft', 'paddle', 'millstone'}),
                        ('complete_open_launder', {'launder'}),
                        ('complete_millhouse', set(KINDS)-{'bearing','hub','shaft','paddle','millstone','launder'})]:
        actual = Counter(signature(p) for p in document.placements if p.role in roles)
        target = Counter(signature(p) for p in expected if p.role in roles)
        yield code, actual == target, 'Members occupy their specified seats.', (
            'A member is missing, duplicated, or displaced.'), []
