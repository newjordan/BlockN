"""North Holland stolp: a hipped farm roof carried by an independent four-post core."""
from math import ceil
import sys

from .historic import Composer, Voids, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('stolp', '1.0.0', 'North Holland Stolp Farmhouse Architect')
PRODUCT = STYLE = 'north-holland-stolp-farmhouse'
SIZE = dict(width=(9., 12.), height=(7.8, 10.8), depth=(12.5, 16.))
PROFILES = ('central-wagon-entry', 'side-wagon-entry')
VARIANTS = ('red-brick-and-reed', 'buff-brick-and-clay')
KINDS = dict(plinth='foundation', wall='wall', post='column', tie='beam', brace='beam',
             lintel='beam', glazing='window', rafter='beam', tile='roof')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(plinth='granite', wall='fired-clay-brick', glazing='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'Hipped North Holland farmhouse with four-post hay core and wagon entry.',
                       (10.5, 9.2, 13.5), VARIANTS, KINDS, size=SIZE,
                       lines={'plan': PROFILES})}


class Stolp(Composer):
    module = sys.modules[__name__]
    SIZE = (7.8, 16.)
    TIMBER_KINDS = frozenset({'beam', 'column'})

    def substance(self, role, kind):
        if role == 'tile':
            return 'thatch' if self.variant == VARIANTS[0] else 'clay-roof-tile'
        return super().substance(role, kind)

    def layout(self):
        w, h, d = (number(value, key, *SIZE[key]) for key, value in
                   zip(SIZE, (self.w, self.h, self.d)))
        x, z = w/2-.34, d/2-.34
        core = 1.55*self.vary('hay-core', .10)
        eave = max(3.2, h-w/2*self.vary('hip-pitch', .09))
        wagon = 0. if verse(self.request)['plan'] == PROFILES[0] else x-1.36
        tie = h-(h-eave)*core/(w/2)-.43
        return x, z, core, eave, wagon, tie

    def compose(self):
        x, z, core, eave, wagon, tie = self.layout()
        reed = self.variant == VARIANTS[0]
        self.PALETTE = dict(plinth=(104,100,94,255), wall=(149,75,54,255) if reed else (195,159,110,255),
                            beam=(91,63,42,255), column=(103,73,49,255), glazing=(87,126,138,255),
                            tile=(154,129,83,255) if reed else (159,68,48,255))
        for sx in (-1, 1):
            for sz in (-1, 1):
                a, b = sx*core, sz*core
                self.member('plinth', a-.28,a+.28,0,.24,b-.28,b+.28)
                self.member('post', a-.15,a+.15,.24,tie,b-.15,b+.15)
            a = sx*core
            self.member('tie', a-.14,a+.14,tie,tie+.26,-core-.15,core+.15)
            self.member('tie', -core+.14,core-.14,tie,tie+.26,a-.14,a+.14)
            # Braces climb inward from the posts to the longitudinal ties.
            for sz in (-1, 1):
                self.mesh('brace', hull([(a+dx,y+dy,b) for dx in (-.07,.07)
                                         for dy in (-.075,.075) for y,b in
                                         ((tie-.84,sz*core),(tie+.06,sz*(core-.9)))]))

        for face, (axis, cross, reach) in enumerate((('x',-z,x+.14),('x',z,x+.14),
                                                       ('z',-x,z-.14),('z',x,z-.14))):
            openings = Voids(0.)
            if face == 0:
                openings.rect(wagon, 2.04, 0., 2.65, 'wagon')
                self.member('lintel', wagon-1.17,wagon+1.17,2.65,2.83,cross-.16,cross+.16)
            else:
                n = ceil(2*reach/3.2)
                for i in range(n):
                    u = -reach+(2*i+1)*reach/n
                    openings.rect(u,.76,1.16,.91,f'sash-{i}')
                    bounds = (u-.38,u+.38,1.16,2.07,cross-.026,cross+.026) if axis == 'x' else (
                        cross-.026,cross+.026,1.16,2.07,u-.38,u+.38)
                    self.member('glazing', *bounds, face=face, bay=i)
            # Wall heads follow the hip plane at the wall line, not the lower eave.
            head = eave + .34*(self.h-eave)/(self.w/2)-.09
            self.run('wall', axis, 0,cross,2*reach,0,head,.28,openings,face=face)

        a,b = self.w/2,self.d/2
        ridge = b-a
        # Principal couples bear directly over the four posts. At shorter
        # ridges their heads meet the end hip instead of the ridge itself.
        for side in (-1,1):
            for end in (-1,1):
                head = max(0., core-ridge)
                self.mesh('rafter', hull([(side*u,y-drop,end*core+dz)
                                          for u in (head,a-.28)
                                          for y in (self.h-(self.h-eave)*u/a,)
                                          for drop in (.13,.34) for dz in (-.085,.085)]),
                          frame='principal', side=side, end=end)
        for side in (-1,1):
            options = dict(thickness=.13 if reed else .055, course=.38 if reed else .24,
                           piece=.64 if reed else .31, rafter='rafter', spacing=.58, section=(.09,.19))
            self.roof_plane('tile', [(side*a,eave,-b),(side*a,eave,b),(0,self.h,ridge),(0,self.h,-ridge)],
                            face=f'long-{side}', **options)
            self.roof_plane('tile', [(-a,eave,side*b),(a,eave,side*b),(0,self.h,side*ridge)],
                            face=f'hip-{side}', **options)
        return self.document(dict(core_half_span=core, wagon_axis=wagon, eave=eave))


def build_document(request):
    return Stolp(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values(), 'thatch', 'clay-roof-tile'}


def rule_checks(document, form):
    _, z, core, _, wagon, tie = Stolp(document.request).layout()
    posts = [p for p in document.placements if p.role == 'post']
    def rounded(row):
        return tuple(round(v, 6) for v in row)
    expected = sorted(rounded((a*core,(.24+tie)/2,b*core,.3,tie-.24,.3))
                      for a in (-1,1) for b in (-1,1))
    yield ('stolp_four_post_core', sorted(rounded((*p.position,*p.dimensions)) for p in posts) == expected,
           'All four posts rise from the stone feet to the hay frame.',
           'A hay-frame post is missing or displaced.', [p.id for p in posts])
    probe = ((wagon-1.,wagon+1.),(.02,2.63),(-z-.16,-z+.16))
    blocked = [p.id for p in document.placements if all(
        min(v+d/2,b)-max(v-d/2,a)>1e-6 for v,d,(a,b) in zip(p.position,p.dimensions,probe))]
    yield ('stolp_wagon_clearance', not blocked, 'The wagon doorway remains open.',
           'A member obstructs the wagon doorway.', blocked)
