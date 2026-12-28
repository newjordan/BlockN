"""Korean open maru pavilion: raised timber deck and a curved tiled gable."""
from math import ceil
import sys

from .historic import Composer, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('maru', '1.0.0', 'Korean Maru Pavilion Architect')
PRODUCT = STYLE = 'korean-open-maru-pavilion'
SIZE = dict(width=(5.5, 13.), height=(4.2, 6.8), depth=(4.5, 8.))
VARIANTS = ('natural-pine-and-grey-tile', 'painted-pine-and-charcoal-tile')
PROFILES = ('quiet-eaves', 'swept-eaves')
KINDS = dict(foot='foundation', pier='column', post='column', sill='beam', joist='beam',
             deck='floor', step='foundation', bracket='beam', tie='beam', strut='beam',
             purlin='beam', rafter='beam', tile='roof', ridge='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Korean pavilion with a raised open plank hall and swept tiled gable.',
                       (8.6, 5.4, 6.2), VARIANTS, KINDS, size=SIZE,
                       lines={'eave-profile': PROFILES})}


class Maru(Composer):
    module = sys.modules[__name__]
    SIZE = (4.2, 13.)
    TIMBER_KINDS = frozenset({'beam', 'column', 'floor'})
    def substance(self, role, kind):
        if role in ("foot", "pier", "step"):
            return "granite"
        return "clay-roof-tile" if kind == "roof" else "softwood"

    def compose(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        painted = self.variant == VARIANTS[1]
        timber = (124, 57, 42, 255) if painted else (145, 96, 49, 255)
        self.PALETTE = dict.fromkeys(KINDS, timber)
        self.PALETTE.update(dict.fromkeys(('foot', 'pier', 'step'), (133, 130, 123, 255)))
        self.PALETTE.update(deck=(174, 131, 85, 255), tile=(52, 56, 59, 255) if painted else
                            (84, 88, 87, 255), ridge=(47, 50, 51, 255),
                            bracket=(47, 105, 89, 255) if painted else timber)
        x, z = self.w/2, self.d/2
        px, pz = x-.60, z-.82
        bays = ceil(2*px/2.95)
        frames = [-px+2*px*i/bays for i in range(bays+1)]
        floor = .54
        cap = self.h-.10
        rise = min(self.h-3.25, z*.58)*self.vary('roof-rise', .06)
        swept = verse(self.request)['eave-profile'] == PROFILES[1]
        # From lip to ridge, each strip gets steeper. The first purlin sits
        # precisely over the column line, not at an arbitrary roof fraction.
        stations = (z, pz, pz*.50, 0.)
        levels = (cap-rise, cap-rise*(.97 if swept else .91), cap-rise*.55, cap)
        beam_tops = [y-.18 for y in levels]
        tie = beam_tops[1]-.16
        for i, a in enumerate(frames):
            for s in (-1, 1):
                b = s*pz
                self.drum('foot', a,b,0,.14,.27,.23,sides=8, frame=i)
                self.drum('pier', a,b,.14,.34,.17,.16,sides=8, frame=i)
                self.drum('post', a,b,.34,tie-.31,.128,.108,sides=16, frame=i)
                for layer in range(2):
                    y = tie-.31+.075*layer
                    arm = .20+.07*layer
                    self.member('bracket', a-arm,a+arm,y,y+.075,b-.094,b+.094, frame=i)
                    self.member('bracket', a-.091,a+.091,y+.016,y+.075,b-arm,b+arm, frame=i)
            self.member('tie', a-.10,a+.10,tie-.16,tie,-pz-.19,pz+.19, frame=i)
            for j in (-1, 0, 1):
                b = j*stations[2]
                self.member('strut', a-.075,a+.075,tie,beam_tops[2 if j else 3]-.16,
                            b-.075,b+.075, frame=i)
        # Beams and floorboards break at the frame lines.
        for i, (a,b) in enumerate(zip(frames, frames[1:])):
            for s in (-1, 1):
                c = s*pz
                self.member('sill', a-.10,b+.10,.29,.40,c-.075,c+.075,bay=i)
            n = ceil((b-a)/.49)
            for j in range(n+1):
                if i and not j:
                    continue
                c = a+(b-a)*j/n
                self.member('joist', c-.055,c+.055,.40,.49,-pz-.13,pz+.13,bay=i)
            count = ceil((2*pz+.27)/.23)
            for j in range(count):
                c,d = [-pz-.135+(2*pz+.27)*k/count for k in (j,j+1)]
                self.member('deck', a+.003,b-.003,.49,floor,c+.003,d-.003,bay=i)
        for j in range(3):
            self.member('step', -.79,.79,j*.18,(j+1)*.18,pz+.135,pz+.81-j*.225, tread=j)

        # Purlins span the posts and short struts; the thin eave strip projects
        # from the outer purlin. Segmented courses follow the changing pitch.
        cuts = [-x+.09]+frames[1:-1]+[x-.09]
        for i,(a,b) in enumerate(zip(cuts,cuts[1:])):
            for j in (-2,-1,0,1,2):
                k = 3-abs(j)
                c = stations[k]*(1 if j >= 0 else -1)
                y = beam_tops[k]
                self.member('purlin', a,b,y-.16,y,c-.095,c+.095,bay=i, line=j)
        for s in (-1,1):
            for j in range(3):
                a,b = s*stations[j],s*stations[j+1]
                u,v = levels[j:j+2]
                self.roof_plane('tile', [(-x,u,a),(x,u,a),(x,v,b),(-x,v,b)],
                                thickness=.045,course=.31,piece=.29,rafter='rafter',
                                spacing=.52,section=(.086,.18), side=s, strip=j)
        n = ceil(self.w/.38)
        for i in range(n):
            self.mesh('ridge', hull([(a,y,b) for a in (-x+self.w*i/n,-x+self.w*(i+1)/n)
                                     for y,b in ((cap-.095,-.16),(cap-.095,.16),
                                                 (self.h,-.056),(self.h,.056))]))
        return self.document(dict(frame_centres=frames, post_row_half_span=pz,
                                  floor_height=floor, clear_height=tie-.16-floor,
                                  roof_stations=stations, roof_levels=levels))


def build_document(request):
    return Maru(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'granite', 'softwood', 'clay-roof-tile'}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('maru_fitted_members', not bad and len(actual) == len(document.placements),
           'The raised deck, post frame, and curved gable retain their fitted members.',
           'A pavilion member is missing, displaced, duplicated or changed.', bad)
