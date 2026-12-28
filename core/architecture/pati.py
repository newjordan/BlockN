"""Newar pati: a raised, open-front public resting porch."""
from math import ceil, sqrt
import sys

from .historic import Composer, _bond, hull, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('pati', '1.0.0', 'Newar Street Resthouse Architect')
PRODUCT = STYLE = 'newar-pati-resthouse'
SIZE = dict(width=(5., 13.), height=(3.6, 5.4), depth=(3., 5.))
VARIANTS = ('red-brick-and-blackwood', 'ochre-brick-and-redwood')
PROFILES = ('close-bays', 'wide-bays')
KINDS = dict(plinth='foundation', paving='floor', tread='stair', wall='wall',
             post_foot='foundation', post='column', capital='beam', plate='beam',
             tie='beam', rafter='beam', tile='roof', ridge='roof', bench='floor',
             bench_leg='column')
FORMS = {PRODUCT: form(PRODUCT, 'Raised Newar street resthouse with a brick back and an open timber colonnade.',
                       (8., 4.2, 4.), VARIANTS, KINDS, size=SIZE, lines={'colonnade': PROFILES})}
SUBSTANCES = dict.fromkeys(KINDS, 'oak')
SUBSTANCES.update(plinth='fired-clay-brick', wall='fired-clay-brick', paving='limestone',
                  tread='limestone', post_foot='limestone', tile='clay-roof-tile', ridge='clay-roof-tile')
DECK = .45


class Pati(Composer):
    module = sys.modules[__name__]
    SIZE = (3., 13.)
    TIMBER_KINDS = frozenset({'beam', 'column', 'floor'})

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        x, z = self.w/2, self.d/2
        end = x-.34
        spacing = 1.93 if verse(self.request)['colonnade'] == PROFILES[0] else 2.64
        bays = ceil(2*end/(spacing*self.vary('bay-spacing', .065)))
        marks = [-end+2*end*i/bays for i in range(bays+1)]
        front, back = -z+.65, z-.42
        peak = self.h-.09
        pitch = min(.55*self.vary('roof-pitch', .09), (peak-2.98)/z)
        # Normal roof thickness projected to vertical at the rear plate.
        seat = peak-pitch*back-.24*sqrt(1+pitch*pitch)
        return marks, front, back, peak, pitch, seat

    def compose(self):
        marks, front, back, peak, pitch, seat = self.layout()
        x, z = self.w/2, self.d/2
        dark = self.variant == VARIANTS[0]
        timber = (69, 45, 34, 255) if dark else (125, 57, 40, 255)
        self.PALETTE = dict.fromkeys(KINDS, timber)
        self.PALETTE.update(paving=(141, 135, 122, 255), tread=(160, 151, 133, 255),
                            post_foot=(139, 130, 119, 255),
                            capital=(106, 66, 43, 255) if dark else (151, 78, 47, 255),
                            tile=(133, 65, 48, 255) if dark else (159, 89, 55, 255),
                            ridge=(105, 52, 41, 255) if dark else (131, 68, 42, 255))
        left, right = marks[0]-.16, marks[-1]+.16
        deck_front, deck_back = front-.25, back+.14
        depth = deck_back-deck_front
        # Filled plinth in linear masonry lifts with a stone-paved top.
        self.PALETTE['plinth'] = (138, 77, 60, 255) if dark else (164, 104, 67, 255)
        self.ashlar('plinth', (0, .18, (deck_front+deck_back)/2), (right-left, .36, depth))
        for a, b in _bond(left, right, ceil((right-left)/.58), False):
            for c, d in _bond(deck_front, deck_back, ceil(depth/.48), False):
                self.member('paving', a, b, .36, DECK, c, d)
            self.member('tread', a, b, 0, .15, -z, deck_front)
            self.member('tread', a, b, .15, .30, -z+.20, deck_front)
        courses = ceil((seat-.18-DECK)/.083)
        tones = ((159, 85, 62, 255), (170, 94, 70, 255), (151, 78, 59, 255)) if dark else (
                 (178, 112, 66, 255), (188, 121, 72, 255), (169, 104, 62, 255))
        for j in range(courses):
            y = DECK+(seat-.18-DECK)*j/courses
            top = DECK+(seat-.18-DECK)*(j+1)/courses
            for i, (a, b) in enumerate(_bond(left, right, ceil((right-left)/.25), bool(j%2))):
                self.PALETTE['wall'] = tones[(i+2*j)%len(tones)]
                self.member('wall', a+.003, b-.003, y, top, back-.14, back+.14, course=j)
        for i, u in enumerate(marks):
            self.member('post_foot', u-.14, u+.14, DECK, .58, front-.14, front+.14, frame=i)
            self.member('post', u-.085, u+.085, .58, seat-.32, front-.085, front+.085, frame=i)
            cap = [(u-.085,seat-.34),(u+.085,seat-.34),(u+.14,seat-.25),
                   (u+.24,seat-.18),(u-.24,seat-.18),(u-.14,seat-.25)]
            self.mesh('capital', oriented_profile(cap, .19, 'x', 0, front), frame=i)
            self.member('tie', u-.075, u+.075, seat, seat+.14, front-.10, back+.10, frame=i)
        for i, (a, b) in enumerate(zip(marks, marks[1:])):
            for v in (front, back):
                self.member('plate', left if i == 0 else a, right if i == len(marks)-2 else b,
                            seat-.18, seat+pitch*(back-abs(v)), v-.115, v+.115, bay=i)
            self.member('bench', a+.005, b-.005, .89, .96, back-.64, back-.18, bay=i)
            for u in (a+.20, b-.20):
                self.member('bench_leg', u-.055, u+.055, DECK, .89,
                            back-.55, back-.26, bay=i)
        for sign in (-1, 1):
            self.roof_plane('tile', [(-x,peak,0),(x,peak,0),(x,peak-pitch*z,sign*z),
                                     (-x,peak-pitch*z,sign*z)], thickness=.05, course=.24, piece=.25,
                            rafter='rafter', spacing=.47, section=(.075,.19), side=sign)
        for a, b in _bond(-x, x, ceil(self.w/.38), False):
            self.mesh('ridge', hull([(u,y,v) for u in (a,b) for y,v in
                                     ((peak-pitch*.13,-.13),(self.h,0),
                                      (peak-pitch*.13,.13),(peak-.04,0))]))
        return self.document(dict(bays=len(marks)-1, roof_pitch=pitch, platform_height=DECK))


def build_document(request):
    return Pati(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return set(SUBSTANCES.values())


def rule_checks(document, form):
    model = Pati(document.request)
    marks, front, back, _, _, seat = model.layout()
    posts = [p for p in document.placements if p.role == 'post']
    expected = [(u, (.58+seat-.32)/2, front, .17, seat-.32-.58, .17) for u in marks]
    rounded = lambda rows: sorted(tuple(round(v, 6) for v in row) for row in rows)
    yield ('pati_post_stations', rounded((*p.position,*p.dimensions) for p in posts) == rounded(expected),
           'The colonnade follows its bay stations.', 'A colonnade post is missing or displaced.',
           [p.id for p in posts])
    blocked = [p.id for p in document.placements if any(
        all(min(c+d/2, hi)-max(c-d/2, lo) > 1e-6 for c, d, (lo, hi) in zip(
            p.position, p.dimensions, ((a+.25,b-.25),(DECK,DECK+2.),(-model.d/2,back-.65))))
        for a, b in zip(marks, marks[1:]))]
    yield ('pati_open_bays', not blocked, 'All bays are open to the street.',
           'A member blocks access from the street.', blocked)
