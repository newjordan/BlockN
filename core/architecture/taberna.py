"""Pompeian-inspired street shops with timber lofts behind open thresholds."""
import math
import sys
from collections import Counter

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('taberna', '1.0.0', 'Roman Street Shop Architect')
PRODUCT = STYLE = 'roman-street-tabernae'
SIZE = {'width': (7, 28), 'height': (4.4, 6.6), 'depth': (5, 9)}
VARIANTS = ('red-brick-and-terracotta', 'lime-plaster-and-terracotta')
KINDS = dict(paving='floor', masonry='wall', jamb='wall', lintel='beam', sill='floor',
             joist='beam', loft_board='floor', ladder='beam', rafter='beam', batten='beam', tile='roof', cover_tile='roof')
SUBSTANCES = dict(paving='limestone', sill='limestone', lintel='oak', joist='oak',
                  loft_board='oak', ladder='oak', rafter='oak', batten='oak', tile='clay-roof-tile', cover_tile='clay-roof-tile')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
FORMS = {PRODUCT: form(PRODUCT, 'Roman street shops with broad openings and rear timber lofts.',
                       (11, 5, 6.8), VARIANTS, KINDS, lines={}, size=SIZE)}
FLOOR = .16
PIER = .38


class Taberna(Composer):
    module = sys.modules[__name__]
    SIZE = (4.4, 28)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        count = max(2, round(self.w / (3.6 * self.vary('shop-pitch', .10))))
        pitch = (self.w - PIER) / count
        return [(-self.w/2 + PIER + i*pitch, -self.w/2 + (i+1)*pitch)
                for i in range(count)]

    def levels(self):
        return (2.30 * self.vary('lintel-height', .05),
                self.d * .15 * self.vary('roof-pitch', .10))

    def compose(self):
        bays = self.layout()
        head, rise = self.levels()
        x, z = self.w/2, self.d/2
        back = z-PIER
        loft = .04*self.d
        deck = head+.32
        brick = (192, 175, 148, 255) if self.variant == VARIANTS[1] else (165, 87, 63, 255)
        self.PALETTE = dict(masonry=brick, jamb=brick, lintel=(111, 72, 46, 255),
                            sill=(158, 147, 128, 255), paving=(175, 162, 140, 255),
                            loft_board=(132, 90, 58, 255), joist=(108, 70, 46, 255),
                            ladder=(113, 73, 43, 255), rafter=(102, 67, 41, 255),
                            batten=(118, 81, 56, 255), tile=(155, 77, 52, 255), cover_tile=(176, 92, 62, 255))

        def roof(p):
            return self.h - rise*(z-p)/self.d

        def masonry(role, a, b, c, d, low, high):
            for i,(y0,y1) in enumerate(_bond(low, high, math.ceil((high-low)/.22), False)):
                for u,v in _bond(a,b,math.ceil((b-a)/.43),i%2):
                    self.member(role,u,v,y0,y1,c,d,construction='coursed-masonry')

        def slope(role, a, b, c, d, drop, thick):
            y0,y1 = roof(c)-drop,roof(d)-drop
            self.mesh(role, oriented_profile([(c,y0-thick),(d,y1-thick),(d,y1),(c,y0)],
                                             b-a,'z',0,(a+b)/2))

        def closure(a, b, c, d):
            low, high = roof(c)-.135, roof(d)-.135
            for u,v in _bond(a,b,math.ceil((b-a)/.43),False):
                self.mesh('masonry', oriented_profile([(c,low),(d,low),(d,high)],
                                                       v-u,'z',0,(u+v)/2))

        self.slab('paving', -x,x,-z,z,0,FLOOR,module=.57)
        masonry('masonry', -x,x,back,z,FLOOR,roof(back)-.135)
        closure(-x,x,back,z)
        for a in [-x] + [b for _,b in bays]:
            # Shared walls separate tenancies; the end walls use the same pier module.
            for c,d in _bond(-z,back,math.ceil(self.d/.52),False):
                masonry('jamb' if c == -z else 'masonry',a,a+PIER,c,d,FLOOR,roof(c)-.135)
                closure(a,a+PIER,c,d)
        for i,(a,b) in enumerate(bays):
            self.slab('sill', a, b, -z, -z+PIER, FLOOR, FLOOR+.06, bay=i)
            self.member('lintel',a-.12,b+.12,head,head+.25,-z,-z+PIER,bay=i)
            masonry('masonry',a,b,-z,-z+PIER,head+.25,roof(-z)-.135)
            closure(a,b,-z,-z+PIER)
            n = math.ceil((back-loft)/.55)
            for j in range(n):
                p = loft+.07+(back-loft-.14)*j/(n-1)
                self.member('joist',a,b,deck-.18,deck,p-.06,p+.06,bay=i,index=j)
            for u,v in _bond(a,b,math.ceil((b-a)/.22),False):
                self.member('loft_board',u,v,deck,deck+.055,loft,back,bay=i)
            for u in (a+.18,a+.64):
                self.member('ladder',u,u+.07,FLOOR,deck+.50,loft-.12,loft-.05)
            for j in range(1,math.ceil((deck-FLOOR)/.28)):
                y = FLOOR+j*.28
                self.member('ladder',a+.25,a+.64,y,y+.05,loft-.12,loft-.05)
        n = math.ceil(self.w/.65)
        for j in range(n):
            a = -x+(j+.5)*self.w/n
            slope('rafter',a-.07,a+.07,-z,z,.195,.15)
        tiles = _bond(-x,x,math.ceil(self.w/.33),False)
        for j,(c,d) in enumerate(_bond(-z,z,math.ceil(self.d/.39),False)):
            for a,b in _bond(-x,x,math.ceil(self.w/3),j%2):
                slope('batten',a,b,c+.04,c+.11,.135,.06)
            for a,b in tiles:
                slope('tile',a,b,c,d,.06,.075)
            # Convex imbrices mask the seams between flat tegulae.
            for _, joint in tiles[:-1]:
                cap = oriented_profile([(-.075,-.06),(-.043,-.016),(0,0),
                                        (.043,-.016),(.075,-.06),(.053,-.06),
                                        (.027,-.035),(0,-.027),(-.027,-.035),(-.053,-.06)],
                                       d-c,'x',joint,(c+d)/2)
                cap.vertices[:, 1] += self.h - rise*(z-cap.vertices[:, 2])/self.d
                self.mesh('cover_tile', cap)
        return self.document({'shops': len(bays), 'loft_depth': back-loft, 'opening_head': head})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values()}


def build_document(request):
    return Taberna(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    c = Taberna(document.request)
    bays = c.layout()
    head, _ = c.levels()
    members = [p for p in document.placements if p.role in ('lintel', 'joist')]
    n = math.ceil((c.d/2-PIER-.04*c.d)/.55)
    expected = Counter([('lintel', i, None) for i in range(len(bays))] +
                       [('joist', i, j) for i in range(len(bays)) for j in range(n)])
    actual = Counter((p.role,p.parameters.get('bay'),p.parameters.get('index')) for p in members)
    yield ('taberna_members', expected == actual, 'Every shop has a lintel and complete loft framing.',
           'A lintel or loft joist is missing or duplicated.', [p.id for p in members])

    def hits(p, a, b):
        return all(v+s/2 > lo+1e-6 and v-s/2 < hi-1e-6 for v,s,lo,hi in zip(
            p.position, p.dimensions, (a,FLOOR+.06,-c.d/2), (b,head,-c.d/2+PIER)))

    blocked = [p.id for p in document.placements if any(hits(p,a,b) for a,b in bays)]
    yield ('taberna_open_fronts', not blocked, 'Each street opening is clear.',
           'A member blocks a street opening.', blocked)
