"""Wharenui-inspired meeting house: a deep front porch under a continuous gable."""
from math import ceil
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('wharenui', '1.0.0', 'Aotearoa Wharenui Architect')
PRODUCT = STYLE = 'aotearoa-wharenui'
SIZE = dict(width=(6., 11.), height=(4.8, 7.), depth=(9., 18.))
PORCHES = ('open-mahau', 'sheltered-mahau')
VARIANTS = ('red-ochre-and-cream', 'weathered-red-and-timber')
KINDS = dict(pad='foundation', bearer='beam', deck='floor', board='wall',
             post='column', plate='beam', sill='beam', trim='ornament',
             sash='window', inlay='ornament', rafter='beam', shingle='roof', bargeboard='beam')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = {'pad': 'basalt', 'sash': 'window-glass'}
FORMS = {PRODUCT: form(PRODUCT, 'Gabled timber meeting hall with a recessed front wall and deep mahau.',
                       (8., 5.8, 13.), VARIANTS, KINDS, size=SIZE, lines={'porch': PORCHES})}
DOOR = (1.04, 2.06)
DOOR_LEFT = -1.20
DECK = .32


class Wharenui(Composer):
    module = sys.modules[__name__]
    SIZE = (4.8, 18.)

    def layout(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        eave = max(2.93, h-w*.29*self.vary('gable-rise', .10))
        porch = 2.65 if verse(self.request)['porch'] == PORCHES[1] else 1.85
        return w/2-.46, -d/2+porch, d/2-.30, eave, porch

    def compose(self):
        x, front, rear, eave, porch = self.layout()
        half, nose, tail = self.w/2, -self.d/2, self.d/2
        weathered = self.variant == VARIANTS[1]
        red = (119, 57, 43, 255) if weathered else (156, 53, 38, 255)
        pale = (152, 117, 83, 255) if weathered else (226, 206, 169, 255)
        self.PALETTE = dict.fromkeys(KINDS, red) | dict(
            pad=(91, 87, 83, 255), board=pale, deck=(133, 100, 72, 255),
            shingle=(110, 101, 89, 255) if weathered else (67, 54, 45, 255),
            sash=(48, 66, 67, 255), inlay=pale)
        deck_front = nose+.12
        bays = _bond(front, rear, ceil((rear-front)/(2.1*self.vary('bay-run', .12))), False)
        for a, b in [(deck_front,front), *bays]:
            self.member('bearer', -x,x,.14,.25,a,a+.14)
            for c in (-x+.25, 0, x-.25):
                self.member('pad', c-.20,c+.20,0,.14,a,a+.33)
            for c, d in _bond(-x,x,ceil(2*x/.21),False):
                self.member('deck', c,d-.004,.25,DECK,a,b)
        self.member('bearer', -x,x,.14,.25,rear-.14,rear)
        for c in (-x+.25, 0, x-.25):
            self.member('pad', c-.20,c+.20,0,.14,rear-.33,rear)

        def boards(a,b,y,top,z, side=False):
            for c,d in _bond(a,b,ceil((b-a)/.22),False):
                bounds = (z,z+.085,y,top,c,d) if side else (c,d,y,top,z,z+.085)
                self.member('board', *bounds)

        for a,b in bays:
            for side in (-1,1):
                edge = side*(x-.085) - (.085 if side == -1 else 0)
                boards(a,b,DECK,eave-.10,edge,True)
        for side in (-1,1):
            edge = side*(x-.14)
            for a,b in [(deck_front,front), *bays]:
                self.member('plate', edge-.10,edge+.10,eave-.18,eave+.18,a,b)
            for z in (deck_front+.11, front, *(b-.09 for _,b in bays)):
                self.member('post', edge-.10,edge+.10,DECK,eave-.16,z-.09,z+.09)
            if porch > 2.:
                boards(deck_front,front,DECK,1.12,edge-.04,True)
                self.member('sill',edge-.075,edge+.115,1.12,1.21,deck_front,front)

        # A single off-centre door and a separate window share the sheltered front wall.
        dl, dr = DOOR_LEFT, DOOR_LEFT+DOOR[0]
        wl, wr = .55, 1.69
        head = DECK+DOOR[1]
        for a,b in ((-x,dl),(dr,wl),(wr,x)):
            boards(a,b,DECK,eave-.10,front)
        boards(dl,dr,head,eave-.10,front)
        boards(wl,wr,DECK,1.18,front)
        boards(wl,wr,2.23,eave-.10,front)
        boards(-x,x,DECK,eave-.10,rear-.085)
        for c in (dl,dr,wl,wr):
            bottom, top = (DECK,head) if c in (dl,dr) else (1.13,2.28)
            l,r = (c-.096,c) if c in (dl,wl) else (c,c+.096)
            self.member('trim',l,r,bottom,top,front-.045,front+.03)
        for a,b,y in ((dl-.096,dr+.096,head),(wl-.096,wr+.096,2.23),(wl-.096,wr+.096,1.13)):
            self.member('sill',a,b,y,y+.076,front-.05,front+.11)
        for a,b in _bond(wl,wr,3,False):
            self.member('sash',a,b,1.18,2.23,front+.025,front+.06)
            self.member('trim',a,a+.035,1.18,2.23,front-.012,front+.03)
        self.member('trim',wl,wr,1.69,1.73,front-.012,front+.03)

        # Individual gable boards on both enclosure ends, with the porch rafters exposed.
        def roof_y(u):
            return self.h-(self.h-eave)*abs(u)/half

        for z in (front,rear-.085):
            for a,b in _bond(-x,x,ceil(2*x/.22),False):
                top = min(roof_y(a),roof_y(b))-.15
                self.mesh('board', hull([(u,y,v) for u in (a,b) for v in (z,z+.085)
                                         for y in (eave-.10,top+roof_y(u)-min(roof_y(a),roof_y(b)))]))
        for side in (-1,1):
            self.roof_plane('shingle', [(side*half,eave,nose),(side*half,eave,tail),
                                         (0,self.h,tail),(0,self.h,nose)],
                            thickness=.035, course=.31, piece=.29, rafter='rafter',
                            spacing=.74, section=(.09,.17))
            for a,b in _bond(0,half,ceil(half/2.1),False):
                self.mesh('bargeboard', hull([(side*u,roof_y(u)-drop,z)
                          for u in (a,b) for drop in (.055,.36) for z in (nose,nose+.10)]))
                self.mesh('inlay', hull([(side*u,roof_y(u)-drop,z)
                          for u in (a,b) for drop in (.225,.263) for z in (nose,nose+.008)]))
        return self.document(dict(porch_depth=porch, wall_bays=len(bays), doorway=list(DOOR)))


def build_document(request):
    return Wharenui(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, front, rear, _, _ = Wharenui(document.request).layout()
    blocked = []
    for p in document.placements:
        x,y,z = p.position
        w,h,d = p.dimensions
        if (x+w/2 > DOOR_LEFT+1e-6 and x-w/2 < DOOR_LEFT+DOOR[0]-1e-6
                and y+h/2 > DECK+1e-6 and y-h/2 < DECK+DOOR[1]-1e-6
                and z-d/2 < front+.085 and z+d/2 > -document.request.depth/2 and z < rear):
            blocked.append(p.id)
    yield ('clear_mahau_entry', not blocked, 'The porch and doorway give a clear approach.',
           'A member blocks the porch approach or doorway.', blocked)
