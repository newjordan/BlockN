"""Maltese limestone townhouse with enclosed timber street balconies."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('gallarija', '1.0.0', 'Maltese Gallarija Architect')
PRODUCT = STYLE = 'maltese-gallarija-townhouse'
SIZE = dict(width=(4.8, 10.), height=(6.8, 13.), depth=(6., 13.))
PROFILES = ('three-lights', 'five-lights')
VARIANTS = ('honey-limestone-and-green', 'pale-limestone-and-blue')
KINDS = dict(ashlar='wall', lintel='beam', sill='trim', corbel='trim',
             floor='floor', balcony_floor='floor', balcony_cap='roof', panel='wall', stile='trim',
             glazing='window', joist='beam', roof='roof', coping='trim')
SUBSTANCES = dict.fromkeys(KINDS, 'limestone')
SUBSTANCES.update(panel='painted-timber', stile='painted-timber', glazing='window-glass',
                  joist='oak', floor='oak', balcony_floor='oak', balcony_cap='painted-timber')
FORMS = {PRODUCT: form(PRODUCT, 'Limestone townhouse with enclosed, corbelled street balconies.',
                       (7.2, 9.8, 9.), VARIANTS, KINDS, size=SIZE,
                       lines={'balcony-lights': PROFILES})}


class Gallarija(Composer):
    module = sys.modules[__name__]
    SIZE = (4.8, 13.)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        projection = .76*self.vary('balcony-projection', .10)
        bays = max(2, round(self.w/2.65))
        levels = max(2, round((self.h-.62)/3.05))
        lights = 3 if verse(self.request)['balcony-lights'] == PROFILES[0] else 5
        return projection, bays, levels, lights

    def balconies(self, base, center, front, projection, lights, level, bay):
        edge = front-projection
        l, r = center-.89, center+.89
        tags = dict(level=level, bay=bay)
        for side in (-1, 1):
            mid = center+side*.60
            section = [(front+.12, base-.66), (front-.02, base-.66),
                       (edge+.28, base-.39), (edge+.08, base-.28),
                       (edge+.08, base-.12), (front+.12, base-.12)]
            self.mesh('corbel', hull([(x,y,z) for x in (mid-.11, mid+.11)
                                      for z,y in section]), side=side, **tags)
        self.member('balcony_floor', l,r,base-.12,base,edge,front, **tags)
        self.member('balcony_cap', l,r,base+1.98,base+2.07,edge,front, **tags)
        # Each light is a separate inset panel and pane, bounded by full-height stiles.
        for i in range(lights+1):
            x = l+.03+(r-l-.06)*i/lights
            self.member('stile', x-.03,x+.03,base,base+1.98,edge,edge+.07)
            if i == lights:
                break
            right = x+(r-l-.06)/lights-.03
            self.member('panel', x+.03,right,base,base+.74,edge+.025,edge+.065)
            self.member('stile', x+.03,right,base+.74,base+.80,edge,edge+.07)
            self.member('glazing', x+.03,right,base+.80,base+1.98,edge+.04,edge+.055,
                        light=i, **tags)
        for side, (a,b) in zip((-1, 1), ((l,l+.06),(r-.06,r))):
            self.member('panel', a,b,base,base+.74,edge+.07,front)
            self.member('stile', a,b,base+.74,base+.80,edge+.07,front)
            self.member('stile', a,b,base+.80,base+1.98,front-.06,front)
            self.member('glazing', a+.02,b-.02,base+.80,base+1.98,edge+.07,front-.06, side=side, **tags)

    def compose(self):
        projection,bays,levels,lights = self.layout()
        x, rear = self.w/2, self.d/2
        front = -rear+projection
        roof = self.h-.62
        wall = .32
        green = self.variant == VARIANTS[0]
        stone = (211,178,126,255) if green else (226,208,174,255)
        paint = (37,90,65,255) if green else (43,79,118,255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(panel=paint, stile=paint, balcony_cap=paint,
                            glazing=(94,128,138,255), joist=(104,74,47,255))

        def courses(a,b,low,high,c,d,axis='x'):
            count = ceil((high-low)/.26)
            for row in range(count):
                y = low+(high-low)*row/count
                top = low+(high-low)*(row+1)/count
                for l,r in _bond(a,b,ceil((b-a)/.64),row % 2):
                    self.member('ashlar', *((l,r,y,top,c,d) if axis=='x' else (c,d,y,top,l,r)))

        for side, (c,d) in enumerate(((front,front+wall),(rear-wall,rear))):
            for level in range(levels):
                base, top = (roof*j/levels for j in (level,level+1))
                for bay in range(bays):
                    a,b = (-x+self.w*j/bays for j in (bay,bay+1))
                    center = (a+b)/2
                    balcony = side == 0 and level > 0
                    door = level == bay == 0
                    low = base if balcony or door else base+.78
                    high = base+1.96 if balcony else (2.12 if door else base+1.97)
                    l,r = center-.48, center+.48
                    courses(a,l,base,high,c,d)
                    courses(r,b,base,high,c,d)
                    courses(a,l-.11,high,high+.17,c,d)
                    courses(r+.11,b,high,high+.17,c,d)
                    self.member('lintel', l-.11,r+.11,high,high+.17,c,d)
                    courses(a,b,high+.17,top,c,d)
                    if balcony:
                        self.balconies(base, center, front, projection, lights, level, bay)
                    elif not door:
                        courses(l,r,base,low-.10,c,d)
                        self.member('sill',l,r,low-.10,low,c,d)
                        self.member('glazing',l,r,low,high,(c+d)/2-.01,(c+d)/2+.01)

        for a,b in ((-x,-x+wall),(x-wall,x)):
            courses(front+wall,rear-wall,0,roof,a,b,'z')
            courses(front+wall,rear-wall,roof,self.h-.10,a,b,'z')
            for l,r in _bond(front+wall,rear-wall,ceil((rear-front-2*wall)/.65),False):
                self.member('coping',a,b,self.h-.10,self.h,l,r)
        for c,d in ((front,front+wall),(rear-wall,rear)):
            courses(-x,x,roof,self.h-.10,c,d)
            for l,r in _bond(-x,x,ceil(self.w/.65),False):
                self.member('coping',l,r,self.h-.10,self.h,c,d)
        for level in range(1, levels+1):
            y = roof*level/levels
            for a,b in _bond(front+wall,rear-wall,ceil((rear-front-2*wall)/.52),False):
                mid = (a+b)/2
                self.member('joist',-x+.17,x-.17,y-.24,y-.09,mid-.05,mid+.05)
            self.slab('roof' if level==levels else 'floor',
                      -x+wall,x-wall,front+wall,rear-wall,y-.09,y,module=.62)
        return self.document(dict(bays=bays, levels=levels, balcony_lights=lights,
                                  balcony_projection=projection))


def build_document(request):
    return Gallarija(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return set(SUBSTANCES.values())


def rule_checks(document, form):
    model = Gallarija(document.request)
    projection,bays,levels,lights = model.layout()
    front = -model.d/2+projection
    for level in range(1, levels):
        for bay in range(bays):
            center = -model.w/2+model.w*(bay+.5)/bays
            model.balconies((model.h-.62)*level/levels, center, front, projection, lights, level, bay)

    def signature(p):
        return (p.role, p.parameters.get('level'), p.parameters.get('bay'), p.parameters.get('side'),
                p.parameters.get('light'), tuple(round(v,5) for v in (*p.position,*p.dimensions)))

    roles = {'corbel', 'balcony_floor', 'balcony_cap', 'glazing'}
    for role_set, code in ((roles-{'glazing'}, 'supported_balconies'),
                           ({'glazing'}, 'complete_balcony_lights')):
        def members(placements):
            return [p for p in placements if p.role in role_set and 'bay' in p.parameters]
        expected = Counter(map(signature, members(model.placements)))
        actual = members(document.placements)
        seen = Counter(map(signature, actual))
        yield (code, seen == expected, 'Balcony members follow the street bay rhythm.',
               'Missing, duplicate or displaced balcony members.',
               [p.id for p in actual if seen[signature(p)] > expected[signature(p)]])
