"""German graduation tower: brine trickles through stacked blackthorn bundles."""
from collections import Counter
from math import ceil
from random import Random
import sys

import trimesh

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('gradierwerk', '1.0.0', 'German Graduation Tower Architect')
PRODUCT = STYLE = 'german-blackthorn-gradierwerk'
SIZE = dict(width=(9., 25.), height=(4.8, 9.), depth=(4.6, 7.))
PROFILES = ('thin-bed', 'deep-bed')
VARIANTS = ('silver-larch-and-slate', 'tarred-larch-and-red-tile')
KINDS = dict(paving='floor', curb='wall', post='column', tie='beam', brace='beam',
             ledger='beam', bearer='beam', brush='detail', flume='detail', rafter='beam', roof='roof')
SUBSTANCES = dict.fromkeys(('post', 'tie', 'brace', 'ledger', 'bearer', 'brush', 'flume', 'rafter'), 'softwood') | dict(
    paving='sandstone', curb='sandstone', roof='slate')
FORMS = {PRODUCT: form(PRODUCT, 'Braced saltworks tower with blackthorn packing and an open return basin.',
                       (16., 6.6, 5.6), VARIANTS, KINDS, size=SIZE, lines={'packing': PROFILES})}
FLOOR = .15


def substances_for(form):
    return set(SUBSTANCES.values()) | {'clay-roof-tile'}


class Gradierwerk(Composer):
    module = sys.modules[__name__]
    SIZE = (4.6, 25.)

    def substance(self, role, kind):
        if role == 'roof' and self.variant == VARIANTS[1]:
            return 'clay-roof-tile'
        return super().substance(role, kind)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        half = .34 if verse(self.request)['packing'] == PROFILES[0] else .59
        end = self.w/2-.32
        spans = _bond(-end, end, ceil(2*end/(2.65*self.vary('bent-spacing', .08))), False)
        return half, spans, self.h-.66*self.vary('roof-rise', .13)

    @staticmethod
    def cells(spans, eave):
        top = eave-.62
        levels = ceil((top-.75)/.43)
        for bay,(a,b) in enumerate(spans):
            for course in range(levels):
                lo = .75+(top-.75)*course/levels
                hi = .75+(top-.75)*(course+1)/levels
                for column,(u,v) in enumerate(_bond(a+.12,b-.12,ceil((b-a-.24)/.57),False)):
                    for layer in (-1, 1):
                        yield (bay,course,column,layer), (u,v,lo,hi)

    def pole(self, role, a, b, radius, **params):
        self.mesh(role, trimesh.creation.cylinder(radius, sections=6, segment=(a,b)), **params)

    def compose(self):
        half, spans, eave = self.layout()
        rim, bent = half+.55, half+.22
        dark = self.variant == VARIANTS[1]
        wood = (62,47,35,255) if dark else (133,117,100,255)
        self.PALETTE = dict.fromkeys(KINDS, wood) | dict(
            paving=(157,143,122,255), curb=(188,174,145,255),
            roof=(158,72,48,255) if dark else (76,87,98,255))
        self.slab('paving', -self.w/2,self.w/2,-self.d/2,self.d/2,0,FLOOR,module=1.1)
        end = self.w/2-.06
        for a,b in _bond(-end,end,ceil(2*end/.8),False):
            for z in (-rim,rim-.20):
                self.member('curb',a,b,FLOOR,.51,z,z+.20)
        for x in (-end,end-.2):
            for a,b in _bond(-rim+.20,rim-.20,ceil((2*rim-.40)/.60),False):
                self.member('curb',x,x+.20,FLOOR,.51,a,b)
        bearing = eave+(self.h-eave)*(1-bent/(rim+.11))-.18
        for x in [spans[0][0],*(b for _,b in spans)]:
            for z in (-bent,bent):
                self.member('post',x-.115,x+.115,FLOOR,bearing,z-.115,z+.115)
            self.member('tie',x-.115,x+.115,eave-.65,eave-.50,-bent-.13,bent+.13)
        for a,b in spans:
            for z in (-bent,bent):
                for y in (.65,eave-.27,bearing-.07):
                    self.member('ledger',a,b,y-.07,y+.07,z-.1,z+.1)
                self.pole('brace',(a,eave-1.07,z),(a+.82,eave-.27,z),.049)
                self.pole('brace',(b,eave-1.07,z),(b-.82,eave-.27,z),.049)
            for u,v in _bond(a,b,ceil((b-a)/.30),False):
                x = (u+v)/2
                self.member('bearer',x-.045,x+.045,.72,.80,-bent,bent)
            # Three boards leave a continuous open distribution channel.
            y = eave-.50
            self.member('flume',a,b,y,y+.06,-.19,.19)
            for z in (-.19,.14):
                self.member('flume',a,b,y+.06,y+.19,z,z+.05)
        rng = Random(self.request.seed)
        count = 0
        for key,(a,b,lo,hi) in self.cells(spans,eave):
            # Faceted tied bundles bed against adjacent courses. Their cut
            # faces vary in projection and tone without widening the walks.
            for u,v in ((a,(a+b)/2),((a+b)/2,b)):
                c = rng.randrange(48,105)
                self.PALETTE['brush'] = (c+9,c,c-12,255)
                sign = key[-1]
                shoulder = sign*(half-.13)
                tip = sign*(half+rng.uniform(-.055,.065))
                inset = min(.045,(v-u)*.16)
                self.mesh('brush', hull([(x,y,z) for x in (u,v) for y in (lo,hi)
                                         for z in (0.,shoulder)] +
                                        [(x,y,tip) for x in (u+inset,v-inset)
                                         for y in (lo+.04,hi-.04)]), cell=list(key))
            count += 1
        for sign in (-1,1):
            z = sign*(rim+.11)
            self.roof_plane('roof',[(-self.w/2,eave,z),(self.w/2,eave,z),
                                    (self.w/2,self.h,0.),(-self.w/2,self.h,0.)],
                            course=.37,piece=.34,rafter='rafter',spacing=.66,section=(.10,.14))
        return self.document(dict(bays=len(spans), packing_depth=2*half, brush_cells=count,
                                  aisle_width=self.d/2-rim))


def build_document(request):
    return Gradierwerk(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    house = Gradierwerk(document.request)
    half, spans, eave = house.layout()
    cells = dict(house.cells(spans,eave))
    expected = Counter({key: 2 for key in cells})
    brush = [p for p in document.placements if p.role == 'brush']
    observed = Counter()
    for p in brush:
        key = tuple(p.parameters.get('cell', ()))
        if key in cells:
            a,b,lo,hi = cells[key]
            x,y,z = p.position
            if a < x < b and lo < y < hi and 0 < key[-1]*z < half:
                observed[key] += 1
    intact = observed == expected
    yield ('stocked_thorn_bays', intact, 'All thorn cells retain their bundles.',
           'Thorn bundles are missing or duplicated.', [] if intact else [p.id for p in brush])
    rim = half+.55
    blocked = [p.id for p in document.placements if
               abs(p.position[2])+p.dimensions[2]/2 > rim+1e-6
               and p.position[1]+p.dimensions[1]/2 > FLOOR+1e-6
               and p.position[1]-p.dimensions[1]/2 < FLOOR+2.1]
    yield ('clear_return_walks', not blocked, 'Both return walks have clear headroom.',
           'A member obstructs a return walk.', blocked)
