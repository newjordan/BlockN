"""Provençal public washhouse with a stone basin and inward-facing sheds."""
from math import ceil
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('lavoir', '1.0.0', 'Provençal Basin Lavoir Architect')
PRODUCT = STYLE = 'provencal-basin-lavoir'
SIZE = dict(width=(8., 18.), height=(3.4, 5.6), depth=(6., 9.))
PROFILES = ('single-bank', 'opposed-banks')
VARIANTS = ('honey-limestone-and-clay', 'grey-limestone-and-aged-clay')
KINDS = dict(paving='floor', basin='wall', washstone='wall', post='column',
             plate='beam', brace='beam', rafter='beam', tile='roof')
SUBSTANCES = dict.fromkeys(('post', 'plate', 'brace', 'rafter'), 'oak') | {'tile': 'terracotta'}
FORMS = {PRODUCT: form(PRODUCT, 'Open public washhouse with inclined washing stones and clay-tile sheds.',
                       (13., 4.2, 7.), VARIANTS, KINDS, size=SIZE, lines={'banks': PROFILES})}
FLOOR, RIM, BASIN = .16, .68, .90


class Lavoir(Composer):
    module = sys.modules[__name__]
    SIZE = (3.4, 18.)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        end = self.w/2-.78
        bays = ceil(2*end/(2.65*self.vary('bay-spacing', .08)))
        marks = [-end+2*end*i/bays for i in range(bays+1)]
        sides = (1,) if verse(self.request)['banks'] == PROFILES[0] else (-1, 1)
        pitch = min(.36*self.vary('shed-pitch', .12), (self.h-2.55)/(self.d/2-.61))
        return marks, sides, pitch

    def basin_blocks(self, end):
        for i in range(2):
            y0, y1 = FLOOR + i*(RIM-FLOOR)/2, FLOOR + (i+1)*(RIM-FLOOR)/2
            for a,b in _bond(-end,end,ceil(2*end/.72),bool(i)):
                yield a,b,y0,y1,-BASIN-.24,-BASIN
                yield a,b,y0,y1,BASIN,BASIN+.24
            for x in (-end, end-.24):
                for a,b in _bond(-BASIN,BASIN,3,bool(i)):
                    yield x,x+.24,y0,y1,a,b

    def compose(self):
        marks, sides, pitch = self.layout()
        end = marks[-1]
        grey = self.variant == VARIANTS[1]
        stone = (162,164,155,255) if grey else (193,167,123,255)
        self.PALETTE = dict.fromkeys(KINDS, stone) | dict(
            washstone=(193,197,185,255) if grey else (217,191,145,255),
            tile=(135,81,64,255) if grey else (177,83,52,255))
        self.PALETTE.update(dict.fromkeys(SUBSTANCES.keys()-{'tile'}, (99,73,50,255)))
        self.slab('paving', -self.w/2,self.w/2,-self.d/2,self.d/2,0,FLOOR,module=.86)
        for bounds in self.basin_blocks(end):
            self.member('basin', *bounds)

        def roof(z):
            return self.h-pitch*(self.d/2-.10-abs(z))

        for side in sides:
            for a,b in _bond(-end+.24,end-.24,ceil((2*end-.48)/.56),False):
                # The smooth faces drain toward the common basin.
                self.mesh('washstone', hull([(x,y,side*z) for x in (a,b) for y,z in (
                    (RIM,.87),(RIM+.05,.87),(RIM+.18,1.38),(RIM,1.38))]))
            for line in (1.53,self.d/2-.37):
                z = side*line
                top = roof(z)-.23
                for i,x in enumerate(marks):
                    self.member('post', x-.10,x+.10,FLOOR,top-.20,z-.10,z+.10, bay=i)
                for i,(a,b) in enumerate(zip(marks,marks[1:])):
                    self.member('plate', a-(.13 if i==0 else 0),b+(.13 if i==len(marks)-2 else 0),
                                top-.20,top,z-.10,z+.10, bay=i)
                    for x,sign in ((a,1),(b,-1)):
                        self.mesh('brace', hull([(x+sign*u,top-v,zz)
                            for u,v in ((.08,.72),(.08,.57),(.60,.19),(.44,.19))
                            for zz in (z-.065,z+.065)]), bay=i)
            inner, outer = side*.61, side*(self.d/2-.10)
            self.roof_plane('tile', [(-self.w/2,roof(inner),inner),(self.w/2,roof(inner),inner),
                                     (self.w/2,self.h,outer),(-self.w/2,self.h,outer)],
                            course=.33,piece=.32,rafter='rafter',spacing=.60,section=(.105,.17))
        return self.document(dict(bays=len(marks)-1, working_banks=len(sides), shed_pitch=pitch,
                                  basin_clear_width=2*BASIN))


def build_document(request):
    return Lavoir(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    house = Lavoir(document.request)
    marks, sides, _ = house.layout()

    def key(bounds):
        return tuple(round(v, 6) for v in bounds)

    def bounds(p):
        return tuple(v for c,d in zip(p.position,p.dimensions) for v in (c-d/2,c+d/2))

    rim = [p for p in document.placements if p.role == 'basin']
    intact = sorted(key(bounds(p)) for p in rim) == sorted(map(key,house.basin_blocks(marks[-1])))
    yield ('continuous_basin', intact, 'The basin retains both complete stone courses.',
           'A basin block is missing, duplicated or displaced.', [] if intact else [p.id for p in rim])
    probes = [(-marks[-1]+.25,marks[-1]-.25,FLOOR,house.h,-.59,.59)]
    for side in sides:
        a,b = sorted((side*1.65,side*(house.d/2-.49)))
        probes.append((-house.w/2,house.w/2,FLOOR,FLOOR+1.95,a,b))
    blocked = [p.id for p in document.placements if any(
        all(min(d,f)-max(c,e)>1e-6 for c,d,e,f in zip(bounds(p)[::2],bounds(p)[1::2],q[::2],q[1::2]))
        for q in probes)]
    yield ('clear_washhouse', not blocked, 'The wash lanes and sky slot are clear.',
           'A member obstructs a wash lane or the sky slot.', blocked)
