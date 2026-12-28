"""Japanese plastered kura with a namako tile skirt."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('kura', '1.1.0', 'Japanese Namako Kura Architect')
PRODUCT = STYLE = 'japanese-namako-kura'
SIZE = dict(width=(4.4, 7.4), height=(4.4, 6.8), depth=(5.2, 11))
PROFILES = ('low-skirt', 'high-skirt')
VARIANTS = ('white-plaster-and-charcoal', 'ivory-plaster-and-blue-grey')
KINDS = dict(plinth='foundation', floor='floor', core='wall', plaster='wall', joint_bed='wall',
             diamond='wall', jamb='wall', lintel='beam', rafter='beam', tile='roof')
SUBSTANCES = dict(plinth='granite', floor='granite', core='mud-brick', plaster='lime-plaster',
                  joint_bed='lime-plaster', diamond='terracotta', jamb='cedar', lintel='cedar',
                  rafter='cedar', tile='clay-roof-tile')
FRAME = ('post', 'tie', 'strut', 'purlin')
KINDS.update(dict.fromkeys(FRAME, 'beam'))
SUBSTANCES.update(dict.fromkeys(FRAME, 'cedar'))
DOORS = ('open', 'left-open', 'right-open', 'shut')
TRACK = ('threshold', 'guide', 'board', 'strap', 'shoe')
KINDS.update(threshold='floor', guide='beam', board='wall', strap='beam', shoe='beam')
SUBSTANCES.update(threshold='granite', guide='cedar', board='cedar',
                  strap='wrought-iron', shoe='cedar')
FORMS = {PRODUCT: form(PRODUCT, 'Plastered Japanese storehouse with a namako tile skirt.',
                       (5.6, 5.3, 7.5), VARIANTS, KINDS, size=SIZE, lines={'skirt': PROFILES, 'sliding-doors': DOORS})}
FLOOR, DOOR_HEAD, HALF_DOOR = .28, 2.54, .65


class Kura(Composer):
    module = sys.modules[__name__]
    SIZE = (4.4, 11)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        return self.w/2-.48, self.d/2-.54, max(3.05, self.h-self.w*.29*self.vary('gable-pitch', .10))

    def runs(self):
        x, z, _ = self.layout()
        return ((-x, -HALF_DOOR-.15, -z, 1, False, True),
                (HALF_DOOR+.15, x, -z, 1, False, True),
                (-x, x, z, -1, False, False),
                (-z+.34, z-.34, -x, 1, True, False),
                (-z+.34, z-.34, x, -1, True, False))

    def skirt(self):
        return 1.80 if verse(self.request)['skirt'] == 'high-skirt' else 1.12

    @staticmethod
    def points(poly, line, direction, side, offsets):
        return [(line+direction*t,y,u) if side else (u,y,line+direction*t)
                for u,y in poly for t in offsets]

    def diamonds(self):
        """Two interleaved lattices; diamonds on the perimeter are cut to fit."""
        top = self.skirt()
        for a,b,line,direction,side,_ in self.runs():
            nx = ceil((b-a)/(.58*self.vary('tile-module', .10)))
            ny = ceil((top-FLOOR)/.48)
            dx, dy = (b-a)/nx, (top-FLOOR)/ny
            for offset in (0., .5):
                for i in range(nx+int(not offset)):
                    for j in range(ny+int(not offset)):
                        u, y = a+(i+offset)*dx, FLOOR+(j+offset)*dy
                        poly = [(max(a,u-dx*.45),y),(u,max(FLOOR,y-dy*.45)),
                                (min(b,u+dx*.45),y),(u,min(top,y+dy*.45))]
                        yield self.points(list(dict.fromkeys(poly)), line, direction, side, (-.045,-.021))

    def roof_y(self, u):
        _, _, eave = self.layout()
        return self.h-(self.h-eave)*abs(u)/(self.w/2)

    def frame(self):
        """Inner door lining and roof bents; purlins scribed to rafter soffits."""
        x, z, _ = self.layout()
        edge = HALF_DOOR+.15
        for front, back in ((-z,-z+.34), (-z+.34,-z+.54)):
            for a,b in ((-edge,-HALF_DOOR),(HALF_DOOR,edge)):
                yield 'jamb', a,b,FLOOR,DOOR_HEAD,front,back
            yield 'lintel', -edge,edge,DOOR_HEAD,DOOR_HEAD+.16,front,back

        # Keep end bents inside the plaster returns and clear of the lining.
        run = z-.34
        outer = x-.34
        seat = self.roof_y(outer)-.245-.15
        ridge = self.roof_y(.10)-.245-.18
        bays = ceil((2*run-.7)/2.1)
        for i in range(bays+1):
            mid = (2*i/bays-1)*(run-.35)
            for a,b in ((-outer,-outer+.20),(outer-.20,outer)):
                yield 'post', a,b,FLOOR,seat-.20,mid-.10,mid+.10
            yield 'tie', -outer,outer,seat-.20,seat,mid-.10,mid+.10
            yield 'strut', -.09,.09,seat,ridge,mid-.09,mid+.09
        for a,b,bed in ((-outer,-outer+.20,seat),(-.10,.10,ridge),(outer-.20,outer,seat)):
            yield 'purlin', a,b,bed,self.roof_y(max(a,min(0,b)))-.245,-run,run

    def shutters(self):
        """Two outward-sliding plank leaves in a common sill and grooved head."""
        _, z, _ = self.layout()
        state = verse(self.request)['sliding-doors']
        # Extend the granite plinth to a lower approach step. Flush flags
        # bridge back to the floor; the sliding shoes run directly on stone.
        for a,b in ((-1.5,0),(0,1.5)):
            yield 'threshold', a,b,0,.18,-z-.54,-z-.08
            yield 'threshold', a,b,.18,FLOOR,-z-.25,-z
        yield 'guide', -1.5,1.5,DOOR_HEAD+.04,DOOR_HEAD+.15,-z-.20,-z
        for a,b in ((-.20,-.15),(-.07,0)):
            yield 'guide', -1.5,1.5,DOOR_HEAD-.03,DOOR_HEAD+.04,-z+a,-z+b
        for sign, side in ((-1,'left-open'),(1,'right-open')):
            offset = .70 if state in ('open',side) else 0
            a,b = sorted((sign*offset, sign*(offset+.74)))
            yield 'shoe', a,b,FLOOR,FLOOR+.08,-z-.15,-z-.07
            for i in range(5):
                yield 'board', a+i*.148,a+(i+1)*.148,FLOOR+.08,DOOR_HEAD+.03,-z-.15,-z-.07
            for y in (.49,1.36,2.24):
                yield 'strap', a,b,y,y+.07,-z-.17,-z-.15

    def compose(self):
        x,z,eave = self.layout()
        blue = self.variant == VARIANTS[1]
        wash = (232,220,187,255) if blue else (241,238,224,255)
        dark = (58,76,86,255) if blue else (53,51,49,255)
        self.PALETTE = dict(plinth=(117,117,110,255), floor=(147,141,125,255), core=(164,130,95,255),
                            plaster=wash, joint_bed=wash, diamond=dark, tile=dark,
                            jamb=(85,62,46,255), lintel=(85,62,46,255), rafter=(99,72,49,255))
        self.PALETTE.update(post=(114,72,44,255), tie=(85,52,36,255),
                            strut=(133,85,51,255), purlin=(104,60,34,255))
        self.PALETTE.update(threshold=(136,134,122,255), guide=(86,54,35,255),
                            shoe=(94,56,34,255), board=(150,87,48,255), strap=(48,44,41,255))
        for part in self.shutters():
            self.member(*part)
        self.slab('plinth',-x-.08,x+.08,-z-.08,z+.08,0,.18)
        self.slab('floor',-x,x,-z,z,.18,FLOOR)
        top = self.skirt()
        for a,b,line,direction,side,front in self.runs():
            def panel(role, u,v,y0,y1, t0,t1):
                s,t = sorted((line+direction*t0,line+direction*t1))
                self.member(role, *((s,t,y0,y1,u,v) if side else (u,v,y0,y1,s,t)))
            intervals = [(a,b)]
            for low,high,y0,y1 in [(a,b,FLOOR,eave-.22)] + (
                    [(-HALF_DOOR-.15,HALF_DOOR+.15,DOOR_HEAD+.16,eave-.22)] if front and a<0 else []):
                for i,(c,d) in enumerate(_bond(y0,y1,ceil((y1-y0)/.46),False)):
                    for u,v in _bond(low,high,ceil((high-low)/1.05),i%2):
                        panel('core',u,v,c,d,.028,.34)
            if front and a<0:
                intervals.append((-HALF_DOOR-.15,HALF_DOOR+.15))
            for low,high in intervals:
                for u,v in _bond(low,high,ceil((high-low)/1.2),False):
                    over_door = low == -HALF_DOOR-.15
                    bottom = DOOR_HEAD+.16 if over_door else top
                    for c,d in _bond(bottom,eave-.22,ceil((eave-.22-bottom)/.46),False):
                        panel('plaster',u,v,c,d,0,.028)
                    if not over_door:
                        for c,d in _bond(FLOOR,top,ceil((top-FLOOR)/.46),False):
                            panel('joint_bed',u,v,c,d,-.021,.028)
        # Pale plaster remains visible between the individually fitted tiles.
        for points in self.diamonds():
            self.mesh('diamond',hull(points))
        roof_y = self.roof_y
        for role,a,b,c,d,f,g in self.frame():
            if role == 'purlin':
                cuts = (a,0,b) if a<0<b else (a,b)
                self.mesh(role,hull([(u,y,v) for u in cuts for v in (f,g)
                                     for y in (c,roof_y(u)-.245)]))
            else:
                self.member(role,a,b,c,d,f,g)
        for line,direction in ((-z,1),(z,-1)):
            for low,high in ((-x,0),(0,x)):
                for a,b in _bond(low,high,ceil((high-low)/.73),False):
                    self.mesh('plaster',hull([(u,y,line+direction*t) for u in (a,b)
                                             for y in (eave-.22,roof_y(u)-.065) for t in (0,.34)]))
        for a,b in ((-self.w/2,0),(0,self.w/2)):
            def patch(role,u,v,c,d,upper,lower):
                self.mesh(role,hull([(xx,roof_y(xx)-t,zz) for xx in (u,v)
                                     for zz in (c,d) for t in (upper,lower)]))
            for c,d in _bond(-z+.34,z-.34,ceil((2*z-.68)/.66),False):
                mid = (c+d)/2
                patch('rafter',a,b,mid-.06,mid+.06,.065,.245)
            for i,(u,v) in enumerate(_bond(a,b,ceil((b-a)/.33),False)):
                for c,d in _bond(-self.d/2,self.d/2,ceil(self.d/.58),i%2):
                    patch('tile',u,v,c,d,0,.065)
        for sign in (-1,1):
            for c,d in _bond(-z+.34,z-.34,ceil((2*z-.68)/1.2),False):
                self.mesh('plaster', hull([(u,y,v) for u in (sign*x,sign*(x-.34))
                                           for y in (eave-.22,roof_y(u)-.065) for v in (c,d)]))
        state = verse(self.request)['sliding-doors']
        width = HALF_DOOR * (2 if state == 'open' else 0 if state == 'shut' else 1)
        return self.document({'clear_door_width': width, 'skirt_height': top})


def build_document(request):
    return Kura(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    kura = Kura(document.request)
    _,z,_ = kura.layout()
    state = verse(document.request)['sliding-doors']
    left = -HALF_DOOR if state in ('open','left-open') else 0
    right = HALF_DOOR if state in ('open','right-open') else 0
    # The reveal behind the shutters must remain clear even when locked.
    openings = [((-HALF_DOOR,HALF_DOOR),(FLOOR,DOOR_HEAD),(-z,-z+.54))]
    if left < right:
        openings.append(((left,right),(FLOOR,DOOR_HEAD-.03),(-z-.25,-z)))
    blocked = [p.id for p in document.placements if any(
        all(min(c+d/2,b)-max(c-d/2,a)>1e-6
            for c,d,(a,b) in zip(p.position,p.dimensions,opening)) for opening in openings)]
    yield 'clear_storehouse_entrance', not blocked, 'The selected passage is unobstructed.', 'The entrance is obstructed.', blocked
    def key(lo, hi):
        # hull() snaps vertices to 9 places. Use the same grid on the
        # design and the measured edges before comparing micrometres.
        return tuple(round(round(v, 9), 6) for v in (*lo, *hi))
    timber = [p for p in document.placements if p.role in (*FRAME, 'lintel', 'jamb')]
    fitted = Counter((p.role, key([c-d/2 for c,d in zip(p.position,p.dimensions)],
                                  [c+d/2 for c,d in zip(p.position,p.dimensions)])) for p in timber)
    design = Counter((role,key((a,c,f),(b,d,g))) for role,a,b,c,d,f,g in kura.frame())
    yield 'storehouse_frame', fitted == design, 'Door lining and bents seated.', \
        'Missing or displaced door or roof timber.', [p.id for p in timber]
    sliding = [p for p in document.placements if p.role in TRACK]
    actual = Counter((p.role, key([c-d/2 for c,d in zip(p.position,p.dimensions)],
                                  [c+d/2 for c,d in zip(p.position,p.dimensions)])) for p in sliding)
    expected = Counter((role,key((a,c,f),(b,d,g))) for role,a,b,c,d,f,g in kura.shutters())
    yield 'sliding_door_fit', actual == expected, 'Leaves seated in track.', \
        'Missing or displaced threshold, track or leaf.', [p.id for p in sliding]
    tiles = [p for p in document.placements if p.role == 'diamond']
    actual = Counter(key([c-d/2 for c,d in zip(p.position,p.dimensions)],
                         [c+d/2 for c,d in zip(p.position,p.dimensions)]) for p in tiles)
    expected = Counter(key(tuple(map(min,zip(*p))),tuple(map(max,zip(*p)))) for p in kura.diamonds())
    yield 'complete_namako_lattice', actual == expected, 'The namako lattice is complete.', \
        'A tile is missing, duplicated or displaced.', [p.id for p in tiles]
