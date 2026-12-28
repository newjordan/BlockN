"""Northern Rio Grande Pueblo-inspired stepped adobe dwelling."""
from math import ceil
import sys

from trimesh.creation import cylinder

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('puebloterrace', '1.0.0', 'Pueblo Adobe Terrace Architect')
PRODUCT = STYLE = 'pueblo-adobe-terrace'
SIZE = {'width': (6, 12), 'height': (5.8, 8), 'depth': (6.5, 10)}
VARIANTS = ('red-adobe-and-pine', 'buff-adobe-and-dark-pine')
PROFILES = ('compact', 'deep')
KINDS = dict(foundation='floor', adobe='wall', parapet='wall', lintel='beam',
             viga='beam', decking='roof', earth='roof', ladder='beam')
DEFAULT_SUBSTANCE = 'mud-brick'
SUBSTANCES = dict(foundation='sandstone', lintel='softwood', viga='softwood', decking='softwood', ladder='softwood')
FORMS = {PRODUCT: form(PRODUCT, 'Two stepped adobe storeys with round vigas and ladder terrace access.',
                       (8, 6.4, 8), VARIANTS, KINDS, size=SIZE, lines={'terrace': PROFILES})}
WALL = .44
BASE = .16


class PuebloTerrace(Composer):
    module = sys.modules[__name__]
    SIZE = (5.8, 12)

    def compose(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        buff = self.variant == VARIANTS[1]
        adobe = (184, 148, 109, 255) if buff else (166, 103, 72, 255)
        pine = (79, 57, 41, 255) if buff else (115, 79, 49, 255)
        self.PALETTE = dict(wall=adobe, roof=adobe, beam=pine, decking=pine,
                            floor=(135, 115, 94, 255))
        profile = verse(self.request)['terrace']
        x, rear = self.w/2, self.d/2
        front = -rear+.72  # working space for the access ladder and projecting viga ends
        step = front+(rear-front)*(.42 if profile == 'compact' else .55)*self.vary('setback', .045)
        terrace = self.h*.51
        upper = self.h-.48
        ladder_x = -x+.95
        bays = ceil(self.w/2.5)
        lights = [self.w*((i+.5)/bays-.5) for i in range(bays)]

        def wall(axis, a, b, c, d, base, cap, openings=(), role='adobe', **tags):
            def piece(kind, u, v, lo, hi, **extra):
                bounds = (u,v,lo,hi,c,d) if axis == 'x' else (c,d,lo,hi,u,v)
                self.member(kind, *bounds, **tags, **extra)

            def masonry(a, b, y0, y1, course):
                if b-a < 1e-6:
                    return
                for u, v in _bond(a, b, ceil((b-a)/.50), course%2):
                    piece(role, u, v, y0, y1, construction='adobe running bond', course=course)

            cuts = sorted({base, cap, *(y for _, _, sill, head in openings for y in (sill, head, head+.14))})
            course = 0
            for lo, hi in zip(cuts, cuts[1:]):
                n = ceil((hi-lo)/.27)
                for row in range(n):
                    y0, y1 = lo+(hi-lo)*row/n, lo+(hi-lo)*(row+1)/n
                    cursor = a
                    for left, right, sill, head in openings:
                        if not sill <= lo < head+.14:
                            continue
                        bearing = .12 if lo >= head else 0
                        masonry(cursor, left-bearing, y0, y1, course)
                        if bearing and row == 0:
                            piece('lintel', left-bearing, right+bearing, lo, hi)
                        cursor = right+bearing
                    masonry(cursor, b, y0, y1, course)
                    course += 1

        for a, b in _bond(-x, x, ceil(self.w), False):
            for c, d in _bond(-rear, rear, ceil(self.d), False):
                self.member('foundation', a,b,0,BASE,c,d)

        for level, start, base, roof in ((0, front, BASE, terrace), (1, step, terrace, upper)):
            soffit = roof-.30
            door = [(-.48,.48,base,base+1.91)]
            windows = [(u-.22,u+.22,base+1.17,base+1.66) for u in lights if abs(u)>1]
            wall('x', -x,x,start,start+WALL,base,soffit,sorted(door+windows), level=level)
            wall('x', -x,x,rear-WALL,rear,base,soffit,windows, level=level)
            for a, b in ((-x,-x+WALL),(x-WALL,x)):
                wall('z', start+WALL,rear-WALL,a,b,base,soffit, level=level)
            if level == 0:
                # The upper front wall sits over this ground-storey cross wall.
                wall('x', -x+WALL,x-WALL,step,step+WALL,base,soffit,door, level=level)
            ends = [(start-.27, step+.21), (step+.21, rear)] if level == 0 else [(start-.27,rear)]
            n = ceil((self.w-.72)/(.48*self.vary('viga-spacing', .10)))
            stations = [-x+.36+(self.w-.72)*i/n for i in range(n+1)]
            for i, u in enumerate(stations):
                for a, b in ends:
                    timber = cylinder(radius=.092, height=b-a, sections=12)
                    timber.apply_translation((u,soffit+.084,(a+b)/2))
                    self.mesh('viga', timber, level=level, station=i)
            # Close the wall head around the round timber ends, while leaving
            # sockets for the vigas; the side walls need no sockets.
            bearings = [(-x, x, start, start+WALL), (-x, x, rear-WALL, rear)]
            if level == 0:
                bearings.append((-x+WALL, x-WALL, step, step+WALL))
            for left, right, c, d in bearings:
                for a, b in zip([-x]+[u+.082 for u in stations], [u-.082 for u in stations]+[x]):
                    wall('x', max(a,left),min(b,right),c,d,soffit,roof-.13,level=level)
            for a, b in ((-x,-x+WALL),(x-WALL,x)):
                wall('z', start+WALL,rear-WALL,a,b,soffit,roof-.13,level=level)
            for a, b in _bond(start, rear, ceil((rear-start)/.23), False):
                self.member('decking', -x,x,roof-.13,roof-.085,a,b,level=level)
            for a, b in _bond(-x,x,ceil(self.w/.50),False):
                for c, d in _bond(start,rear,ceil((rear-start)/.45),False):
                    self.member('earth', a,b,roof-.085,roof,c,d,level=level)
            breaks = [(-x,ladder_x-.36),(ladder_x+.36,x)] if level == 0 else [(-x,x)]
            for a, b in breaks:
                wall('x', a,b,start,start+.26,roof,roof+.48,role='parapet',level=level)
            end = step if level == 0 else rear-.26
            for a,b in ((-x,-x+.26),(x-.26,x)):
                wall('z', start+.26,end,a,b,roof,roof+.48,role='parapet',level=level)
            if level == 1:
                wall('x', -x,x,rear-.26,rear,roof,self.h,role='parapet',level=level)

        def rail(u, a, b):
            # Parallel inclined rails, with level rungs seated between them.
            z = lambda y: -rear+.12+.60*(y-BASE)/(terrace-BASE)
            self.mesh('ladder', oriented_profile([(z(a)-.034,a),(z(a)+.034,a),
                      (z(b)+.034,b),(z(b)-.034,b)], .062, 'z', 0, u), part='rail')

        for u in (ladder_x-.25, ladder_x+.25):
            rail(u,BASE,terrace+.53)
        steps = ceil((terrace-BASE)/.29)
        for i in range(1,steps+1):
            y = BASE+(terrace-BASE)*i/steps
            z = -rear+.12+.60*i/steps
            self.member('ladder',ladder_x-.25,ladder_x+.25,y-.025,y+.025,z-.03,z+.03,part='rung')
        return self.document(dict(terrace=profile, terrace_depth=step-front,
                                  terrace_level=terrace, bearing_wall=step, ladder_rungs=steps))


def build_document(request):
    return PuebloTerrace(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'mud-brick', 'softwood', 'sandstone'}


def rule_checks(document, form):
    roles = {'viga', 'ladder', 'lintel', 'decking', 'earth', 'parapet', 'adobe'}
    expected = {p.id: p for p in build_document(document.request).placements if p.role in roles}
    members = [p for p in document.placements if p.role in roles]
    actual = {p.id: p for p in members}
    changed = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('pueblo_terrace_members', not changed and len(actual) == len(members),
           'Bearing walls, vigas, terrace and access ladder match the stepped layout.',
           'A terrace member is missing, duplicated or altered.', changed)
