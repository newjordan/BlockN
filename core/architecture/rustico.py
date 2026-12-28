"""Ticino rustico: coursed rubble, timber purlins and overlapping stone piode."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('rustico', '1.0.0', 'Ticino Stone Rustico Architect')
PRODUCT = STYLE = 'ticino-stone-rustico'
SIZE = dict(width=(4.2, 6.4), height=(4.4, 6.6), depth=(5., 11.))
PROFILES = ('loft-vent', 'shuttered-loft')
VARIANTS = ('silver-stone-chestnut', 'warm-stone-oxide')
KINDS = dict(wall='wall', gable='wall', lintel='beam', jamb='wall', floor='floor',
             purlin='beam', slab='roof', ridge='roof', shutter='wall')
DEFAULT_SUBSTANCE = 'granite'
SUBSTANCES = dict(slab='slate', ridge='slate', purlin='softwood', shutter='softwood')
FORMS = {PRODUCT: form(PRODUCT, 'Alpine stone dwelling with a lapped piode roof.',
                       (5.2, 5.4, 7.6), VARIANTS, set(KINDS)-{'shutter'}, size=SIZE,
                       lines={'loft': PROFILES})}
DOOR, HEAD, FLOOR = .84, 1.84, .10


class Rustico(Composer):
    module = sys.modules[__name__]
    SIZE = (4.2, 11.)

    def compose(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        loft = verse(self.request)['loft']
        cool = self.variant == VARIANTS[0]
        stone = (148, 151, 146) if cool else (163, 142, 117)
        roof_color = (102, 111, 115) if cool else (119, 106, 96)
        self.PALETTE = dict(floor=(111, 108, 98, 255), lintel=(*stone, 255),
                            jamb=(*stone, 255), purlin=(76, 51, 35, 255),
                            ridge=(*roof_color, 255),
                            shutter=(104, 72, 43, 255) if cool else (139, 62, 44, 255))
        x, z = w/2-.24, d/2-.25
        skin = .41
        rise = (.61 if loft == PROFILES[0] else .52)*self.vary('pitch', .08)
        pitch = .51*self.vary('stone-length', .16)
        plate = h-.12-rise*x-.22

        def roof(u):
            return h-.12-rise*abs(u)

        def prism(role, points, a, b, **tags):
            self.mesh(role, oriented_profile(points, b-a, 'x', 0, (a+b)/2), **tags)

        def tone(role, base):
            shift = self.pick(f'{role}-{self.counts[role]}', (-21, -13, -5, 0, 9, 17))
            self.PALETTE[role] = tuple(v+shift for v in base)+(255,)

        def masonry(l, r, a, b, low, high, side=False):
            if r-l < 1e-7 or high-low < 1e-7:
                return
            start, end = (a,b) if side else (l,r)
            for i, (y0,y1) in enumerate(_bond(low, high, ceil((high-low)/.24), False)):
                for u,v in _bond(start, end, ceil((end-start)/pitch), bool(i%2)):
                    tone('wall', stone)
                    bounds = (l,r,y0,y1,u,v) if side else (u,v,y0,y1,a,b)
                    self.member('wall', *bounds, course=i)

        self.slab('floor', -x,x,-z,z,0,FLOOR,module=.48)
        for l,r in ((-x,-x+skin),(x-skin,x)):
            masonry(l,r,-z+skin,z-skin,FLOOR,plate,side=True)
        half = DOOR/2
        window = .17 if loft == PROFILES[0] else .34
        for end in (-1,1):
            a,b = sorted((end*z,end*(z-skin)))
            if end == 1:
                inlet = half+.16
                masonry(-x,-inlet,a,b,FLOOR,plate)
                masonry(inlet,x,a,b,FLOOR,plate)
                masonry(-inlet,inlet,a,b,FLOOR+HEAD+.15,plate)
                for l,r in ((-inlet,-half),(half,inlet)):
                    for low,high in _bond(FLOOR,FLOOR+HEAD,6,False):
                        self.member('jamb',l,r,low,high,a,b)
                self.member('lintel',-inlet,inlet,FLOOR+HEAD,FLOOR+HEAD+.15,a,b,opening='entry')
            else:
                masonry(-x,x,a,b,FLOOR,plate)
            # Clip each trapezoid to the gable slopes, with an unscaled loft opening.
            peak = roof(0)-.22
            sill, head = plate+.12, plate+(.53 if loft == PROFILES[0] else .69)
            stops = [plate, sill, head, peak] if end == 1 else [plate, peak]
            course = 0
            for low,high in zip(stops,stops[1:]):
                for y0,y1 in _bond(low,high,ceil((high-low)/.22),False):
                    s0,s1 = (peak-y0)/rise,max(0.,(peak-y1)/rise) if peak-y1 > 1e-8 else 0.
                    spans = [(-s0,-window),(window,s0)] if end == 1 and low == sill else [(-s0,s0)]
                    for start,stop in spans:
                        for l,r in _bond(start,stop,ceil((stop-start)/pitch),bool(course%2)):
                            # Intersect vertical joints with both inclined outside faces.
                            points = [(l,y0),(r,y0)]
                            knots = [r, *(v for v in (s1, -s1) if l+1e-8 < v < r-1e-8), l]
                            points.extend((u, min(y1, peak-rise*abs(u)))
                                          for u in dict.fromkeys(knots)
                                          if l < u < r or peak-rise*abs(u) > y0+1e-8)
                            tone('gable', stone)
                            prism('gable', points,a,b,end=end,course=course)
                    course += 1
            if end == 1:
                self.member('lintel',-window-.08,window+.08,head,head+.11,b-.14,b+.02,opening='loft')
                if loft == PROFILES[1]:
                    # An open pair of plank shutters frames the dark loft recess.
                    for l,r in ((-2*window,-window),(window,2*window)):
                        for u,v in _bond(l,r,4,False):
                            self.member('shutter',u,v-.006,sill+.016,head-.022,b,b+.05)
        lines = ceil((w/2-.29)/.64)
        for i in range(-lines,lines+1):
            at = i*(w/2-.29)/lines
            y = roof(at)-.095
            # Continuous longitudinal timber beneath the stone slabs.
            self.member('purlin',at-.055,at+.055,y-.16,y,-d/2+.10,d/2-.10,line=i)
        rows = ceil(w/2/.34)
        for side in (-1,1):
            for i in range(rows):
                a0 = w/2*(1-i/rows)
                a1 = max(0., w/2*(1-(i+1.27)/rows))
                l,r = sorted((side*a0,side*a1))
                yl,yr = roof(l)-.035*(rows-1-i)/rows,roof(r)-.035*(rows-1-i)/rows
                for a,b in _bond(-d/2,d/2,ceil(d/.66),bool(i%2)):
                    tone('slab', roof_color)
                    prism('slab',[(l,yl-.105),(r,yr-.105),(r,yr),(l,yl)],a,b,side=side,course=i)
        for a,b in _bond(-d/2,d/2,ceil(d/.76),False):
            prism('ridge',[(-.20,roof(.20)-.04),(0,h-.13),(.20,roof(.20)-.04),
                           (.20,h-.10),(0,h),(-.20,h-.10)],a,b)
        return self.document(dict(loft=loft, roof_courses=rows))


def build_document(request):
    return Rustico(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    parts = document.placements
    design = Rustico(document.request)
    heads = [p for p in parts if p.role == 'lintel' and p.parameters.get('opening') == 'entry']
    blocked = [p.id for p in parts if p.role in {'wall','jamb'} and
               abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-7 and
               p.position[1]-p.dimensions[1]/2 < FLOOR+HEAD-1e-7 and
               any(abs(p.position[2]-q.position[2]) < (p.dimensions[2]+q.dimensions[2])/2-1e-7
                   for q in heads)]
    yield ('clear_stone_entry', len(heads) == 1 and not blocked,
           'The stone doorway has a clear throat.', 'The doorway is missing or blocked.', blocked)
    for side in (-1,1):
        courses = {}
        for p in parts:
            if p.role == 'slab' and p.parameters['side'] == side:
                courses.setdefault(p.parameters['course'], []).append(p)
        count = ceil(design.w/2/.34)
        complete = set(courses) == set(range(count)) and all(
            abs(sum(p.dimensions[2] for p in tiles)-design.d) < 1e-6
            for tiles in courses.values())
        yield (f'piode_courses_{side:+d}', complete, 'Each slab course spans the roof.',
               'A piode course is missing or incomplete.', [])
