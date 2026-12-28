"""Breton longère: a linear granite house under a continuous slate ridge."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('longere', '1.0.0', 'Breton Longère Architect')
PRODUCT = STYLE = 'breton-granite-longere'
SIZE = dict(width=(5.0, 7.0), height=(5.2, 6.7), depth=(9.0, 21.0))
PROFILES = ('single-dwelling', 'paired-dwellings')
VARIANTS = ('silver-granite-blue', 'rose-granite-green')
KINDS = dict(floor='floor', wall='wall', gable='wall', lintel='beam', sill='beam',
             shutter='wall', rafter='beam', slate='roof', ridge='roof', stack='wall', cap='roof')
DEFAULT_SUBSTANCE = 'granite'
SUBSTANCES = dict(slate='slate', ridge='slate', shutter='softwood', rafter='softwood')
FORMS = {PRODUCT: form(PRODUCT, 'A linear Breton house with end stacks and a slate roof.',
                       (6., 5.9, 14.), VARIANTS, KINDS, size=SIZE,
                       lines={'plan': PROFILES})}
BASE, DOOR, HEAD = .14, .90, 2.0


class Longere(Composer):
    module = sys.modules[__name__]
    SIZE = (5., 21.)

    def compose(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        plan = verse(self.request)['plan']
        silver = self.variant == VARIANTS[0]
        stone = (151, 150, 142) if silver else (176, 143, 126)
        slate = (66, 75, 87) if silver else (78, 76, 82)
        self.PALETTE = {role: (*stone, 255) for role in ('floor', 'lintel', 'sill', 'stack', 'cap')}
        self.PALETTE.update(rafter=(90, 66, 46, 255), ridge=(*slate, 255),
                            shutter=(44, 83, 124, 255) if silver else (58, 91, 69, 255))
        x, z, skin = w/2-.24, d/2-.25, .48
        peak = h-.61
        plate = max(2.36, peak-.82*x)
        pitch = (peak-plate-.14)/x

        def roof(u):
            return peak-pitch*abs(u)

        def prism(role, points, a, b, **tags):
            self.mesh(role, oriented_profile(points, b-a, 'x', 0, (a+b)/2), **tags)

        def tone(role, color):
            shade = self.pick(f'{role}-{self.counts[role]}', (-15,-8,0,6,13))
            self.PALETTE[role] = tuple(c+shade for c in color)+(255,)

        bays = max(4, ceil(2*z/self.pick('bay-target', (2.25, 2.45, 2.65))))
        doors = {bays//2} if plan == PROFILES[0] else {bays//4, 3*bays//4}
        spacing = 2*z/bays
        openings = []
        for i in range(bays):
            c = -z+(i+.5)*spacing
            door = i in doors
            half = DOOR/2 if door else .36
            openings.append((c-half,c+half,BASE if door else .91,HEAD if door else 1.84))
        self.slab('floor', -x,x,-z,z,0,BASE,module=.51)
        for side in (-1,1):
            l,r = sorted((side*x,side*(x-skin)))
            holes = openings if side == 1 else []
            bands = sorted({BASE,plate,*(y for _,_,lo,hi in holes for y in (lo,hi,hi+.14))})
            course = 0
            for low,high in zip(bands,bands[1:]):
                for y0,y1 in _bond(low,high,ceil((high-low)/.23),False):
                    voids = [(a-.13,b+.13) if low >= hi else (a,b)
                             for a,b,lo,hi in holes if lo <= low < hi+.14]
                    for start,stop in zip([-z+skin]+[b for _,b in voids],
                                          [a for a,_ in voids]+[z-skin]):
                        for a,b in _bond(start,stop,ceil((stop-start)/.52),bool(course%2)):
                            tone('wall',stone)
                            self.member('wall',l,r,y0,y1,a,b,side=side,course=course)
                    course += 1
            for a,b,lo,hi in holes:
                self.member('lintel',l,r+.045,hi,hi+.14,a-.13,b+.13)
                if lo != BASE:
                    self.member('sill',r,r+.09,lo-.08,lo,a-.07,b+.07)
                    for start,stop in ((a-.32,a),(b,b+.32)):
                        for u,v in _bond(start,stop,4,False):
                            self.member('shutter',r,r+.042,lo,hi,u,v-.004)
        for end in (-1,1):
            a,b = sorted((end*z,end*(z-skin)))
            for i,(lo,hi) in enumerate(_bond(BASE,peak-.14,ceil((peak-.14-BASE)/.23),False)):
                limit = min(x,(peak-.14-lo)/pitch)
                for l,r in _bond(-limit,limit,ceil(2*limit/.52),bool(i%2)):
                    k = (peak-.14-hi)/pitch
                    top = [(u,min(hi,roof(u)-.14)) for u in sorted({l,r,*(v for v in (-k,k) if l<v<r)},reverse=True)]
                    tone('gable',stone)
                    prism('gable',list(dict.fromkeys([(l,lo),(r,lo),*[(u,y) for u,y in top if y>lo+1e-8]])),a,b,course=i,end=end)
            for i,(lo,hi) in enumerate(_bond(peak-.37,h-.13,4,False)):
                for l,r in _bond(-.32,.32,2,bool(i%2)):
                    self.member('stack',l,r,lo,hi,a,b,end=end,course=i)
            # Four coping stones surround a recessed flue.
            for l,r,u,v in ((-.39,-.18,a-.07,b+.07),(.18,.39,a-.07,b+.07),
                            (-.18,.18,a-.07,a+.10),(-.18,.18,b-.10,b+.07)):
                self.member('cap',l,r,h-.13,h,u,v,end=end)
        for i in range(ceil(2*z/.78)+1):
            n = ceil(2*z/.78)
            c = -z+2*z*i/n
            for l,r in ((-x,0),(0,x)):
                prism('rafter',[(l,roof(l)-.26),(r,roof(r)-.26),(r,roof(r)-.09),(l,roof(l)-.09)],c-.04,c+.04)
        rows = ceil(w/2/.28)
        for side in (-1,1):
            for i in range(rows):
                l,r = sorted((side*w/2*(1-i/rows),side*w/2*max(0,1-(i+1.2)/rows)))
                for a,b in _bond(-d/2,d/2,ceil(d/.42),bool(i%2)):
                    # Keep the slate outside the chimney footprint, including at the ridge.
                    intervals = [(a,b)] if min(abs(l),abs(r)) >= .32 else [
                        (max(a,u),min(b,v)) for u,v in ((-d/2,-z),(-z+skin,z-skin),(z,d/2))]
                    for u,v in intervals:
                        if v-u < 1e-7:
                            continue
                        tone('slate',slate)
                        yl,yr = roof(l)-.019*(rows-i)/rows,roof(r)-.019*(rows-i)/rows
                        prism('slate',[(l,yl-.068),(r,yr-.068),(r,yr),(l,yl)],u,v,course=i,side=side)
        for start,stop in ((-d/2,-z),(-z+skin,z-skin),(z,d/2)):
            for a,b in _bond(start,stop,ceil((stop-start)/.55),False):
                prism('ridge',[(-.12,peak-.15),(.12,peak-.15),(.12,peak-.07),(0,peak+.045),(-.12,peak-.07)],a,b)
        return self.document(dict(plan=plan, facade_bays=bays))


def build_document(request):
    return Longere(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    front = [p for p in document.placements if p.role == 'wall' and p.parameters['side'] == 1]
    heads = [p for p in document.placements if p.role == 'lintel'
             and abs(p.position[1]-(HEAD+.07)) < 1e-7]
    expected = 1 if verse(document.request)['plan'] == PROFILES[0] else 2
    blocked = [wall.id for head in heads for wall in front
               if abs(wall.position[2]-head.position[2]) < (wall.dimensions[2]+DOOR)/2-1e-7
               and wall.position[1]-wall.dimensions[1]/2 < HEAD-1e-7]
    yield ('longere_clear_entries', len(heads) == expected and not blocked,
           'The facade has the planned number of clear entrances.',
           'An entrance is missing or blocked.', blocked)
