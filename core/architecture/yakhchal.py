"""Iranian domed yakhchal: earthen ice repository with a separate shade wall."""
from math import asin, ceil, pi, tau
import sys

from .historic import Composer, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('yakhchal', '1.0.0', 'Persian Yakhchal Architect')
PRODUCT = STYLE = 'persian-domed-yakhchal'
SIZE = dict(width=(10, 20), height=(7, 12), depth=(10, 16))
VARIANTS = ('straw-adobe-and-buff-stone', 'rose-adobe-and-dark-stone')
PROFILES = ('rounded-dome', 'pointed-dome')
KINDS = dict(bed='floor', plinth='wall', footing='wall', drum='wall', lintel='beam', dome='roof',
             string='roof', crown='roof', stair='floor', shade='wall', pier='column', coping='wall')
FORMS = {PRODUCT: form(PRODUCT, 'An earthen icehouse with a ring-built dome and a freestanding shade wall.',
                       (14, 9, 12), VARIANTS, KINDS, size=SIZE,
                       lines={'dome-profile': PROFILES})}
SILL, GRADE, SPRING, WALL, HEAD = .18, 1.08, 2.52, .68, 2.04
DOOR = .92
CAP = .18


class Yakhchal(Composer):
    module = sys.modules[__name__]
    SIZE = (7, 20)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        r = min(.33*self.d, .42*self.w)*self.vary('drum-radius', .05)
        z = -.30
        power = 1.06 if verse(self.request)['dome-profile'] == PROFILES[0] else 1.65
        n = max(ceil((self.h-CAP-SPRING)/.24), ceil(2*power*(r-.30)/.135))
        return r, z, power, n

    def substance(self, role, kind):
        if role in ('bed', 'plinth', 'footing', 'lintel', 'stair', 'coping'):
            return 'basalt' if self.variant == VARIANTS[1] else 'sandstone'
        return 'mud-brick'

    def compose(self):
        r,z,power,n = self.layout()
        rose = self.variant == VARIANTS[1]
        earth = (175,115,89,255) if rose else (205,173,126,255)
        stone = (103,93,88,255) if rose else (177,153,117,255)
        band = (153,91,70,255) if rose else (181,143,97,255)
        self.PALETTE = dict.fromkeys(KINDS, earth) | dict.fromkeys(
            ('bed','plinth','footing','lintel','stair','coping'), stone) | {'string': band, 'crown': band}
        half = asin(DOOR/2/(r-WALL))
        bearing = half+.16/r
        self.slab('bed', -r, r, z-r, z+r, 0, SILL, module=.72)
        self.ring('plinth',0,z,r,WALL,SILL,GRADE,gaps=[(pi/2,half,SILL,GRADE)])
        self.ring('drum',0,z,r,WALL,GRADE,SPRING,
                  gaps=[(pi/2,half,GRADE,HEAD),(pi/2,bearing,HEAD,HEAD+.22)])
        self.mesh('lintel',sector_mesh(0,z,r-WALL,r,pi/2-bearing,pi/2+bearing,HEAD,HEAD+.22))

        def radius(t):
            # The two meridian curves share the same spring and crown.
            return .30+(r-.30)*(1-t**2)**power

        # Refine the rings where the meridian changes faster; bound each radial setback.
        for i in range(n):
            a,b = i/n,(i+1)/n
            ra,rb = radius(a),radius(b)
            y0,y1 = (SPRING+(self.h-CAP-SPRING)*t for t in (a,b))
            role = 'string' if i in (0,n//4,n//2,3*n//4) else 'dome'
            shift = (i%2)*.08
            flare = .065 if role == 'string' else 0
            self.ring(role,0,z,ra+flare,min(WALL*(1-.5*a)+flare,rb-.10),y0,y1,
                      top_radius=rb+flare,arc=(shift,tau+shift),band=i)
        self.drum('crown',0,z,self.h-CAP,self.h,.34,.26,sides=16)

        start = z+r-.09
        end = self.d/2
        for i in range(6):
            a,b = (start+(end-start)*k/6 for k in (i,i+1))
            self.member('stair',-DOOR/2,DOOR/2,0,SILL+(GRADE-SILL)*i/5,a,b,tread=i)

        back = -self.d/2
        top = min(3.65,self.h*.44)
        self.run('footing', 'x', 0, back+.36, self.w-.16, 0, GRADE, .65, foundation=True)
        self.run('shade','x',0,back+.36,self.w-.16,GRADE,top,.56)
        bays = ceil((self.w-.90)/2.8)
        for i in range(bays+1):
            x = (self.w-.90)*(i/bays-.5)
            self.run('pier','z',back+.56,x,.96,0,top-.15,.46,pier_index=i)
        self.run('coping','x',0,back+.36,self.w,top,top+.14,.72)
        return self.document(dict(ground_datum=GRADE, dome_courses=n, shade_bays=bays,
                                  dome_profile=verse(self.request)['dome-profile']))


def build_document(request):
    return Yakhchal(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'mud-brick', 'sandstone', 'basalt'}


def rule_checks(document, form):
    model = Yakhchal(document.request)
    r,z,_,n = model.layout()
    rings = {}
    for p in document.placements:
        if p.role in ('dome','string'):
            rings.setdefault(p.parameters['band'], p)
    crown = [p for p in document.placements if p.role == 'crown']
    yield ('yakhchal_dome_courses', set(rings) == set(range(n)) and len(crown) == 1,
           'The dome has a complete course sequence and crown.', 'A dome course or crown is missing.', [])
    lo,hi = (-DOOR/2+.045,SILL+.01,z+r-WALL+.08),(DOOR/2-.045,HEAD-.01,z+r-.10)
    blocked = [p.id for p in document.placements if p.role in ('plinth','drum','lintel') and
               all(c+s/2 > a and c-s/2 < b for c,s,a,b in zip(p.position,p.dimensions,lo,hi))]
    yield ('yakhchal_loading_entry', not blocked, 'The loading aperture is clear.',
           'A masonry member obstructs the loading aperture.', blocked)
