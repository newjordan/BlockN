"""Cornish mine pumping engine house: the bob wall carries an external beam."""
from math import ceil, tau
import sys

from .historic import Composer, _bond, hull, number, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('cornishengine', '1.0.0', 'Cornish Beam Engine House Architect')
PRODUCT = STYLE = 'cornish-beam-engine-house'
SIZE = dict(width=(5.8, 9.), height=(8., 13.), depth=(7., 12.))
PROFILES = ('left-stack', 'right-stack')
VARIANTS = ('silver-granite-red-brick', 'warm-granite-dark-brick')
KINDS = dict(floor='floor', wall='wall', bob_wall='wall', gable='wall', lintel='beam',
             stack_base='wall', stack='wall', crown='wall', slate='roof', rafter='beam', bearing='beam',
             bob='beam', rod='beam', collar='wall')
DEFAULT_SUBSTANCE = 'granite'
SUBSTANCES = dict(stack='fired-clay-brick', crown='fired-clay-brick', slate='slate',
                  rafter='oak', bearing='cast-iron', bob='cast-iron', rod='cast-iron')
FORMS = {PRODUCT: form(PRODUCT, 'Granite pumping house with a load-bearing bob wall and flanking chimney.',
                       (7.2, 10.5, 9.), VARIANTS, KINDS, size=SIZE, lines={'chimney': PROFILES})}


class EngineHouse(Composer):
    module = sys.modules[__name__]
    SIZE = (5.8, 13.)

    def layout(self):
        w,h,d = (number(v,k,*SIZE[k]) for k,v in zip(SIZE,(self.w,self.h,self.d)))
        sign = -1 if verse(self.request)['chimney'] == PROFILES[0] else 1
        # The chimney shares the rear corner, but the two roof slopes stay centred on the pump.
        x = w/2-.90
        front, back = -d/2+2.04, d/2-.22
        eave = h*.67
        rise = min(x*.78, h*.19)*self.vary('roof-rise', .09)
        return x,front,back,eave,rise,sign

    def machinery(self, front, eave):
        pivot, level, shaft = front+.38, eave-1.15, -self.d/2+.66
        return shaft, level, {
            'bearing': (-.65,.65,level-.53,level, pivot-.24,pivot+.24),
            'bob': (-.22,.22,level,level+.42,shaft-.11,pivot+1.83),
            'rod': (-.065,.065,.18,level+.04,shaft-.065,shaft+.065),
        }

    def compose(self):
        x,f,b,e,r,sign = self.layout()
        shaft,level,machine = self.machinery(f,e)
        warm = self.variant == VARIANTS[1]
        stone = (155,132,105,255) if warm else (152,157,154,255)
        brick = (101,69,58,255) if warm else (164,83,60,255)
        self.PALETTE = dict.fromkeys(KINDS, stone) | dict(stack=brick,crown=brick,
            slate=(54,66,76,255), rafter=(113,84,64,255), bearing=(54,49,46,255),
            bob=(63,57,51,255), rod=(49,47,45,255))
        self.slab('floor', -x,x,f,b,0,.16,module=.95)

        def opening(name, center, width, sill, height):
            return dict(id=name,center=center,width=width,sill=sill,height=height)

        # A substantially thicker bob wall carries the transverse pivot. The
        # section below the bob tunnel is never cut by the doorway.
        depth = .76
        self.ashlar('bob_wall',(0,(e+.16)/2,f+depth/2),(2*x,e-.16,depth),
                    (opening('bob-slot',0,.88,level-.16,.73),
                     opening('bob-head',0,1.24,level+.73-.16,.19),),axis='x')
        self.member('lintel',-.62,.62,level+.73,level+.92,f,f+depth)
        self.shell('wall',-x,x,f+depth-.32,b,.16,e,.32,faces='blr',
                   openings={'back': (opening('service-door',0,1.04,0,2.04),
                                      opening('door-head',0,1.38,2.04,.20)),
                             'left': self.windows(f+depth,b,e), 'right': self.windows(f+depth,b,e)})
        self.member('lintel',-.69,.69,2.20,2.40,b-.32,b)
        for z0,z1 in ((f,f+depth),(b-.32,b)):
            rows = ceil(r/.30)
            for i in range(rows):
                lo,hi = i/rows,(i+1)/rows
                span, upper = x*(1-lo), x*(1-hi)
                n = ceil(2*span/.86)
                for a,c in _bond(-span,span,n,bool(i%2)):
                    self.mesh('gable',hull([(xx,y,z) for xx,y in ((a,e+r*lo),(c,e+r*lo),
                        (c*upper/span,e+r*hi),(a*upper/span,e+r*hi)) for z in (z0,z1)]),course=i)
        for side in (-1,1):
            self.roof_plane('slate',[(side*(x+.17),e-r*.17/x,f-.16),(0,e+r,f-.16),
                                    (0,e+r,b+.22),(side*(x+.17),e-r*.17/x,b+.22)],
                            course=.34,piece=.61,rafter='rafter',spacing=.66)
        cx,cz = sign*(self.w/2-.82), b-.96
        joint = self.h*.73
        self.ring('stack_base',cx,cz,.82,.24,0,joint,top_radius=.56)
        self.ring('stack',cx,cz,.56,.24,joint,self.h-.23,top_radius=.47)
        self.ring('crown',cx,cz,.56,.31,self.h-.23,self.h)
        for i in range(12):
            self.mesh('collar',sector_mesh(0,shaft,.44,.66,i*tau/12,(i+1)*tau/12,0,.18))
        for role, bounds in machine.items():
            self.member(role,*bounds)
        return self.document(dict(shaft_center=shaft,pivot_level=level,stack_side=sign,
                                  window_bays=len(self.windows(f+depth,b,e))))

    def windows(self, start, back, eave):
        # Each side has its own window bays; added length buys additional bays.
        end = back-.32
        light_end = end-1.35
        count = max(1, int((light_end-start)/(2.32*self.vary('bay-spacing', .08))))
        return tuple(dict(id=f'light-{i}',center=(a+b-start-end)/2,width=.68,
                          sill=eave*.43-.16,height=1.15)
                     for i,(a,b) in enumerate(_bond(start,light_end,count,False)))


def build_document(request):
    return EngineHouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    house = EngineHouse(document.request)
    _,f,b,e,_,_ = house.layout()
    shaft,level,expected = house.machinery(f,e)
    seen, bad, blocked = set(), [], []
    for p in document.placements:
        extents = tuple(v for c,s in zip(p.position,p.dimensions) for v in (c-s/2,c+s/2))
        if p.role in expected:
            if p.role in seen or any(abs(a-b)>1e-6 for a,b in zip(extents,expected[p.role])):
                bad.append(p.id)
            seen.add(p.role)
            continue
        for probe in ((-.38,.38,level+.001,level+.68,shaft-.12,f+.76),
                      (-.10,.10,.025,level,shaft-.10,shaft+.10),
                      (-.50,.50,.17,2.18,b-.33,b+.001)):
            if all(a < d-1e-6 and b > c+1e-6 for a,b,c,d in zip(
                    extents[::2],extents[1::2],probe[::2],probe[1::2])):
                blocked.append(p.id)
                break
    yield ('aligned_pump', seen == expected.keys() and not bad,
           'Beam bears on its pivot and the rod aligns with the shaft.',
           'A pump member is missing, duplicated or displaced.', bad)
    yield ('clear_working_openings', not blocked, 'Bob slot, shaft throat and service door are clear.',
           'Masonry or another member obstructs a working opening.', blocked)
