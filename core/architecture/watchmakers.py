"""La Chaux-de-Fonds watchmaking house, with daylight benches on the upper floor."""
from math import ceil, floor
import sys

from .historic import hull
from .masonry import _clip_horizontal_band, _clip_vertical_band
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('watchmakers', '1.0.0', 'Jura Watchmakers’ House Architect')
PRODUCT = STYLE = 'jura-watchmakers-house'
VARIANTS = ('ochre-and-clay', 'sage-and-slate')
WORKSHOPS = ('paired-lights', 'triple-lights')
KINDS = dict(base='foundation', plaster='wall', dress='ornament', glass='window',
             sash='ornament', bench='beam', floor='floor', tile='roof', rafter='beam')
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = dict(base='limestone', dress='limestone', glass='window-glass',
                  sash='painted-timber', bench='softwood', floor='softwood',
                  tile='terracotta', rafter='softwood')
FORMS = {PRODUCT: form(PRODUCT, 'Jura townhouse with grouped watchmaking workshop windows.',
                       (10., 9., 8.), VARIANTS, KINDS, lines={'workshop': WORKSHOPS},
                       size=dict(width=(7., 17.), height=(8.3, 10.), depth=(6., 11.)))}
random_controls = controls_for(sys.modules[__name__])
SILL, HEAD = 6.24, 7.51
DOOR = 1.10


def bays(width):
    return max(3, floor((width-.44)/2.65))


def workshop_openings(center, mode):
    count = WORKSHOPS.index(mode)+2
    return [(center+(i-(count-1)/2)*.60-.25, center+(i-(count-1)/2)*.60+.25,
             SILL, HEAD) for i in range(count)]


def substances_for(_form):
    return {*SUBSTANCES.values(), 'slate'}


class WatchmakersHouse(Poem):
    module = sys.modules[__name__]
    SIZE = (6., 17.)

    def substance(self, role, kind):
        if role == 'tile' and self.variant == VARIANTS[1]:
            return 'slate'
        return super().substance(role, kind)

    def compose(self):
        sage = self.variant == VARIANTS[1]
        self.PALETTE = dict(base=(127,121,109,255), dress=(206,195,173,255),
                            plaster=(161,171,146,255) if sage else (217,182,126,255),
                            glass=(68,101,117,255), sash=(231,224,202,255),
                            bench=(141,103,68,255), floor=(143,115,82,255), rafter=(88,67,50,255),
                            tile=(65,77,85,255) if sage else (137,74,55,255))
        a,b = self.w/2,self.d/2
        x,z = a-.22,b-.34
        eave = 7.93 + .13*(self.h-8.3)*self.vary('pitch', .25)
        q = bays(self.w)
        mode = self.line('workshop')
        centers = [-x+(i+.5)*2*x/q for i in range(q)]

        def wall(edge, plane, sign, axis, openings, top):
            def strip(role,l,r,lo,hi,near,far,**tags):
                if r-l < 1e-7:
                    return
                p,t = plane-sign*near,plane-sign*far
                args = (l,r,lo,hi,p,t) if axis == 'x' else (p,t,lo,hi,l,r)
                self.member(role,*args,**tags)

            cuts = sorted({0.,.19,.38,top, *(.38+.32*i for i in range(1, ceil((top-.38)/.32))),*(y for _,_,lo,hi in openings for y in (lo,hi))})
            for lo,hi in zip(cuts,cuts[1:]):
                left = -edge
                for l,r in [(l,r) for l,r,s,t in openings if s <= lo and hi <= t]+[(edge,edge)]:
                    n = max(1,ceil((l-left)/(.54 if hi <= .38 else .78)))
                    for i in range(n):
                        u,v = left+(l-left)*i/n,left+(l-left)*(i+1)/n
                        gap = .003 if hi <= .38 else 0
                        strip('base' if hi <= .38 else 'plaster',u+gap,v-gap,lo,hi,0,.24,
                              finish='lime render' if hi > .38 else 'exposed stone')
                    left = r
            for l,r,lo,hi in openings:
                for u,v in ((l-.045,l),(r,r+.045)):
                    strip('dress',u,v,lo,hi,-.034,.065)
                strip('dress',l-.045,r+.045,hi,hi+.083,-.049,.065)
                if lo:
                    strip('dress',l-.045,r+.045,lo-.064,lo,-.082,.09)
                    strip('glass',l+.026,r-.026,lo+.026,hi-.026,.10,.117,
                          use='workshop' if lo == SILL else 'domestic')
                    for u in (l,r-.026):
                        strip('sash',u,u+.026,lo,hi,.072,.12)
                    for y in (lo,hi-.026,lo+(hi-lo)*.54):
                        strip('sash',l,r,y,y+.026,.072,.12)
                else:
                    strip('dress',l,r,0,.06,-.095,.24)

        front, back = [], []
        for i,c in enumerate(centers):
            front.append((c-DOOR/2,c+DOOR/2,0.,2.22) if i == q//2 else (c-.39,c+.39,.90,2.22))
            front.extend([(c-.39,c+.39,3.58,4.96), *workshop_openings(c,mode)])
            back.extend((c-.35,c+.35,y,y+1.17) for y in (.97,3.67,6.27))
            self.member('bench',c-.91,c+.91,6.14,6.20,-z+.20,-z+.78,bay=i)
            for u in (c-.78,c+.72):
                self.member('bench',u,u+.06,5.47,6.14,-z+.66,-z+.72,bay=i)
        wall(x,-z,-1,'x',sorted(front),eave)
        wall(x,z,1,'x',sorted(back),eave)
        for sign in (-1,1):
            wall(z-.24,sign*x,sign,'z',[],eave)
            for l,r in ((-z,0),(0,z)):
                def top(v):
                    return self.h-(self.h-eave)*abs(v)/b-.03
                outline = [(l,eave-.07),(r,eave-.07),(r,top(r)),(l,top(l))]
                for column in range(ceil((r-l)/.70)):
                    panel = _clip_vertical_band(outline, l+.70*column, l+.70*(column+1))
                    for course in range(ceil((self.h-eave+.07)/.32)):
                        lo = eave-.07+.32*course
                        unit = _clip_horizontal_band(panel,lo,lo+.32)
                        area = abs(sum(v*t-u*y for (v,y),(u,t) in zip(unit,unit[1:]+unit[:1])))
                        if area > 1e-8:
                            self.mesh('plaster',hull([(sign*u,y,v) for v,y in unit for u in (x-.24,x)]),
                                      construction='rendered limestone ashlar', unit='profile_course')
            self.roof_plane('tile',[(-a,eave,sign*b),(a,eave,sign*b),(a,self.h,0),(-a,self.h,0)],
                            thickness=.027,course=.27,piece=.24,rafter='rafter',spacing=.61,section=(.075,.15))
        for y in (2.79,5.47):
            n = ceil((2*x-.48)/.23)
            for i in range(n):
                l,r = [-x+.24+(2*x-.48)*j/n for j in (i,i+1)]
                self.member('floor',l,r,y-.085,y,-z+.24,z-.24)
        return self.document(dict(workshop=mode, bays=q, door_width=DOOR))


def build_document(request):
    return WatchmakersHouse(request).compose()


def rule_checks(document, _form):
    house = WatchmakersHouse(document.request)
    lights = [p for p in document.placements if p.parameters.get('use') == 'workshop']
    count = WORKSHOPS.index(house.line('workshop'))+2
    yield ('workshop_daylight', len(lights) == bays(house.w)*count,
           'Every workshop bay has its full group of daylight lights.',
           'A workshop daylight group is incomplete.', [p.id for p in lights])
