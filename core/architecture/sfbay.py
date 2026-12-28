"""San Francisco Italianate: stacked canted bays in a narrow timber rowhouse."""
from math import ceil
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('sfbay', '1.0.0', 'San Francisco Italianate Rowhouse Architect')
PRODUCT = STYLE = 'san-francisco-italianate-rowhouse'
SIZE = dict(width=(5.2, 10.4), height=(7.4, 12.), depth=(7., 15.))
PROFILES = ('shallow-bay', 'deep-bay')
VARIANTS = ('sage-and-ivory', 'blue-and-ochre')
KINDS = dict(plinth='foundation', step='stair', floor='floor', joist='beam',
             siding='wall', panel='wall', sash='trim', glass='window', door='door',
             pier='column', belt='trim', bracket='trim', cornice='trim', roof='roof')
SUBSTANCES = dict(plinth='fired-clay-brick', glass='window-glass', roof='copper-sheet')
DEFAULT_SUBSTANCE = 'softwood'
FORMS = {PRODUCT: form(PRODUCT, 'Bracketed timber rowhouse with stacked three-sided sash bays.',
                       (8.6, 10.4, 11.), VARIANTS, KINDS, size=SIZE,
                       lines={'bay-profile': PROFILES})}
ENTRY = .60


class Rowhouse(Composer):
    module = sys.modules[__name__]
    SIZE = (5.2, 15.)

    def compose(self):
        w, h, d = (number(getattr(self, k[0]), k, *bounds) for k, bounds in SIZE.items())
        blue = self.variant == VARIANTS[1]
        wall = (75, 112, 139, 255) if blue else (119, 145, 118, 255)
        trim = (214, 176, 112, 255) if blue else (237, 222, 188, 255)
        self.PALETTE = dict.fromkeys(KINDS, wall)
        self.PALETTE.update(dict.fromkeys(('pier', 'belt', 'sash', 'bracket', 'cornice'), trim))
        self.PALETTE.update(glass=(44, 74, 90, 255), roof=(72, 79, 81, 255),
                            plinth=(122, 86, 73, 255), step=(119, 92, 72, 255),
                            floor=(147, 113, 80, 255), door=(67, 43, 36, 255))
        x, front, back = w/2, -d/2+.96, d/2
        bays, levels = (2 if w >= 7.8 else 1), (3 if h >= 9.5 else 2)
        projection = (.55 if verse(self.request)['bay-profile'] == PROFILES[0] else .82)
        bay_width = 2.36*self.vary('bay-width', .07)
        rise = (h-.47-ENTRY)/levels
        door_c = -x+.85
        centres = [-x+1.65+(w-1.85)*(i+.5)/bays for i in range(bays)]
        box = self.member

        def courses(role, a, b, lo, hi, z0, z1):
            for j, (y0, y1) in enumerate(_bond(lo, hi, ceil((hi-lo)/.19), False)):
                for l, r in _bond(a, b, ceil((b-a)/2.45), j % 2):
                    box(role, l,r,y0,y1,z0,z1, course=j)

        def skin(a, b, z_a, z_b, lo, hi, role, start=0., end=1., thick=.055, **tags):
            if z_a == z_b:
                box(role, a+(b-a)*start,a+(b-a)*end,lo,hi,z_a,z_a+thick,**tags)
            else:
                self.mesh(role, hull([(a+(b-a)*t, y, z_a+(z_b-z_a)*t+s)
                                      for t in (start,end) for y in (lo,hi)
                                      for s in (0.,thick)]), **tags)

        def sash(a,b,za,zb,lo,hi,**tags):
            # Separate jambs, head, sill and meeting rail; two recessed panes.
            mid = (lo+hi)/2
            for t,u in ((0.,.09),(.91,1.)):
                skin(a,b,za,zb,lo,hi,'sash',t,u,**tags)
            for y in (lo, mid-.026, hi-.052):
                skin(a,b,za,zb,y,y+.052,'sash',.09,.91,**tags)
            for l,r in ((lo+.052,mid-.026),(mid+.026,hi-.052)):
                skin(a,b,za+.029,zb+.029,l,r,'glass',.09,.91,.016,**tags)

        for a,b,z0,z1 in ((-x,x,front,front+.20),(-x,x,back-.20,back)):
            courses('plinth',a,b,0,ENTRY,z0,z1)
        for a,b in ((-x,-x+.15),(x-.15,x)):
            for c,e in _bond(front+.20,back-.20,ceil(d/2.),False):
                courses('plinth',a,b,0,ENTRY,c,e)
        for i in range(4):
            box('step',door_c-.54,door_c+.54,i*ENTRY/4,(i+1)*ENTRY/4,-d/2+i*.24,front,tread=i)

        def deck(y, role):
            for c,e in _bond(front, back,ceil((back-front)/2.),False):
                if role == 'floor':
                    for z in (c,(c+e)/2):
                        box('joist',-x+.12,x-.12,y-.21,y-.055,z,z+.08)
                for a,b in _bond(-x,x,ceil(w/.45),False):
                    box(role,a,b,y-.055,y,c,e)

        for level in range(levels):
            y = ENTRY+level*rise
            top = y+rise
            sill, head = y+.75, top-.48
            deck(y,'floor')
            if level == 0:
                door_head = y+2.10
                courses('siding',-x,door_c-.48,y,top,front,front+.12)
                courses('siding',door_c-.48,door_c+.48,door_head,top,front,front+.12)
                box('door',door_c-.48,door_c+.48,y,door_head,front+.085,front+.15)
                for a in (door_c-.56,door_c+.48):
                    box('pier',a,a+.08,y,door_head+.12,front-.035,front+.085)
                box('belt',door_c-.56,door_c+.56,door_head,door_head+.12,front-.035,front+.10)
                cursor = door_c+.48
            else:
                cursor = -x
            for bay,c in enumerate(centres):
                a,b = c-bay_width/2,c+bay_width/2
                p,q = c-bay_width*.28,c+bay_width*.28
                nose = front-projection
                courses('siding',cursor,a,y,top,front,front+.12)
                cursor = b
                for face,(l,r,za,zb) in enumerate(((a,p,front,nose),(p,q,nose,nose),(q,b,nose,front))):
                    tags = dict(bay=bay, storey=level, face=face)
                    if level == 0:
                        skin(l,r,za,zb,0,ENTRY-.055,'plinth',thick=.18,**tags)
                    skin(l,r,za,zb,y,sill,'panel', thick=.12,**tags)
                    skin(l,r,za,zb,head,top,'panel',thick=.12,**tags)
                    skin(l,r,za-.02,zb-.02,sill-.10,sill,'belt',thick=.14,**tags)
                    sash(l,r,za,zb,sill,head,**tags)
                for l,r,edge_a,edge_b in ((a,p,front,nose),(p,q,nose,nose),(q,b,nose,front)):
                    if edge_a != edge_b:
                        self.mesh('floor',hull([(xx,yy,zz) for xx,zz in
                                                ((l,front),(r,front),(l,edge_a),(r,edge_b))
                                                for yy in (y-.055,y)]), bay=bay,storey=level)
                    else:
                        box('floor',l,r,y-.055,y,nose,front,bay=bay,storey=level)
            courses('siding',cursor,x,y,top,front,front+.12)
            for j,(lo,hi) in enumerate(_bond(y,top,ceil(rise/.19),False)):
                for a,b in ((-x,-x+.12),(x-.12,x)):
                    for c,e in _bond(front+.12,back-.12,ceil(d/2.),j%2):
                        box('siding',a,b,lo,hi,c,e,course=j)
            for a,b in _bond(-x,x,bays+1,False):
                p,q = (a+b)/2-.43,(a+b)/2+.43
                courses('siding',a,p,y,top,back-.12,back)
                courses('siding',q,b,y,top,back-.12,back)
                courses('siding',p,q,y,sill,back-.12,back)
                courses('siding',p,q,head,top,back-.12,back)
                sash(p,q,back-.055,back-.055,sill,head,storey=level,face='rear')

        deck(h-.415,'floor')
        for c,e in _bond(front, back,ceil((back-front)/2.5),False):
            for a,b in _bond(-x,x,ceil(w/1.1),False):
                box('roof',a,b,h-.415,h-.405,c,e)
        for a,b in _bond(-x,x,ceil(w/1.7),False):
            box('cornice',a,b,h-.22,h,front-.24,front+.16)
            box('cornice',a,b,h-.47,h-.22,back-.12,back)
        for i in range(ceil(w/.50)):
            a = -x+(i+.5)*w/ceil(w/.50)
            self.mesh('bracket',hull([(l,y,z) for l in (a-.065,a+.065) for y,z in
                                      ((h-.47,front),(h-.22,front-.22),
                                       (h-.22,front+.05),(h-.47,front+.05))]))
        for bay,c in enumerate(centres):
            a,b,p,q = c-bay_width/2,c+bay_width/2,c-bay_width*.28,c+bay_width*.28
            for l,r,za,zb in ((a,p,front,front-projection),(p,q,front-projection,front-projection),
                              (q,b,front-projection,front)):
                self.mesh('roof',hull([(xx,y,zz) for xx,zz in
                                       ((l,za),(r,zb),(l,front+.12),(r,front+.12))
                                       for y in (h-.47,h-.405)]), bay=bay)
        return self.document(dict(storeys=levels, bays=bays, projection=projection,
                                  bay_width=bay_width, entry_rise=ENTRY))


def build_document(request):
    return Rowhouse(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    expected = {p.id:p for p in build_document(document.request).placements}
    actual = {p.id:p for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('italianate_bay_assembly', not bad and len(actual) == len(document.placements),
           'Stacked canted sash bays, stoop, and bracketed cornice match the plan.',
           'A rowhouse member is missing, duplicated or displaced.', bad)
