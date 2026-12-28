"""Wealden hall house: jettied end chambers flank a recessed open hall."""
from collections import Counter
from math import ceil
import sys

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('wealden', '1.0.0', 'Wealden Open Hall House Architect')
PRODUCT = STYLE = 'wealden-open-hall-house'
SIZE = dict(width=(9., 18.), height=(6.8, 9.8), depth=(5.4, 8.))
VARIANTS = ('limewash-and-red-tile', 'ochre-and-weathered-tile')
PROFILES = ('shallow-recess', 'deep-recess')
KINDS = dict(sill='beam', post='column', rail='beam', brace='beam', panel='wall',
             jetty='beam', floor='floor', plate='beam', knee='beam',
             casement='window', door='door', gable='wall', rafter='beam', tile='roof')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(panel='lime-plaster', gable='lime-plaster', tile='clay-roof-tile',
                  casement='window-glass')
FORMS = {PRODUCT: form(PRODUCT, 'Jettied end chambers flanking a recessed double-height hall.',
                       (12., 8., 6.5), VARIANTS, KINDS, size=SIZE, lines={'recess': PROFILES})}


class Wealden(Composer):
    module = sys.modules[__name__]
    SIZE = (5.4, 18.)
    TIMBER_KINDS = frozenset({'beam', 'column', 'floor', 'door'})

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        end = self.w/2-.28
        chamber = 2.6*self.vary('chamber-span', .09)
        hall = end-chamber
        bays = ceil(2*hall/3.05)
        marks = [-end, *[-hall+2*hall*i/bays for i in range(bays+1)], end]
        front = -self.d/2+.38
        recess = .48 if verse(self.request)['recess'] == PROFILES[0] else .72
        # Wall plate and rear line carry through from end to end.
        eave = self.h-min(self.d*.46*self.vary('pitch', .10), self.h-4.62)
        return marks, front, recess, eave

    def compose(self):
        marks, front, recess, eave = self.layout()
        rear = -front
        wall_top, floor = eave-.27, 2.55
        ochre = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (75,53,40,255))
        self.PALETTE.update(panel=(217,187,140,255) if ochre else (235,224,197,255),
                            gable=(217,187,140,255) if ochre else (235,224,197,255),
                            tile=(115,85,70,255) if ochre else (155,72,50,255),
                            casement=(67,85,82,255), door=(88,65,49,255))

        framed_members = set()

        def frame(a, b, y0, y1, line, axis, opening=None, mirrored=False):
            def box(role, u0, u1, l, h, thick):
                args = (u0,u1,l,h,line-thick,line+thick) if axis == 'x' else (
                        line-thick,line+thick,l,h,u0,u1)
                key = role, tuple(round(v, 7) for v in args)
                if key in framed_members:
                    return
                framed_members.add(key)
                if role == 'panel':
                    # Lime-rendered infill has clipped corners where it meets the frame.
                    c = min(.018, (u1-u0)/4, (h-l)/4)
                    polygon = [(u0+c,l),(u1-c,l),(u1,l+c),(u1,h-c),
                               (u1-c,h),(u0+c,h),(u0,h-c),(u0,l+c)]
                    self.mesh(role, oriented_profile(polygon,2*thick,axis,0,line),
                              construction='rendered wattle panel')
                else:
                    self.member(role, *args)

            for u in (a,b):
                box('post',u-.085,u+.085,y0,y1,.09)
            box('sill',a,b,y0,y0+.14,.09)
            box('rail',a,b,y1-.13,y1,.09)
            # Keep the braced outer panels separate from the door or window opening.
            margin = .20 if opening == 'door' else .26
            cuts = [a+.085, a+(b-a)*margin, b-(b-a)*margin, b-.085]
            for u in cuts[1:3]:
                box('post',u-.04,u+.04,y0+.14,y1-.13,.073)
            for i,(l,r) in enumerate(zip(cuts,cuts[1:])):
                if i == 1 and opening:
                    low, high = (y0+.14, y0+1.98) if opening == 'door' else (
                        y0+(y1-y0)*.37,y0+(y1-y0)*.76)
                    if opening == 'casement':
                        box('panel',l,r,y0+.14,low,.046)
                    box('panel',l,r,high,y1-.13,.046)
                    box(opening,l,r,low,high,.035)
                    box('rail',l,r,high-.05,high+.05,.075)
                    if opening == 'casement':
                        box('rail',l,r,low-.05,low+.05,.075)
                        u = (l+r)/2
                        box('post',u-.025,u+.025,low,high,.073)
                else:
                    box('panel',l,r,y0+.14,y1-.13,.046)
                    l,r = (r,l) if (i==0) != mirrored else (l,r)
                    p,q = y0+.14,y1-.13
                    self.mesh('brace',oriented_profile([(l,p),(l,p+.14),(r,q),(r,q-.14)],
                                                        .15,axis,0,line))

        for i,(a,b) in enumerate(zip(marks, marks[1:])):
            end_bay = i in (0,len(marks)-2)
            if end_bay:
                frame(a,b,0,floor,front+recess,'x','casement',i>0)
                frame(a,b,floor,wall_top,front,'x','casement',i>0)
                frame(a,b,0,floor,rear,'x','casement')
                frame(a,b,floor,wall_top,rear,'x','casement')
                n = ceil((b-a)/.39)
                for j in range(n+1):
                    x = a+(b-a)*j/n
                    self.member('jetty',x-.062,x+.062,floor-.17,floor,front-.08,rear+.08)
                rows = ceil((rear-front)/.24)
                for j in range(rows):
                    z = front+(rear-front)*j/rows
                    self.member('floor',a,b,floor,floor+.055,z,z+(rear-front)/rows)
            else:
                frame(a,b,0,wall_top,front+recess,'x','door' if i == 1 else 'casement')
                frame(a,b,0,wall_top,rear,'x','casement')
            for z in (front,rear):
                self.member('plate',a-.085,b+.085,wall_top,eave-.13,z-.09,z+.09)

        for x in (marks[0], marks[-1]):
            frame(front+recess,rear,0,floor,x,'z','casement')
            frame(front,rear,floor,wall_top,x,'z','casement')
            peak = self.h-.26
            self.mesh('gable', oriented_profile([(front,wall_top),(rear,wall_top),
                                                  (rear,eave-.10),(0,peak),(front,eave-.10)],
                                                 .13,'z',0,x))
            self.member('post',x-.084,x+.084,wall_top,peak,-.072,.072)
        for x in marks[1:-1]:
            if x in (marks[1],marks[-2]):
                frame(front,front+recess,floor,wall_top,x,'z')
            # Short raking brackets bring the flying front plate back to hall posts.
            self.mesh('knee', oriented_profile([(front+recess,wall_top-.64),
                        (front+recess,wall_top-.43),(front,wall_top+.14),(front,wall_top)],
                         .16,'z',0,x))
        for sign in (-1,1):
            span, edge = self.w/2, sign*self.d/2
            self.roof_plane('tile',[(-span,eave,edge),(span,eave,edge),
                                    (span,self.h,0),(-span,self.h,0)],
                            thickness=.065,course=.24,piece=.32,rafter='rafter',spacing=.55,
                            face=f'roof-{sign}')
        return self.document(dict(hall_bays=len(marks)-3, hall_recess=recess,
                                  chamber_floor_height=floor, open_hall=True))


def build_document(request):
    return Wealden(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    model = Wealden(document.request)
    marks, _, _, _ = model.layout()
    spanning = [p.id for p in document.placements if p.role in {'floor','jetty'} and
                min(p.position[0]+p.dimensions[0]/2, marks[-2]) -
                max(p.position[0]-p.dimensions[0]/2, marks[1]) > .07]
    yield ('open_hall', not spanning, 'The chamber floors leave the central hall open to the roof.',
           'A chamber floor or joist spans into the hall.', spanning)
    def signature(p):
        return p.role, tuple(round(v, 6) for v in (*p.position, *p.dimensions))
    expected = model.compose().placements
    for code, roles in [('jettied_chambers', {'post','sill','rail','jetty','floor','brace'}),
                        ('flying_wall_plate', {'plate','knee','rafter','tile'})]:
        got = Counter(signature(p) for p in document.placements if p.role in roles)
        want = Counter(signature(p) for p in expected if p.role in roles)
        yield (code, got == want, 'Every member occupies its designed seat.',
               'A member is missing, displaced, or duplicated.', [])
