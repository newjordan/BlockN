"""Northumbrian horse-engine house with a faceted roof over the sweep."""
from collections import Counter
from math import ceil, cos, hypot, pi, sin
import sys

import numpy as np

from .historic import Voids, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('gingang', '1.0.0', 'Northumbrian Gin Gang Architect')
PRODUCT = STYLE = 'northumbrian-horse-gin-house'
VARIANTS = ('buff-sandstone-and-blue-slate', 'red-sandstone-and-grey-slate')
PLANS = ('eight-sided', 'twelve-sided')
ENTRY = (1.30, 2.04)
KINDS = dict(floor='foundation', wall='wall', jamb='column', lintel='beam',
             wallplate='beam', hip='beam', purlin='beam', slate='roof',
             spindle='column', sweep='beam', collar='trim')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict.fromkeys(('floor', 'wall', 'jamb', 'lintel'), 'sandstone') | {
    'slate': 'slate', 'collar': 'wrought-iron'}
FORMS = {PRODUCT: form(PRODUCT, 'Faceted masonry horse-engine house with a radial slate roof.',
                       (9., 5.8, 9.), VARIANTS, KINDS, lines={'wall-plan': PLANS},
                       size=dict(width=(8., 13.), height=(5., 8.), depth=(8., 13.)),
                       ratios={'depth/width': (.9, 1.1), 'height/width': (.46, .8)})}
random_controls = controls_for(sys.modules[__name__])


class GinGang(Poem):
    module = sys.modules[__name__]
    SIZE = (5., 13.)

    def compose(self):
        red = self.variant == VARIANTS[1]
        stone = (155, 102, 82, 255) if red else (169, 151, 114, 255)
        self.PALETTE = dict.fromkeys(SUBSTANCES, stone) | {
            'floor': (118, 110, 95, 255), 'slate': (77, 82, 84, 255) if red else (55, 65, 79, 255),
            'collar': (50, 48, 44, 255), **dict.fromkeys(('wallplate', 'hip', 'purlin', 'spindle', 'sweep'),
                                                         (96, 72, 49, 255))}
        n = 8 if self.line('wall-plan') == PLANS[0] else 12
        # A flat entry face on -Z, with the cardinal faces setting the envelope.
        angles = [-pi/2-pi/n+i*2*pi/n for i in range(n)]
        vertices = np.array([(cos(a)*self.w, sin(a)*self.d) for a in angles])/(2*cos(pi/n))
        walls = vertices * (1-.66/min(self.w, self.d))
        eave = (.50*self.h+.17)*self.vary('eave-datum', .018)
        paving_rings = ceil(max(self.w, self.d)/1.65)

        def strip(role, a, b, normal, thickness, low, high, **tags):
            self.mesh(role, hull([(p[0], y, p[1]) for end, ys in ((a, low), (b, high))
                                  for p in (end-normal*thickness/2, end+normal*thickness/2)
                                  for y in ys]), **tags)

        for i, (a, b) in enumerate(zip(walls, np.roll(walls, -1, axis=0))):
            mid = (a+b)/2
            length = hypot(*(b-a))
            tangent = (b-a)/length
            normal = np.array((tangent[1], -tangent[0]))

            def warp(v):
                plan = mid+v[:, :1]*tangent-v[:, 2:]*normal
                return np.column_stack((plan[:, 0],v[:, 1],plan[:, 1]))

            # Stone flags laid in radial bands, cut to the wall polygon.
            for row in range(paving_rings):
                s, t = row/paving_rings, (row+1)/paving_rings
                count = ceil(length*t/.82)
                for tile in range(count):
                    ends = (a+(b-a)*k/count for k in (tile,tile+1))
                    self.mesh('floor', hull([(p[0]*f,y,p[1]*f) for p in ends for f in (s,t)
                                             for y in (0.,.14)]), face=i, row=row)

            voids = Voids(0.)
            if i == 0:
                # Separate dressed quoins fit inside the opening left by the rubble courses.
                voids.rect(0., ENTRY[0]+.44, .14, ENTRY[1]+.20, 'entry')
                for side in (-1,1):
                    center = mid+side*(ENTRY[0]/2+.11)*tangent
                    for row in range(5):
                        y = .14+row*ENTRY[1]/5
                        strip('jamb',center-.11*tangent,center+.11*tangent,normal,.41,
                              (y,y+ENTRY[1]/5),(y,y+ENTRY[1]/5),face=i,row=row)
                strip('lintel',mid-(ENTRY[0]/2+.22)*tangent,mid+(ENTRY[0]/2+.22)*tangent,
                      normal,.41,(.14+ENTRY[1],.34+ENTRY[1]),(.14+ENTRY[1],.34+ENTRY[1]),face=i)
            elif i in (n//4,3*n//4):
                voids.rect(0., .48, 1.26, .65, f'light-{i}')
            self.run('wall','x',0.,0.,length+.13,0.,eave-.18,.39,voids,warp=warp,face=i)
            strip('wallplate',a,b,normal,.25,(eave-.19,eave),(eave-.19,eave),face=i)

            u,v = vertices[i],vertices[(i+1)%n]
            hip_a, hip_b = u*.97, u*.035
            hip_normal = np.array((u[1],-u[0]))/hypot(*u)
            strip('hip',hip_a,hip_b,hip_normal,.15,(eave-.27,eave-.065),
                  (self.h-.39,self.h-.16),face=i)
            for row, t in enumerate((.30,.61,.84)):
                y = eave+(self.h-eave)*t-.085
                strip('purlin',u*(1-t),v*(1-t),normal,.12,(y-.12,y),(y-.12,y),face=i,row=row)
            courses = ceil(hypot(hypot(*u),self.h-eave)/.42)
            for row in range(courses):
                s,t = row/courses,min((row+1.18)/courses,1.)
                count = max(1,ceil(hypot(*(v-u))*(1-s)/.50))
                joints = [0.] + [(k+(.20 if row%2 else 0.))/count for k in range(1,count)] + [1.]
                for l,r in zip(joints,joints[1:]):
                    self.mesh('slate',hull([(p[0], eave+(self.h-eave)*f-off,p[1])
                                            for f in (s,t) for k in (l,r) for off in (0.,.065)
                                            for p in ((u+(v-u)*k)*(1-f),)]),face=i,row=row)

        # The timber sweep ends clear of the walls, leaving a horse's circuit inside.
        self.member('spindle',-.14,.14,.14,eave+.15,-.14,.14)
        end = min(self.w,self.d)*.35
        self.member('sweep',-.16,end,1.48,1.72,-.10,.10)
        self.member('collar',-.18,.18,1.43,1.76,-.18,.18)
        return self.document(dict(faces=n, entry=list(ENTRY), sweep_radius=end))


def build_document(request):
    return GinGang(request).compose()


def rule_checks(document, _form):
    n = 8 if GinGang(document.request).line('wall-plan') == PLANS[0] else 12
    hips = [p for p in document.placements if p.role == 'hip']
    ok = Counter(p.parameters.get('face') for p in hips) == Counter(range(n))
    yield ('roof_hips', ok, 'One principal hip per wall corner.',
           'Principal roof hips do not match the wall plan.', [] if ok else [p.id for p in hips])
