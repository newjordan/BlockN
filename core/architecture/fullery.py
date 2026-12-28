"""Saint Blaise: paired trip stocks and transverse wind galleries over the wash races."""
from math import pi
import numpy as np
from core.architectural_geometry import extrude_profile
from .cathedral import pointed_arc
from .grammar import Bounds
from .watermill import site


def stocks(c,block,s,hub):
    x,z = site(c)
    # The cam noses lift alternate helves. All profiles share the wheel's Z/Y plane.
    def piece(part,u,width,poly,station=-1):
        m = extrude_profile(poly,width)
        m.vertices = np.column_stack((-m.vertices[:,2],m.vertices[:,1],m.vertices[:,0]))
        m.apply_translation((x+s*u,c.b,z))
        c.mesh('pier_capital',m,register=part,station=station,bank=s)
        c.placements[-1].material = (182,100,43,255) if part!='beetle' else (72,71,69,255)

    def beam(part,u,w,v,y,d,h):
        piece(part,u,w,[(v,y),(v+d,y),(v+d,y+h),(v,y+h)])

    for a,b in ((.82,3.25),(3.25,5),(5,6.96)):
        beam('shaft',(a+b)/2,b-a,12.87,hub-.13,.26,.26)
    beam('fulcrum',2,2.42,11.61,1.09,.18,.18)
    for u in (.89,3.1,6.77):
        block('bearing',u*s,13,0,.21,.52,hub-.13)
        if u<4:
            block('trestle',u*s,11.7,0,.21,.45,1.09)
    for i in range(4):
        u = 1.25+.5*i
        up = (i%2==0) == (s>0)
        slope = .24 if up else 0
        nose = 1.08+1.3*slope if up else .22
        piece('cam',u,.24,[(12.84,hub),(13.16,hub),(13.06,nose+.06*slope),(12.94,nose-.06*slope)],i)
        def arm(part,a,b,low,high,w):
            piece(part,u,w,[(v,y+slope*(v-11.7)) for v,y in
                            ((a,low),(b,low),(b,high),(a,high))],i)
        arm('helve',11.45,14.56,1.08,1.28,.22)
        arm('beetle',14.04,14.56,.24,1.08,.4)
    block('vat',s*2,14.3,0,2.4,1.6,.24,'sill')
    for k in (-1,1):
        block('lip',s*2,14.3+k*.71,.24,2.4,.18,.46)
        block('lip',s*(2+k*1.1),14.3,.24,.2,1.24,.46)


def tenter(c,block,s):
    x,z = site(c)
    block('sole',16*s,33,-.6,16,6,.6,'foundation')
    block('terrace',16*s,33,4.1,16,6,.4,'floor')
    for k in (-1,1):
        v = 33+k*2.68
        for j in range(4):
            u = s*(10+4*j)
            c.arch('cloister_portal',x+u,c.b,z+v,3.4,3.8,.64,.24)
            c.portal_infill(x+u,z+v,3.4,3.8,2,c.b+4.1,depth=.64)
            block('dado',u,v,4.5,4,.64,.8)
            c.window('clerestory_frame',x+u,c.b+5.3,z+v,4,3.2,.64,lights=2,glazed=False)
            # Opposed frames with iron tenterhooks and alternating lengths of broadcloth.
            for t in (-1,1):
                block('upright',u+t*1.72,33+2*k,4.5,.14,.16,3.1)
            for y in (4.86,7.4):
                block('bar',u,33+2*k,y,3.36,.15,.12,'sill')
                for n in range(12):
                    c.add('pier_capital',(x+u-1.54+.28*n,c.b+y+.06,z+33+1.89*k),(.05,.08,.16),register='hook')
            for n in range(3):
                for course in range(4):
                    c.add('glazing',(x+u+(n-1)*1.06,c.b+4.92+(course+.5)*.635,z+33+1.84*k),
                          (1.04,.635,.04),register='wool')
                    c.placements[-1].material = [(134,49,39,255),(229,186,95,255),(48,96,123,255)][(j+n)%3]
        c.plate('nave_roof',[(0,4.6),(3.3*k,1.3),(3.3*k,1),(0,4.3)],16.8,x+16*s,c.b+8.5,z+33,-pi/2)
        block('cornice',16*s,v,8.5,16,.64,1.3)
    # Transverse pointed tunnel: heavier ribs on the arcade pier lines.
    outer = pointed_arc(3,3.5,11)
    for j in range(32):
        inner = pointed_arc(3-(.55 if j%8 in (0,7) else .36),3.5-(.55 if j%8 in (0,7) else .36),11)
        for i in range(21):
            a,b = i+int(i>10), i+1+int(i>=10)
            c.profile('vault_web',np.vstack((outer[a:b+1],inner[a:b+1][::-1])),.5,
                      x+s*(8.25+j*.5),c.b+8.5,z+33,-pi/2,register='tunnel',ring=j,key=i,bank=s)
    c.window('clerestory_frame',x+s*23.75,c.b+4.5,z+33,6,4,.5,pi/2,lights=4,glazed=False)
    c.plate('facade_gable',[(-3,0),(3,0),(3,1.3),(0,4.3),(-3,1.3)],.5,x+24.25*s,c.b+8.5,z+33,-pi/2)


def walks():
    yield Bounds((-23,4.5,31.7),(23,6.6,34.3))
    for s in (-1,1):
        yield Bounds((16*s-7,0,31),(16*s+7,2.1,35))
