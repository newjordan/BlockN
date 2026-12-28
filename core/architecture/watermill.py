"""Twin undershot wheels below the Cistercian grange of Saint Victor."""
from math import cos, sin, pi, tau
import numpy as np
from .galilee import barrel, WEST
from .grammar import Bounds, paved_below
from .historic import sector_mesh
from .infirmary import site as ward_site


def site(c):
    x,z = ward_site(c)
    return x,z+25.2


def mill(c):
    x,z = site(c)

    def block(part,u,v,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z+v),(w,h,d),register=part)

    hub = .82 if c.fullery else -1.5

    def wheel(u):
        # Section in the Z/Y plane. Two independent shrouds joined by floats.
        def piece(part,r,R,a,b,offset,depth):
            poly = [(q*cos(t),q*sin(t)) for q,t in ((r,a),(R,a),(R,b),(r,b))]
            c.profile('pier_capital',poly,depth,x+u+offset,c.b+hub,z+13,-pi/2,register=part)
            c.placements[-1].substance = 'sandstone'
            c.placements[-1].material = (189,112,51,255)

        for i in range(32):
            a,b = i*tau/32,(i+1)*tau/32
            piece('float',2.68,3.12,a,a+.035,0,2.24)
            for k in (-.94,.94):
                piece('rim',2.44,2.68,a,b,k,.24)
                if i%4==0:
                    piece('spoke',.12,2.46,a,a+.104,k,.22)
        if c.fullery:
            from .fullery import stocks
            stocks(c,block,u/5,hub)
        else:
            block('axle',u,13,-1.68,3.6,.36,.36,'pier_capital')

    block('race_bed',0,18,-5.5,16,37.2,.5,'foundation')
    block('spine',0,18,-5,6,37.2,4.6)
    block('flags',0,18,-.4,6,37.2,.4,'floor')
    for s in (-1,1):
        u = s*5
        block('bank',7.5*s,18,-5,1,37.2,5)
        for side in (-1,1):
            block('spring',u+side*1.75,18,-5,.5,36,2.25)
            block('pit',u+side*1.75,13,-2.75,.5,8,2.75)
            if c.fullery:
                for k in (-1,1):
                    block('rail',u+side*1.75,13+k*2.14,0,.32,3.72,.82)
            else:
                block('rail',u+side*1.75,13,0,.32,8,.82)
            block('rail',u,13+side*4.12,0,4,.24,.82)
        for v,length in ((0,9),(17,19)):
            barrel(c,x+u,z+v-WEST,length,c.b-2.75,2,2.35,True)
            block('bridge',u,v+length/2,-.4,4,length,.4,'floor')
        for v in (-.3,36.3):
            block('lintel',u,v,-.4,4,.6,.4,'floor')
        wheel(u)
        # Paired bed and runner stones with open feed eyes.
        for v in (() if c.fullery else (10,13,16)):
            for y in (0,.37):
                for j in range(12):
                    m = sector_mesh(x+2.07*s,z+v,.18,.88,j*tau/12,(j+1)*tau/12,
                                    c.b+y,c.b+y+.37)
                    c.mesh('pier_capital' if y else 'sill',m,register='quern')
        for j in range(25):
            h = .18*(j+1)
            v = 18.16+j*.32
            block('mill_step',u,v,0,2,.32,h,'approach_step')
            for k in (-1,1):
                block('cheek',u+.91*k,v,h,.18,.32,.86)
        for j in range(6):
            v = 3+6*j
            if c.fullery and j==5:
                block('threshold',s*7.5,v,0,1,6,4.5)
                c.arch('cloister_portal',x+s*7.5,c.b+4.5,z+v,5,5.5,1,.32,pi/2)
                continue
            base = 5.5 if j>=4 else 1.35
            block('sill',s*7.5,v,0,1,6,base)
            c.window('clerestory_frame',x+s*7.5,c.b+base,z+v,5,10-base,1,pi/2,lights=3)
            for k in (-1,1):
                block('jamb',s*7.5,v+k*2.75,base,1,.5,10-base)
        for j in range(7):
            if c.fullery and j>=5:
                continue
            for k in range(5):
                w = 2.2-.4*k
                block('spur',s*(8+w/2),6*j,-5+3*k,w,1,3,'cloister_spur')
            c.profiled_prism('pinnacle',x+s*8.3,c.b+10,z+6*j,.6,.6,3.8)
        e = 8.6*s
        c.plate('nave_roof',[(0,8.6),(e,0),(e,-.35),(0,8.25)],38,x,c.b+10,z+18)
        block('eave',7.5*s,18,10,1,36,.25)
        for v in (-.3,36.3):
            block('end',s*5.5,v,0,5,.6,5.5)
            c.window('clerestory_frame',x+5.5*s,c.b+5.5,z+v,5,4.5,.6,lights=3)
        if c.fullery:
            from .fullery import tenter
            tenter(c,block,s)
        else:
            for j in range(4):
                v = 29.5+j*1.7
                block('bin',4*s,v,4.5,5,.2,1.24)
            for u in (1.6,6.4):
                block('bin',u*s,32.05,4.5,.2,4.9,1.24)
        block('guard',s*6.5,26.14,4.5,1,.28,1)
    for v in (-.3,36.3):
        if v<0:
            c.arch('cloister_portal',x,c.b,z+v,4,5,.6,.3)
            c.portal_infill(x,z+v,4,5,3,c.b+5.5,depth=.6)
        else:
            block('end',0,v,0,6,.6,5.5)
        c.window('clerestory_frame',x,c.b+5.5,z+v,6,4.5,.6,lights=4)
        c.plate('facade_gable',[(-8,0),(8,0),(0,8.25)],.6,x,c.b+10,z+v)
    for v in (26.4,31,35.6):
        for u in (-4.66,0,4.66):
            c.arch('cloister_portal',x+u,c.b,z+v,4,3.8,.8,.26)
            c.portal_infill(x+u,z+v,4,3.8,7/3,c.b+4.1,depth=.8)
    block('loft',0,31,4.1,14,10,.4,'floor')
    block('guard',0,26.14,4.5,8,.28,1)


def routes():
    def lane(a,b,d,e,y=0,h=2.05):
        return Bounds((a,y,d),(b,y+h,e))
    yield lane(-.67,.67,-1.5,35)
    yield lane(-5.6,5.6,17.32,18)
    yield lane(-6,6,27,29,4.5)
    yield lane(-1,1,28,35,4.5)
    for s in (-1,1):
        u = 5*s
        for a,b,h in ((0,9,1.6),(9,17,.32),(17,36,1.6)):
            yield lane(u-1.3,u+1.3,a,b,-5,h)
        yield lane(u-.65,u+.65,26,29,4.5)
        for j in range(25):
            v = 18+j*.32
            yield lane(u-.65,u+.65,v,v+.32,.18*(j+1))


def faults(c,boxes,*,composed=False):
    x,z = site(c)
    datum = 5.5 if composed else c.b
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[x,datum,z]
    from .fullery import walks
    for lane in (*routes(), *(walks() if c.fullery else ())):
        # Floats intentionally dip into the flow; inspect the clear bed below.
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if any(lane.intersects(p) for p in near) or not paved_below(lane,near):
            yield lane
