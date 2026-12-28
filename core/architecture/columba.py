"""Columba — twin tithe lofts flank the scales on the way to the pigeon court."""
from math import tau
import numpy as np
from .grammar import Bounds, paved_below
from .historic import sector_mesh
from .lazarus import aisled_hall, site


def grange(c):
    stone = aisled_hall(c,4,through=True)
    x,z = site(c)
    for s in (-1,1):
        for j in range(25):
            y = .18*(j+1)
            v = 4.16+.32*j
            stone('tithe_step',5*s,v,0,2,.32,y,'approach_step')
            for k in (-1,1):
                stone('cheek',5*s+.91*k,v,y,.18,.32,.85)
        for v in (12.4,18,23.6):
            c.arch('cloister_portal',x+6*s,c.b,z+v,4.8,3.8,.8,.25)
            c.portal_infill(x+6*s,z+v,4.8,3.8,3,c.b+4.1,depth=.8)
        stone('loft',6*s,18,4.1,6,12,.4,'floor')
        stone('rail',3.25*s,18,4.5,.24,12,.95)
        stone('rail',7.5*s,12.12,4.5,3,.24,.95)
        for j in range(6):
            stone('divider',7.5*s,13.5+2*j,4.5,2.8,.18,1.24)
            if j<5:
                stone('grain',7.5*s,14.5+2*j,4.5,2.42,1.82,.62+.13*((j*s)%4),'pier_capital')
        for u in (6.19,8.81):
            stone('bin',u*s,18.5,4.5,.18,9.82,1.24)
    # Equal-arm balance set along the aisle to leave the cart road clear.
    stone('fulcrum',1.8,9,0,.36,.36,3)
    stone('beam',1.8,9,3,.2,4,.22,'pier_capital')
    for v in (7.2,10.8):
        stone('hanger',1.8,v,1,.08,.08,2)
        stone('pan',1.8,v,.84,1.4,1.4,.16,'pier_capital')
    stone('court',0,33,-c.b,16,16.8,c.b,'cloister_floor')

    # Open-front boulins: continuous weather skin, radial webs and projecting lips.
    def ring(part,y,h,r,R,n=48,skip=(),width=1,taper=0,role='cloister_pier'):
        for i in range(n):
            if i in skip:
                continue
            m = sector_mesh(x,z+33,r,R,i*tau/n,(i+width)*tau/n,c.b+y,c.b+y+h,
                            r-taper,R-taper)
            c.mesh(role,m,register=part,course=round(y,3),sector=i)

    for j in range(8):
        ring('plinth',.5*j,.5,5.6,7,skip=range(34,38) if j<6 else ())
    stone('lintel',0,26.85,3,3.8,1.7,.5,'pier_capital')
    for j in range(16):
        y = 4+.6*j
        ring('skin',y,.6,6.56,7)
        ring('lip',y,.14,5.42,6.56,role='pier_capital')
        ring('web',y+.14,.46,5.6,6.56,width=.2)
    ring('cornice',13.6,.4,5.42,7.48,role='pier_capital')
    for j in range(16):
        R = 7.48-.36*j
        ring('mantle',14+.48*j,.48,R-.53,R,taper=.36,role='nave_roof')
    # Open flight lantern under a separate cap.
    for j in range(3):
        ring('lantern',21.68+.5*j,.5,1.23,1.72,12,width=.38)
    ring('cap',23.18,.32,1,2,12,role='pier_capital')
    for j in range(5):
        R = 2-.32*j
        ring('spire',23.5+.5*j,.5,R-.28,R,12,taper=.32,role='nave_roof')
    stone('finial',0,33,25.9,.84,.84,.6,'pier_capital')


def routes():
    def lane(a,b,d,e,y=0):
        return Bounds((a,y,d),(b,y+2.05,e))
    yield lane(-.65,.65,-1.5,37)
    yield lane(-5.5,5.5,2,3.5)
    yield lane(-5,5,32,34)
    for s in (-1,1):
        u = 5*s
        yield lane(u-.6,u+.6,3,4)
        for j in range(25):
            v = 4+j*.32
            yield lane(u-.6,u+.6,v,v+.32,.18*(j+1))
        yield lane(u-.6,u+.6,12,23.4,4.5)


def faults(c,boxes):
    x,z = site(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[x,c.b,z]
    for lane in routes():
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if any(lane.intersects(p) for p in near) or not paved_below(lane,near):
            yield lane
