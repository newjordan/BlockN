"""Vesper — paired casting beds and pattern loggias beyond Great Peter."""
from math import pi, tau
import numpy as np
from .abbey_tower import site
from .historic import sector_mesh
from .grammar import Bounds, paved_below


def casting_yard(c,stone):
    x,z = site(c)
    floor = 'cloister_floor'
    for v in (-43.3,-58.3):
        stone('kiln_flags',0,v,-2.52,26,9,2.52,floor)
    stone('haul',0,-50.8,-2.52,4,6,2.52,floor)
    for s in (-1,1):
        stone('bank',10.5*s,-50.8,-2.52,5,6,2.52,floor)
        stone('bed',5*s,-50.8,-2.52,6,6,.36,floor)
        for j in range(12):
            stone('bed_step',7.2*s,-47.95-.3*j,-2.16,1.6,.3,.18*(12-j),floor)

        def course(part,v,y,r,R,h,taper=0,skip=(),color=None):
            for i in range(24):
                if i in skip:
                    continue
                m = sector_mesh(x+5*s,z+v,r,R,tau*i/24,tau*(i+1)/24,c.b+y,c.b+y+h,
                                r-taper,R-taper)
                c.mesh('cloister_pier',m,register=part,bank=s,level=round(y,3),sector=i)
                if color:
                    c.placements[-1].material = (*color,255)

        # Loam cope and bronze sound bow share a tapered joint; one mould stripped.
        stone('plinth',5*s,-50.8,-2.16,2.7,2.7,.18)
        r = 1.34
        y = -1.98
        for h,t in ((.18,.02),(.32,.29),(.37,.18),(.45,.09),(.45,.09),(.32,.08),(.25,.31)):
            course('casting',-50.8,y,r-.16,r,h,t,color=(180,117,48))
            course('cope',-50.8,y,r,r+.23,h,t,range(12) if s<0 else (), (147,78,52))
            y += h
            r -= t
        stone('sprue',5*s,-50.8,y,.68,.68,.48,'pier_capital')
        # Fire door to the rear, low tap through the front ring, uninterrupted throat.
        for j in range(8):
            skip = (16,17,18,19) if j<5 else ()
            if j in (2,3):
                skip += (5,6)
            course('hearth',-57.8,.4*j,1.45,2,.4,skip=skip,color=(139,76,55))
        for j in range(4):
            course('hood',-57.8,3.2+j*.4,1.45-.2*j,2-.2*j,.4,.2)
        for j in range(24):
            course('flue',-57.8,4.8+.45*j,.65,1.48 if j%6==5 else 1.2,.45)
        course('crown',-57.8,15.6,.65,1.2,.65,skip=range(1,24,2))
        course('lip',-57.8,16.25,.65,1.54,.36)
        for v in (-55.5,-54.1,-52.8):
            stone('trestle',5*s,v,-2.16 if v>-53.8 else 0,.44,.36,3 if v>-53.8 else .84)
        stone('runner',5*s,-53.75,.84,.64,5.9,.12,'pier_capital')
        for k in (-1,1):
            stone('curb',5*s+k*.27,-53.75,.96,.1,5.9,.18)

        for j in range(24):
            v = -41.2-(j+.5)*.4
            y = .18*(j+1)
            stone('pattern_step',10*s,v,0,2,.4,y,floor)
            for k in (-1,1):
                stone('cheek',10*s+k*.91,v,y,.18,.4,.92)
        stone('pattern_floor',10.5*s,-56.8,3.96,5,12,.36,floor)
        for k in (-1,1):
            u = s*(10.5+2.18*k)
            for j in range(3):
                v = -52.8-j*4
                c.arch('cloister_portal',x+u,c.b,z+v,3.2,3.6,.64,.22,pi/2)
                c.portal_infill(x+u,z+v,3.2,3.6,2,c.b+3.96,pi/2,.64)
                stone('parapet',u,v,4.32,.64,4,.9)
                c.window('clerestory_frame',x+u,c.b+5.22,z+v,4,3.8,.64,pi/2,lights=2,glazed=False)
                if k>0:
                    stone('bench',11.7*s,v,4.32,1.1,3.9,.82)
                    for n in (-1,0,1):
                        c.stack_member('pier_capital',x+11.7*s,c.b+5.14,z+v+n*1.25,.85,.85,.3+.14*(n+1),'CYLINDER',register='pattern')
            c.plate('nave_roof',[(0,3),(2.85*k,0),(2.85*k,-.26),(0,2.74)],12.6,x+s*10.5,c.b+9.31,z-56.8,0)
            stone('eaves',u,-56.8,9.02,.64,12,.71)
        for v in (-51.1,-62.5):
            stone("tie",10.5*s,v,9.02,4.36,.6,.4,"pier_capital")
            c.plate('facade_gable',[(-2.5,0),(2.5,0),(0,2.63)],.6,x+s*10.5,c.b+9.42,z+v,0)
        stone('end_guard',10.5*s,-62.65,4.32,4,.3,.9)


def routes():
    def path(u,w,a,b,y=0):
        return Bounds((u-w,y,a),(u+w,y+2.05,b))
    yield path(0,1.2,-62.8,-39)
    yield path(0,.7,-39,-38.6)
    yield path(0,10.6,-41.2,-39.8)
    yield path(0,7.8,-47.8,-46.5)
    yield path(0,7,-62,-60.4)
    for s in (-1,1):
        for j in range(12):
            v = -47.8-.3*j
            yield path(7.2*s,.55,v-.3,v,-.18*j)
        yield path(7.2*s,.55,-53.5,-51.4,-2.16)
        for j in range(24):
            v = -41.2-.4*j
            yield path(10*s,.6,v-.4,v,.18*(j+1))
        yield path(10*s,.6,-62,-50.8,4.32)


def faults(c,boxes):
    x,z = site(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[x,c.b,z]
    active = (lo[:,2]<-38.5) & (lo[:,1]<17.1) & (hi[:,1]>-2.17)
    lo,hi = lo[active],hi[active]
    for lane in routes():
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if any(lane.intersects(p) for p in near) or not paved_below(lane,near):
            yield lane
    for s in (-1,1):
        for u,v,y,w,d,h in [(5*s,-57.8,.02,.4,.4,17),(5*s,-60,0,.51,1.9,1.85)]:
            if ((lo<[u+w,y+h,v+d]) & (hi>[u-w,y+.001,v-d])).all(1).any():
                yield 'fire passage',s,v
