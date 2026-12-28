"""Emmaus: private pilgrim cells overlooking a common table and high chapel."""
from math import pi
import numpy as np
from .cathedral import pointed_arc
from .grammar import Bounds, paved_below
from .hospice import site as gate
from .ribvault import web_courses


def site(c):
    x,z = gate(c)
    return x,z+84


def guesthouse(c):
    x,z = site(c)
    floor = 'cloister_floor'
    gold = 'pier_capital'

    def stone(part,u,v,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z+v),(w,h,d),emmaus=part)

    def bay(u,v,y,w,h,turn=True,glass=False):
        c.window('clerestory_frame',x+u,c.b+y,z+v,w,h,.48,pi/2 if turn else 0,
                 lights=2,glazed=glass)

    stone('court',0,-6.7,-c.b,14,13.4,c.b,floor)
    stone('hall',0,20,-c.b,23,40,c.b,floor)
    for s in (-1,1):
        for i in range(20):
            v,y = -10+.4*i+.2,.2*(i+1)
            stone('stair',5.5*s,v,0,2.6,.4,y,floor)
            for k in (-1,1):
                stone('rail',5.5*s+1.2*k,v,y,.2,.4,.88,'cloister_spur')
        stone('landing',5.5*s,-1,0,3,2,4,floor)
        for u in (4.14,6.86):
            stone('rail',u*s,-1,4,.28,2,.88)
        stone('walk',7.75*s,20,3.6,7.5,40,.4,floor)
        stone('eaves',7.75*s,20,7.6,7.5,40,.4,'chapter_slate')
        for v in (0,40):
            for y in (0,4):
                bay(5.5*s,v,y,3,3.6,False,v==40)
                bay(9*s,v,y,4,3.6,False,True)
        for v in range(0,41,4):
            for y in (0,4):
                if v not in (0,40):
                    stone('partition',9*s,v,y,4,.34,3.6)
            for i in range(4):
                d = 1.7-.36*i
                stone('spur',(11.24+d/2)*s,v,2*i,d,.8,2,'cloister_spur')
            c.profiled_prism('pinnacle',11.5*s+x,c.b+8,z+v,.6,.6,3.2)
        for v in range(2,40,4):
            for y in (0,4):
                bay(11*s,v,y,4,3.6,glass=True)
                bay(7*s,v,y,4,3.6)
                stone('pallet',9.12*s,v+1.12,y,2.5,1.04,.48)
                stone('cover',8.83*s,v+1.12,y+.48,1.92,1.04,.14,'chapter_slate')
                stone('bolster',10.08*s,v+1.12,y+.48,.58,1.04,.24,gold)
                stone('chest',10.17*s,v-1.14,y,.88,1,.72,'cloister_spur')
            bay(4*s,v,0,4,3.6)
            if v<32:
                stone('parapet',4*s,v,4,.48,4,.96)
                bay(4*s,v,4.96,4,2.64)
            else:
                bay(4*s,v,4,4,3.6)
            bay(4*s,v,7.6,4,4.4,glass=True)
        for v in range(0,41,8):
            stone('respond',4*s,v,0,.7,.72,11.6)
            stone('impost',4*s,v,11.6,1,1,.4,gold)
            c.profiled_prism('pinnacle',x+4*s,c.b+12,z+v,.86,.86,5.8)
        for v in (8,16,24):
            for k in (-2,2):
                stone('trestle',1.96*s,v+k,0,.74,.38,.84)
            stone('board',1.96*s,v,.84,1,6,.16,gold)
            stone('bench',2.94*s,v,0,.48,6,.48,'cloister_spur')

    # Three parallel arcades carry the chapel across the width of the hall.
    stone('chapel',0,36,3.6,8,8,.4,floor)
    stone('screen',0,32,4,8,.48,.94)
    for v in (32,36,40):
        for u in (-2,2):
            bay(u,v,0,4,3.6,False,v==40)
    for u in (-1,1):
        stone('foot',u,38,4,.44,.86,1)
    stone('altar',0,38,5,3,1,.24,gold)
    stone('cross',0,38.3,5.24,.22,.2,4,gold)
    stone('beam',0,38.3,8,2.5,.2,.24,gold)
    bay(0,0,0,8,7.6,False)
    for u in (-2,2):
        bay(u,0,7.6,4,4.4,False,True)
        bay(u,40,4,4,8,False,True)
    spring = c.b+12
    arc = pointed_arc(4,5,12)
    profile = [(1+a/4,spring+b) for a,b in arc[:13]]
    for v in range(0,41,8):
        c.rib('cloister_rib',[(x+a,spring+b,z+v) for a,b in arc],.24)
        if v in (0,40):
            for half in (arc[:13],arc[12:]):
                c.plate('wall_spandrel',np.vstack((half,[0,0])),.48,x,spring,z+v)
        if v==40:
            break
        for course,m in web_courses(profile,4,z+v,z+v+8,.26):
            m.apply_translation((x,0,0))
            c.mesh('cloister_web',m,construction='ashlar stack',unit='web',
                   emmaus='groin',cell=v,course=course)
        stone('boss',0,v+4,16.54,.8,.8,.64,gold)
        for s in (-1,1):
            c.rib('cloister_rib',[(x+a,spring+b,z+v+4+s*a) for a,b in arc],.21,
                  emmaus='diagonal',cell=v,side=s)
            for half in (arc[:13],arc[12:]):
                c.plate('wall_spandrel',np.vstack((half,[0,0])),.48,x+4*s,spring,z+v+4,pi/2)


def routes():
    def lane(u,v,w,d,y=0):
        return Bounds((u-w,y,v-d),(u+w,y+2.05,v+d))
    yield lane(0,9,.76,22.4)
    yield lane(0,-11.6,6.2,.74)
    yield lane(0,2,6,.48)
    yield lane(0,34,6,.48,4)
    yield lane(0,35.5,.68,1.7,4)
    for s in (-1,1):
        for j in range(20):
            yield lane(5.5*s,-9.8+.4*j,.8,.2,.2*(j+1))
        for y in (0,4):
            yield lane(5.5*s,18.5 if y else 20,.68,20.5 if y else 19,y)
            for v in range(2,40,4):
                yield lane(7.5*s,v,2.4,.46,y)


def faults(c,boxes):
    x,z = site(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[x,c.b,z]
    keep = (hi[:,2]>-13.5)&(lo[:,1]<7)&(hi[:,1]>-1e-5)
    lo,hi = lo[keep],hi[keep]
    for lane in routes():
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if any(lane.intersects(p) for p in near) or not paved_below(lane,near):
            yield lane
