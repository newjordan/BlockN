"""St Lazarus: two recovery wards share an unscreened liturgical axis."""
from math import pi
import numpy as np
from .cathedral import pointed_arc
from .grammar import Bounds, paved_below
from .infirmary import site as admission
from .ribvault import web_courses


def site(c):
    x,z = admission(c)
    return x,z+25.2


def aisled_hall(c, bays, through=False):
    x,z = site(c)
    spring = c.b+8
    arc = pointed_arc(3,4,12)
    profile = [(1+a/3,spring+b) for a,b in arc[:13]]

    def stone(part,u,v,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z+v),(w,h,d),register=part)

    def light(u,v,angle,base):
        c.window('clerestory_frame',x+u,c.b+base,z+v,5,8-base,.6,angle,lights=4)
        for s in (-1,1):
            stone('jamb',u+(0 if angle else s*2.75),v+(s*2.75 if angle else 0),base,
                  .6 if angle else .5,.5 if angle else .6,8-base)

    def head(u,v,angle):
        for half in (arc[:13],arc[12:]):
            c.plate('wall_spandrel',np.vstack((half,[0,0])),.6,x+u,spring,z+v,angle)

    stone('hall_flags' if through else 'hospital_flags',0,3*bays,-c.b,19.2,6*bays+1.2,c.b,'cloister_floor')
    for v in (-.3,6*bays+.3):
        for u in (-6,0,6):
            head(u,v,0)
            if not u and (through or v<0):
                c.arch('cloister_portal',x,c.b,z+v,3.8,4.2,.6,.22)
                c.portal_infill(x,z+v,3.8,4.2,3,c.b+4.6,depth=.6)
                light(u,v,0,4.6)
            else:
                base = 5.3 if v>0 else 1.4
                stone('dado',u,v,0,6,.6,base)
                light(u,v,0,base)
        for s in (-1,1):
            stone('quoin',9.3*s,v,0,.6,.6,8)

    for j in range(bays+1):
        v = j*6
        for s in (-1,1):
            for y,w,h in [(0,1,.46),(.46,.64,7.12),(7.58,1.06,.42)]:
                stone('respond',3*s,v,y,w,w,h)
            for k in range(5):
                reach = 2.2-.4*k
                stone('spur',s*(9.6+reach/2),v,k*1.6,reach,1,1.6,'cloister_spur')
            c.profiled_prism('pinnacle',x+9.9*s,spring,z+v,.66,.66,4.8)
            if j==bays:
                continue
            base = 5.3 if j>=bays-(2 if through else 1) else 1.4
            stone('dado',9.3*s,v+3,0,.6,6,base)
            light(9.3*s,v+3,pi/2,base)
            head(9.3*s,v+3,pi/2)
            for u in (3*s,9*s):
                c.rib('cloister_rib',[(x+u,spring+b,z+v+3+a) for a,b in arc],.18)
            if not through and j<5:
                for k in (1,3,5):
                    stone('cot',7.35*s,v+k,0,2.6,1.1,.51)
                    stone('bolster',8.32*s,v+k,.51,.58,1.06,.18,'pier_capital')
        for u in (-6,0,6):
            c.rib('cloister_rib',[(x+u+a,spring+b,z+v) for a,b in arc],.2)
            if j==bays:
                continue
            for course,m in web_courses(profile,3,z+v,z+v+6,.22):
                m.apply_translation((x+u,0,0))
                c.mesh('cloister_web',m,construction='ashlar stack',unit='web',
                       register='tithe_web' if through else 'lazarus_web',cell=(u,j),course=course)
            for s in (-1,1):
                c.rib('cloister_rib',[(x+u+a,spring+b,z+v+3+s*a) for a,b in arc],.18)
            stone('boss',u,v+3,11.58,.68,.68,.58,'pier_capital')

    return stone


def hospital(c):
    x,z = site(c)
    stone = aisled_hall(c,6)
    # Low altar leaves a processional passage on either hand.
    for s in (-1,1):
        stone('stipes',s*.78,15,0,.42,.78,1)
        for j in range(6):
            stone('sedile',s*2.45,7+j*1.5,0,.66,1.25,.55)
    stone('mensa',0,15,1,2.4,1,.22,'pier_capital')
    # Paired stairs land either side of the gallery's centre mullion.
    for s in (-1,1):
        for j in range(24):
            h = .18*(j+1)
            v = 30-(23.5-j)*.32
            stone('dispensary_step',1.45*s,v,0,1.8,.32,h,'cloister_floor')
            for k in (-1,1):
                stone('cheek',1.45*s+.82*k,v,h,.16,.32,.88)
        stone('guard',5.7*s,30.13,4.32,6.6,.26,1)
        for j in range(5):
            u = s*(3.6+j*1.1)
            stone('counter',u,34.7,4.32,1,.82,.9)
            stone('mortar',u,34.7,5.22,.55,.5,.28,'pier_capital')
    stone('guard',0,30.13,4.32,1,.26,1)
    for u in (-6,0,6):
        for v in (30.38,33,35.62):
            c.arch('cloister_portal',x+u,c.b,z+v,4.8,3.65,.76,.24)
            c.portal_infill(x+u,z+v,4.8,3.65,3,c.b+3.96,depth=.76)
    stone('dispensary',0,33,3.96,18,6,.36,'cloister_floor')


def routes():
    def lane(a,b,d,e,y=0):
        return Bounds((a,y,d),(b,y+2.05,e))
    yield lane(-.55,.55,-1.6,14.4)
    yield lane(-5.8,5.8,2.4,3.6)
    yield lane(-2,2,20,21)
    for s in (-1,1):
        yield lane(s*4.7-.7,s*4.7+.7,1,30)
        yield lane(s*5.38-.60,s*5.38+.60,29,35)
        yield lane(s*1.65-.34,s*1.65+.34,12,22.32)
        for v in range(1,30,2):
            yield lane(s*5.5-.53,s*5.5+.53,v-.4,v+.4)
        for j in range(24):
            v = 22.32+j*.32
            yield lane(s*1.45-.52,s*1.45+.52,v,v+.32,.18*(j+1))
        yield lane(s*1.45-.52,s*1.45+.52,30,33,4.32)
    yield lane(-8.6,8.6,32,34,4.32)


def faults(c,boxes):
    x,z = site(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[x,c.b,z]
    for lane in routes():
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if any(lane.intersects(p) for p in near) or not paved_below(lane,near):
            yield lane
