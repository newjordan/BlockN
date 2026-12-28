"""Horologium: a pierced astronomical wheel over the pilgrims' cross passage."""
from math import cos, sin, pi
import numpy as np
from .emmaus import site as hospice
from .galilee import WEST, barrel
from .grammar import Bounds, paved_below


def site(c):
    x,z = hospice(c)
    return x+32,z-12


def transept(c):
    x,z = site(c)
    floor, gold = 'cloister_floor','pier_capital'

    def bed(part,u,v,y,w,d,h,role='transept'):
        c.ashlar(role,(x+u,c.b+y+h/2,z+v),(w,h,d),horologium=part)

    def rod(part,points,r,role=gold):
        c.rib(role,[(x+a,c.b+b,z+d) for a,b,d in points],r,horologium=part)

    def light(u,v,y,w,h,side=False,glass=True):
        c.window('clerestory_frame',x+u,c.b+y,z+v,w,h,.5,pi/2 if side else 0,
                 lights=2,glazed=glass)

    bed('link',-19,0,-c.b,12,2.8,c.b,floor)
    bed('crossing',0,-1,-c.b,26,6,c.b,floor)
    bed('parvis',0,-12,-c.b,26,16,c.b,floor)
    bed('island',0,4,-c.b,6,4,c.b,floor)
    barrel(c,x,z-2-WEST,4,c.b+3.6,6,4,True)
    bed('bridge',0,0,7.6,12,4,.4,floor)
    for v in (-1.85,1.85):
        bed('rail',0,v,8,12,.3,.9,'sill')
    for s in (-1,1):
        bed('abutment',7.75*s,0,0,3.5,4,8)
        # The public route skirts the abutments via the south parvis.
        bed('aisle',9*s,4,-c.b,8,4,c.b,floor)
        for j in range(40):
            v,y = -17.8+.4*j,.2*(j+1)
            bed('rise',8*s,v,0,2.8,.4,y,floor)
            for a in (-1,1):
                bed('cheek',8*s+1.28*a,v,y,.24,.4,.95,'cloister_spur')
        bed('guard',9.35*s,0,8,.3,4,1)
        bed('guard',7.75*s,1.85,8,3.5,.3,1)
        # Leave two metres of open shaft behind the bridge, down to -7 m.
        bed('pit',4*s,4,-7.4,2,4,.4,floor)
        for u in (2.8,5.2):
            bed('liner',u*s,4,-7,.4,4,7)
        for v in (1.8,6.2):
            bed('liner',4*s,v,-7,2,.4,7)
        bottom = -5 if s<0 else 1
        bed('weight',4*s,4,bottom,1.2,1.2,2,'ridge')
        rod('cable',[(4*s,bottom+2,4),(4*s,14,4)],.077,'ridge')
        bed('bearing',6*s,4,0,.9,1,19)
        bed('lintel',3*s,4,13.6,6,.68,.8)
        for u in (6,13):
            for v in (-4,6):
                bed('respond',u*s,v,0,1,1,20)
                for k in range(5):
                    d = 2.5-.4*k
                    bed('buttress',u*s,v+(d/2+.5)*(1 if v>0 else -1),4*k,1.2,d,4,'cloister_spur')
                c.profiled_prism('pinnacle',x+u*s,c.b+20,z+v,1,1,6)
        light(6*s,1,8,10,12,True,False)
        for v in (-1.5,3.5):
            for y in range(0,20,5):
                light(13*s,v,y,5,5,True,y!=0)
        for v in (-4,6):
            for y in range(10,20,5):
                light(9.5*s,v,y,7,5)
        light(9.5*s,6,0,7,10)
        for u in (1.5,4.5):
            for y in range(0,20,5):
                light(u*s,6,y,3,5)
        barrel(c,x+s*9.5,z-4-WEST,10,c.b+20,3.5,4)
    barrel(c,x,z-4-WEST,10,c.b+20,6,7)
    light(0,-4,0,12,20,glass=False)

    # Twelve cusped houses, a 60-division limb and eccentric solar pointer.
    def polar(r,a,v=2.6):
        return r*sin(a),14+r*cos(a),v

    rod('axle',[(0,14,1.86),(0,14,4)],.28,'ridge')
    for r in (.62,3.75,5.18,5.58):
        rod(('limb',r),[polar(r,j*pi/60) for j in range(121)],.14)
    for j in range(60):
        a = j*pi/30
        rod('division',[polar(5.18,a),polar(5.58,a)],.07,'ridge')
        if j%5==0:
            rod('spoke',[polar(.62,a),polar(5.18,a)],.12)
            u,y,v = polar(4.46,a+pi/12)
            rod("stem",[polar(3.75,a+pi/12),polar(4.46,a+pi/12)],.07)
            rod('house',[(u+.83*sin(t)*sin(3*t),y+.83*cos(t)*sin(3*t),v)
                         for t in np.linspace(0,pi,37)],.078,'vault_boss')
    for s in (-1,1):
        rod('anchor',[(5.58*s,14,2.6),(6*s,14,4)],.2)
    for a,r,v in ((-.92,3.4,2.15),(.84,5.38,1.92)):
        rod('hand',[polar(-.6,a,v),polar(r,a,v)],.14,'ridge')
        u,y,_ = polar(r,a,v)
        bed('sun',u,v,y-.3,.6,.28,.6,'vault_boss')


def routes():
    def lane(x,z,w,d,y=0):
        return Bounds((x-w,y,z-d),(x+w,y+2.05,z+d))
    yield lane(-18,0,7,.6)
    yield lane(-11,-9.5,.55,10)
    yield lane(-1.5,-19,10,.5)
    yield lane(0,-9,.7,10)
    yield lane(0,0,8.5,.68,8)
    for s in (-1,1):
        for j in range(40):
            yield lane(8*s,-17.8+.4*j,.74,.2,.2*(j+1))
        yield lane(8*s,-1,.74,1,8)


def faults(c,boxes):
    x,z = site(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[x,c.b,z]
    keep = (hi[:,0]>-25.1)&(hi[:,2]>-20)&(lo[:,2]<2)&(lo[:,1]<10.1)&(hi[:,1]>-1e-5)
    lo,hi = lo[keep],hi[keep]
    for lane in routes():
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if any(lane.intersects(p) for p in near) or not paved_below(lane,near):
            yield lane
