"""Kunchi — imagined seven courts of the coiling dragon. Metres, Y up."""
from math import sin, cos, pi
import numpy as np
import trimesh
from .akita import rod
from .garan import place
from .kigumi import block


def turn(a,axis=1):
    return trimesh.transformations.rotation_matrix(a,np.eye(3)[axis])


def vertebra(yaw,pitch):
    """Universal joint: incoming vertical bearings, outgoing transverse bearings."""
    swivel = turn(yaw)
    yield 'heart',block(-.2,.2,-.2,.2,-.2,.2).apply_transform(swivel)
    for axis in (1,2):
        frame = turn(-pi/2,0) if axis==1 else swivel@turn(pitch,2)
        d = -1 if axis==1 else 1
        for s in (-1,1):
            v = np.eye(3)[axis]*s
            yield 'journal',rod(.2*v,.57*v,.115).apply_transform(swivel)
            m = trimesh.creation.annulus(.12,.265,height=.16,sections=32)
            # Extend the outer arc into a parallel-sided cheek with square heel.
            x,y,z = m.vertices.T
            mask = (d*x>1e-7)&(x*x+y*y>.04)
            t = np.arctan2(y[mask],abs(x[mask]))*16/pi
            x[mask] = d*.83*np.minimum(1,(8-abs(t))/4)
            y[mask] = .265*np.clip(t/4,-1,1)
            z[:] += s*.41
            yield 'yaw' if axis==1 else 'pitch',m.apply_transform(frame)
        yield 'heel',block(min(d*.83,d*1.06),max(d*.83,d*1.06),-.265,.265,-.49,.49).apply_transform(frame)


def point(a,r,h):
    return np.array([r*sin(a),h,r*cos(a)])


def dragon():
    for i in range(18):
        a = i*pi/9
        p,q = point(a,9,4),point(a+pi/9,9,4)
        for role,m in vertebra(pi/9,0):
            yield role,m.apply_transform(turn(a-pi/18)).apply_translation(p)
        mid = (p+q)/2
        length = np.linalg.norm(q-p)/2-1.06
        yield 'spine',block(-length,length,-.26,.26,-.26,.26).apply_transform(turn(a+pi/18)).apply_translation(mid)
        yield 'pole',rod(mid-[0,3.74,0],mid-[0,.26,0],.095)
        for k in range(-2,3):
            hoop = trimesh.creation.annulus(.52,.6+.06*cos(k),height=.14,sections=16)
            yield 'gold' if k%2 else 'jade',hoop.apply_translation([0,0,k*.17]).apply_transform(turn(a+pi/18+pi/2)).apply_translation(mid)
        for s in (-1,1):
            yield 'jade',rod(mid+[0,s*.26,0],mid+[0,s*.54,0],.12)
        yield 'red',rod(mid+[0,.62,0],mid+point(a+pi/18,.35,1.35),.13)
        if i==0:
            yield 'jade',block(-.78,.78,.6,1.55,-.7,.7).apply_transform(turn(a+pi/18)).apply_translation(mid)
            for s in (-1,1):
                yield 'lamp',rod(mid+[.32,1.24,s*.46],mid+[.32,1.24,s*.84],.21)
                yield 'gold',rod(mid+[0,1.55,s*.4],mid+[-1,2.6,s*.84],.12)


def panel(a,b,r,R,h,H,depth):
    m = block(0,1,0,depth,0,1)
    for v in m.vertices:
        u,y,t = v
        v[:] = point(a+(b-a)*u,r+(R-r)*t,h+(H-h)*t+y)
    if R<r:
        m.invert()
    return m


def court(h):
    yield from dragon()
    yield 'stage',rod((0,0,0),(0,.26,0),11.4)
    step = pi/48
    for i in range(192):
        a,b = i*step,(i+1)*step
        y = .46+i*.082
        for k in range(4):
            yield 'tread',panel(a,b,11+k,12+k,y-.16,y-.16,.16)
        for r in (11,15):
            yield 'red',rod(point(a,r,y),point(a,r,y+1.1),.07)
            for j in (.45,1.1):
                yield 'gold' if j>1 else 'rail',rod(point(a,r,y+j),point(b,r,y+j+.082),.065)
            if i%3==0:
                yield 'lamp',rod(point(a,r,y+1.1),point(a,r,y+1.84),.24)
        if i%4==0:
            yield 'nuki',rod(point(a,10.45,y-.31),point(a,15.55,y-.31),.19)
    for i in range(24):
        a,b = 4*i*step,4*(i+1)*step
        for r in (10.55,15.45):
            p = point(a,r,0)
            yield 'ishi',rod(p,p+[0,.5,0],.55)
            yield 'red',rod(p+[0,.5,0],p+[0,h,0],.34)
            for j in range(3):
                y = h-.9+j*.36
                yield 'gold' if j==1 else 'nuki',rod(point(a,r-1-j*.55,y),point(a,r+1+j*.55,y),.23)
            yield 'keta',rod(point(a,r,h),point(b,r,h),.31)
            for j in range(3):
                yield 'brace',rod(point(a,r,1+6*j),point(b,r,6+6*j),.12)
        yield 'tie',rod(point(a,0,h),point(a,16,h),.25)
        yield 'strut',rod(point(a,10.55,h),point(a,3,h+11),.24)
    yield 'shinbashira',rod((0,.26,0),(0,h+19,0),.68)
    for tier,(r,R,rise) in enumerate(((18,8,5),(11,3,6),(6,.54,5))):
        def roof(a,t):
            return h+rise*(.35*t+.65*t*t)+1.3*(1-t)**2*(.5+.5*cos(8*a))**3
        for i in range(96):
            a,b = step*i,step*(i+1)
            yield 'gold',rod(point(a,r,roof(a,0)),point(b,r,roof(b,0)),.18)
            for j in range(10):
                t,u = j/10,(j+1)/10
                lo,hi = r+(R-r)*t,r+(R-r)*u
                m = panel(a,b,lo,hi,roof(a,t),roof(a,u),.2)
                for v in m.vertices:
                    f = t if np.hypot(v[0],v[2])>(lo+hi)/2 else u
                    if v[0]*cos(a)-v[2]*sin(a)>1e-6:
                        v[1] += roof(b,f)-roof(a,f)
                yield 'kawara',m
                if i%2==0:
                    yield 'rafter',rod(point(a,lo,roof(a,t)-.14),point(a,hi,roof(a,u)-.14),.145)
                if i%12==0:
                    yield 'ridge',rod(point(a,lo,roof(a,t)+.3),point(a,hi,roof(a,u)+.3),.21)
            if i%4==0 and tier<2:
                yield 'red',rod(point(a,R,h+rise-1),point(a,R,h+rise+2),.23)
        h += rise
    for i in range(9):
        yield 'gold',rod((0,h+i*.32,0),(0,h+i*.32+.16,0),1.32-.075*i)


def members():
    yield from court(33)
    for i in range(6):
        x,_,z = point((i+.5)*pi/3,41,0)
        yield from place(court(20+3*(i%2)),x,z)
