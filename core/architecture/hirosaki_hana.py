"""Hirosaki Hana: imagined cherry viewing court. Static hinoki fans, Y up, m."""
from math import pi, cos, sin, tan
import numpy as np
from .akita import rod
from .garan import place
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


STEP = pi/10


def socket():
    """Drop a hooked rib into a mitred stave, then drive the cross key from +Z."""
    xs = [1.4,1.65,2.08,2.32,2.54,3,3.6]
    ys = [0,.32,.71,.9,1.16,1.4]
    zs = [-1,-.15,.15,1]

    def hook(i,j):
        return (i==1 and j>=1) or (i>1 and j>=2)

    hub = cut_stock(xs[:-1],ys,zs,lambda i,j,k:not (k==1 and hook(i,j) or i==3 and j==3))
    v = hub.vertices
    edge = abs(v[:,2])>.9
    v[edge,2] *= v[edge,0]*tan(STEP/2)
    rib = cut_stock(xs,ys,zs[1:3],lambda i,j,k:hook(i,j) and not (i==3 and j==3))
    key = block(2.32,2.54,.9,1.16,-.34,.34)
    # Trim key ends flush to both mitres before planing the common incline.
    key.vertices[:,2] = np.sign(key.vertices[:,2])*key.vertices[:,0]*tan(STEP/2)
    for role,m in [('hub',hub),('hook',rib),('key',key)]:
        v = m.vertices
        mask = np.isclose(v[:,1],1.16)
        v[mask,1] += .24*v[mask,2]
        yield role,m


def point(a,r,y):
    return np.array([r*cos(a),y,r*sin(a)])


def flower(h):
    for i in range(20):
        a = i*STEP
        for role,m in socket():
            m.vertices[:] = m.vertices @ [[cos(a),0,sin(a)],[0,1,0],[-sin(a),0,cos(a)]]+[0,h,0]
            yield role,m
        def rib(j):
            return petal(a,j/24,h)
        for j in range(24):
            yield 'vein',rod(rib(j),rib(j+1),.22)
            yield 'purlin',rod(rib(j+1),petal(a+STEP,(j+1)/24,h),.108)
        yield 'brace',rod(point(a,1.4,h-8),rib(12),.25)
        end = rib(24)
        yield 'cord',rod(end,end-[0,2,0],.04)
        for j in range(8):
            yield 'gold' if j in (0,7) else 'lamp',rod(end-[0,2+j*.18,0],end-[0,2.18+j*.18,0],.26+.21*sin(pi*j/7))
    for i in range(180):
        a = (i+_W)*STEP/9
        for j in range(24):
            t = (j+_U)/24
            r = 3.6+(10+2*np.cos(5*a))*t
            y = h+1.275-9*t+5*t*t+1.8*t*t*np.cos(5*a)
            color = 'gold' if j in (3,23) else 'ruby' if i%36 in (17,18) or j<3 else 'blush' if (i//3+j//6)%2 else 'silk'
            yield color,solid(np.column_stack((r*np.cos(a),y+.105*_V,r*np.sin(a))))
    yield 'mast',rod((0,1,0),(0,h+6,0),1.4)
    yield "seat",rod((0,h-.48,0),(0,h,0),2.92)
    for j in range(9):
        yield 'gold',rod((0,h+1.4+j*.5,0),(0,h+1.68+j*.5,0),3-.22*j)


def petal(a,t,h):
    return point(a,3.6+(10+2*cos(5*a))*t,h+1.055-9*t+5*t*t+1.8*t*t*cos(5*a))


def dais(h):
    yield 'ishi',block(-13,13,-1,.4,-13,13)
    for j in range(-52,52):
        yield 'board',block(j/4,j/4+.25,.8,1,-13,13)
    for j in range(-12,13):
        yield 'joist',block(j-.18,j+.18,.4,.8,-13,13)
    for i in range(20):
        a = i*STEP
        head = petal(a,.75,h)
        foot = head.copy()
        foot[1] = 1
        yield 'ruby',rod(foot,head,.33)
        for j in range(1,int(h-7),4):
            for d in (-1,1):
                yield 'gold',rod(foot+[0,j+d*.15,0],foot+[0,j+.1+d*.15,0],.41)
            b,c = petal(a+STEP,.75,h),head.copy()
            b[1] = c[1] = j+1
            yield 'tie',rod(b,c,.19)
            yield 'strut',rod(c,b+[0,2,0],.13)
    yield from flower(h)


def members():
    yield 'pond',block(-57,57,-1.3,-1,-37,37)
    for x in (-34,0,34):
        for z in (-17,17):
            yield from place(dais(17+8*(z>0)+9*(x==0)),x,z)
            for turn in range(2):
                if (z if turn else x)<17:
                    for j in range(32):
                        yield from place([('board',block(13+j/4,13.25+j/4,.8,1,-3,3))],x,z,turn)
                    for s in (-2,2):
                        yield from place([('joist',block(13,21,.4,.8,s-.22,s+.22))],x,z,turn)
