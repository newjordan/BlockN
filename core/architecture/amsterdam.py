"""Amsterdam East Indiaman yard. Interpretive oak launching ways, local X uphill."""
from math import atan, pi
import numpy as np
from trimesh.transformations import rotation_matrix
from .kigumi import block
from .hida import timber
from .woolhall import cut_stock

GRADE = rotation_matrix(atan(1/16),[0,0,1])
STATIONS = range(-18,19,3)


def lock():
    """An inverted channel rides the rail. Opposed folding wedges fill one drift."""
    x = [-1.5,-.14,.14,1.5]
    y = [0,.14,.26,.48,.64,.9]
    z = [-.52,-.29,.29,.52]
    def wood(i,j,k):
        return not (i==1 and j==2)
    yield 'way',cut_stock(x,y,z,lambda i,j,k: k==1 and j<4 and wood(i,j,k))
    yield 'shoe',cut_stock(x,y,z,lambda i,j,k: j>=1 and (k!=1 or j==4) and wood(i,j,k))
    for name,a,b in [('sole',.26,.37),('gib',.37,.48)]:
        m = block(-.14,.14,a,b,-.85,.85)
        v = m.vertices
        v[v[:,1]==.37,1] += .09*v[v[:,1]==.37,2]
        yield name,m


def cradle(travel=0):
    if not 0 <= travel <= 12.5:
        raise ValueError("shoe beyond way")
    for s in (-1,1):
        z = s*2.4
        yield 'way',block(-32,-19.5,0,.64,z-.29,z+.29)
        for x in STATIONS:
            for role,m in lock():
                if travel and role in ("sole","gib"):
                    continue
                yield role,m.apply_translation([x-(travel if role=="shoe" else 0),0,z])
    for x in STATIONS:
        x -= travel
        yield 'bolster',block(x-.27,x+.27,.9,1.35,-4,4)
        for s in (-1,1):
            yield 'shore',timber((x,1.35,s*3.7),np.subtract(frame(x+travel,6,s),[travel,0,0]),.17)
    for x in range(-31,21):
        yield 'sleeper',block(x-.23,x+.23,-.34,0,-4,4)


def frame(x,j,s):
    # Flared floors, tumblehome and rising sheer at bow and stern.
    t = j*pi/42
    width = 6.1*(1-.84*(np.abs(x)/24)**3)
    return x,1.95+8.3*(1-np.cos(t))+2.3*(x/24)**4*j/24,s*(.22+width*np.sin(t))


def hull(courses):
    for x in range(-24,24):
        yield 'keel',block(x,x+1,1.35,2.12,-.25,.25)
    for x in range(-24,25):
        for s in (-1,1):
            for j in range(24):
                yield 'futtock',timber(frame(x,j,s),frame(x,j+1,s),.143)
            if x<24:
                for j in range(4,25,4):
                    yield 'wale',timber(frame(x,j,s),frame(x+1,j,s),.18)
        if x%3==0:
            yield 'beam',timber(frame(x,18,-1),frame(x,18,1),.16)
            for s in (-1,1):
                a,b,c = frame(x,18,s)
                yield 'knee',timber(frame(x,14,s),(a,b,c*.68),.14)
    for x in (-24,24):
        for j in range(1,25):
            yield 'transom',timber(frame(x,j,-1),frame(x,j,1),.12)
    for s in (-1,1):
        for x in range(-24,24):
            for j in range(courses):
                plank = block(x,x+1,j,j+1,-.072,.072)
                u,v,w = plank.vertices.copy().T
                _,h,d = frame(u,v,s)
                plank.vertices[:,1] = h
                plank.vertices[:,2] = d+s*.18+w
                yield 'strake' if j%4 else 'tar',plank


def staging(z):
    for x in range(-24,25,3):
        for d in (-.9,.9):
            yield 'standard',block(x-.11,x+.11,-.34,12,z+d-.11,z+d+.11)
            if x<24:
                for y in range(0,12,4):
                    yield 'brace',timber((x,y,z+d),(x+3,y+4,z+d),.07)
        for y in (3,7,11):
            yield 'ledger',block(x-.12,x+.12,y-.22,y,z-1.1,z+1.1)
            if x<24:
                for k in range(10):
                    a = z-.8+k*.16
                    yield 'board',block(x,x+3,y,y+.09,a,a+.15)
                yield 'rail',block(x,x+3,y+.89,y+1,z+.84,z+.96)


def yard(courses,travel=0):
    yield from cradle(travel)
    for role,m in hull(courses):
        yield role,m.apply_translation([-travel,0,0])
    for z in (-8,8):
        yield from staging(z)
    for x in (-15,12):
        for s in (-1,1):
            yield 'sheer',timber((x,-.34,s*9.6),(x,22,0),.24)
            yield 'stay',timber((x+s*9,-.34,s*9.6),(x,22,0),.054)
        yield 'fall',timber((x,22,0),(x,15,0),.065)
        yield 'tackle',block(x-.3,x+.3,14.3,15,-.23,.23)


def members(travel=0):
    yield 'ij',block(-49,30,-4,-3,-33,33)
    for z,n in [(-21,23),(0,12),(21,4)]:
        for role,m in yard(n,travel):
            yield role,m.apply_transform(GRADE).apply_translation([0,0,z])
        for x in range(-30,26,3):
            for d in (-9.6,-7,-3,3,7,9.6):
                yield 'pile',block(x-.24,x+.24,-3,x/16-.59,z+d-.24,z+d+.24)
            yield 'bent',block(x-.26,x+.26,-.59,-.34,-10,10).apply_transform(GRADE).apply_translation([0,0,z])
