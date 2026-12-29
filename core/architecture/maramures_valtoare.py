"""Maramureș-inspired fulling cascade. Imagined monumental scale; Y up, metres."""
from math import pi, sin, cos, tan
import numpy as np
from trimesh.transformations import rotation_matrix
from .garan import slope
from .hakama_shoro import rod
from .kigumi import block
from .woolhall import cut_stock


STATIONS = [(22*i,6-3*i,0) for i in range(-2,3)]


def saddle(p=.1):
    """Split journal with two vertical oak drifts. Plane twelve facets per half."""
    if not .06 <= p <= .14:
        raise ValueError('pin half-width')
    arc = [.46*cos(i*pi/12) for i in range(12,-1,-1)]
    xs = [-1.6,-1-p,-1+p,*arc,1-p,1+p,1.6]
    for side,role in ((-1,'bed'),(1,'bonnet')):
        m = cut_stock(xs,sorted([0,side*.94]),[-.5,-p,p,.5],
                      lambda i,j,k: not (i in (1,len(xs)-3) and k==1))
        x,y,_ = m.vertices.T
        mask = (y==0)&(abs(x)<.46)
        y[mask] = side*np.sqrt(.46**2-x[mask]**2)
        yield role,m
    for d in (-1,1):
        yield 'drift',block(d-p,d+p,-.94,1.15,-p,p)


def wheel():
    yield 'axle',rod((0,0,-3.6),(0,0,3.6),.455)
    for z in (-1,1):
        yield 'hub',rod((0,0,z-.24),(0,0,z+.24),.87)
    for i in range(32):
        mat = rotation_matrix(i*pi/16,[0,0,1])
        for z in (-1,1):
            if not i%2:
                yield 'spoke',block(-.14,.14,.8,4.86,z-.12,z+.12).apply_transform(mat)
            m = block(-1,1,4.86,5.22,z-.17,z+.17)
            m.vertices[:,0] *= m.vertices[:,1]*tan(pi/32)
            yield 'felloe',m.apply_transform(mat)
        yield 'paddle',block(-.09,.09,5.22,6,-1.32,1.32).apply_transform(mat)


def mill():
    yield 'race',block(-11,11,-7,-5.5,-2,2)
    yield 'bank',block(-11,11,-7,-4,2,23)
    yield 'fall',block(10.85,11,-10,-7,-2,2)
    for z in (-2.65,2.65):
        for role,m in saddle():
            yield role,m.apply_translation([0,0,z])
        for x in (-1,1):
            yield 'pile',block(x-.4,x+.4,-7,-1.28,z-.4,z+.4)
        yield 'sill',block(-1.8,1.8,-1.28,-.94,z-.51,z+.51)
    for i in range(60):
        x = -9+i*.3
        yield 'board',block(x,x+.296,-2.2,-2,4,20)
    def pitch(x,z):
        return 24-1.6*abs(x)
    for z in range(4,21,4):
        yield 'sill',block(-9,9,-2.6,-2.2,z-.2,z+.2)
        yield 'tie',block(-9,9,10,10.4,z-.22,z+.22)
        yield "rack",block(-8,8,7.055,7.32,z-.1,z+.1)
        yield 'king',block(-.2,.2,10.4,24,z-.2,z+.2)
        for s in (-1,1):
            x = 8*s
            yield 'pile',block(x-.23,x+.23,-4,-2.6,z-.23,z+.23)
            yield 'oak',block(x-.23,x+.23,-2,10,z-.23,z+.23)
            shoe = block(x-.22,x+.22,10.4,12,z-.2,z+.2)
            top = shoe.vertices[:,1]==12
            shoe.vertices[top,1] = pitch(shoe.vertices[top,0],z)
            yield "seat",shoe
            yield 'brace',rod((x,6,z),(4*s,10,z),.18)
            yield slope('rafter',*sorted([0,10*s]),z-.2,z+.2,pitch,.48)
    for s in (-1,1):
        for j in range(40):
            x = j*.25*s
            a,b = sorted([x,x+.25*s])
            yield slope('lath',a,b,2,22,lambda x,z:pitch(x,z)+.48,.09)
            for k in range(64):
                z = 2+k*.3125
                role = ('fir','fir','bark','cedar')[(k*13+j*j+j//3)%4]
                yield slope(role,a,b,z,z+.309,lambda x,z:pitch(x,z)+.57,.12+.012*(j%2))
        for j in range(28):
            y = -2+j*.36
            yield 'log',block(8*s-.16,8*s+.16,y,y+.35,4.23,19.77)
        for j in range(9):
            x = s*(1+j*.76)
            yield 'warp',rod((x,7,4),(x,7,20),.055)
            for k in range(4):
                for t in range(15):
                    y = 6.7-.3*t
                    z = 4.55+4*k
                    role = ('cream','red','indigo')[(j+k)%3 if t not in (1,3,11,13) else (j+k+1)%3]
                    yield role,block(x-.05,x+.05,y,y+.3,z,z+2.9)
        for z in (4,20):
            for j in range(32):
                a,b = sorted([s*j*.25,s*(j+1)*.25])
                m = block(a,b,10.4,11,z-.1,z+.1)
                x,y,_ = m.vertices.T
                y[y==11] = 24.02-1.6*abs(x[y==11])
                yield 'cedar' if j%3 else 'log',m
    for z in (4,20):
        yield 'gold',rod((0,24,z),(0,27,z),.2)
        yield 'gold',rod((-.8,26,z),(.8,26,z),.14)


def members():
    for origin in STATIONS:
        for stream in (mill(),wheel()):
            for role,m in stream:
                yield role,m.apply_translation(origin)
