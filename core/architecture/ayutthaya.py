"""Ayutthaya-inspired royal flotilla. Interpretive pinned sweeps; metres, Y up."""
from math import pi, sin
import numpy as np
from trimesh.transformations import rotation_matrix
from .chichibu import roundwood
from .hida import timber
from .kigumi import block
from .garan import place

SIGNS = (-1,1)
AXIS = rotation_matrix(-pi/2,[0,0,1])


def bored(x,width):
    m = roundwood(1,width,0,x,0,.064).apply_transform(AXIS)
    yz = m.vertices[:,1:]
    r = abs(yz).max(1)
    outer = r>.5
    yz[outer] *= (.16/r[outer,None])
    return m


def cradle(angle):
    """Stretch only the outer stock; leave all three 48-sided eyes concentric."""
    if not .25<=angle<=.68:
        raise ValueError('outside rowing stroke')
    for x in (-.24,.1):
        m = bored(x,.14)
        y = m.vertices[:,1]
        y[np.isclose(y,-.16)] = -.62
        yield 'lug',m
    rot = rotation_matrix(angle,[1,0,0])
    m = bored(-.098,.196)
    z = m.vertices[:,2]
    z[np.isclose(z,-.16)] = -1.35
    z[np.isclose(z,.16)] = 3.5
    yield 'sweep',m.apply_transform(rot)
    m = block(-.23,.23,-.065,.065,3.5,4.8)
    m.vertices[m.vertices[:,2]<4,0] *= .098/.23
    yield 'blade',m.apply_transform(rot)
    yield 'pin',roundwood(.062,.54,0,-.24,0).apply_transform(AXIS)
    yield 'button',roundwood(.112,.06,0,-.3,0).apply_transform(AXIS)


def hull():
    def form(m):
        x,y,z = m.vertices.T
        t = np.maximum(0,(abs(x)-20)/10)
        z *= 1-.94*t**1.6
        y += 3*t**3
        return m
    for i in range(-30,30):
        yield 'keel',form(block(i,i+1,-.78,-.57,-.84,.84))
        for s in SIGNS:
            for j in range(12):
                h = -.57+j*.15
                m = block(i,i+1,h,h+.15,.7,.84)
                y = m.vertices[:,1]
                m.vertices[:,2] += 2.16*(1-((1.23-y)/1.8)**2)
                if s<0:
                    m.apply_scale([1,1,-1])
                yield 'gold' if j in (7,11) else 'lacquer',form(m)
            yield 'rail',form(block(i,i+1,1.23,1.43,2.93*s-.22,2.93*s+.22))
        for j in range(4):
            yield 'board',form(block(i+j/4,i+(j+1)/4,.88,1,-2.78,2.78))
    for x in range(-20,21):
        yield 'beam',block(x-.09,x+.09,.69,.88,-2.67,2.67)
        for s in SIGNS:
            for j in range(6):
                def rib(k):
                    return [x,-.57+.3*k,s*(.63+2.16*(1-(1-k/6)**2))]
                yield 'rib',timber(rib(j),rib(j+1),.075)
    for s in SIGNS:
        for i in range(12):
            def neck(j):
                return [s*(29.7+2*sin(j*pi/15)),4+j*.46,0]
            yield 'gold',timber(neck(i),neck(i+1),.31-i*.015)
            yield 'flame',timber(neck(i),np.add(neck(i),[-s*.85,1,0]),.09)
        yield 'gold',timber(neck(12),[s*33,9.1,0],.17)


def canopy(h,w,n):
    def height(z):
        return h+3.6*(1-abs(z)/w)**1.6
    for s in SIGNS:
        for j in range(16):
            a,b = sorted([s*w*j/16,s*w*(j+1)/16])
            for i in range(-n,n):
                m = block(i*.25,(i+1)*.25,0,.09,a,b)
                m.vertices[:,1] += height(m.vertices[:,2])
                yield 'gold' if j in (0,15) or abs(i+.5)>n-2 else ('jade' if j<10 else 'tile'),m
            for x in range(-n//4,n//4+1):
                yield 'rafter',timber([x,height(a)-.09,a],[x,height(b)-.09,b],.074)
        x = s*n/4
        yield 'flame',timber([x,h+3.6,0],[x+s*.68,h+5.1,0],.115)
        for t in SIGNS:
            yield 'flame',timber([x,h,t*w],[x+s*.4,h+.98,t*(w+.35)],.09)
    yield 'ridge',block(-n/4,n/4,h+3.59,h+3.79,-.12,.12)


def barge(levels,phase):
    yield from hull()
    for s in SIGNS:
        for i in range(9):
            x = s*(8+1.4*i)
            yield 'bench',block(x-.23,x+.23,1,1.37,-2.7,2.7)
            for t in SIGNS:
                for name,m in cradle(.49+.18*sin(phase+i*.41)):
                    if t<0:
                        m.apply_scale([1,1,-1])
                    yield name,m.apply_translation([x,2.05,t*2.93])
        for x in range(-5,6,2):
            z = 2*s
            yield 'vermilion',block(x-.14,x+.14,1,5.5,z-.14,z+.14)
            for j in range(6):
                y = 4.3+j*.2
                yield 'gold',block(x-.22,x+.22,y,y+.2,z-.25-j*.16,z+.25+j*.16)
            yield 'tie',block(x-.12,x+.12,5.45,5.7,-3,3)
        yield 'lintel',block(-6,6,5.3,5.55,2*s-.15,2*s+.15)
    for k in range(levels):
        for x in range(-4,5,2):
            yield "king",block(x-.09,x+.09,5.7+2.65*k,8.55+2.65*k,-.09,.09)
        yield from canopy(5+k*2.65,3.7-k*.75,28-k*4)
    top = 8.6+(levels-1)*2.65
    yield 'mast',block(-.19,.19,1,top+5,-.19,.19)
    for i in range(18):
        yield 'gold',roundwood(1.22-i*.063,.21,0,top+i*.24,0)


def members():
    yield 'water',block(-54,54,-1,0,-41,41)
    for lane in range(-2,3):
        yield from place(barge(4-abs(lane),lane),-9*abs(lane)+9,16*lane)
