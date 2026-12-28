"""Aveiro-inspired maritime guild cathedral. Invented ship-frame nave, metres Y up."""
from math import cos, sin, pi
import numpy as np
import trimesh
from .garan import place
from .kigumi import solid, block, _U, _V, _W
from .stave import _round_stock as rod


def eye(z, width, bore):
    """Square oak billet with a regular 16-sided through bore."""
    m = trimesh.creation.annulus(bore,.5,height=width,sections=16)
    v = m.vertices
    outer = np.linalg.norm(v[:,:2],axis=1)>.4
    v[outer,:2] *= .5/np.abs(v[outer,:2]).max(axis=1)[:,None]
    return m.apply_translation([0,0,z])


def davit(angle):
    if not 0 <= angle <= pi/3:
        raise ValueError('out of working arc')
    c,s = cos(angle),sin(angle)
    for side in (-1,1):
        z = side*.55
        yield 'jaw',eye(z,.4,.16)
        yield 'leg',block(-.5,.5,-5,-.5,z-.2,z+.2)
        yield 'stop',rod((0,0,.75*side),(0,0,.88*side),.26)
    yield 'pin',rod((0,0,-.75),(0,0,.75),.16)
    rotation = trimesh.transformations.rotation_matrix(angle,[0,0,1])
    yield 'hub',eye(0,.66,.18).apply_transform(rotation)
    yield 'boom',block(.5,9,-.32,.32,-.33,.33).apply_transform(rotation)
    yield 'stay',rod((-2,5,0),(8*c-.32*s,8*s+.32*c,0),.062)
    x,y = 8.7*c+.32*s,8.7*s-.32*c
    yield 'fall',rod((x,y,0),(x,-3,0),.045)
    yield 'weight',block(x-.24,x+.24,-3.65,-3,-.24,.24)


def vault(i,z,d,offset,t,step=1):
    # Concentric strips meet on radial planes, including the crown seam.
    a = (i+step*_U)*pi/48
    r = 12+offset+t*_V
    return solid(np.column_stack((r*np.sin(a),15+1.5*r*np.cos(a),z+d*_W)))


def aisle(x,w,z,d,y,t):
    u,v = x+w*_U,z+d*_W
    h = y-.48*(u-12)+.75*np.abs((v+2)%4-2)
    return solid(np.column_stack((u,h+t*_V,v)))


def flank():
    for j in range(-8,9):
        z = 4*j
        yield 'mast',block(11.7,12.5,0,15,z-.33,z+.33)
        post = block(21.7,22.3,0,1,z-.16,z+.16)
        post.vertices[:,1] = _V*(14.2-.48*(9.7+.6*_U))
        yield 'post',post
        for dz in (-.16,0):
            yield 'truss',aisle(12.5,12,z+dz,.16,14.2,.8)
        yield 'brace',rod((12.5,8,z),(19.5,10.6,z),.24)
        if j%2==0:
            for role,m in davit((32+15*cos(j*pi/4))*pi/180):
                yield role,m.apply_translation([24,5,z])
    for j in range(-16,16):
        z = j*2
        yield 'fold',aisle(12.5,12,z,2,15,.16)
        for k in range(10):
            for l in range(4):
                yield 'copper',aisle(12.5+k*1.2,1.2,z+l*.5,.5,15.16,.09)
    for j in range(-8,8):
        for k in range(16):
            z = j*4+(k+.5)/4
            h = 15+1.5*cos((k-7.5)*pi/16)
            yield 'gold' if k%3==0 else 'blue',block(12.31,12.49,14.9,h,z-.125,z+.125)


def members():
    yield 'lagoon',block(-39,39,-2.1,-2,-42,42)
    for j in range(-8,9):
        z = 4*j
        for x in range(-24,25,4):
            yield 'pile',rod((x,-3,z),(x,-.9,z),.42)
        yield 'sleeper',block(-25,25,-.9,-.25,z-.42,z+.42)
        for i in range(-24,24):
            yield 'rib',vault(i,z-.33,.66,0,.6)
    for i in range(-50,50):
        yield 'board',block(i*.5,i*.5+.499,-.25,0,-33,33)
    for i in range(-24,24):
        yield 'stringer',vault(i,-33,66,.6,.18)
        for j in range(-100,100):
            for k in range(2):
                yield 'kawara',vault(i+k*.5,j*.33,.33,.78,.09,.5)
    for turn in (0,2):
        yield from place(flank(),0,0,turn)
    for s in (-1,1):
        z = 32*s
        yield 'lintel',block(-11.7,11.7,14.2,15,z-.3,z+.3)
        for j in range(-23,24):
            x = j*.5
            h = 15+18*np.sqrt(1-((abs(x)+.25)/12)**2)
            yield 'fan',block(x-.045,x+.045,15,h,z-.13,z+.13)
            if abs(j)>9:
                for k in range(14):
                    yield 'blue' if (j+k)%5<2 else 'ivory',block(x-.25,x+.25,k,k+1,z-.1,z+.1)
        for i in range(32):
            a = i*pi/16
            yield 'gold',rod((0,22,z+s*.24),(6*cos(a),22+6*sin(a),z+s*.24),.09)
        yield 'rose',trimesh.creation.annulus(5.95,6.45,height=.32,sections=64).apply_translation([0,22,z+s*.25])
