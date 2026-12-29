"""Tosa washi court, speculative festival palace. Six sun walls, metres Y up."""
from math import radians, sin, cos
import numpy as np
import trimesh
from .garan import place, slope
from .kigumi import block, wedged_bent
from .nagasaki_jaodori import eye
from .sanmon import members as gate
from .woolhall import cut_stock


def stay(degrees):
    """Local +Z outboard. Withdraw dog axially before indexing the quadrant."""
    if degrees not in range(0,76,15):
        raise ValueError('between notches')
    yield 'journal',trimesh.creation.cylinder(.15,1.3,sections=120).apply_translation([0,0,.65])
    yield 'bearing',eye(1,-np.pi/2,.05,.65)
    angles = list(range(-84,7,3))
    wheel = cut_stock([.15,2.52,3],angles,[.7,1.16],
                      lambda i,j,k: i==0 or angles[j]%15 not in (12,0))
    r,a,_ = wheel.vertices.copy().T
    t = np.radians(a+degrees)
    wheel.vertices[:,0] = r*np.sin(t)
    wheel.vertices[:,1] = -r*np.cos(t)
    yield 'quadrant',wheel
    # Two facets on the dog's crown register against the notch floor.
    w,h = 2.52*sin(radians(3)),2.52*cos(radians(3))
    def shape(m):
        for p in m.vertices:
            if abs(p[1]+h)<1e-8 and abs(p[0])<.3:
                p[0] = np.sign(p[0])*w
                if not p[0]:
                    p[1] = -2.52
        return m
    b = 3.6*np.tan(radians(3))
    yield 'dog',shape(cut_stock([-b,0,b],[-3.6,-h],[0,1.45],lambda *p: True))
    yield 'stile',shape(cut_stock([-.4,-b,0,b,.4],[-8,-3.6,-h,-.85],[.05,.65],
                                  lambda i,j,k: not (j==1 and i in (1,2))))


def screen():
    yield 'spindle',block(-.26,.26,-.26,.26,-13,13)
    for s in (-1,1):
        for j in range(-13,14):
            yield 'upright',block(-.13,.13,*sorted((s*.26,s*6.55)),max(-13,j-.05),min(13,j+.05))
        for i in range(6):
            y = s*(.8+i)
            for j in range(-13,13):
                yield 'washi' if (i+j)%7 else 'indigo',block(-.18,-.13,y-.48,y+.48,j+.01,j+.99)
                for k in range(5):
                    v = y-.4+.2*k
                    yield 'bamboo',block(.13,.17,v-.03,v+.03,j,j+1)
                yield 'clamp',block(-.23,-.18,y+.41,y+.48,j,j+1)


def hall(degrees):
    turn = trimesh.transformations.rotation_matrix(radians(degrees),[0,0,1])
    for role,m in screen():
        yield role,m.apply_transform(turn).apply_translation([0,8,0])
    for s in (-1,1):
        for role,m in stay(degrees):
            if s<0:
                m.apply_transform(np.diag([1,1,-1,1]))
            yield role,m.apply_translation([0,8,13*s])
        yield 'ishi',block(-.8,.8,-.4,0,13.35*s-.8,13.35*s+.8)
    # Covered pulp workshops behind each open drying apron.
    for z in range(-12,13,4):
        yield from place(wedged_bent(4,0,0,12),13,z)
        for x in (9,17):
            yield 'ishi',block(x-.6,x+.6,-.4,0,z-.6,z+.6)
            yield 'hijiki',block(x-1.8,x+1.8,12,12.4,z-.4,z+.4)
        yield 'tie',block(7,19,12.4,12.8,z-.24,z+.24)
        for x in range(8,19):
            yield 'king',block(x-.12,x+.12,12.8,roof(x,z),z-.15,z+.15)
    for j in range(-56,56):
        z = j/4
        yield 'board',block(-7,19,-.25,0,z,z+.25)
        for x in range(7,19):
            yield slope('kawara',x,x+1,z,z+.25,roof,.21)
            if j%4==0:
                yield slope('cap',x,x+1,z,z+.13,lambda u,v:roof(u,v)+.21,.13)
        yield slope('ridge',12.7,13.3,z,z+.25,lambda u,v:roof(13,v)+.34,.56)
        yield 'renji',block(17.25,17.39,0,11.8,z,z+.09)
    for z in range(-10,11,4):
        yield 'vat',block(11,15,0,.7,z-1.4,z+1.4)
        yield 'pulp',block(11.1,14.9,.7,.97,z-1.3,z+1.3)
        for s in (-1,1):
            yield 'rim',block(13+1.95*s-.05,13+1.95*s+.05,.7,1.1,z-1.4,z+1.4)
            yield 'rim',block(11.1,14.9,.7,1.1,z+1.35*s-.05,z+1.35*s+.05)


def roof(x,z):
    return 13.1+.14*(6-abs(x-13))**2+1.6*(z/14)**6


def members():
    yield from gate()
    yield 'court',block(-60,60,-.6,0,-16,16)
    for i,x in enumerate((-45,-5,35)):
        for s in (-1,1):
            yield from place(hall(15*(2*i+(s+1)//2)),x,30*s)
