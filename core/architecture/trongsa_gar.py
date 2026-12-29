"""Trongsa Gar — speculative Bhutanese festival court. Local +Z faces dancers."""
import numpy as np
from math import pi, sin, cos
from .woolhall import block, cut_stock


def corbel(flare=.09):
    """Slide successive arms across X; alternating dovetails resist lift."""
    for n,role in enumerate(('root','elbow','nose')):
        h = .5*n
        zs = [-2,.35,.85,1.35,1.85,2+1.25*n]
        m = cut_stock([-.36,.36],[h,h+.2,h+.5,h+.7],zs,
                      lambda i,j,k: (j!=0 or not n or k!=2*n-1) and
                      (j!=2 or n<2 and k==2*n+1))
        _,y,z = m.vertices.T
        for t in (0,1):
            a = .35+t
            for s,b in ((-1,a),(1,a+.5)):
                z[(abs(y-(.7+.5*t))<1e-7)&(abs(z-b)<1e-7)] += s*flare
        yield role,m


def roof(w,d,h):
    # Continuous flared eaves; shingle ends follow the same grid across bays.
    for x in range(2-w,w-1,2) if w==10 else range(-4,5,2):
        for s in (-1,1):
            for j,k in zip((0,d-2),(d-2,d)):
                a,b = sorted((s*j,s*k))
                m = block(x-.13,x+.13,h-.28,h,a-3,b-3)
                z = abs(m.vertices[:,2]+3)
                m.vertices[:,1] += .46*(d-z)+.25*np.maximum(0,z-d+2)
                yield 'rafter',m
            r = d-6 if d>5 else 2
            m = block(x-.13,x+.13,h,h+1,-3+s*r-.15,-3+s*r+.15)
            top = m.vertices[:,1]>h+.5
            m.vertices[top,1] = h+.46*(d-abs(m.vertices[top,2]+3))-.28
            yield 'pine',m
    for s in (-1,1):
        for i in range(-2*w,2*w):
            for j in range(d):
                a,b = sorted((s*j,s*(j+1)))
                m = block(i/2,(i+1)/2,h,h+.16,a-3,b-3)
                x,y,z = m.vertices.T
                y += .46*(d-abs(z+3))+.12*np.maximum(0,abs(x)-w+2)+max(0,j-d+2)*.25
                # Raise outer edge relative to inner edge on the eave courses.
                y += .25*(abs(z+3)-j) if j>=d-2 else 0
                yield ('copper' if not j else 'jade' if (i+j)%5 else 'sea'),m
    yield 'gold',block(-w,w,h+.46*d+.16,h+.46*d+.5,-3.2,-2.8)


def tower(levels):
    yield 'plaster',block(-9,9,0,4,-7,0)
    stock = list(corbel())
    for n in range(levels):
        h = 4+6*n
        for x in range(-8,9,2):
            for r,m in stock:
                yield r,m.copy().apply_translation([x,h,0])
            yield 'pine',block(x-.32,x+.32,h+1.5,h+6,-1.5,-.5)
            yield 'red',block(x-.18,x+.18,h+1.8,h+5.8,3.8,4.16)
            for k in range(3):
                a = .26+.18*k
                yield ('gold','blue','red')[k],block(x-a,x+a,h+5.2+.2*k,h+5.4+.2*k,3.6,4.36)
        yield 'plaster',block(-9,9,h,h+1.5,-7,-2)
        yield 'plaster',block(-9,9,h+1.8,h+6,-7,-6.5)
        yield 'board',block(-9,9,h+1.5,h+1.8,-7,4.5)
        yield 'red',block(-9,9,h+5.8,h+6,3.55,4.4)
        for s in (-1,1):
            yield 'plaster',block(8.75*s-.25,8.75*s+.25,h+1.8,h+6,-6.5,0)
        for i in range(-8,8):
            yield 'blue',block(i,i+1,h+1.8,h+2.55,4.17,4.27)
            for j in range(5):
                x = i+.1+.2*j
                yield ('gold' if j==2 else 'red'),block(x-.05,x+.05,h+1.85,h+2.98,4.27,4.37)
                yield 'sill',block(x-.04,x+.04,h+2,h+5.7,-.46,-.34)
        for y in (2,3,4.8,5.7):
            yield 'red',block(-8,8,h+y-.08,h+y+.08,-.34,-.2)
        yield 'gold',block(-8,8,h+2.98,h+3.1,4.17,4.4)
    h = 4+levels*6
    yield 'red',block(-9,9,h,h+.7,-7,4.4)
    yield from roof(10,9,h+.7)
    if levels>=5:
        yield 'plaster',block(-5,5,h+5.34,h+8,-6,0)
        yield 'red',block(-5,5,h+8,h+9,-6,0)
        yield from roof(7,5,h+9)
        for x in (-5,0,5):
            yield 'gold',block(x-.17,x+.17,h+11.8,h+14,-3.17,-2.83)


def place(stream,x,z,a):
    for r,m in stream:
        u,_,v = m.vertices.T
        u[:],v[:] = x+cos(a)*u+sin(a)*v,z+cos(a)*v-sin(a)*u
        yield r,m


def mask(i):
    m = block(-1,1,0,1.9,-1,1)
    x,y,z = m.vertices.T
    x *= 1-.36*y
    z *= 1-.36*y
    yield ['red','blue','gold'][i%3],m
    yield 'jade',block(-1.65,1.65,1.55,1.9,-.24,.24)
    yield 'red',block(-.55,.55,1.9,2.95,-.4,.4)
    for s in (-1,1):
        yield 'plaster',block(.26*s-.18,.26*s+.18,2.44,2.73,.4,.49)
        yield 'sill',block(.26*s-.08,.26*s+.08,2.49,2.67,.49,.57)
    for k in range(-2,3):
        yield 'gold',block(.21*k-.08,.21*k+.08,2.95,3.45-.14*abs(k),-.18,.18)


def members():
    yield 'ishi',block(-51,51,-1,0,-10,50)
    for i in range(-2,3):
        yield from place(tower(7-2*abs(i)),20*i,0,0)
    for s in (-1,1):
        for n in range(2):
            yield from place(tower(3-n),42*s,18+20*n,-s*pi/2)
    for i in range(20):
        a = pi*i/10
        yield from place(mask(i),15*sin(a),26+15*cos(a),a+pi)
