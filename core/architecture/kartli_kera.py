"""Kartli Kera — speculative Georgian hillside congress of five hearth halls.
Square gvirgvini courses shrink by half a beam; opposing oak slips lock each lap.
"""
from itertools import product
import numpy as np
from .woolhall import cut_stock, block


HALLS = [(0,4,0,14,13)] + [(x,h,z,9,8) for x in (-26,26) for h,z in ((0,-22),(8,22))]
SWAP = np.eye(4)[[2,1,0,3]]


def course(r, draft=.09):
    """One whole crib. Headless keys finish flush so the next course bears flat."""
    if not 0 < draft < .19 or r < 2:
        raise ValueError('key taper or crown radius')
    end = [r-.6,r-.2,r+.2,r+.6,r+.9]
    length = [-x for x in reversed(end)]+end
    width = [-.6,-.2,0,.2,.6]
    for upper in (False,True):
        m = cut_stock(length,[0,.4,.8],width,lambda i,j,k:
                      (i in (0,4,8) or j==upper) and not (i in (2,6) and k in (1,2)))
        if upper:
            m.apply_transform(SWAP)
        for s in (-1,1):
            yield ('cap' if upper else 'bed'),m.copy().apply_translation([s*r,0,0] if upper else [0,0,s*r])
    for x,z in product((-r,r),repeat=2):
        for s in (-1,1):
            key = cut_stock(sorted([0,s*.2]),[0,.4,.8],[-.2,.2],lambda *p: True)
            u,v,_ = key.vertices.T
            u[u==0] = draft*(v[u==0]/.4-1)
            yield ('slip' if s<0 else 'drift'),key.apply_translation([x,0,z])


def sides(parts):
    for role,m in parts:
        for k in range(4):
            yield role,m.copy().apply_transform(np.linalg.matrix_power(TURN,k))


TURN = np.array([[0,0,-1,0],[0,1,0,0],[1,0,0,0],[0,0,0,1]])


def skin(r):
    # Mitre both hips by interpolating each shingle's width along its fall.
    backing = block(.6-r,r-.6,0,.8,r+.6,r+1.55)
    x,y,z = backing.vertices.T
    z[z>r+.7] -= .75*y[z>r+.7]
    yield "oak",backing
    n = round(6*r)
    for i in range(n):
        m = block(i/n,(i+1)/n,0,.8,0,.12)
        x,y,z = m.vertices.T
        z += r+1.55-.75*y
        x[:] = (2*x-1)*z
        yield ('slate','lichen','slate','blue','blue')[(i*i+i//3)%5],m


def arcade(r,h):
    for i in range(-3,4):
        x = i*r/4
        yield 'ishi',block(x-.79,x+.79,0,.5,r-.79,r+.79)
        yield 'oak',block(x-.46,x+.46,.5,h-1,r-.46,r+.46)
        for j in range(5):
            a = .52+.14*j
            yield ('amber','coal')[j%2],block(x-a,x+a,h-1+j*.2,h-.8+j*.2,r-.6,r+.6)
        for j in range(24):
            a = .04+.057*(5.5-abs(j%12-5.5))
            y = 1+j*.2
            for s in (-1,1):
                yield ('amber','rust')[j//6%2],block(x-a,x+a,y,y+.2,r+s*.51-.05,r+s*.51+.05)
    for i in range(4):
        x = r*(i-1.5)/2
        yield 'seat',block(x-r/4,x+r/4,0,.55,r-2.5,r-1.5)
    for j in range(6):
        yield 'hearth',block(j*.6-1.8,j*.6-1.2,0,.44,1.8,2.4)


def hall(radius,h):
    yield from sides(arcade(radius,h))
    for x,z in product((-radius,radius),repeat=2):
        yield 'oak',block(x-.6,x+.6,0,h,z-.6,z+.6)
    for j in range(2*radius):
        r = radius-.6*j
        if r<2:
            break
        for role,m in course(r):
            yield role,m.apply_translation([0,h+.8*j,0])
        for role,m in sides(skin(r)):
            yield role,m.apply_translation([0,h+.8*j,0])


def members():
    yield 'earth',block(-40,40,-2,0,-36,36)
    yield 'earth',block(-40,40,0,4,-11,36)
    yield 'earth',block(-16,16,0,4,-16,-11)
    yield 'earth',block(-16,16,4,8,17,36)
    for x in (-40,16):
        yield 'earth',block(x,x+24,4,8,11,36)
    for x,h,z,r,height in HALLS:
        for role,m in hall(r,height):
            yield role,m.apply_translation([x,h,z])
    for x,z,h in [(0,-16,0),(-26,11,4),(26,11,4)]:
        for j in range(20):
            for k in range(12):
                a = x-3+.5*k
                yield 'stair',block(a,a+.5,h,h+.2*(j+1),z-8+.4*j,z-7.6+.4*j)
