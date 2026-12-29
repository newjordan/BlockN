"""Nagoya-inspired staggered shoin wings; speculative dimensions, metres Y up."""
import numpy as np
from .kigumi import block, sori, mitesaki
from .woolhall import cut_stock


def jamb(left=True,right=True):
    # Leave a 100 mm web between opposed blind sockets.
    return cut_stock([-.2,-.05,.05,.2],[.4,.86,1,5,5.14,6],[-.2,-.1,.1,.2],
        lambda i,j,k: not (k==1 and j in (1,3) and (i==0 and left or i==2 and right)))


def rail(upper):
    m = cut_stock([-2.95,-2.8,2.8,2.95],[.8,.86,1,1.04,1.1],
                  [-.18,-.14,-.1,-.04,.04,.1,.14,.18],
                  lambda i,j,k: (j!=3 or k not in (1,2,4,5)) if i==1 else j==1 and 2<=k<=4)
    if upper:
        m.apply_transform([[1,0,0,0],[0,-1,0,6],[0,0,1,0],[0,0,0,1]])
    return m


def leaf():
    yield 'shoe',block(-1.42,1.42,1.04,1.14,-.045,.045)
    yield 'guide',block(-1.42,1.42,4.86,4.95,-.045,.045)
    for s in (-1,1):
        yield 'lacquer',block(1.37*s-.05,1.37*s+.05,1.14,4.86,-.05,.05)
    yield 'foil',block(-1.32,1.32,1.14,4.86,-.034,.034)
    # Relief pine and rising sun on kinpaku ground.
    for j in range(9):
        r = np.sqrt(.45**2-((j-4)*.1)**2)
        yield 'sun',block(.68-r,.68+r,3.74+j*.1,3.84+j*.1,-.04,-.034)
    for j in range(6):
        x = -.7+.11*j
        y = 1.14+.5*j
        yield 'ink',block(x-.12,x+.12,y,y+.5,-.041,-.034)
        w = .75-.06*j
        a = x+.23*(-1)**j
        yield 'pine',block(max(-1.31,a-w),a+w,y+.34,y+.5,-.048,-.041)


def bay(opening=0):
    if not 0<=opening<=1:
        raise ValueError('travel stop')
    yield 'shikii',rail(False)
    yield 'kamoi',rail(True)
    for x,z in ((-1.38+2.76*opening,-.09),(1.38,.09)):
        for role,m in leaf():
            yield role,m.apply_translation([x,0,z])


def ceiling():
    # Swept quarter-circle cove, mitred along the four diagonals.
    for side in range(4):
        for j in range(8):
            m = block(-1,1,0,.07,0,1)
            v = m.vertices
            a = (j+v[:,2])*np.pi/16
            d = 2+.8*np.cos(a)
            v[:,0] *= d
            v[:,1] += 5.6+.8*np.sin(a)
            v[:,2] = -d
            for _ in range(side):
                v[:,[0,2]] = v[:,[2,0]]*[-1,1]
            yield 'cove' if j%4 else 'gilt',m
    for i in range(-2,3):
        yield 'rib',block(i-.05,i+.05,6.24,6.4,-2.05,2.05)
        for j in range(-2,2):
            yield 'rib',block(j+.05,j+.95,6.24,6.4,i-.05,i+.05)
            if i<2:
                yield 'azure',block(i,i+1,6.4,6.49,j,j+1)
                yield 'gilt',block(i+.33,i+.67,6.34,6.4,j+.33,j+.67)


def wing(rank):
    for z in range(-9,10,6):
        for x in range(-12,13,6):
            yield 'ishi',block(x-.38,x+.38,0,.4,z-.38,z+.38)
            yield 'jamb',jamb(x>-12,x<12).apply_translation([x,0,z])
            yield 'tie',block(x-.2,x+.2,6,6.53,z-.2,z+.2)
            if abs(z)==9:
                yield from mitesaki(x,6.53,z,z//9)
        for x in range(-9,10,6):
            for role,m in bay():
                yield role,m.apply_translation([x,0,z])
            yield 'transom',block(x-2.8,x+2.8,5.2,5.6,z-.1,z+.1)
            yield 'tie',block(x-2.8,x+2.8,5.6,6.53,z-.2,z+.2)
            if z<9:
                for role,m in ceiling():
                    yield role,m.apply_translation([x,0,z+3])
                for i in range(3):
                    for j in range(6):
                        a,b = x-3+2*i,z+j
                        yield 'mat',block(a,a+1.99,.55,.8,b+.025,b+.975)
                        yield 'border',block(a,a+2,.55,.8,b,b+.025)
    for x in range(-12,13,6):
        for z in (-6,0,6):
            yield 'tie',block(x-.2,x+.2,5.6,6.53,z-2.8,z+2.8)
    # Longitudinal spine over the two inner screen walls carries ridge stools.
    for z in (-3,3):
        yield 'beam',block(-12.2,12.2,6.53,7,z-.21,z+.21)
    for x in (-3,0,3):
        yield 'beam',block(x-.2,x+.2,7,7.44,-3.4,3.4)
        yield 'stool',block(x-.17,x+.17,7.44,13.65+rank,-.1,.1)
    for s in (-1,1):
        z = s*10.8
        yield 'plate',block(-13,13,8.33,8.62,z-.2,z+.2)
    yield from sori(14,11,10.9,5+rank,8.65,10)
    yield 'ridge',block(-3.5,3.5,13.65+rank,14.3+rank,-.23,.23)


def members():
    for i in range(-2,3):
        for role,m in wing(2-abs(i)):
            yield role,m.apply_translation([30*i,0,8*i])
        if i<2:
            for j in range(12):
                z = 8*i+1+j*.5
                yield 'board',block(30*i+12,30*i+18,.55,.8,z,z+.498)
