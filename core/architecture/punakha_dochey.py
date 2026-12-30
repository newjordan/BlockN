"""Dochey: interpretive Bhutanese twin festival courts around a central utse. Y up, m."""
import numpy as np
from .dzong import tower
from .petajavesi_crib import turn
from .woolhall import block, cut_stock


def tusk(draft=.12):
    """Blue pine nose shoulders against the jamb; drive the tapered key from above."""
    if not .06 <= draft <= .18:
        raise ValueError('key draft')
    yield 'jamb',cut_stock([-.4,-.18,.18,.4],[-1,-.24,.24,4],[-.38,.38],
                           lambda i,j,k:(i,j)!=(1,1))
    arm = cut_stock([-.29,-.18,-.09,.09,.18,.29],[-.4,-.24,.24,.4],[-2.2,-.38,.38,.64,1],
                    lambda i,j,k:k==0 or (j==1 and 1<=i<=3 and (i,k)!=(2,2)))
    key = block(-.09,.09,-.7,.7,.38,.64)
    for role,m in [('pine',arm),('tusk',key)]:
        _,y,z = m.vertices.T
        face = np.isclose(z,.64)
        z[face] += draft*y[face]
        yield role,m


def bay():
    for x in (-2,2):
        for role,m in tusk():
            yield role,m.apply_translation([x,0,0])
    yield 'shelf',block(-2.96,2.96,.4,.62,-2.18,-.38)
    yield 'red',block(-2.96,2.96,.62,1.28,-2,-1.76)
    for i in range(-3,4):
        x = .84*i
        yield 'red',block(x-.1,x+.1,1.28,3.58,-2.04,-1.7)
        yield 'jade',block(x-.21,x+.21,3.38,3.58,-2.13,-2.04)
        if i==3:
            break
        yield 'shadow',block(x+.1,x+.74,1.28,3.58,-1.81,-1.7)
        for j in (1,2,3):
            t = x+.21*j
            yield 'ochre',block(t-.027,t+.027,1.28,3.58,-1.9,-1.81)
        for h in (2.84,3.18):
            yield 'gold',block(x+.1,x+.74,h,h+.055,-1.98,-1.9)
        yield 'gold',block(x+.28,x+.56,.81,1.09,-2.08,-2)
    for x in (-2.72,2.72):
        yield 'red',block(x-.1,x+.1,1.28,3.58,-2,-.38)
    yield 'red',block(-3,3,3.58,4,-2.21,-.38)
    for i in range(-7,8):
        yield 'white',block(i*.4-.11,i*.4+.11,3.64,3.94,-2.3,-2.21)


def wing(a,levels):
    stock = list(bay())
    h = levels*5
    for x in range(3-a,a,6):
        for z in (-5,5):
            yield 'post',block(x-.29,x+.29,5 if z<0 and abs(x)>3 else 0,h,z-.29,z+.29)
        for n in range(levels):
            y = 5*n
            yield 'tie',block(x-.26,x+.26,y+4.36,y+4.8,-4.62,4.71)
            if n:
                for role,m in stock:
                    yield role,m.copy().apply_translation([x,y+1,-5])
            elif abs(x)>3:
                yield 'white',block(x-3,x+3,0,5,-5.38,-4.62)
            for i in range(16):
                t = x-3+i*.375
                yield 'board',block(t,t+.372,y+4.8,y+5,-4.62,5.5)
            if not n and abs(x)==3:
                yield 'lintel',block(x-3,x+3,4.1,5,-5.4,-4.62)
                continue
            yield 'rail',block(x-3,x+3,y+1,y+1.18,4.86,5.14)
            for i in range(1,12):
                t = x-3+i*.5
                yield 'red',block(t-.05,t+.05,y,y+1,4.94,5.06)
    for side in (-1,1):
        for x in range(-a,a,3):
            yield 'prop',block(x,x+.24,h,h+1.75,side*5-.12,side*5+.12)
        yield 'red',block(-a,a,h+1.75,h+2,side*5-.24,side*5+.24)
        for i in range(-2*a-3,2*a+3):
            for role,lo,hi,w in [('rafter',-.26,0,.16),('slate',0,.16,.5)]:
                m = block(i*.5,i*.5+w,lo,hi,0,8)
                m.vertices[:,1] += h+4.26-.4*m.vertices[:,2]
                yield from turn([(role,m)],0 if side==1 else 4)
    yield 'ridge',block(-a-2,a+2,h+4.42,h+4.8,-.22,.22)


def members():
    yield 'court',block(-65,65,-2.2,0,-41,41)
    yield from tower(12,12,7)
    for q in range(4):
        a,d,n = (24,54,4) if q%2 else (60,30,3)
        for role,m in turn(wing(a,n),2*q):
            yield role,m.apply_translation([(0,d,0,-d)[q],0,(-d,0,d,0)[q]])
    for s in (-1,1):
        for i in range(25):
            z = s*(12.22+i*.44)
            yield 'tread',block(5,8,0,5-.2*i,z-.22,z+.22)
        for x in (-4,4):
            yield 'post',block(x-.22,x+.22,0,4.6,s*18-.22,s*18+.22)
            yield 'tie',block(x-.25,x+.25,4.6,4.8,s*18-6,s*18+6)
        for i in range(48):
            z = s*18-6+i*.25
            yield 'board',block(-5,5,4.8,5,z,z+.25)
