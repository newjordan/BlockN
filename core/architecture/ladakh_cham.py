"""Cham — imagined Ladakhi winter dance court. Local +Z runs uphill; Y up."""
from itertools import product
import numpy as np
from .woolhall import block, cut_stock


ARMS = ('lotus','cloud','wing')


def capital(d=.08):
    """One long post tongue threads three stepped leaves; drift the last across Z."""
    if not .05 <= d <= .11:
        raise ValueError('drift half width')
    z = [-.38,-.18,.18,.38]
    x = [-.38,-.21,-d,d,.21,.38]
    y = [0,3.8,4.2,4.6,4.8-d,4.8+d,5]
    yield 'poplar',cut_stock(x,y,z,lambda i,j,k: not j or (
        1<=i<=3 and k==1 and not (j==4 and i==2)))
    for n,role in enumerate(ARMS):
        a = .54+.42*n
        grid = [-a-.34,-a-.17,-a,*x[1:-1],a,a+.17,a+.34]
        h = y[n+1]
        levels = [h,h+.1,h+.2,h+.4] if n<2 else y[3:]
        yield role,cut_stock(grid,levels,z,lambda i,j,k:
            abs(i-4)<=2+j and not (3<=i<=5 and k==1 or n==2 and i==4 and j==1))
    yield 'drift',block(-d,d,4.8-d,4.8+d,-.58,.58)


def gallery(bays,shrine=False):
    w = bays*2
    stack = list(capital())
    for z in (0,7):
        for x in range(2-w,w,4):
            for role,m in stack:
                yield role,m.copy().apply_translation([x,0,z])
            for s,n in product((-1,1),range(3)):
                a = x+s*(.54+.34*n)
                yield 'gilt',block(a-.11,a+.11,4.77,4.96,z-.41,z-.38)
        yield 'plate',block(-w,w,5,5.4,z-.4,z+.4)
    for i in range(8*w):
        x = -w+.25*i
        yield 'joist',block(x,x+.19,5.4,5.69,-1,9)
        yield 'snow',block(x,x+.25,5.69,6,-1,9)
        yield 'gilt' if i%4==0 else 'red',block(x,x+.25,5.69,5.88,-1.07,-1)
    yield 'plaster',block(-w,w,0,5.4,8,9)
    for s in (-1,1):
        yield 'plaster',block(s*(w-.2)-.2,s*(w-.2)+.2,0,5.4,.48,6.6)
    for x in range(4-w,w,4):
        if not x:
            continue
        for i in range(10):
            a = x-1.5+i*.32
            yield 'baluster',block(a,a+.09,0,1.1,-.08,.08)
        yield 'rail',block(x-1.62,x+1.62,1.1,1.27,-.14,.14)
        for j in range(4):
            z = 1.2+j*1.35
            yield 'bench',block(x-1.5,x+1.5,0,.36,z,z+.85)
            yield 'red',block(x-1.5,x+1.5,.36,.45,z,z+.85)
    if shrine:
        for s in (-1,1):
            yield 'gilt',block(s*3-.13,s*3+.13,6,9,.14,.4)
            for j in range(1,7):
                yield 'gilt',block(s*3-.48+.05*j,s*3+.48-.05*j,6+j*.34,6.22+j*.34,-.22,.14)


def bank(count,bays,central):
    for j in range(count):
        n = bays-2*j
        w = 2*n
        if j:
            yield 'red' if central and j>=5 else 'plaster',block(-w,w,0,6*j,9*j,9*j+9)
        for role,m in gallery(n,central and j==count-1):
            yield role,m.apply_translation([0,6*j,9*j])
        if j==count-1:
            yield 'red',block(-w,w,6*count,6*count+.6,-1+9*j,-.52+9*j)
            for i in range(2*w):
                yield 'gilt',block(i-w,i-w+.28,6*count+.6,6*count+.9,9*j-.94,9*j-.62)


def members():
    yield 'ice',block(-80,80,-1,0,-35,101)
    for r,m in bank(8,18,True):
        yield r,m.apply_translation([0,0,26])
    for s in (-1,1):
        rot = np.array([[0,0,s,31*s],[0,1,0,0],[-s,0,0,0],[0,0,0,1]])
        for role,m in bank(5,12,False):
            yield role,m.apply_transform(rot)
        for i,j in product(range(10),range(2)):
            a = 12+i*1.75
            yield 'tier',block(*sorted((s*a,s*(a+1.75))),0,.48*(i+1),-21+j*22,j*22)
            for k in range(21):
                z = -21+j*22+k
                yield 'bench',block(*sorted((s*(a+.8),s*(a+1.6))),.48*(i+1),.48*(i+1)+.28,z,z+.96)
            for k in range(3):
                yield 'tread',block(*sorted((s*(a+k*1.75/3),s*(a+(k+1)*1.75/3))),0,
                                    .48*i+.16*(k+1),-22+j*22,-21+j*22)
    for j in range(5):
        yield 'tread',block(-10+.45*j,10-.45*j,.18*j,.18*(j+1),-10+.45*j,10-.45*j)
    for i,j in product(range(40),repeat=2):
        x,z = (i-20)*.41,(j-20)*.41
        yield 'red' if int(np.hypot(x+.205,z+.205)) in (3,7) else 'board',block(x,x+.41,.9,1,z,z+.41)
