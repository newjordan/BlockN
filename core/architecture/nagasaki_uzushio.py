"""Uzushio: imagined revolving Kunchi amphitheatre, metres Y up."""
from math import pi, sin, cos, tau
import numpy as np
from .gojunoto import members as tower
from .nagasaki_kunchi import point, panel, turn
from .nagasaki_ja import globe
from .bonsho import rod
from .woolhall import cut_stock, block

STATIONS = [18*j+k for j in range(3) for k in range(14)]


def lift(i,t):
    return 5+np.sin(i*tau/9-t*pi/2)


def socket(w=.08):
    """Reduced square head, housed transom and removable transverse lock."""
    xs = [-.2,-.13,-w,w,.13,.2]
    zs = [-.2,-.13,.13,.2]
    yield 'staff',cut_stock(xs,[-6.5,0,.52,.68,.81],zs,lambda i,j,k:
                            j==0 or (0<i<4 and k==1 and (i,j)!=(2,2)))
    yield 'socket',cut_stock([-.98,-.13,.13,.98],[0,.52],[-.32,-.13,.13,.32],
                             lambda i,j,k:(i,k)!=(1,1))
    yield 'lock',block(-w,w,.52,.68,-.49,.49)


def link(i):
    yield from socket()
    if i%18==13:
        yield 'sea',globe(0,1.18,0,1.45,1.24,1.47)
        for s in (-1,1):
            yield 'fire',globe(1.45,1+s*.49,0,1.28,.31,1.12)
            yield 'gold',rod((0,2,s*.66),(-1.45,3.55,s*1.34),.15)
            yield 'ivory',globe(.59,1.82,s*1.19,.52,.49,.38)
            yield 'ink',globe(.77,1.85,s*1.46,.22,.24,.19)
            yield 'gold',rod((2,1.55,s*.83),(.1,.9,s*3),.06)
            for k in range(6):
                yield 'ivory',rod((1+.23*k,1.28,s*.71),(1+.23*k,1,s*.71),.073)
        return
    for j in range(7):
        x = (j-3)*.38
        r = 1.26-.036*(j-3)**2
        if j in (1,5):
            yield 'rib',rod((x,.52,0),(x,1.05,0),.09)
        yield 'sea',globe(x,1.05,0,.25,r,r)
        for k in range(16):
            a = tau*(k+.5*(j%2))/16
            role = ('gold','jade','jade','sea','fire')[(j+k+i)%5]
            yield role,block(-.17,.17,r-.04,r+.08,-.18*r,.18*r).apply_transform(turn(a,0)).apply_translation([x,1.05,0])
        yield 'fire',rod((x,1+r,0),(x-.45,1.78+r,0),.091)


def carousel():
    for j in range(216):
        yield 'race',panel(j*tau/216,(j+1)*tau/216,23,29,-2.9,-2.9,.25)
    for i in STATIONS:
        a = i*tau/54
        for s in (-1,1):
            yield 'frame',block(-.32,.32,-2.65,1,26+s*.51-.09,26+s*.51+.09).apply_transform(turn(a))
        yield 'guide',cut_stock([-.6,-.21,.21,.6],[1,2],[25.4,25.79,26.21,26.6],
                                lambda j,k,l:(j,l)!=(1,1)).apply_transform(turn(a))
    for i in STATIONS:
        for role,m in link(i):
            yield role,m.apply_transform(turn(i*tau/54)).apply_translation(point(i*tau/54,26,0))


def gallery():
    step = tau/48
    for i in range(-17,18):
        a = step*i
        for r in (33,38,43):
            yield 'ishi',rod(point(a,r,0),point(a,r,.6),.67)
            yield 'red',rod(point(a,r,.6),point(a,r,12),.39)
            for j in range(3):
                h = 12+.36*j
                yield 'gold' if j==1 else 'nuki',rod(point(a,r-1-j*.48,h),point(a,r+1+j*.48,h),.24)
            if i<17:
                yield 'keta',rod(point(a,r,13),point(a+step,r,13),.29)
        yield 'tie',rod(point(a,31,13.4),point(a,45,13.4),.28)
        yield 'strut',rod(point(a,38,13.4),point(a,38,16.6),.28)
        for j in range(12):
            r,h = 32+j,1+j*.64
            yield 'joist',rod(point(a,r,h-.2),point(a,r+1,h-.2),.2)
            if j not in (1,6,11):
                yield 'prop',rod(point(a,r+.5,0),point(a,r+.5,h-.38),.14)
            if i<17:
                yield 'tread',panel(a,a+step,r,r+1,h,h,.2)
                yield 'seat',panel(a,a+step,r+.64,r+1,h+.2,h+.2,.37)
        if i==17:
            continue
        for k in range(8):
            b,c = a+k*step/8,a+(k+1)*step/8
            for s in (-1,1):
                def eave(j):
                    return point(b,38+s*(8-j),13.55+3*(j/8)**2)
                for j in range(8):
                    p,q = eave(j),eave(j+1)
                    yield 'taruki',rod(p,q,.09)
                    yield 'kawara',panel(b,c,38+s*(8-j),38+s*(7-j),p[1]+.09,q[1]+.09,.14)
                if k%2==0:
                    yield 'lamp',rod(eave(0)-[0,1.45,0],eave(0),.29)
            yield 'ridge',rod(point(b,38,16.84),point(c,38,16.84),.22)


def members():
    yield from tower()
    yield from gallery()
    for j in range(144):
        for r,R in ((.1,22.9),(29.1,46)):
            yield 'court',panel(j*tau/144,(j+1)*tau/144,r,R,-3,-3,3)
    yield from carousel()
