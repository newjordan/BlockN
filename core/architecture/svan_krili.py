"""Svan Krili — speculative chestnut polyphony court in a snowy Georgian pass."""
from math import pi
import numpy as np
from .garan import place
from .woolhall import cut_stock, block, brace


def crib(w=.14):
    """Both ends of each log hooked across a three-level saddle. Rotate alternate beds."""
    if not .08 <= w <= .22:
        raise ValueError('hook half-width')
    cross = [-.36,-w,w,.36]
    run = [-7]+[s+d for s in (-6,6) for d in cross]+[7]
    y = [0,.2,.4,.6,.8]
    for s in (-6,6):
        side = [s+d for d in cross]
        def lower(i,j,k):
            return i in (0,4,8) or j < 1+(i in (2,6))+(k==1)
        def upper(i,j,k):
            return k in (0,4,8) or j >= 1+(k in (2,6))+(i==1)
        yield 'hook',cut_stock(run,y,side,lower)
        yield 'return',cut_stock(side,y,run,upper)


def mantle(h):
    # Homothetic shingle courses: all four hips share their end lines.
    for j in range(17):
        a = 9-j*.5
        for i in range(-18,18):
            m = block(i/18,(i+1)/18,0,.22,-a,.5-a)
            v = m.vertices
            v[:,0] *= -v[:,2]
            v[:,1] += h+(9+v[:,2])*.78
            yield ('kawara','frost','snow','snow','snow')[min(j,4)],m


def balcony():
    for i in range(-3,4):
        x = 2*i
        if i != 3:
            yield 'post',block(x-.23,x+.23,2.4,4.6,-6.23,-5.77)
        yield 'arm',block(x-.23,x+.23,4.6,5,-8.4,-6.23 if i==3 else -5.5)
        if i < 3:
            yield "lintel",block(x+.23,x+1.77,4.38,4.6,-6.16,-5.84)
        for s in (-1,1):
            if abs(i)==3 and i*s>0:
                continue
            yield 'knee',brace(x+s*.33,3.6,-6,s*.65,.78)
    for j in range(4):
        a = 6.36+.41*j
        m = block(-1,1,0,.18,-a-.41,-a)
        m.vertices[:,0] *= -m.vertices[:,2]
        yield 'board',m
    yield 'rail',block(-7.72,7.72,1.26,1.44,-7.82,-7.62)
    for i in range(-15,16):
        x = i*.5
        yield 'spoke',block(x-.065,x+.065,.18,1.26,-7.8,-7.64)
    for x in (-4,4):
        yield 'iron',block(x-.11,x+.11,1.44,2.08,-7.83,-7.61)
        for i,d in enumerate((.34,.25,.16,.08)):
            y = 2.08+i*.23
            yield ('iron','flame','gold','flame')[i],block(x-d,x+d,y,y+.23,-7.72-d,-7.72+d)


def tower(n):
    bed = list(crib())
    yield 'ishi',block(-8,8,-1,0,-8,8)
    for level in range(n):
        h = level*5
        for j in range(3):
            turn = (level+j)%2
            for role,m in bed:
                yield from place([(role,m.copy().apply_translation([0,h+.8*j,0]))],0,0,turn)
        for t in range(4):
            for role,m in place(balcony(),0,0,t):
                yield role,m.apply_translation([0,h,0])
        for x in range(-4,5,2):
            yield 'tie',block(x-.23,x+.23,h+4.6,h+5,-5.5,5.5)
        for i in range(-11,11):
            yield 'deck',block(i/2,(i+1)/2,h,h+.18,-5.64,5.64)
    h = 5*n
    for t in range(4):
        cap = block(-7,7,h,h+1.18,-7.15,-6.85)
        yield from place([('cap',cap)],0,0,t)
        yield from place(mantle(h),0,0,t)
        for i in range(-8,9):
            m = block(i-.11,i+.11,-.38,0,-9,-.5)
            v = m.vertices
            v[:,0] *= -v[:,2]/9
            v[:,1] += h+(9+v[:,2])*.78
            yield from place([('rib',m)],0,0,t)
    yield 'gold',block(-.5,.5,h+6.63,h+7.5,-.5,.5)


def members():
    yield 'frost',block(-52,52,-2,-1,-34,36)
    for i in range(-2,3):
        yield from place(tower(9-2*abs(i)),20*i,24)
    for s in (-1,1):
        for i in range(2):
            yield from place(tower(5-i),40*s,4-20*i)
    # Concentric choir risers, open towards the approach.
    yield 'ishi',block(-7,7,-1,1,-9,5)
    for j in range(12):
        r = 12+j*1.4
        for i in range(-32,32):
            m = block(-.5,.5,-1,.45*j,-.57,.57)
            v = m.vertices
            angle = (i+.5+v[:,0])*pi/40
            radius = r+v[:,2]
            v[:,0],v[:,2] = np.sin(angle)*radius,np.cos(angle)*radius-11
            yield 'seat' if j%2 else 'board',m
