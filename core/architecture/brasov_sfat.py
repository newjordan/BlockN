"""Brașov Sfat — imagined Carpathian council house, not a reconstruction.
Y up; the three hammer stages climb in five metre increments on each bank.
"""
from .woolhall import block, cut_stock

BENTS = range(-40,41,5)


def pendant(w=.105):
    """Return-stepped vertical scarf bisected by the hammer tongue.
    One cross key through each half locks both to the same horizontal timber.
    """
    if not .07 <= w <= .15:
        raise ValueError('key half width')
    x = [-.6,-.3-w,-.3+w,0,.3-w,.3+w,.6]
    y = [-2,-1.1,-.7,-.45,-w,w,.45,.7,1.1,4.55]
    z = [-.54,-.21,.21,.54]
    # Width of the lower timber by course, including two reversed hooks.
    split = [6,2,3,3,3,3,3,4,0]
    for lower in (True,False):
        def keep(i,j,k):
            return ((i<split[j])==lower and not (3<=j<=5 and k==1)
                    and not (j==4 and i in (1,4)))
        yield 'drop' if lower else 'shaft',cut_stock(x,y,z,keep)
    yield 'hammer',cut_stock([-.95,*x,4.4],y[3:7],z[1:3],
                             lambda i,j,k: j!=1 or i not in (2,5))
    for role,c in [('inner',-.3),('outer',.3)]:
        yield role,block(c-w,c+w,-w,w,-.85,.85)


def slope(a,b,y,h,z,d):
    m = block(a,b,y,y+h,z,z+d)
    m.vertices[:,1] -= m.vertices[:,0]
    return m


def half():
    yield 'ishi',block(17,19,0,.8,-1,1)
    yield 'shaft',block(17.4,18.6,.8,11.45,-.54,.54)
    for x in (18,13,8,3):
        cap = block(x-.6,x+.6,29.45-x,30.05-x,-.45,.45)
        top = cap.vertices[:,1]>29.9-x
        cap.vertices[top,1] = 30.05-cap.vertices[top,0]+.08
        yield 'head',cap
    yield 'rafter',slope(0,20,30.05,.55,-.45,.9)
    for x in (13,8,3):
        y = 24-x
        for role,m in pendant():
            yield role,m.apply_translation((x,y,0))
        for j in range(3):
            a = .86-.14*j
            yield 'gold' if j==0 else 'red',block(x-a,x+a,y-2.22-.22*j,y-2-.22*j,-a,a)
        # Polygonal arch, cut plumb at each shared spring line.
        for j in range(8):
            m = block(j*.475,(j+1)*.475,-.49,0,-.2,.2)
            u = m.vertices[:,0].copy()
            m.vertices[:,1] += y-.45-3.3*(u/3.8)**2
            m.vertices[:,0] += x+.6
            yield 'arch',m
        for j in range(7):
            a = x+1+j*.48
            yield 'tracer',block(a-.08,a+.08,y+.45,30.05-a,-.11,.11)
        for start in (-2.5,.54):
            yield 'purlin',block(x-.6,x+.6,y+4.55,y+5.45,start,start+1.96)
    yield 'arch',slope(0,2.4,25,1,-.32,.64)


def bank():
    for z in BENTS:
        for role,m in half():
            yield role,m.apply_translation((0,0,z))
    for j in range(40):
        for k in range(84):
            yield 'kawara' if j%10 else 'copper',slope(j/2,j/2+.5,30.6,.18,k-42,.99)
    for i in range(16):
        z = i*5-40
        for j in range(11):
            a = z+.52+j*.36
            yield 'board',block(17.9,18.1,.1,4,a,a+.35)
            yield 'gold' if j%2 else 'red',block(17.9,18.1,9,10.6,a,a+.35)
            yield 'tracer',block(17.9,18.1,4,9,a,a+.09)
        for y in (4,6.5,9,10.6):
            yield 'rail',block(17.7,18.3,y,y+.18,z+.54,z+4.46)
    for j in range(11):
        x = 3+j*1.2
        y = (j+1)*.26
        yield 'tread',block(x,x+1.2,0,y,-36,36)
        for k in range(36):
            if k%9==0:
                continue
            z = k*2-36
            yield 'seat',block(x+.36,x+1,y+.44,y+.56,z,z+1.94)
            yield 'red',block(x+.92,x+1,y+.56,y+1,z,z+1.94)
            for b in (.14,1.68):
                yield 'leg',block(x+.44,x+.94,y,y+.44,z+b,z+b+.12)
    for z in (-40.6,40.6):
        for i in range(45):
            x = i*.4
            yield 'board',block(x,x+.39,0 if i>=7 else 6,29.45-x,z-.06,z+.06)
            if i%4==0:
                yield 'rail',block(x,x+.18,6,29.45-x,z-.17,z+.17)
        for i in range(1,11):
            m = block(0,1,0,.28,z-.23,z+.23)
            u = m.vertices[:,0].copy()
            m.vertices[:,0] = u*i*1.18
            m.vertices[:,1] += 28-i*.88-u*i*.85
            yield 'gold' if i%2 else 'red',m


def members():
    yield 'ishi',block(-23,23,-1,0,-45,45)
    for i in range(100):
        yield 'board',block(-18,18,0,.06,i*.8-40,i*.8-39.21)
    for role,m in bank():
        # The streaming exporter rebases stock in place before requesting the next piece.
        reflected = m.copy().apply_transform([[-1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
        yield role,m
        yield role,reflected
    yield 'ridge',block(-.3,.3,30.6,31.2,-42,42)
    for z in (-30,0,30):
        yield 'rail',block(-2,2,28,33,z-2,z+2)
        for i in range(9):
            a = 3-i*.3
            yield 'copper',block(-a,a,33+i*.87,33.88+i*.87,z-a,z+a)
        yield 'gold',block(-.12,.12,40.83,43,z-.12,z+.12)
