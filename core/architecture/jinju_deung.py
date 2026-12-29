"""Jinju river lights: imagined Korean festival palace, metres, Y up."""
from .garan import place
from .kigumi import block, sori, wedged_bent, tokyo
from .woolhall import cut_stock


def saddle():
    """Crossed gongpo arms: raised central table between two lower shoulders."""
    inner = [-.6,-.31,-.12,.12,.31,.6]
    y = [2,2.32,2.62,3]
    outer = [-1.8,*inner,1.8]
    def lower(i,j,k):
        return not (i==3 and k==2) and (i in (0,6) or j==0 or j==1 and 2<=i<=4)
    def upper(i,j,k):
        return not (i==2 and k==3) and (k in (0,6) or j==2 or j==1 and i in (0,4))
    yield 'table',cut_stock(outer,y,inner,lower)
    yield 'saddle',cut_stock(inner,y,outer,upper)
    yield 'lock',cut_stock([-.12,.12],[2,2.32,2.62,3,3.25],[-.12,.12],lambda *a: True)


def springer():
    yield 'ishi',block(-1,1,-1,.5,-1,1)
    yield 'pile',block(-.59,.59,.5,2,-.59,.59)
    yield from saddle()
    for i in range(5):
        run = 1+2*i
        for sign in (-1,1):
            z = sign*(.29+.33*i)
            m = block(-.22,.22,3,8.35,z-.13,z+.13)
            m.vertices[:,0] += run*(m.vertices[:,1]-3)/5.35
            yield 'ray',m


def lamp(x,h,z,color):
    yield 'cord',block(x-.03,x+.03,h-1,h,z-.03,z+.03)
    yield color,block(x-.27,x+.27,h-1.84,h-1,z-.27,z+.27)
    for d in (1,1.8):
        yield 'gold',block(x-.3,x+.3,h-d-.06,h-d,z-.3,z+.3)
    yield 'silk',block(x-.05,x+.05,h-2.3,h-1.86,z-.05,z+.05)


def bridge():
    for s in (-1,1):
        for z in (-2,2):
            yield from place(springer(),10*s,z,1+s)
        for j in (1,3,5,7,9):
            yield 'joist',block(j*s-.25,j*s+.25,8.35,8.7,-4,4)
        z = 3.8*s
        yield 'rail',block(-12,12,10.2,10.4,z-.1,z+.1)
        for i in range(-47,48):
            x = i/4
            yield 'pale',block(x-.05,x+.05,9,10.2,z-.05,z+.05)
        for x in range(-10,11,4):
            yield 'pole',block(x-.11,x+.11,9,13,z-.11,z+.11)
            yield 'jade',block(x-.1,x+.1,13,13.2,z-.85,z+.85)
            yield from lamp(x,13,z+s*.7,'red' if x%8==2 else 'amber')
    for i in range(-20,20):
        yield 'plank',block(-12,12,8.7,9,i/5,(i+1)/5)


def pavilion(levels):
    for z in range(-8,9,4):
        for x in (-6,0,6):
            yield 'ishi',block(x-.8,x+.8,-1,.6,z-.8,z+.8)
            yield 'pile',block(x-.36,x+.36,.6,8,z-.36,z+.36)
        yield 'beam',block(-8,8,8,8.7,z-.32,z+.32)
    for i in range(-40,40):
        yield 'board',block(i/5,(i+1)/5,8.7,9,-9,9)
    for j in range(levels):
        r,h = 7-2*j,9+7*j
        if j:
            yield 'floor',block(-r-.5,r+.5,h-.3,h,-r-1.5,r+1.5)
        for z in range(-r-1,r+2,2):
            yield from wedged_bent(r,z,h,h+6)
            for s in (-1,1):
                yield from place(tokyo(z,h+6,-r*s,-s),0,0,1)
                yield from lamp((r+.5)*s,h+6.46,z,'amber' if z%4 else 'red')
                if j+1<levels and abs(z)<=r-1:
                    x = s*(r-2)
                    yield 'king',block(x-.16,x+.16,h,h+6.7,z+.28,z+.6)
        for s in (-1,1):
            z = s*(r+1)
            for d in (1.1,4.7,5.3):
                yield 'jade',block(-r,r,h+d,h+d+.17,z-.13,z+.13)
            for i in range(-5*r,5*r):
                x = i/5
                yield 'screen',block(x,x+.072,h+1.27,h+4.7,z-.04,z+.04)
                yield 'gold',block(x,x+.13,h+4.87,h+5.3,z-.08,z+.08)
        top = j==levels-1
        yield from sori(r+2,r+3,r+1.9 if top else 3.5,5 if top else 2,h+6.7,14 if top else 9)
        if top:
            yield 'ridge',block(-.22,.22,h+11.6,h+12,-1.6,1.6)
            for z in (-1.4,1.4):
                yield 'gold',block(-.15,.15,h+12,h+12.9,z-.15,z+.15)


def members():
    yield 'water',block(-94,94,-1,0,-19,19)
    for i in range(-2,3):
        yield from place(pavilion(3-abs(i)),40*i,0)
        if i<2:
            yield from place(bridge(),40*i+20,0)
