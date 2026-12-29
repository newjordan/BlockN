"""Toyama snow-light palace. Nine independently indexed lantern lifts, metres Y up."""
from math import pi
from .kanmon_tide import yaw
from .kigumi import block, sori, wedged_bent
from .oji_kitsune import lantern
from .woolhall import cut_stock


def guide(lift, retreat=0):
    """Outward is +Z. Withdraw to clear tail before moving between detents."""
    if not (0 <= lift <= 8 and 0 <= retreat <= .56):
        raise ValueError('travel stop')
    if retreat < .56 and lift % 2:
        raise ValueError('dog engaged between sockets')
    xs = [-.5,-.2,-.1,.1,.2,.5]
    rail = cut_stock(xs,[0,9.88,10.12,12],[0,.3,.6],
                     lambda i,j,k: not (k==0 and 1<=i<=3 or i==2 and j==1))
    levels = [0,*[h+d for h in range(2,11,2) for d in (-.12,.12)],16]
    slide = cut_stock(xs,levels,[-.5,-.26,0,.3],lambda i,j,k:
                      not (k==2 and i in (0,4) or i==2 and j%2 and k>0))
    for role,m in [('guide',rail),('tail',slide)]:
        x,y,z = m.vertices.T
        x[(abs(x)==.2)&(z==.3)] *= 1.6
        yield role,m.apply_translation([0,lift if role=='tail' else 0,0])
    dog = cut_stock([-.1,.1],[9.88,9.95,10.05,10.12],[-.26,.74,1.4,1.6],
                    lambda i,j,k: j!=1 or k!=1)
    yield 'dog',dog.apply_translation([0,0,retreat])
    for a,b in [(-.32,-.1),(.1,.32)]:
        yield 'cheek',cut_stock([a,b],[9.8,9.95,10.05,10.2],[.6,1.3,1.4,1.52],
                               lambda i,j,k: j!=1 or k!=1)
    yield 'keeper',block(-.42,.42,9.95,10.05,1.3,1.4)


def face(lift):
    for x in (-2,2):
        for role,m in guide(lift):
            yield role,m.apply_translation([x,0,4])
        yield 'prop',block(x-.22,x+.22,0,7.8,5.8,6.2)
        yield 'tie',block(x-.2,x+.2,6,6.4,4.6,6.2)
    yield 'purlin',block(-6,6,7.8,8.04,5.8,6.2)
    for y in range(0,16,2):
        h = lift+y
        yield 'frame',block(-3.5,3,h,h+.25,3,3.5)
        yield 'paper',block(-3,3,h+.25,h+2,2.91,3)
        for i in range(-10,11):
            x = i*.3
            yield 'renji',block(x-.035,x+.035,h+.25,h+2,3,3.11)
        for s in (-1,1):
            bar = block(-.045,.045,h+.25,h+2,3.11,3.18)
            bar.vertices[:,0] += s*(bar.vertices[:,1]-h-.25)*.86
            yield 'gold',bar
    for i in range(-4,5):
        yield from lantern(i*1.6,4.74,7,.5)
    yield 'rail',block(-7,7,5.805,5.97,6.85,7.15)
    for x in (-2,2):
        yield 'arm',block(x-.12,x+.12,5.805,5.97,6.2,6.85)


def tower(lift,storeys):
    yield 'ishi',block(-8,8,-.7,0,-8,8)
    for j in range(storeys):
        y = 6*j
        for z in range(-6,7,2):
            yield from wedged_bent(6,z,y,y+5.4)
            yield 'joist',block(-7,7,y+5.4,y+5.75,z-.21,z+.21)
        for k in range(-28,28):
            yield 'board',block(k/4,k/4+.25,y+5.75,y+6,-7,7)
        for i in range(4):
            for k in range(-24,24):
                if abs(k+.5)>6:
                    yield 'renji',block(k/4,k/4+.1,y,y+5.4,6.25,6.37).apply_transform(yaw(i*pi/2))
    base = storeys*6
    for i in range(4):
        for role,m in face(lift):
            yield role,m.apply_transform(yaw(i*pi/2)).apply_translation([0,base,0])
    yield from sori(10,10,4,2,base+6,rows=10)
    head = base+lift+16
    for i in range(-16,16):
        yield 'board',block(-4,4,head,head+.28,i/4,i/4+.25)
    for r in (1,2,3):
        for i in range(4):
            yield 'crib',block(-r-.15,r-.15,head+.28,head+.28+4*(.48*(6-r)/5.7+.52*((6-r)/5.7)**2)-.18,r-.15,r+.15).apply_transform(yaw(i*pi/2))
    yield from sori(6,6,5.7,4,head+.28,rows=12)
    yield 'gold',block(-.3,.3,head+.28,head+7,-.3,.3)


def members():
    yield 'snow',block(-40,40,-1,-.65,-40,40)
    for i in range(-1,2):
        for k in range(-1,2):
            for role,m in tower(8-2*(abs(i)+abs(k)-k),3-abs(i)-abs(k)):
                yield role,m.apply_translation([24*i,0,24*k])
            for turn,index in [(0,i),(1,k)]:
                if index==1:
                    continue
                for j in range(-10,10):
                    yield 'walk',block(8,16,-.24,0,j/4,j/4+.25).apply_transform(yaw(turn*pi/2)).apply_translation([24*i,0,24*k])
