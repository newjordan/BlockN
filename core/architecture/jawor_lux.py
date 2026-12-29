"""Hypothetical daylight reconstruction over Jawor's painted galleries (Y up)."""
from math import tau
from .jawor import BENTS, nave, shake, brace, block, cut_stock
from .hida_school import rotation


def hanger():
    """Two opposing folding slopes under a mortised tie; flat upper bearings."""
    xs = [-.45,-.34,-.26,-.08,.08,.26,.34,.45]
    zs = [-.5,-.3,.3,.5]
    yield 'tie',cut_stock([-12.4,*xs[1:-1],12.4],[18.3,19],zs,
                          lambda i,j,k: k!=1 or i in (0,6))
    m = cut_stock(xs,[17.62,18,18.3,19,33.55],zs,lambda i,j,k:
                  j==3 or (k==1 and 0<i<6 and not (j==1 and i in (2,4))))
    x,y,z = m.vertices.T
    mask = y==18
    y[mask] += .15*z[mask]*(2*(x[mask]>0)-1.)
    yield 'pendant',m
    for s in (-1,1):
        m = cut_stock(sorted([s*.08,s*.26]),[18,18.3],[-.8,*zs,.8],lambda *p: True)
        _,y,z = m.vertices.T
        y[y==18] += s*.15*z[y==18]
        yield 'cotter',m


def chandelier():
    yield 'gold',block(-.08,.08,12,17.62,-.08,.08)
    for j in range(3):
        y = 12+j*1.16
        radius = 2.1-.56*j
        for i in range(16):
            t = rotation(tau*(i+j/2)/16)
            yield 'gold',block(0,radius+.1,y,y+.08,-.04,.04).apply_transform(t)
            yield 'cup',block(radius-.1,radius+.1,y+.08,y+.2,-.1,.1).apply_transform(t)
            yield 'wax',block(radius-.05,radius+.05,y+.2,y+.58,-.05,.05).apply_transform(t)


def slope(s,a,b,y,t,z,w):
    m = block(*sorted([a*s,b*s]),y,y+t,z,z+w)
    m.vertices[:,1] -= abs(m.vertices[:,0])
    return m


def bent():
    yield from hanger()
    for s in (-1,1):
        for x in (7*s,12*s):
            yield 'post',block(x-.27,x+.27,.5,18.3,-.27,.27)
            yield 'ishi',block(x-.55,x+.55,0,.5,-.55,.55)
        tower = block(4*s-.25,4*s+.25,19,30,-.25,.25)
        x,y,_ = tower.vertices.T
        y[y==30] = 34-abs(x[y==30])
        yield 'tower',tower
        yield 'web',brace(.45*s,20,0,3.3*s,5.5)
        yield 'web',brace(4.25*s,19,0,3.75*s,4)
        yield 'rake',slope(s,4.25,12,31,.48,-.24,.48)
        yield 'rake',slope(s,.45,4.5,34,.48,-.24,.48)


def members():
    yield from nave()
    for z in BENTS:
        for role,m in bent():
            yield role,m.apply_translation((0,0,z))
        if abs(z)<=20 and z%10==0:
            for role,m in chandelier():
                yield role,m.apply_translation((0,0,z))
    for s in (-1,1):
        for a,b,h in ((4,13,31),(0,5,34)):
            for i in range(a*4,b*4):
                yield 'batten',slope(s,i/4,(i+1)/4,h+.48,.10,-31,62)
                for j in range(155):
                    yield shake(i,j),slope(s,i/4,(i+1)/4,h+.58,.12+.018*(i%2),j*.4-31,.4)
        for y in (27.55,29.62):
            yield 'wine',block(4*s-.3,4*s+.3,y,y+.13,-30,30)
        for z in range(-30,30):
            yield 'glass',block(4*s-.05,4*s+.05,27.68,29.62,z,z+1)
            yield 'rib',block(4*s-.12,4*s+.12,27.68,29.62,z-.07,z+.07)
        for i in range(16):
            x = (i-8)*.5
            yield 'azure',block(x,x+.5,31-abs(x+.25),34-abs(x+.25),30*s-.12,30*s+.12)
            yield 'gold',block(x,x+.08,31-abs(x+.25),34-abs(x+.25),30*s-.16,30*s+.16)
    spine = cut_stock([-.45,0,.45],[33.55,34.48],[-31,31],lambda *p: True)
    x,y,_ = spine.vertices.T
    y[y>34] -= abs(x[y>34])
    yield 'spine',spine
    yield 'ridge',block(-.16,.16,34.58,34.9,-31,31)
