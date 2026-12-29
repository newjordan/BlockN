"""Jawor-inspired Peace Church. Four painted galleries under a queen-post attic."""
from .kigumi import block
from .woolhall import brace, cut_stock
from .surdesti import shake


BENTS = range(-30,31,5)


def strain(z):
    """Double trenails through both ends of the shouldered straining beam."""
    ys = [25,25.1,25.2,25.31,25.49,25.6,25.7,25.8]
    zs = [z-.4,z-.18,z+.18,z+.4]
    xs = [-5.55,-5.08,-4.92,-4.6,4.6,4.92,5.08,5.55]
    yield 'strainer',cut_stock(xs,ys,zs,lambda i,j,k: i==3 or
        (k==1 and 1<=j<=5 and not (i in (1,5) and j in (2,4))))
    for x in (-5,5):
        yield 'queen',cut_stock([x-.4,x-.08,x+.08,x+.4],[19,*ys[1:-1],26],zs,
            lambda i,j,k: not (1<=j<=5 and k==1 or i==1 and j in (2,4)))
        for y in (25.2,25.49):
            yield 'peg',block(x-.08,x+.08,y,y+.11,z-.58,z+.58)


def roof():
    for z in BENTS:
        yield from strain(z)
        yield 'tie',block(-12.4,12.4,18.3,19,z-.42,z+.42)
        for s in (-1,1):
            yield 'rake',brace(12*s,19,z,-12*s,12)
            yield 'web',brace(5.4*s,19,z,3.3*s,3.3)
            yield 'web',brace(4.6*s,22,z,-2.8*s,3)
            for x in (7*s,12*s):
                yield 'post',block(x-.27,x+.27,.5,18.3,z-.27,z+.27)
                yield 'ishi',block(x-.55,x+.55,0,.5,z-.55,z+.55)
    for s in (-1,1):
        for i in range(13):
            x = s*(i+.5)
            y = 31-abs(x)
            yield 'purlin',block(x-.13,x+.13,y-.12,y+.28,-31,31)
        for i in range(-31,32):
            yield 'rafter',brace(13*s,18.3,i,-13*s,13)
        for i in range(52):
            x = s*(i+.5)*.25
            for j in range(155):
                z = j*.4-31
                m = block(x-.125,x+.125,31.42,31.53+.018*(i%2),z,z+.4)
                m.vertices[:,1] -= abs(m.vertices[:,0])
                yield shake(i,j),m
    yield 'ridge',block(-.17,.17,31.45,31.8,-31,31)


def facade(z):
    for i in range(48):
        x = (i-23.5)*.5
        y = 31-abs(x)
        yield 'oak',block(x-.25,x+.25,18.3,y,z-.13,z+.13)
        if i%4==0:
            yield 'rib',block(x-.08,x+.08,18.3,y,z-.2,z+.2)
    for i in range(-6,6):
        x = 2*i
        yield 'rib',block(x-.1,x+.1,.5,18.3,z-.2,z+.2)
        for j in range(5):
            y = .5+j*3.5
            if not j and -2<=x<2:
                continue
            yield 'glass' if i%3==1 else 'plaster',block(x,x+2,y,y+3.5,z-.09,z+.09)
            yield 'rib',block(x,x+2,y+3.3,y+3.5,z-.2,z+.2)
            if i%3!=1:
                yield 'rib',brace(x,y,z,2,3.4)
    yield 'rib',block(-12,12,18,18.4,z-.2,z+.2)


def gallery(s,z,j):
    y = .7+j*3.5
    def plank(role,a,b,c,d,e,f):
        return role,block(*sorted((s*a,s*b)),y+c,y+d,z+e,z+f)
    yield plank('rib',11.8,12.24,3.1,3.5,0,5)
    for i in range(5):
        yield plank('glass' if i==2 else 'plaster',11.91,12.09,0,3.1,i,i+1)
        yield plank('rib',11.8,12.24,0,3.1,i,i+.1)
    for a,r in ((0,2),(5,-2)):
        m = block(11.84,12.19,0,3.1,-.09,.09)
        m.vertices[:,2] += r*m.vertices[:,1]/3.1
        if s<0:
            m.apply_translation((-24,0,0))
        yield 'rib',m.apply_translation((0,y,z+a))
    if not j:
        return
    yield plank('joist',6.5,12,-.55,-.2,-.2,.2)
    yield plank('joist',6.5,6.9,-.55,-.2,0,5)
    for i in range(20):
        yield plank('board',6.5,12,-.2,0,i*.25,i*.25+.25)
    yield plank('gold',6.4,6.64,1.14,1.25,0,5)
    for i in range(4):
        a = i*1.25
        yield plank('azure' if (i+j)%2 else 'wine',6.46,6.6,0,1.14,a,a+1.25)
        for d in (0,1.06):
            yield plank('gold',6.4,6.46,d,d+.08,a,a+1.25)
        yield plank('gold',6.4,6.46,0,1.14,a,a+.08)
        for r in (-1,1):
            m = block(-.05,.05,-.4,.4,-.05,.05)
            m.vertices[:,2] += r*m.vertices[:,1]
            yield 'gold',m.apply_translation((6.37*s,y+.57,z+a+.65))
    for a in (0,2,4):
        yield plank('wine',8,11.4,0,1,a,a+.1)
    for a in (0,2):
        yield plank('azure',8,11.4,0,1,a+.1,a+.21)
        yield plank('seat',8,11.4,.42,.56,a+.21,a+.78)
        for x in (8,11.3):
            yield plank('oak',x,x+.1,0,.87,a+.21,a+2)


def members():
    yield from roof()
    yield from nave()


def nave():
    for i in range(240):
        yield 'board',block(-12,12,.5,.7,i*.25-30,i*.25-29.75)
    for s in (-1,1):
        yield from facade(30*s)
        for z in list(BENTS)[:-1]:
            for j in range(5):
                yield from gallery(s,z,j)
        for z in range(-24,21,2):
            x = s*3.7
            yield 'seat',block(x-2,x+2,1.15,1.3,z,z+.55)
            yield 'wine',block(x-2,x+2,.7,1.88,z-.14,z)
    yield 'altar',block(-5,5,.7,2,24,29)
    for i in range(-20,21):
        x = i*.22
        yield 'pipe',block(x-.09,x+.09,2,16-abs(i)*.32,27,27.4)
    yield 'gold',block(-.18,.18,2,11,25,25.38)
    yield 'gold',block(-2,2,8,8.36,25,25.38)
