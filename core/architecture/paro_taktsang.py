"""Paro cliff retreat, an interpretation rather than a site survey. Y up."""
from .woolhall import block, cut_stock
from .trongsa_gar import roof
from .hakama_shoro import rod


def anchor(w=.13):
    """Side-assemble a double return scarf; pin through both stepped tongues."""
    if not .08 <= w <= .18:
        raise ValueError('drift half-width')
    z = [-7,-3,-2.6,-2,-1.5-w,-1.5+w,-1,-.4,0,5]
    y = [0,.2,.42-w,.42,.42+w,.78,1]
    # Deep and shallow teeth alternate at both ends of the lap.
    for root in (True,False):
        def keep(i,j,k):
            if k==4 and y[j]>=.42-w and y[j+1]<=.42+w:
                return False
            return root == (y[j] < (1,.2,.78,.42,.42,.42,.78,.2,0)[k])
        yield 'root' if root else 'hook',cut_stock([-.4,.4],y,z,keep)
    yield 'drift',block(-.7,.7,.42-w,.42+w,-1.5-w,-1.5+w)


def gallery(openings=()):
    stock = list(anchor())
    for x in range(-8,9,2):
        for role,m in stock:
            yield role,m.copy().apply_translation([x,0,0])
        for z in (-6,-.5,4):
            yield 'cedar',block(x-.23,x+.23,1.2,5.2,z-.23,z+.23)
            for j in range(4):
                a = .32+.18*j
                yield ('red','gold','blue','red')[j],block(x-a,x+a,5.2+.2*j,5.4+.2*j,z-a/2,z+a/2)
        if x==8:
            continue
        if x in openings:
            continue
        yield 'red',block(x,x+2,1.2,1.47,4.24,4.48)
        yield 'gold',block(x,x+2,2.48,2.62,4.24,4.48)
        for j in range(8):
            a=x+j*.25
            yield 'red',block(a+.04,a+.21,1.47,2.48,4.29,4.43)
            yield 'blue',block(a+.01,a+.24,1.86,2.09,4.24,4.48)
            yield 'gold',block(a+.08,a+.17,1.93,2.02,4.48,4.53)
            yield 'renji',block(a+.08,a+.16,1.2,5.2,-.18,-.05)
        for j in range(12):
            yield ('gold','blue','red')[j%3],block(x+j/6,x+(j+1)/6,5.44,5.94,4.46,4.6)
    for j in range(48):
        yield 'board',block(-10,10,1,1.2,-7+j/4,-7+(j+1)/4)
    yield 'plaster',block(-10,10,1.2,6,-7,-6.4)
    yield 'red',block(-10,10,5.2,6,4.43,4.46)
    for s in (-1,1):
        x=s*9
        yield 'plaster',block(x-.3,x+.3,1.2,6,-6.4,0)


def shrine(n):
    levels = 2+max(0,3-abs(n))
    base = 14-3*abs(n)
    for j in range(10):
        for i in range(10):
            x=-10+2*i
            front = -.15+(i*7+j*3)%5*.22+(9-j)*.22
            yield 'ishi',block(x,x+2,-28+(base+28)*j/10,-28+(base+28)*(j+1)/10,-13,front)
    for x in range(-8,9,2):
        yield 'brace',rod((x,base-4,0),(x,base,4),.24)
    for j in range(levels):
        openings = [s*u-1 for s in (-1,1) if -4<=n+s<=4 for u in (5,7)] if not j else ()
        for r,m in gallery(openings):
            yield r,m.apply_translation([0,base+j*6,0])
    h=base+levels*6
    for r,m in roof(10,9,h):
        yield ('gilt' if r=='jade' else 'amber' if r=='sea' else r),m
    if not n:
        for r,m in roof(7,5,h+5):
            yield r,m
        yield 'red',block(-5,5,h+2.7,h+5,-6,0)
        for j in range(12):
            a=1.2-.09*j
            yield 'gold',block(-a,a,h+7.8+.38*j,h+8.18+.38*j,-3-a,-3+a)


def members():
    for n in range(-4,5):
        for r,m in shrine(n):
            yield r,m.apply_translation([20*n,0,0])
    # Outboard stair flights climb three metres per tower boundary.
    for s in (-1,1):
        for k in range(4):
            x=s*(10+20*k)
            y=15.2-3*k
            for i in range(16):
                a=x+s*(i-7.5)*.36
                b=y-3*i/16
                yield 'tread',block(a-.18,a+.18,b-.19,b,5,7)
                yield 'red',block(a-.06,a+.06,b,b+1,6.86,7)
            for d in (-1,1):
                a=x+d*s*3.5
                b=y-(3 if d==1 else 0)
                yield 'board',block(a-.62,a+.62,b-.2,b,5,7)
                yield 'brace',rod((a,b-4,0),(a,b-.2,6.6),.19)
            yield 'gold',rod((x-s*2.88,y+1,6.93),(x+s*2.88,y-2,6.93),.09)
