"""Nam River beacon — imagined Korean pine festival citadel. Metres, Y up."""
from math import pi, sin, cos
from .woolhall import block, cut_stock
from .kigumi import sori
from .gyeonghoeru import column


def lock(span=1.8, t=.09):
    """Rebated crossing: the lap rises a step on either side of a square drift."""
    w = [-.27,-t,t,.27]
    h = [0,.24,.4,.64]
    yield 'jade',cut_stock([-span,*w,span],h,w,lambda i,j,k:
        i in (0,4) or (not (i==2 and k==1) and j < (2 if i==2 else 1)))
    yield 'lotus',cut_stock(w,h,[-span,*w,span],lambda i,j,k:
        k in (0,4) or (not (i==1 and k==2) and j >= (2 if i==1 else 1)))
    yield 'gold',block(-t,t,0,.64,-t,t)


def tree():
    for x,z in [(0,0),(1.44,0),(-1.44,0),(0,1.44),(0,-1.44)]:
        upper = bool(x or z)
        y = float(upper)
        yield 'shoe',block(x-.35,x+.35,y,y+.36,z-.35,z+.35)
        for r,m in lock(1.07 if upper else 1.8):
            yield r,m.apply_translation([x,y+.36,z])


def hall(a,b,h):
    crown = list(tree())
    for x in range(-a,a+1,6):
        yield 'tie',block(x-.34,x+.34,h+9,h+9.55,-b-2.6,b+2.6)
        for z in range(-b,b+1,6):
            yield 'ishi',block(x-.72,x+.72,h,h+.4,z-.72,z+.72)
            yield 'red',column(x,z,.49,h+.4,h+6.4)
            for i,r in enumerate(['jade','gold','lotus','collar','jade','gold']):
                yield r,column(x,z,.51,h+6.4+i*.1,h+6.5+i*.1)
            for r,m in crown:
                yield r,m.copy().apply_translation([x,h+7,z])
    for z in range(-b,b+1,6):
        for x in range(-a,a+1,6):
            for s in (-1,1):
                yield "tie",block(x+s*1.44-.27,x+s*1.44+.27,h+9,h+9.55,z-.9,z+.9)
    for j in range(-b-2,b+3):
        yield 'jade',block(-a-2.7,a+2.7,h+9.55,h+10,j-.18,j+.18)
    for s in (-1,1):
        for l,d in ((a,b),(b,a)):
            for i in range(-4*l-8,4*l+9):
                u,v = i/4,s*(d+2)
                x,z = (u,v) if l==a else (v,u)
                yield 'pale',block(x-.055,x+.055,h,h+1.25,z-.055,z+.055)
            for y in (h+.24,h+1.25):
                yield 'red',block(-l-2,l+2,y,y+.14,v-.1,v+.1) if l==a else block(v-.1,v+.1,y,y+.14,-l-2,l+2)
        for x in range(-a,a+1,2):
            z = s*(b+2)
            yield 'cord',block(x-.03,x+.03,h+8,h+9.55,z-.03,z+.03)
            yield 'sun' if x%4 else 'fire',column(x,z,.43,h+6.8,h+8)
            yield 'gold',column(x,z,.26,h+6.6,h+6.8)
    top = b==6
    yield from sori(a+3,b+3,b+2.8 if top else 7.5,8 if top else 3.4,h+10.18,16 if top else 10)
    if top:
        yield 'ridge',block(-12.4,12.4,h+18,h+18.8,-.36,.36)
        for s in (-1,1):
            for i in range(7):
                x = s*(12+i*.18)
                yield 'ridge',block(x-.24,x+.24,h+18.3+i*i*.05,h+19+i*i*.05,-.4,.4)
    else:
        yield 'beam',block(-a+4.5,a-4.5,h+10,h+13.32,-b+4.5,b-4.5)
        for j in range(-4*b+15,4*b-15):
            yield 'board',block(-a+3.8,a-3.8,h+13.32,h+13.6,j/4,(j+1)/4)


def members():
    yield 'river',block(-72,72,-2,0,-81,34)
    for i in range(12):
        for j in range(-16,16):
            x = 3*j+(i%2)*1.5
            yield 'ishi',block(x,x+2.98,i*.75,(i+1)*.75,-27+i*.34,30)
    for j in range(-46,47,2):
        if abs(j)>33:
            yield 'sangi',block(j-.78,j+.78,9,10.6,-23.3,-22)
    for i in range(3):
        yield from hall(30-i*6,18-i*6,9+13.6*i)
    # Two opposed, expanding wakes of floating lights.
    for s in (-1,1):
        for j in range(18):
            r = 3+j*1.22
            for i in range(2*j+6):
                a = pi*i/(2*j+6)+r*.115
                x,z = s*1.85*r*cos(a),-53+s*r*sin(a)
                yield 'raft',block(x-.58,x+.58,-.12,.22,z-.58,z+.58)
                yield 'fire' if s==1 else 'sky',block(x-.45,x+.45,.22,1.42,z-.45,z+.45)
                yield 'sun',block(x-.48,x+.48,1.42,1.54,z-.48,z+.48)
