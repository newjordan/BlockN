"""Paro masked dance, imagined five-stage festival dzong. Y up, metres."""
from .dzong import tower
from .lhuentse import canopy
from .kigumi import block
from .woolhall import cut_stock


def fan():
    """Crossed outriggers and straight cap. One headed oak bolt, driven tusk below."""
    for i,(role,slope) in enumerate(zip(('leftwing','rightwing','spine'),(.29,-.29,0))):
        m = cut_stock([-.32,-.14,.14,.32],[i*.5,i*.5+.5],[-5,-.14,.14,4],
                      lambda a,b,c:(a,c)!=(1,1))
        x,y,z = m.vertices.T
        # Skew only the outer faces; the common mortise remains plumb.
        outer = (abs(x)>.2) | (abs(z)>.2)
        x[outer] += slope*z[outer]
        yield role,m
        if i<2:
            for w in (-4.65,3.65):
                a = block(-.18,.18,.5+i*.5,1.5,w-.17,w+.17)
                a.vertices[:,0] += slope*a.vertices[:,2]
                yield 'packer',a
    yield 'bolt',cut_stock([-.28,-.14,.14,.28],[-.42,-.23,0,1.5,1.72],
                           [-.28,-.14,-.07,.07,.14,.28],lambda i,j,k:
                           j==3 or i==1 and 1<=k<=3 and (j,k)!=(1,2))
    # Bevel only the projecting lead, not the bearing inside the bolt.
    tusk = cut_stock([-.58,.14,.58],[-.23,0],[-.07,.07],lambda *p:True)
    x,y,z = tusk.vertices.T
    y[(x>.2)&(y<0)] += .11
    yield 'tusk',tusk


def balcony():
    for x in range(-12,13,4):
        for role,m in fan():
            yield role,m.apply_translation([x,0,0])
        for z in (.75,3.45,9):
            yield 'post',block(x-.28,x+.28,-5,-.55,z-.28,z+.28)
        for z in (-4.65,3.65,9):
            yield 'vermilion',block(x-.22,x+.22,2.08,7.38,z-.22,z+.22)
            for j in range(4):
                r = .34+.16*j
                yield 'jade' if j%2 else 'gold',block(x-r,x+r,7.38+.18*j,7.56+.18*j,z-.32,z+.32)
        for j in range(6):
            yield 'jade',block(x-.23,x+.23,2.25+.14*j,2.31+.14*j,-4.89,-4.87)
        if x==12:
            continue
        for j in range(15):
            u = x+.36+j*.23
            yield 'jade',block(u,u+.08,2.08,3.14,-4.74,-4.56)
            yield 'gold',block(u-.04,u+.12,2.74,2.9,-4.8,-4.5)
        yield 'vermilion',block(x+.22,x+3.78,3.14,3.31,-4.8,-4.5)
        for k in range(8):
            for j in range(6):
                u,w = x+.5*k,4+.8*j
                yield 'mat',block(u,u+.48,2.08,2.14,w,w+.75)
    for z in (.75,3.45,9):
        yield 'sill',block(-14,14,-.55,0,z-.3,z+.3)
    for z in (-4.65,1,3.65,9):
        yield 'carrier',block(-14,14,1.5,1.9,z-.24,z+.24)
    for z in (-4.65,3.65,9):
        yield 'vermilion',block(-14,14,8.1,8.6,z-.34,z+.34)
    for j in range(112):
        u = -14+j*.25
        yield 'board',block(u,u+.25,1.9,2.08,-5,10)
        yield 'gold',block(u,u+.14,8.23,8.45,-5.06,-4.99)
    for i in range(-13,14):
        yield 'joist',block(i-.13,i+.13,0,1.5,4,9.5)
        yield 'beam',block(i-.13,i+.13,8.6,9,-12,16)
        for s in (-1,1):
            z = 2+10*s
            yield 'strut',block(i-.12,i+.12,9,9+.36*(14-max(10,abs(i))),z-.14,z+.14)
    for role,m in canopy(14,9):
        yield role,m.apply_translation([0,0,2])


def members():
    yield 'court',block(-78,78,-2,-1,-36,61)
    for i in range(-2,3):
        x,h,z = 30*i,6*(2-abs(i)),7*(2-abs(i))
        yield 'plaster',block(x-14,x+14,-1,h,z,z+15)
        yield 'ishi',block(x-14,x+14,-1,h+2,z+15,z+44)
        yield "landing",block(x-3,x+3,-1,h,z-1,z)
        for j in range(5*(h+1)):
            w = z-1-.34*j
            yield 'tread',block(x-3,x+3,-1,h-.2*j,w-.34,w)
        for role,m in balcony():
            yield role,m.apply_translation([x,h+5,z])
        for role,m in tower(10,10,8-2*abs(i)):
            yield role,m.apply_translation([x,h+4,z+30])
