"""Yabusame: three judging galleries opposite target shelters along a 240 m run."""
from .kigumi import block
from .woolhall import cut_stock, brace


STATIONS = (9,13,17,21)


def rake(m):
    """Cut on the flat, then pitch the seat, bore and key together. Keep feet level."""
    x,y,z = m.vertices.T
    y[y>.4] += .4*(z[y>.4]-8)
    return m


def bent():
    ys = [1,1.22,1.38,1.6]
    cuts = [z+d for z in STATIONS for d in (-.09,.09)]
    yield 'raker',rake(cut_stock([-.18,.18],ys,[8,*cuts,22],
                                 lambda i,j,k: not (j==1 and k%2)))
    for z in STATIONS:
        fork = cut_stock([-.38,-.18,.18,.38],[.4,*ys],
                         [z-.38,z-.09,z+.09,z+.38],
                         lambda i,j,k: j==0 or (i!=1 and not (j==2 and k==1)))
        yield 'fork',rake(fork)
        yield 'lock',rake(block(-.38,.38,1.22,1.38,z-.09,z+.09))
        yield 'ishi',block(-.55,.55,0,.4,z-.55,z+.55)
    for i in range(14):
        y = 1.6+.4*i
        shoe = block(-.38,.38,y,y+.48,8+i,9+i)
        x,h,z = shoe.vertices.T
        h[h<y+.1] += .4*(z[h<y+.1]-8-i)
        yield 'shoe',shoe


def roof(w,d,h):
    def slope(m):
        x,y,z = m.vertices.T
        y += h-.56*abs(z)+.018*z*z+1.3*(x/w)**8
        return m
    for side in (-1,1):
        for i in range(4*w):
            x = i*.5-w
            for a in range(0,d,2):
                ends = sorted((side*a,side*min(a+2,d)))
                yield 'rafter',slope(block(x+.18,x+.32,-.25,0,*ends))
            for j in range(2*d):
                z = side*(j+.5)/2
                yield 'kawara',slope(block(x,x+.5,0,.14,z-.25,z+.25))
            yield 'ridge',slope(block(x,x+.5,.14,.58,min(0,side*.24),max(0,side*.24)))


def gallery():
    frame = list(bent())
    for x in range(-28,29,4):
        for r,m in frame:
            yield r,m.copy().apply_translation((x,0,0))
        for z in (7,23):
            yield 'ishi',block(x-.6,x+.6,0,.4,z-.6,z+.6)
            yield 'pillar',block(x-.32,x+.32,.4,12,z-.32,z+.32)
            for s in (-1,1):
                if abs(x+s)<28:
                    yield 'brace',brace(x,10,z,2*s,2)
            for j in range(3):
                a = .46+j*.28
                yield 'nuki',block(x-a,x+a,12+j*.28,12.28+j*.28,z-.38,z+.38)
        yield 'tie',block(x-.22,x+.22,12.84,13.3,6,24)
        for z in (7,11,15,19,23):
            yield 'king',block(x-.18,x+.18,13.3,16.95-.56*abs(z-15)+.018*(z-15)**2,z-.18,z+.18)
    for z in range(7,24,4):
        a = abs(z-15)
        top = 17.35-.56*a+.018*a*a
        yield 'purlin',block(-30,30,top-.4,top,z-.22,z+.22)
    for i in range(14):
        y,z = 2.08+.4*i,8+i
        for x in range(-28,28,4):
            for j in range(4):
                yield 'board',block(x,x+4,y,y+.12,z+j/4,z+(j+1)/4)
            if x%16==0:
                yield 'tread',block(x,x+4,y+.12,y+.32,z+.5,z+1)
            else:
                for j in range(2):
                    yield 'mat',block(x+2*j+.03,x+2*j+1.97,y+.12,y+.18,z+.04,z+.96)
    for x in (-16,0,16):
        for j in range(11):
            yield 'tread',block(x+.65,x+3.35,0,.2*(j+1),4.7+.3*j,5+.3*j)
    for r,m in roof(31,10,17.6):
        yield r,m.apply_translation((0,0,15))


def target():
    for x in (-5,0,5):
        for z in (-3,3):
            if x or z<0:
                yield 'ishi',block(x-.5,x+.5,0,.3,z-.5,z+.5)
                yield 'pillar',block(x-.25,x+.25,.3,5,z-.25,z+.25)
        yield 'tie',block(x-.18,x+.18,5.4,5.8,-4,4)
        yield 'king',block(x-.2,x+.2,5.8,6.85,-.2,.2)
    for z in (-3,3):
        yield 'nuki',block(-6,6,5,5.4,z-.25,z+.25)
    yield 'ridge',block(-6,6,6.85,7.25,-.2,.2)
    for i in range(40):
        x = i/4-5
        yield 'board',block(x,x+.25,0,5,-2.72,-2.56)
    yield 'mast',block(-.12,.12,0,2.7,2.4,2.6)
    for j,a in enumerate((.65,.44,.22)):
        yield ('bull' if j!=1 else 'plaster'),block(-a,a,2.2-a,2.2+a,2.6+j*.05,2.65+j*.05)
    yield from roof(7,5,7.5)


def members():
    yield 'sand',block(-120,120,-.22,0,-4,4)
    for z in (-4,4):
        for x in range(-120,121,3):
            yield 'stake',block(x-.06,x+.06,0,.82,z-.06,z+.06)
        yield 'rope',block(-120,120,.7,.74,z-.02,z+.02)
    for x in (-70,0,70):
        for r,m in gallery():
            yield r,m.apply_translation((x,0,0))
        for r,m in target():
            yield r,m.apply_translation((x,0,-12))
