"""Imagined Merina hill court. Crossed roof horns in rosewood forks; Y up, m."""
from .garan import place, slope
from .hida import timber
from .kigumi import block
from .woolhall import cut_stock


def fork(rise=6):
    """Two parallel horn beds with a single tapered transverse key."""
    ys = [-.8,-.14,.14]
    def taper(m):
        x,y,z = m.vertices.T
        y[y==.14] += .08*z[y==.14]
        return m
    yield 'fork',taper(cut_stock([-1.05,-.15,.15,1.05],[-14,*ys,.8],
        [-.65,-.36,.36,.65],lambda i,j,k: not j or (k!=1 and (i,j)!=(1,2))))
    for s in (-1,1):
        m = cut_stock([-.42,-.15,.15,.42],[*ys,rise],sorted([0,.36*s]),
                      lambda i,j,k:(i,j)!=(1,1))
        x,y,z = m.vertices.T
        edge = (abs(x)>.4) | (y==rise) | (y==-.8)
        taper(m)
        x[edge] += .625*s*y[edge]
        yield 'horn' if s>0 else 'mate',m
    yield 'key',taper(block(-.15,.15,-.14,.14,-.91,.91))


def canopy():
    for s in (-1,1):
        for role,m in fork():
            yield role,m.apply_translation([0,14,11*s])
        for j in range(24):
            a,b = sorted([s*j/3,s*(j+1)/3])
            for i in range(46):
                yield slope(('straw','reed','ochre')[(i*i+j)%3],a,b,-10.35+.45*i,
                            -9.9+.45*i,lambda x,z:14-1.6*s*x,.26)
        for z in range(-10,11):
            yield 'rafter',timber((0,13.65,z),(8*s,.85,z),.18)
        for i in range(1,16):
            x = .48*i*s
            for z in (-10,10):
                yield 'gablewood',block(x-.22,x+.22,0,13.1-1.6*abs(x),z-.1,z+.1)
        yield 'plate',block(7.4*s-.26,7.4*s+.26,0,1.26,-10.35,10.35)
    yield 'sill',block(-.35,.35,12.95,13.45,-10.35,10.35)
    for z in range(-10,11,5):
        yield 'tie',block(-7.14,7.14,0,.52,z-.2,z+.2)
        yield 'king',block(-.28,.28,.52,12.95,z-.18,z+.18)
        for s in (-1,1):
            yield 'brace',timber((s*.28,2,z),(s*4,7,z),.18)


def front(w,d,entry):
    for i in range(-w,w+1):
        if not i%2:
            yield 'post',block(i-.17,i+.17,.7,5,-d-.17,-d+.17)
            for s in (-1,1):
                if abs(i+s)<=w:
                    yield 'ivory',timber((i,4,-d),(i+.87*s,4.9,-d),.085)
        if i==w or entry and i in (-1,0): continue
        for j in range(4):
            x = i+.25*j+.125
            yield 'red' if j%2 else 'ivory',block(x-.05,x+.05,.7,2,-d-.06,-d+.06)
        yield 'rail',block(i,i+1,2,2.14,-d-.1,-d+.1)
    for i in range(2-w,w-2):
        if entry and i in (-1,0): continue
        for j in range(10):
            if 3<=j<=7 and i%4 in (1,2): continue
            yield 'bark' if j%3 else 'cedar',block(i,i+1,.7+.43*j,1.13+.43*j,2-d,2.2-d)


def storey(ground):
    for z in range(-11,12):
        for a,b in ([(-7.7,3),(4.5,7.7)] if not ground and 2<=z<=7 else [(-7.7,7.7)]):
            yield "joist",block(a,b,0,.5,z-.16,z+.16)
    for i in range(60):
        x = -7.5+.25*i
        for a,b in ([(-11.5,2),(7,11.5)] if not ground and 3<=x<4.5 else [(-11.5,11.5)]):
            yield 'board',block(x,x+.25,.5,.7,a,b)
    if not ground:
        for i in range(20):
            yield 'tread',block(3,4.5,-4.55+.25*i,-4.3+.25*i,2+.25*i,2.25+.25*i)
    for t in range(4):
        yield from place(front(11,7,False) if t%2 else front(7,11,True),0,0,t)
    for s in (-1,1):
        for z in range(-8,9,4):
            yield 'mast',block(2.5*s-.24,2.5*s+.24,.7,5,z-.24,z+.24)
        for i in range(12):
            z = -6.5+i
            yield 'mat',block(1.5*s-.5,1.5*s+.5,.7,.79,z-.45,z+.45)
    for i in range(36):
        yield 'red' if i%3 else 'keycloth',block(-.92,.92,.7,.76,-9+.4*i,-8.6+.4*i)
    yield 'dais',block(-2,2,.7,1.2,5.5,8.5)
    yield 'seat',block(-.8,.8,1.2,1.85,6,7.2)
    yield 'gold',block(-.8,.8,1.85,3.7,7,7.2)


def hall(n):
    for j in range(n+1):
        for role,m in (canopy() if j==n else storey(j==0)):
            yield role,m.apply_translation([0,5*j,0])
    for j in range(3):
        yield 'tread',block(-1,1,0,.7*(j+1)/3,-13+.5*j,-12.5+.5*j)


def members():
    yield 'earth',block(-44,44,-3,0,-52,42)
    yield from place(hall(5),0,16,scale=1.4)
    for s in (-1,1):
        for j in range(3):
            yield from place(hall(j+1),29*s,25*j-33,2+s)
        for i in range(184):
            z = -51+.5*i
            yield 'pale',block(43*s-.25,43*s+.25,0,3+i%3*.2,z,z+.46)
        for i in range(86):
            x = s*(i+.5)*.5
            for z in (-51,41):
                if z<0 and i<8: continue
                yield 'pale',block(x-.23,x+.23,0,3+i%3*.2,z-.25,z+.25)
    for i in range(68):
        yield 'path',block(-4,4,0,.08,-51+.74*i,-50.28+.74*i)
