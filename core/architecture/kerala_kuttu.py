"""Koothambalam-inspired performance court. Speculative jackwood framing, metres Y up."""
from .garan import place
from .hida import timber
from .kigumi import block
from .woolhall import cut_stock


def pendant(top=21, pitch=.09):
    """Shouldered drop through a tie. Opposed folding wedges bear on its soffit."""
    yield 'tie',cut_stock([-12,-.36,.36,12],[8,8.8],[-.52,-.28,.28,.52],
                          lambda i,j,k:(i,k)!=(1,1))
    yield 'drop',cut_stock([-.56,-.36,-.2,.2,.36,.56],[7.18,7.6,8,8.8,top],
                           [-.44,-.28,.28,.44],lambda i,j,k:j==3 or
                           (k==1 and 1<=i<=3 and (i,j)!=(2,1)))
    for role,h in [('heel',7.6),('slide',8)]:
        m = block(-.2,.2,min(h,7.8),max(h,7.8),-1,1)
        _,y,z = m.vertices.T
        y[y==7.8] += pitch*z[y==7.8]
        yield role,m


def face():
    # Contract each copper course toward the lantern; seams follow the hip lines.
    for j in range(26):
        for i in range(40):
            m = block(-1+i/20,-1+(i+1)/20,0,.13,-14+j*.5,-13.5+j*.5)
            x,y,z = m.vertices.T
            x *= -z
            y += 22+z
            yield ('copper','oxide','rose')[(i*7+j*j)%3],m
    for i in range(-20,20):
        u = i/20
        yield 'rafter',timber((14*u,7.8,-14),(u,20.8,-1),.14)
        x = .7*i
        yield 'brass' if i%2 else 'red',block(x,x+.68,7.45,7.8,-14,-13.8)
    yield 'plate',block(-12,12,7.3,8,-11.3,-10.7)
    for i in range(-11,11):
        if i in (-1,0): continue
        for k in range(5):
            x = i+.2*k
            yield 'screen',block(x,x+.09,1.2,6.8,-11.06,-10.94)
        for h in (2,4,6.7):
            yield 'red',block(i,i+1,h,h+.16,-11.14,-10.86)
    for i in range(-10,11,2):
        if not i: continue
        yield 'post',block(i-.24,i+.24,1.2,7.3,-11.24,-10.76)
        for h,w in [(1.2,.48),(1.55,.36),(6.6,.36),(6.95,.55)]:
            yield 'brass',block(i-w,i+w,h,h+.35,-11-w,-11+w)
        for s in (-1,1):
            yield 'strut',timber((i,5.8,-11),(i+s,7.3,-11),.15)
    for j in range(6):
        yield 'tread',block(-1,1,0,.2*(j+1),-15+.5*j,-14.5+.5*j)


def theatre():
    yield 'ishi',block(-12,12,0,1,-12,12)
    for i in range(96):
        yield 'board',block(-12,12,1,1.2,i/4-12,i/4-11.75)
    for t in range(4):
        yield from place(face(),0,0,t)
    for z in (-4,0,4):
        top = 21-max(0,abs(z)-1)
        yield from place(pendant(top),0,z)
        if not z:
            for x in (-11,11):
                yield "mast",block(x-.25,x+.25,1.2,7.3,-.25,.25)
        if z:
            yield "purlin",block(-3.8,3.8,top,top+.32,z-.45,z+.45)
        for s in (-1,1):
            yield 'principal',timber((11*s,8.8,z),(.56*s,top-.35,z),.36)
            yield 'web',timber((.56*s,9.2,z),(6*s,8.8+(top-9.15)*5/10.44,z),.24)
        for j,w in enumerate((.42,.58,.45,.29,.14)):
            yield 'brass',block(-w,w,7.03-.15*j,7.18-.15*j,z-w,z+w)
    yield 'cap',block(-1.1,1.1,21,21.28,-1.1,1.1)
    for i in range(10):
        w = .85-.08*i
        yield 'brass',block(-w,w,21.28+i*.3,21.58+i*.3,-w,w)
    # Raised acting platform with a suspended checkerboard canopy and rear entrances.
    yield 'dais',block(-6,6,1.2,2,2,10)
    for i in range(4):
        yield 'tread',block(-2,2,1.2,1.4+.2*i,.4*i+.4,.4*i+.8)
    for x in (-5.6,5.6):
        for z in (2.4,9.6):
            yield 'red',block(x-.21,x+.21,2,6,z-.21,z+.21)
    for i in range(24):
        x = i*.5-6
        if not 3<=abs(x+.25)<=4.5:
            yield 'teal',block(x,x+.5,2,6,9,9.16)
        for j in range(16):
            yield 'red' if (i+j)%2 else 'brass',block(x,x+.5,6,6.2,2+j*.5,2.5+j*.5)
    for s in (-1,1):
        for i in range(8):
            x = s*(1.6+1.1*i)
            for j in range(10):
                yield 'mat',block(x-.5,x+.5,1.2,1.27,-10+j,-9.08+j)
        for j in range(7):
            w = (.38,.23,.12,.12,.24,.49,.08)[j]
            x = s*3.6
            yield 'brass',block(x-w,x+w,2+.24*j,2.24+.24*j,3-w,3+w)


def members():
    yield 'grass',block(-55,55,-2,0,-54,53)
    yield from place(theatre(),0,20,scale=2)
    for s in (-1,1):
        for z in (-34,-2):
            yield from place(theatre(),s*42,z,1 if s<0 else 3,.9)
    for i in range(43):
        yield 'path',block(-5,5,0,.04,-53+i,-52.04+i)
    for s in (-1,1):
        yield 'pool',block(*sorted([7*s,27*s]),0,.06,-48,-15)
        for i in range(8):
            x = 6*s
            z = -48+4*i
            yield 'post',block(x-.13,x+.13,0,5,z-.13,z+.13)
            for j in range(7):
                yield 'brass',block(x-.55,x+.55,1+.55*j,1.1+.55*j,z-.55,z+.55)
