"""Haeinsa-inspired Tripitaka court. Metres, Y up; south is -Z."""
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock

LEVELS = tuple(.32+.68*i for i in range(6))


def rack():
    """Shelf shoulders bear inside the standards; drop keys draw them tight."""
    depths = [-.45,-.14,.14,.45]
    for s in (-1,1):
        yield 'standard',cut_stock(sorted((1.1*s,1.24*s)),
            [0,*[v for y in LEVELS for v in (y,y+.14)],4.38],depths,
            lambda i,j,k: not (j%2 and k==1))
    for y in LEVELS:
        shelf = cut_stock([-1.44,-1.33,-1.24,-1.1,1.1,1.24,1.33,1.44],
                          [y,y+.14],[-.45,-.14,-.06,.06,.14,.45],
                          lambda i,j,k: i==3 or k in (1,3) or k==2 and i not in (1,5))
        v = shelf.vertices
        for s in (-1,1):
            lip = abs(v[:,0]-s*1.33)<1e-6
            v[lip,0] += s*.16*(v[lip,1]-y)
        yield 'shelf',shelf
        for s in (-1,1):
            key = block(*sorted((1.24*s,1.33*s)),y-.13,y+.29,-.06,.06)
            v = key.vertices
            lip = abs(v[:,0]-s*1.33)<1e-6
            v[lip,0] += s*.16*(v[lip,1]-y)
            yield 'kusabi',key
        for i in range(40):
            x = (i-19.5)*.054
            yield 'tablet' if i%5 else 'index',block(x-.022,x+.022,y+.14,y+.39,-.4,.4)


def wall(s):
    # Large low apertures on the south, large high apertures on the north.
    z = s*5
    for i in range(-7,8):
        x = 4*i
        if i==0:
            yield 'lintel',block(-1.8,1.8,3.9,5.4,z-.11,z+.11)
            continue
        for a,b in [(0,.48),(2.38,3.02),(4.92,5.4)]:
            yield 'plaster',block(x-1.8,x+1.8,a,b,z-.11,z+.11)
        for d,y in [(-1,1.43),(1,3.97)]:
            h = .84 if s==d else .46
            for t in (-1,1):
                yield 'sill',block(x-1.8,x+1.8,*sorted((y+t*h,y+t*.95)),z-.13,z+.13)
            for j in range(-11,12):
                u = x+j*.15
                yield 'lattice',block(u-.03,u+.03,y-h,y+h,z-.045,z+.045)
            for j in (-1,0,1):
                yield 'bar',block(x-1.8,x+1.8,y+j*h*.6-.03,y+j*h*.6+.03,z+.045,z+.105)


def hall():
    yield 'ishi',block(-31,31,-1,0,-6,6)
    for s in (-1,1):
        yield from wall(s)
        for i in range(5):
            yield 'tread',block(-2,2,-1,-.2*i,*sorted(((6+.4*i)*s,(6.4+.4*i)*s)))
        for i in range(-9,10):
            if i:
                yield from place(rack(),3*i,s*2.25)
        yield 'gable',block(*sorted((29.8*s,30.2*s)),0,5.4,-4.8,4.8)
        for j in range(10):
            w = 5-.45*j
            yield 'board',block(*sorted((29.85*s,30.15*s)),5.4+.3*j,5.7+.3*j,-w,w)
    for x in range(-30,31,4):
        for z in (-5,5):
            yield 'column',block(x-.2,x+.2,0,5.4,z-.2,z+.2)
        yield 'tie',block(x-.19,x+.19,5.4,5.8,-5.65,5.65)
        for z in (-3,0,3):
            yield 'strut',block(x-.14,x+.14,5.8,8.6-.56*abs(z),z-.15,z+.15)
    def roof(x,z):
        return 9-.56*abs(z)+.085*(abs(x)-29).clip(min=0)**2
    for z in (-5,-3,0,3,5):
        yield 'purlin',block(-31,31,8.6-.56*abs(z),8.84-.56*abs(z),z-.12,z+.12)
    for s in (-1,1):
        for j in range(-79,80):
            x = .4*j
            yield slope('rafter',x-.075,x+.075,*sorted((0,s*6.75)),lambda x,z: roof(x,z)-.16,.16)
            for k in range(14):
                yield slope('kawara',x-.2,x+.2,*sorted((s*k*.48,s*(k+1)*.48)),roof,.13)
        for j in range(-15,16):
            yield slope('ridge',2*j-1,2*j+1,*sorted((6.5*s,6.75*s)),roof,.25)
    for j in range(-79,80):
        yield slope('ridge',.4*j-.2,.4*j+.2,-.25,.25,lambda x,z: roof(x,z)+.13,.43)


def members():
    yield 'court',block(-36,36,-1.35,-1,-21,21)
    for s in (-1,1):
        yield from place(hall(),0,13*s)
