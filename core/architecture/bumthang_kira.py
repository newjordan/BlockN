"""Imagined Bumthang weaving monastery; three ascending terraces, metres Y up."""
from .garan import slope
from .kigumi import block
from .woolhall import cut_stock


def outrigger(t=.08):
    """Blue pine shoulder against outer jamb; drive tusk down behind inner face."""
    if not .04 <= t <= .12:
        raise ValueError('taper')
    yield 'jamb',cut_stock([-.45,-.18,.18,.45],[-1,-.3,.3,4.5],[-.4,.4],
                          lambda i,j,k:(i,j)!=(1,1))
    def rake(m):
        for v in m.vertices:
            if v[2]==-.62:
                v[2] -= t*v[1]
        return m
    arm = cut_stock([-.34,-.18,-.11,.11,.18,.34],[-.45,-.3,.3,.45],
                    [-1,-.62,-.4,.4,2.9],lambda i,j,k:k==3 or
                    (0<i<4 and j==1 and (i,k)!=(2,1)))
    yield 'arm',rake(arm)
    yield 'tusk',rake(block(-.11,.11,-.65,.65,-.62,-.4))


def place(parts,x,y,z):
    for role,m in parts:
        yield role,m.apply_translation([x,y,z])


DYES = ('madder','turquoise','saffron','indigo')


def kira(seed):
    """Diamond repeat built pick by pick on a hanging panel."""
    for i in range(11):
        for j in range(22):
            ring = abs(i-5)+abs(j%11-5)
            yield DYES[(seed+ring//2)%4],block(.15*i-.825,.15*i-.675,.15*j,.15*j+.15,0,.045)


def rabsel(seed):
    for h in (.45,3.7,4.05):
        yield 'madder',block(-3,3,h,h+.28,2.35,2.85)
        yield 'saffron',block(-3,3,h+.1,h+.18,2.85,2.92)
    for i in range(-4,5):
        x = .66*i
        yield 'pine',block(x-.1,x+.1,.73,3.7,2.5,2.75)
        for y in (.73,3.3):
            yield 'turquoise',block(x-.18,x+.18,y,y+.4,2.45,2.8)
        if i<4:
            yield 'indigo',block(x+.1,x+.56,.73,3.7,2.52,2.56)
    for s in (-1,1):
        yield 'pine',block(2.88*s-.1,2.88*s+.1,.45,4.33,.4,2.35)
    yield from place(kira(seed),0,.55,2.93)


def loom(seed):
    for s in (-1,1):
        yield 'pine',block(s-.1,s+.1,0,3.8,-.12,.12)
        yield 'sill',block(s-.2,s+.2,0,.2,-1,1)
    for h in (.26,3.56):
        yield 'saffron',block(-.9,.9,h-.09,h+.09,-.1,.1)
    yield from place(kira(seed),0,.26,.1)
    yield 'board',block(-1,1,0,.52,1.2,1.65)


def hall(n,levels):
    w = 6*n+3
    for l in range(levels):
        y = 5.5*l
        for j in range(32):
            z = -16+.5*j
            yield 'board',block(-w,w,y-1,y-.75,z,min(-.4,z+.495))
        yield 'plaster',block(-w,w,y-.75,y+4.5,-16,-15.3)
        for s in (-1,1):
            yield 'plaster',block(s*(w-.35)-.35,s*(w-.35)+.35,y-.75,y+4.5,-15.3,-.4)
        for x in range(-w,w+1,6):
            yield from place(outrigger(),x,y,0)
            yield 'tie',block(x-.25,x+.25,y+3.9,y+4.5,-15.3,-.4)
            for z in (-12,-6):
                yield 'pine',block(x-.28,x+.28,y-.75,y+3.9,z-.28,z+.28)
            if x<w:
                if l==0:
                    if x!=-3:
                        yield 'plaster',block(x+.45,x+5.55,y-1,y+4.5,-.4,.4)
                else:
                    yield from place(rabsel(x+l),x+3,y,0)
                    yield 'board',block(x+.34,x+5.66,y+.22,y+.45,.4,2.85)
                for z in (-11,-5):
                    yield from place(loom(x+z),x+3,y-.75,z)
        if l:
            yield "tie",block(-w,w,y+4.33,y+4.5,2.35,2.85)
    h = levels*5.5-1
    yield 'madder',block(-w-.5,w+.5,h,h+1,-16,2)
    for z in (-14,-7,0):
        top = h+5-.32*abs(z+7)
        yield "pine",block(-w-3,w+3,top-.35,top,z-.18,z+.18)
    for x in range(-w,w+1,3):
        for z in (-14,-7,0):
            yield 'pine',block(x-.18,x+.18,h+1,h+4.65-.32*abs(z+7),z-.18,z+.18)
    for s in (-1,1):
        for x in (-w-2.8,w+2.8):
            yield slope("rafter",x-.2,x+.2,min(-7,-7+s*12),max(-7,-7+s*12),lambda x,z:h+5-.32*s*(z+7),.32)
        def pitch(x,z):
            return h+5-.32*s*(z+7)
        for x in range(-w,w+1,3):
            yield slope('rafter',x-.2,x+.2,min(-7,-7+s*12),max(-7,-7+s*12),pitch,.32)
        for i in range(-2*w-6,2*w+6):
            for j in range(16):
                z = -7+s*(j+.5)*.75
                yield slope('kawara',i*.5,i*.5+.497,z-.375,z+.375,lambda x,z:pitch(x,z)+.32,.12)
    yield 'ridge',block(-w-3,w+3,h+5.44,h+5.88,-7.25,-6.75)
    for j in range(8):
        a = .85-.09*j
        yield 'saffron',block(-a,a,h+5.88+.45*j,h+6.33+.45*j,-7-a,-7+a)


def members():
    for i in range(3):
        z,y = 30-30*i,9*i
        yield 'ishi',block(-40+6*i,40-6*i,-5,y-1,z-19,z+6)
        yield from place(hall(5-i,2+i),0,y,z)
        if i<2:
            for s in (-1,1):
                for j in range(30):
                    x = s*(38-6*i-j*.10)
                    yield 'approach',block(x-2,x+2,-5,y-1+.3*(j+1),z-.8*(j+1),z-.8*j)
