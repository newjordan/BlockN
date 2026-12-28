"""Paro Chhu festival crossing, Bhutan-inspired. Conjectural butterfly stacks, Y up."""
from .dzong import tower
from .garan import place, slope
from .hida import timber
from .kigumi import block
from .woolhall import cut_stock

KEYS = (-9,-3)
ROWS = range(-6,7,2)


def flare(m):
    x,_,z = m.vertices.T
    for centre in KEYS:
        edge = abs(abs(x-centre)-.16)<1e-7
        x[edge] = centre+(x[edge]-centre)*(1+abs(z[edge])*2)
    return m


def stack():
    # Each course bears on a raised transverse tooth in the preceding pair.
    # Two full-depth bow ties prevent the halves from spreading apart.
    for n in range(8):
        y = n-8
        xs = [-12,-9.16,-8.84,-6.4,-5.6,-3.16,-2.84,2.25*(n+1)]
        for side in (-1,1):
            def keep(i,j,k):
                if i in (1,5) and k==(side<0):
                    return False
                if j==0 and n and i==3:
                    return False
                return j<2 or i==3
            m = cut_stock(xs,[y,y+.2,y+1]+([y+1.2] if n<7 else []),
                          sorted([0,.4*side,.85*side]),keep)
            yield 'tail' if side<0 else 'mate',flare(m)
    for x in KEYS:
        yield 'butterfly',flare(cut_stock([x-.16,x+.16],[-8,0],[-.4,0,.4],lambda *_: True))


def bank():
    yield 'ishi',block(-15,0,-20,-8,-10,10)
    for z in ROWS:
        yield from place(stack(),0,z)
    yield 'threshold',block(-12,0,0,1,-9,9)
    for x in (-11,-6,-1):
        yield 'lintel',block(x-.55,x+.55,6,7,-9,9)
        for z in (-8,-4,4,8):
            yield 'post',block(x-.42,x+.42,1,5.45,z-.42,z+.42)
            yield 'gold',block(x-.5,x+.5,5.45,5.65,z-.72,z+.72)
            yield 'vermilion',block(x-.55,x+.55,5.65,6,z-1,z+1)
    for role,m in place(tower(6,8,3),-6,0):
        yield role,m.apply_translation([0,9,0])


def arcade():
    for x in range(-24,25,3):
        for z in (3,6):
            yield 'post',block(x-.14,x+.14,1,4.55,z-.14,z+.14)
            for j in range(3):
                a = .24+.18*j
                yield 'gold' if j==1 else 'vermilion',block(x-.17,x+.17,4.55+.15*j,4.7+.15*j,z-a,z+a)
        yield 'lintel',block(x-.18,x+.18,5,5.32,2.35,6.65)
        if x==24:
            continue
        for y in (1.16,2.2):
            yield 'vermilion',block(x+.14,x+2.86,y,y+.14,5.92,6.08)
        for j in range(12):
            u = x+.29+.22*j
            yield 'gold',block(u-.04,u+.04,1.3,2.2,5.96,6.04)
        for j in range(10):
            u = x+.3*j
            yield 'fascia',block(u,u+.29,4.71,5,6.65,6.74)
    for z in (3,4.5,6):
        yield 'purlin',block(-24,24,5.32,6.28-.5*abs(z-4.5),z-.1,z+.1)
    for s in (-1,1):
        for j in range(10):
            a,b = sorted(4.5+s*.25*k for k in (j,j+1))
            def pitch(x,z):
                return 6.28-.5*abs(z-4.5)
            for i in range(120):
                x = -24+.4*i
                yield slope('rafter',x,x+.1,a,b,pitch,.15)
            for i in range(192):
                x = -24+.25*i
                yield slope('shake',x,x+.25,a,b,lambda x,z:pitch(x,z)+.15,.09)


def members():
    yield 'river',block(-24,24,-20,-18,-16,16)
    yield from place(bank(),-24,0)
    yield from place(bank(),24,0,2)
    for z in ROWS:
        for a,b in [(-24,-8),(-8,8),(8,24)]:
            yield 'girder',block(a,b,0,.8,z-.45,z+.45)
    for i in range(192):
        x = -24+i*.25
        yield 'board',block(x,x+.25,.8,1,-6.6,6.6)
    for turn in (0,2):
        yield from place(arcade(),0,0,turn)
    for x in range(-21,22,3):
        for i in range(15):
            z = -3+.4*i
            def sag(t):
                return 4.14+.09*t*t
            yield 'cord',timber((x,sag(z),z),(x,sag(z+.4),z+.4),.018)
            yield slope(('blue','fascia','vermilion','jade','gold')[i%5],x-.02,x+.02,z,z+.37,
                        lambda x,t:sag(t)-.56,.56)
