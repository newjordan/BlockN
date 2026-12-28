"""Punakha-inspired covered bazam between paired dzong gate courts (Y up)."""
from .dzong import tower, rabsel
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock


LANES = range(-4,5)
LOCKS = (-7,-3)


def bank_course(level):
    """Nine projecting tails, two transverse deadmen, flush hardwood drifts.

    Local bank lip Z=0; each successive lift advances 1.85 m into the gorge.
    """
    ys = [0,.4,.8]
    zs = [-9]+[z+d for z in LOCKS for d in (-.36,-.09,.09,.36)]+[1.85*(level+1)]
    for x in LANES:
        yield 'tail',cut_stock([x-.34,x-.09,x+.09,x+.34],ys,zs,
            lambda i,j,k: not (j and k%4 or i==1 and k%4==2))
    xs = [u+d for u in LANES for d in (-.09,.09)]
    for z in LOCKS:
        yield 'deadman',cut_stock([-5,*xs,5],ys[1:],[z-.36,z-.09,z+.09,z+.36],
                                  lambda i,j,k: not (i%2 and k==1))
        for x in LANES:
            yield 'drift',block(x-.09,x+.09,0,.8,z-.09,z+.09)


def gate():
    # Local Z increases away from the bridge. Court paving covers the tails.
    yield 'ishi',block(-23,23,-20,-6.4,0,20)
    for side in (-1,1):
        a,b = sorted((5*side,23*side))
        yield 'ishi',block(a,b,-6.4,-1.2,0,20)
        for role,m in place(tower(8,8,4),14*side,10):
            yield role,m.apply_translation([0,.8,0])
        a,b = sorted((5*side,5.3*side))
        yield 'post',block(a,b,-1.2,5.3,3,3.4)
    yield 'ishi',block(-5,5,-6.4,0,9,20)
    yield 'threshold',block(-5,5,0,.8,0,20)
    for i in range(8):
        for role,m in place(bank_course(i),0,0,2):
            yield role,m.apply_translation([0,-6.4+.8*i,0])
    for x in (-4,0,4):
        for role,m in place(rabsel(),x,3):
            yield role,m.apply_translation([0,5.6,0])
    yield 'lintel',block(-6,6,5.3,5.6,2.5,4)
    yield 'gold',block(-6,6,9.6,9.84,1,4)


def members():
    yield 'river',block(-31,31,-21,-18,-30,30)
    yield from place(gate(),0,30)
    yield from place(gate(),0,-30,2)
    for x in LANES:
        for a,b in ((-30,-17),(-17,17),(17,30)):
            yield 'girder',block(x-.33,x+.33,0,.65,a,b)
    for j in range(240):
        z = -30+j/4
        yield 'board',block(-4.6,4.6,.65,.8,z,z+.25)
    for s in (-1,1):
        x = 4*s
        for j in range(20):
            z = -30+j*3
            yield 'rail',block(x-.13,x+.13,2,2.18,z+.18,z+2.82)
            for k in range(11):
                u = z+.3+.24*k
                yield 'jade',block(x-.06,x+.06,.8,2,u-.05,u+.05)
        for j in range(21):
            z = -30+j*3
            yield 'post',block(x-.18,x+.18,.8,4.4,z-.18,z+.18)
            for i in range(3):
                w = .38+.3*i
                yield 'gold' if i==1 else 'vermilion',block(x-w,x+w,4.4+i*.2,4.6+i*.2,z-.22,z+.22)
    def pitch(x,z):
        return 7.7-.4*abs(x)
    for j in range(21):
        z = -30+j*3
        yield 'tie',block(-5.4,5.4,5,5.3,z-.18,z+.18)
        for x in (-5,-4,-3,-2,-1,-.25,.25,1,2,3,4,5):
            m = block(x-.1,x+.1,5.3,6,z-.12,z+.12)
            top = m.vertices[:,1]>5.4
            m.vertices[top,1] = pitch(m.vertices[top,0],z)-.25
            yield "strut",m
    for x in (-5,-4,-3,-2,-1,-.25,.25,1,2,3,4,5):
        yield slope("purlin",x-.12,x+.12,-30.4,30.4,lambda u,v:pitch(u,v)-.25,.25)
    for a in (-6,0):
        for j in range(121):
            z = -30+j*.5
            yield slope('rafter',a,a+6,z-.09,z+.09,pitch,.18)
        for j in range(240):
            z = -30+j*.25
            for i in range(24):
                x = a+i*.25
                yield slope('blue' if (i+j)%4 else 'slate',x,x+.25,z,z+.25,
                            lambda u,v:pitch(u,v)+.18,.12)
    yield 'ridge',block(-.16,.16,8,8.25,-30,30)
