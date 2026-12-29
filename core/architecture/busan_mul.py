"""Busan Mul — speculative Korean tide bridge with three audience halls, Y up."""
from .woolhall import block, cut_stock


def bracket(w=.09):
    """Two half-depth housings, pinned independently through the cantilever."""
    if not .05 <= w <= .14:
        raise ValueError('pin half width')
    x = [-.36,-w,w,.36]
    z = [-2,*[a+b for a in (-1,1) for b in (-.4,-w,w,.4)],2]
    yield 'arm',cut_stock(x,[0,.4,.8],z,lambda i,j,k:
                          (not j or k in (0,4,8)) and not (i==1 and k in (2,6)))
    for a in (-1,1):
        yield 'rail',cut_stock([-2,*x,2],[0,.4,1],[a-.4,a-w,a+w,a+.4],
                               lambda i,j,k: (j or i in (0,4)) and not (i==2 and k==1))
        yield 'pin',block(-w,w,-.18,1.18,a-w,a+w)


def height(x,z):
    r = max(abs(x)-4,abs(z))
    return 16+.072*(10-r)**2+2.4*(abs(x)/14)**4*(abs(z)/10)**3


def tile(x,z):
    m = block(x,x+.25,0,.21,z,z+.5)
    for v in m.vertices:
        v[1] += height(v[0],v[2])
    return m


def hall():
    for x in range(-10,11,4):
        for s in (-1,1):
            z = s*6
            yield 'pillar',block(x-.48,x+.48,6,14,z-.48,z+.48)
            for role,m in bracket():
                yield role,m.apply_translation((x,14,z))
            for a in (-1,1):
                b = z+a
                for d in (-1,1):
                    yield 'jade',block(x+d-.45,x+d+.45,15,15.5,b-.4,b+.4)
                yield 'gold',block(x-2,x+2,15.5,16,b-.38,b+.38)
        yield 'tie',block(x-.3,x+.3,16,16.6,-7,7)
        for z in range(-6,7,2):
            prop = block(x-.19,x+.19,16.6,height(x,z),z-.19,z+.19)
            for v in prop.vertices:
                if v[1]>16.6:
                    v[1] = height(v[0],v[2])
            yield 'strut',prop
    for i in range(-56,56):
        for j in range(-20,20):
            yield ('kawara','cap')[i%3==0],tile(i/4,j/2)
    for i in range(-16,16):
        yield 'crest',block(i/4,(i+1)/4,23.39,24, -.28,.28)
    for s in (-1,1):
        for i in range(6):
            z = s*(1.5+i*.68)
            for j in range(-12,12):
                if j not in (-1,0):
                    yield 'seat' if i%2 else 'bench',block(j,j+1,6,6+.31*(i+1),z-.34,z+.34)


def members():
    yield 'sea',block(-52,52,-1,0,-19,19)
    for x in range(-46,47,4):
        for z in (-6,0,6):
            yield 'ishi',block(x-.9,x+.9,-1,1,z-.9,z+.9)
            yield 'pile',block(x-.6,x+.6,1,4.4,z-.6,z+.6)
        yield 'sill',block(x-.5,x+.5,4.4,5.2,-8,8)
    for z in range(-8,9):
        yield 'nuki',block(-48,48,5.2,5.8,z-.24,z+.24)
    for i in range(-192,192):
        yield 'board',block(i/4,(i+1)/4,5.8,6,-8.4,8.4)
        for z in (-8,8):
            yield 'baluster',block(i/4,i/4+.11,6,7.2,z-.08,z+.08)
    for z in (-8,8):
        yield 'jade',block(-48,48,7.2,7.42,z-.16,z+.16)
    for a in (-32,0,32):
        for role,m in hall():
            yield role,m.apply_translation((a,0,0))
    for s in (-1,1):
        for i in range(30):
            a,b = sorted([s*(48+.32*i),s*(48+.32*(i+1))])
            yield 'tread',block(a,b,-1,6-.2*i,-8,8)
