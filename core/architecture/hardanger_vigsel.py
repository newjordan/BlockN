"""Vigsel — speculative Hardanger wedding hall like an upturned boat. Y up, metres."""
from itertools import product
from .woolhall import block, cut_stock, brace


def keel(pin=.1):
    """Pair of opposed stub tenons meeting inside one transverse port; top-driven dogs."""
    if not .06 <= pin <= .14:
        raise ValueError('dog half width')
    xs = [-.4,-.24,-pin,pin,.24,.4]
    ys = [30,30.3,30.42,30.78,30.9,31.2]
    zs = [-1,-.5-pin,-.5+pin,0,.5-pin,.5+pin,1]
    yield 'keel',cut_stock([-2,*xs,2],ys,zs,lambda i,j,k: not (
        j==2 and 2<=i<=4 or i==3 and k in (1,4)))
    for s in (-1,1):
        end = 0 if s<0 else 3
        grid = [-2,*zs[:4]] if s<0 else [*zs[3:],2]
        yield 'shoulder',cut_stock(xs,ys[1:-1],grid,lambda i,j,k: k==end or
            j==1 and 1<=i<=3 and not (i==2 and k==(2 if s<0 else 1)))
        yield 'dog',block(-pin,pin,30,31.2,s*.5-pin,s*.5+pin)


def crown(r):
    return 30.9-.42*(r-2)-.11*(r-2)**2


def strand(hand,r):
    # Each four-metre strip reverses the two ribs; swap levels only in clear air.
    t = r-2
    return hand*(2-abs(t%8-4)), .3*hand*max(-1,min(1,2-abs((t-2)%8-4)))*min(1,t,12-t)


def braid(x,s,hand):
    for j in range(2,14):
        m = block(-.4,.4,-.6,0,*sorted((s*j,s*(j+1))))
        for p in m.vertices:
            r = abs(p[2])
            shift,lift = strand(hand,r)
            p[0] += x+shift
            p[1] += crown(r)+lift
        yield m


def prow(s):
    # Climbing stem, recurved neck and gilt open jaws.
    for i in range(16):
        x = 36+.38*i
        m = block(*sorted((s*x,s*(x+.38))),-1.3,0,-.56,.56)
        for p in m.vertices:
            p[1] += 31.2+.24*(abs(p[0])-36)**2
        yield 'stem',m
    for i in range(7):
        x = s*(41.7-.22*i)
        yield 'stem',block(x-.6,x+.6,40+i*.6,40.6+i*.6,-.55,.55)
    yield 'head',block(*sorted((s*39.5,s*41.8)),43,45,-.7,.7)
    for y in (43,44.3):
        yield 'gold',block(*sorted((s*41.8,s*44)),y,y+.42,-.5,.5)
    for t in (-1,1):
        yield 'gold',block(s*41-.28,s*41+.28,44,44.56,t*.72-.05,t*.72+.05)


def members():
    yield 'fjord',block(-56,56,-1,0,-31,31)
    for x,z in product(range(-36,37,4),range(-20,21,4)):
        yield 'pile',block(x-.38,x+.38,-.6,2,z-.38,z+.38)
    for z in range(-20,21,4):
        yield 'sill',block(-38,38,2,2.6,z-.45,z+.45)
    for i in range(190):
        yield 'board',block(-38+i*.4,-37.6+i*.4,2.6,2.85,-21,21)
    for x in range(-34,35,4):
        for role,m in keel():
            yield role,m.apply_translation([x,0,0])
    for x in range(-32,33,8):
        for s,h in product((-1,1),repeat=2):
            for m in braid(x,s,h):
                yield 'warp' if h==1 else 'weft',m
    for s in (-1,1):
        yield from prow(s)
        for j in range(2,15):
            # Split the bearing at the change of slope, including the weave lift.
            for k in (j-1,j):
                if not 2<=k<14:
                    continue
                a,b = (j-.12,j) if k<j else (j,j+.12)
                m = block(-36,36,0,1,*sorted((s*a,s*b)))
                for p in m.vertices:
                    r = abs(p[2])
                    lift = abs(strand(1,r)[1])
                    p[1] = crown(k)+(r-k)*(crown(k+1)-crown(k))+(.52 if p[1] else lift)
                yield 'batten',m
        for j,i in product(range(32),range(180)):
            r = 1+j*13/32
            m = block(-36+.4*i,-35.6+.4*i,0,.16,*sorted((s*r,s*(r+13/32))))
            for p in m.vertices:
                a = max(2,abs(p[2]))
                k = int(a)
                p[1] += .52+crown(k)+(a-k)*(crown(k+1)-crown(k))
            yield 'copper' if j in (0,15,31) else 'shake' if j%2 else 'kawara',m
        yield 'ridge',block(-36,36,31.2,31.7,*sorted((0,s)))
        y = crown(14)-.6
        yield 'plate',block(-36,36,y-.65,y,s*14-.5,s*14+.5)
        for x in range(-34,35,4):
            yield 'mast',block(x-.4,x+.4,2.85,y-.65,s*14-.4,s*14+.4)
            for t in (-1,1):
                yield 'knee',brace(x,y-2.65,s*14,t*1.9,2)
            yield 'post',block(x-.26,x+.26,2.85,6,s*19-.26,s*19+.26)
        yield 'rail',block(-36,36,6,6.4,s*19-.32,s*19+.32)
        for j,i in product(range(12),range(144)):
            a = 14.5+.5*j
            m = block(-36+i*.5,-35.5+i*.5,0,.18,*sorted((s*a,s*(a+.5))))
            m.vertices[:,1] += 6.4+.49*(19.32-abs(m.vertices[:,2]))
            yield 'kawara',m
        for i in range(180):
            x = -36+i*.4
            yield 'stave',block(x,x+.4,2.85,5,s*18-.1,s*18+.1)
            yield 'grille',block(x,x+.09,5,7.01,s*18-.07,s*18+.07)
        for i,j in product(range(46),range(3)):
            x = -30+i*1.2
            z = s*(3.5+3.6*j)
            for t in (-1,1):
                yield 'foot',block(x,x+.44,2.85,3.27,z+t-.12,z+t+.12)
            yield 'pew',block(x,x+.55,3.27,3.42,z-1.46,z+1.46)
            yield 'back',block(x,x+.11,3.42,4.05,z-1.46,z+1.46)
        for i in range(70):
            a = .2*i
            top = crown(max(2,a+.2))-.6
            for t in (-1,1):
                yield 'gable',block(t*36-.12,t*36+.12,8 if a<2 else 2.85,top,
                                    *sorted((s*a,s*(a+.2))))
    for j in range(5):
        yield 'tread',block(26+j*.52,35,2.85+j*.19,3.04+j*.19,-7,7)
    yield 'altar',block(30,32,3.8,5,-3,3)
    yield 'gold',block(31,31.4,5,13,-.2,.2)
    yield 'gold',block(31,31.4,10,10.4,-2,2)
