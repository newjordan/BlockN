"""Aizu Byakkotai — imagined seven-house archery muster, metres, Y up."""
from .kigumi import block, sori, tokyo
from .woolhall import cut_stock
from .bonsho import rod


def rack(stop=0, flare=.09):
    """Drop the tongue down an open-ended way, then drive a lateral square pin."""
    if stop not in range(5):
        raise ValueError('No pin station')
    levels = [0]+[1+.55*i+d for i in range(5) for d in (-.07,.07)]+[4.5]
    z = [0,.12,.26,.38,.58]
    post = cut_stock([-.42,-.1,.1,.42],levels,z,
                     lambda i,j,k: not ((i==1 and k<3) or (j%2 and k==1)))
    arm = cut_stock([-.1,.1],[-.22,-.07,.07,.22,.39],[-1,-.84,-.55,-.4,*z[:4]],
                    lambda i,j,k: (j<3 and not (j==1 and k==5)) or (j==3 and k in (0,2)))
    for mesh,s in ((post,.09),(arm,flare)):
        for p in mesh.vertices:
            if abs(p[0])==.1 and p[2]>0:
                p[0] *= 1+s*p[2]/.038
    h = 1+.55*stop
    yield 'way',post
    yield 'arm',arm.apply_translation([0,h,0])
    yield 'pin',block(-.56,.56,h-.07,h+.07,.12,.26)


def stand(stop):
    for x in (-.7,.7):
        for role,m in rack(stop):
            yield role,m.apply_translation([x,0,0])
    # The inner edges of the two cradles carry the parabolic belly.
    for i in range(-10,10):
        limb = block(.12*i,.12*(i+1),0,.08,-.76,-.64)
        for p in limb.vertices:
            p[1] += 1.22+.55*stop+.33*(p[0]**2-.36)
        yield 'grip' if -4<=i<-1 else 'yumi',limb
    h = 1.62+.55*stop
    yield 'string',block(-1.2,1.2,h,h+.015,-.71,-.69)


def gallery(n):
    for x in range(-9,10,3):
        for z in (-6,0,6):
            yield 'ishi',block(x-.56,x+.56,-.7,0,z-.56,z+.56)
            yield 'pillar',block(x-.22,x+.22,0,5*n+.36,z-.22,z+.22)
    for j in range(n):
        y = 5*j
        for z in ((-6,0,6) if not j else (0,)):
            yield 'nuki',block(-9.6,9.6,y,y+.34,z-.16,z+.16)
        for k in range(56):
            z = -7+.25*k
            yield 'board',block(-9.4,9.4,y+.34,y+.5,z,z+.248)
        for i in range(-3,3):
            x = 3*i+1.5
            for role,m in stand((i+j+3)%5):
                yield role,m.apply_translation([x,y+.5,5])
            yield 'paper',block(x-1.3,x+1.3,y+.5,y+5,5.93,6.07)
            for k in range(9):
                u = x-1.2+.3*k
                yield 'renji',block(u,u+.05,y+.5,y+5,5.87,6.13)
                yield 'baluster',block(u,u+.075,y+.5,y+1.44,-7,-6.9)
            for k in range(6):
                v = y+.8+.72*k
                yield 'renji',block(x-1.5,x+1.5,v,v+.06,5.85,6.15)
            yield 'tie',block(x-1.64,x-1.36,y+4.68,y+5,-7,7)
        yield 'rail',block(-9.5,9.5,y+1.44,y+1.59,-7.06,-6.84)
        for s in (-1,1):
            for z in (-6,0):
                yield 'brace',rod((9*s,y+.5,z),(9*s,y+5,z+6),.126)
            yield 'nuki',block(-9.6,9.6,y+5,y+5.36,6*s-.17,6*s+.17)
            for k in range(-9,10):
                yield from tokyo(k,y+5.36,6*s,s)
        if j<n-1:
            for s in (-1,1):
                for k in range(88):
                    m = block(-11+.25*k,-10.75+.25*k,0,.15,6,9)
                    for p in m.vertices:
                        p[1] += y+6.2-.38*(p[2]-6)+.53*(p[0]/11)**8
                        p[2] *= s
                    if s<0:
                        m.invert()
                    yield 'kawara',m
    y = 5*n+1
    for x in range(-9,10,3):
        yield 'tie',block(x-.16,x+.16,y-.24,y,-9,9)
        if abs(x)<=6:
            for z in (-4,4):
                yield 'pillar',block(x-.16,x+.16,y,y+4,z-.16,z+.16)
                yield 'brace',rod((x,y,z/4),(x,y+3.6,z),.14)
            yield 'tie',block(x-.15,x+.15,y+6.7,y+7,-6,6)
            if abs(x)<=3:
                yield 'pillar',block(x-.16,x+.16,y+7,y+11.8,-.16,.16)
                for s in (-1,1):
                    yield 'brace',rod((x,y+7,4*s),(x,y+11.6,0),.14)
    for z in (-4,4):
        yield 'nuki',block(-6.3,6.3,y+3.7,y+4,z-.16,z+.16)
    yield from sori(11,9,5,4,5*n+1,11)
    yield 'plaster',block(-6,6,5*n+4.95,5*n+7,-4,4)
    yield from sori(8,6,5.95,5,5*n+7,10)
    yield 'ridge',block(-2.5,2.5,5*n+12,5*n+12.56,-.2,.2)
    for s in (-1,1):
        yield 'gold',rod((2*s,5*n+12.4,0),(2.65*s,5*n+14,0),.23)


def members():
    for i in range(-3,4):
        for role,m in gallery(5-abs(i)):
            yield role,m.apply_translation([23*i,0,-4*abs(i)])
        for k in range(-3,3):
            x = 23*i+3*k+1.5
            yield 'stake',block(x-.1,x+.1,-.7,2,-46,-45.8)
            for j in range(5):
                z = -45.8+.06*j
                yield ('gold' if j==4 else 'paper' if j%2 else 'ink'),rod((x,2,z),(x,2,z+.06),1-.2*j)
