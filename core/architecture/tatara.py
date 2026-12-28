"""Mountain ironworks study. Y up, metres. Open smoke slot above the clay hearth."""
from .kigumi import block, wedged_bent
from .tomioka import pitched


def bent(z):
    yield from wedged_bent(10,z,.32,8)
    yield 'beam', block(-10.3,10.3,8,8.4,z-.18,z+.18)
    yield from wedged_bent(1.8,z,8.4,15)
    yield 'crown', block(-2.2,2.2,15,15.4,z-.18,z+.18)
    for s in (-1,1):
        x = s*10
        yield 'ishi', block(x-.45,x+.45,0,.32,z-.45,z+.45)
        for a,b,h,base in [(2,10,13.4,8.4),(0,1.8,16.3,15.4)]:
            yield 'principal', pitched(s*a,s*b,h,.32,z-.16,z+.16)
            for u in ([2,6,9.6] if a else [1.4]):
                prop = block(*sorted((s*u,s*(u+.32))),base,h,z-.16,z+.16)
                top = prop.vertices[:,1]>base+.1
                prop.vertices[top,1] -= abs(prop.vertices[top,0])*.5
                yield 'jack', prop


def roof(start, end, height, length):
    # Bevel both purlin faces to the same pitch as the principals.
    for s in (-1,1):
        for x in range(start,end,2):
            if end==4 and x==2:
                x = 1.55
            yield 'keta', pitched(s*x,s*(x+.2),height,.22,-length,length)
        for i in range(-3*length,3*length):
            z = i/3
            yield 'taruki', pitched(s*start,s*end,height+.22,.16,z,z+.1)
            for j in range(start*2,end*2):
                yield 'bark' if (i+j)%3 else 'cedar', pitched(s*j/2,s*(j+1)/2,height+.38,.14,z,z+1/3)


def bellows(s, slope):
    """Opposed tread platforms. Leather folds follow the rocking board soffit."""
    x = 3*s
    yield 'sole', block(x-.8,x+.8,0,.18,-2.4,2.4)
    def skew(m, high=False):
        mask = m.vertices[:,1]>.8 if high else slice(None)
        m.vertices[mask,1] += slope*m.vertices[mask,2]
        return m
    yield "fulcrum", skew(block(x-.74,x+.74,.18,.85,-.075,.075),True)
    yield 'rocker', skew(block(x-.75,x+.75,.85,.98,-2.4,2.4))
    for i in range(-11,12):
        yield 'tread', skew(block(x-.74,x+.74,.98,1.02,i*.2-.04,i*.2+.04))
    for d in (-1,1):
        a,b = sorted((d*.075,d*2.32))
        for edge in (x-.74,x+.68):
            yield 'hide', skew(block(edge,edge+.06,.18,.85,a,b),True)
        yield 'hide', skew(block(x-.68,x+.68,.18,.85,*sorted((d*2.26,d*2.32))),True)
        yield 'duct', block(*sorted((s*1.24,s*2.26)),.18,.46,a,b)
        for i in range(5):
            z = d*(.3+.4*i)
            yield 'tuyere', block(*sorted((s*.6,s*1.24)),.24,.4,z-.08,z+.08)


def forge(slope=.16):
    if abs(slope)>.22:
        raise ValueError('tread travel')
    yield 'hearth', block(-.9,.9,0,.24,-2.2,2.2)
    yield 'bloom', block(-.6,.6,.24,1.25,-2,2)
    for s in (-1,1):
        yield from bellows(s,s*slope)
        yield 'clay', block(-.9,.9,.24,1.48,*sorted((2*s,2.2*s)))
        left,right = sorted((.6*s,.9*s))
        last = -2
        for i in range(10):
            z = (-1 if i<5 else 1)*(.3+.4*(4-i if i<5 else i-5))
            yield 'clay', block(left,right,.24,.4,last,z-.08)
            last = z+.08
        yield 'clay', block(left,right,.24,.4,last,2)
        for j in range(6):
            yield 'clay', block(left,right,.4+j*.18,.58+j*.18,-2,2)


def shed():
    for z in range(-15,16,3):
        yield from wedged_bent(3,z,.24,4)
        yield 'lintel', block(-3.2,3.2,4,4.3,z-.15,z+.15)
        for s in (-1,1):
            yield 'ishi', block(s*3-.34,s*3+.34,0,.24,z-.34,z+.34)
            yield 'principal', pitched(0,s*3,5.8,.24,z-.12,z+.12)
        yield 'king', block(-.1,.1,4.3,5.75,z-.1,z+.1)
        for s in (-1,1):
            heel = block(*sorted((s*2.64,s*2.96)),4.3,5,z-.12,z+.12)
            top = heel.vertices[:,1]>4.4
            heel.vertices[top,1] = 5.8-abs(heel.vertices[top,0])*.5
            yield "heel", heel
    yield from roof(0,4,6.04,16)
    for s in (-1,1):
        for u in (1.2,2.55):
            x = s*u
            for z in range(-15,16,3):
                yield 'stanchion', block(x-.08,x+.08,0,3.22,z-.08,z+.08)
        for j in range(4):
            h = .28+j*.8
            for u in (1.33,2.42):
                x = s*u
                yield 'rail', block(x-.05,x+.05,h-.14,h,-15,15)
            for i in range(-60,60):
                z = i/4
                yield 'board', block(*sorted((1.28*s,2.47*s)),h,h+.06,z,z+.22)
                for k in range(3):
                    x = s*(1.48+.38*k)
                    yield 'coal', block(x-.16,x+.16,h+.06,h+.32+.06*((i+k)%4),z,z+.19)


def members():
    yield 'floor', block(-23,23,-.24,0,-21,21)
    for z in range(-18,19,3):
        if z:
            yield from bent(z)
    yield from roof(2,12,13.72,19)
    yield from roof(0,4,16.62,20)
    yield 'ridge', block(-.18,.18,17.14,17.46,-20,20)
    for s in (-1,1):
        for i in range(7):
            h = 12.94+.18*i
            yield 'louvre', block(s*2.05-.05,s*2.05+.05,h,h+.11,-18,18)
        for z in range(-18,18,3):
            if z in (-3,0):
                continue
            for i in range(19):
                h = .12+i*.32
                yield 'siding', block(s*10.05-.05,s*10.05+.05,h,h+.3,z+.2,z+2.8)
        for role,m in shed():
            yield role,m.apply_translation([18*s,0,0])
    yield from forge()
