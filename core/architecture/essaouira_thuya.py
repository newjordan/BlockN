"""Essaouira — imagined Atlantic merchants' court, cedar galleries and thuya combs."""
from math import pi
from .huanghe import turn
from .woolhall import cut_stock, block


def comb(flare=.08):
    """Two continuous backspans. Slide the fascia along Z before bedding the deck."""
    if not .04 <= flare <= .12:
        raise ValueError('tail flare')
    xs = [-2.5]
    for a in (-1.25,1.25):
        xs.extend([a-.36,a-.16,a+.16,a+.36])
    xs.append(2.5)
    beam = cut_stock(xs,[0,.36,.66],[22.6,23.4],lambda i,j,k:j or i not in (2,6))
    for a in (-1.25,1.25):
        arm = cut_stock([a-.36,a-.16,a+.16,a+.36],[-.64,0,.36],
                        [22.5,22.6,23.4,33.5],lambda i,j,k:not j or i==k==1)
        for m in (arm,beam):
            x,y,_ = m.vertices.T
            mask = (y==.36)&(abs(x-a)<.2)
            x[mask] += flare*(x[mask]-a)/.16
        yield 'thuya',arm
    yield 'comb',beam


def bay(gate):
    for level in range(5):
        h = 5*level
        if level:
            for role,m in comb():
                yield role,m.apply_translation([0,h,0])
            for j in range(20):
                z = 23.4+j*.505
                yield 'joist',block(-2.5,2.5,h,h+.5,z,z+.22)
                yield 'board',block(-2.5,2.5,h+.5,h+.66,z,z+.505)
            for j in range(19):
                x = (j-9)*.235
                for a,b,w in [(0,.21,.07),(.21,.82,.04),(.82,1,.08)]:
                    yield 'blue',block(x-w,x+w,h+.66+a,h+.66+b,22.91,23.09)
            yield 'gold',block(-2.32,2.32,h+1.66,h+1.78,22.88,23.12)
        if gate and not level:
            for z in (23,26,33):
                yield 'gatebeam',block(-2.5,2.5,3.7,4.36,z-.32,z+.32)
                for x in (-2.16,2.16):
                    yield 'gatepost',block(x-.31,x+.31,.66,3.7,z-.31,z+.31)
            yield 'lintel',block(-2.5,2.5,4.36,5,22.75,23.25)
            continue
        for a in (-1.25,1.25):
            for z in (26,33):
                yield 'cedar',block(a-.28,a+.28,h+.66,h+4.36,z-.28,z+.28)
        if level==4:
            yield 'tie',block(-2.5,2.5,24.36,25,23.25,33.5)
        yield 'pillar',block(-2.68,-2.32,h+.66,h+4.36,22.82,23.18)
        yield 'lintel',block(-2.5,2.5,h+4.36,h+5,22.75,23.25)
        # Stepped carved spandrels follow a parabolic intrados.
        for j in range(24):
            x = (j-12)*.19
            lo = h+4.24-1.42*((x+.095)/2.28)**2
            yield 'honey',block(x,x+.19,lo,h+4.36,22.89,23.11)
            yield 'blue',block(x,x+.19,lo-.09,lo,22.85,23.15)
        for side in (-1,1):
            a,b = sorted((side*.9,side*2.5))
            yield 'lime',block(a,b,h+.66,h+4.36,26.3,26.52)
            a,b = sorted((side*.96,side*2.5))
            yield 'lime',block(a,b,h+.66,h+4.36,33.5,33.8)
        yield 'lime',block(-.9,.9,h+3.3,h+4.36,26.3,26.52)
        for j in range(10):
            a = -.9+.18*j
            yield 'blue',block(a,a+.176,h+.66,h+3.3,26.32,26.46)
        for a,b in ((.66,1.68),(3.6,4.36)):
            yield 'lime',block(-.96,.96,h+a,h+b,33.5,33.8)
        for j in range(12):
            for s in (-1,1):
                m = block(-.96,.96,-.032,.032,33.66+s*.04,33.74+s*.04)
                x,y,_ = m.vertices.T
                y += h+1.79+.154*j+s*(.86-abs((j-5.5)*.154))*x
                yield 'screen',m
        yield 'partition',block(-2.5,-2.34,h+.66,h+4.36,26.52,33.5)
        yield 'header',block(-2.5,2.5,h+4.36,h+5,33.5,33.8)
    for a in (-1.25,1.25):
        for z in (23,28,33):
            m = block(a-.19,a+.19,25,26,z-.18,z+.18)
            _,y,v = m.vertices.T
            y[y==26] = 27.88-.5*abs(v[y==26]-28)
            yield 'king',m
    for s in (-1,1):
        for j in range(20):
            a = -2.5+j*.25
            for role,w,t,d in [('jade',.25,0,.14),('glaze',.07,.14,.08)]:
                m = block(a,a+w,t,t+d,*sorted((28,28+s*6.6)))
                m.vertices[:,1] += 28.3-.5*abs(m.vertices[:,2]-28)
                yield role,m
        for a in (-1.25,1.25):
            m = block(a-.19,a+.19,-.42,0,*sorted((28,28+s*6.6)))
            m.vertices[:,1] += 28.3-.5*abs(m.vertices[:,2]-28)
            yield 'rafter',m


def beacon():
    for i in range(6):
        h = 5*i+.66
        for a in (24,32):
            for b in (24,32):
                yield 'pillar',block(a-.34,a+.34,h,h+5,b-.34,b+.34)
        for z in (24,32):
            yield 'landing',block(24.34,31.66,h-.3,h,z-1.5,z+1.5)
        yield 'bridge',block(22.5,24.34,h-.3,h,23,25.5)
        for s in (-1,1):
            for j in range(12):
                z = 28+s*(j-5.5)*5/12
                y = h+(s+1)*1.25+(j+1)*2.5/12
                yield 'tread',block(*sorted((28,28+s*2)),y-.22,y,z-5/24,z+5/24)
        for s in (-1,1):
            for x in (False,True):
                p = (28+4*s-.3,28+4*s+.3)
                q = (23.66,32.34)
                yield 'honey',block(*(p if x else q),h+4.3,h+5,*(q if x else p))
    yield 'landing',block(24.34,31.66,30.36,30.66,22.5,25.5)
    for j in range(32):
        w = 6-j*.18
        yield 'jade',block(28-w,28+w,30.66+j*.28,30.94+j*.28,28-w,28+w)
    yield 'gold',block(27.84,28.16,39.62,42,27.84,28.16)


def members():
    yield 'sand',block(-39,39,-.5,.66,-39,39)
    common = list(bay(False))
    for k in range(4):
        yield from turn(beacon(),k*pi/2)
        for x in range(-20,21,5):
            parts = bay(True) if x==0 and k%2==0 else common
            yield from turn(((r,m.copy().apply_translation([x,0,0])) for r,m in parts),k*pi/2)
    for j in range(16):
        yield from turn([('blue',block(-.99,.99,.66,1.18,5,5.3))],j*pi/8)
    yield 'water',block(-3.5,3.5,.66,.91,-3.5,3.5)
