"""Winter brewery. Metres, Y up; pressing at the street, kōji at the rear."""
from math import sin, cos, tau
from .kigumi import block, wedged_bent
from .suisya import shaft
from .tomioka import pitched


def vat(x, z):
    """Thirty-two radial bevels; bamboo hoops follow the same polygon as the staves."""
    def sector(i, inner, outer, low, high):
        m = block(inner,outer,low,high,0,1)
        for v in m.vertices:
            a = tau*(i+v[2])/32
            v[0],v[2] = x+v[0]*cos(a), z+v[0]*sin(a)
        return m
    for i in range(32):
        yield ('cedar' if i%2 else 'stave'), sector(i,1.34,1.44,0,2.7)
        for h in (.18,.48,1.35,2.25,2.52):
            yield 'hoop', sector(i,1.44,1.49,h,h+.095)
    for role,a,b in [('bottom',0,.12), ('mash',.12,2.12)]:
        m = shaft(0,0,a,b,1.34)
        m.vertices[:] = m.vertices[:,[0,2,1]] * [1,1,-1]
        yield role, m.apply_translation([x,0,z])


def press(z):
    """Fune press, static loaded position. Overhead stop pin, ram and hung stone."""
    for s in (-1,1):
        c = z+s*.32
        yield 'cheek', block(-.26,.26,0,2.64,c-.12,c+.12)
        yield 'sling', block(4.94,5.06,.64,2.12,z+s*.22-.02,z+s*.22+.02)
    yield 'pivot', shaft(0,2.23,z-.56,z+.56,.11)
    yield 'lever', block(-.42,5.38,1.8,2.12,z-.2,z+.2)
    yield 'strap', block(4.94,5.06,2.12,2.18,z-.24,z+.24)
    yield 'saddle', block(4.6,5.4,.54,.64,z-.45,z+.45)
    for s in (-1,1):
        yield 'weight', block(4.6,5.4,.64,1.28,*sorted((z+s*.24,z+s*.45)))
    yield 'ram', block(.84,1.16,1.16,1.8,z-.16,z+.16)
    yield 'lid', block(.55,1.45,1,1.16,z-.8,z+.8)
    yield 'bottom', block(.45,1.55,0,.14,z-.9,z+.9)
    for s in (-1,1):
        x = 1+s*.5
        yield 'cedar', block(x-.05,x+.05,.14,1.1,z-.9,z+.9)
        yield 'cedar', block(.55,1.45,.14,1.1,*sorted((z+s*.8,z+s*.9)))
    for j in range(10):
        yield 'bag', block(.55,1.45,.14+j*.086,.226+j*.086,z-.8,z+.8)


def loft(y):
    for z in range(8,33,4):
        for x in (-7.4,-2.6,2.6,7.4):
            yield 'prop', block(x-.16,x+.16,y-3.2,y-.44,z-.16,z+.16)
        yield 'summer', block(-7.72,7.72,y-.44,y-.14,z-.16,z+.16)
    for j in range(31):
        x = (j-15)*.5
        yield 'joist', block(x-.06,x+.06,y-.14,y-.05,7.8,32.16)
    for j in range(120):
        z = 7.8+j*.2
        yield 'board', block(-7.72,7.72,y-.05,y,z,z+.2)
    for x in (-6,-4,4,6):
        for z in range(10,32,4):
            for d in (-.54,.54):
                yield 'trestle', block(x-.55,x+.55,y,y+.84,z+d-.06,z+d+.06)
            yield 'tray', block(x-.64,x+.64,y+.84,y+.93,z-1,z+1)
            yield 'rice', block(x-.6,x+.6,y+.93,y+.99,z-.96,z+.96)


def members():
    yield 'floor', block(-8.5,8.5,-.25,0,-32.5,32.5)
    for y in (3.2,6.4):
        yield from loft(y)
    # Side-by-side ladders, the upper flight starts on a projecting landing.
    yield 'landing', block(-.2,2,3.06,3.2,6.4,7.8)
    for x in (.1,1.7):
        yield 'prop', block(x-.09,x+.09,0,3.06,6.5,6.68)
    for x,y in ((-1,0),(1,3.2)):
        for d in (-.5,.5):
            yield 'rail', block(x+d-.05,x+d+.05,y,y+4,7.64,7.8)
        for j in range(1,11):
            h = y+.32*j
            yield 'tread', block(x-.45,x+.45,h-.07,h,7.58,7.8)
    for z in range(-30,-19,4):
        for s in (-1,1):
            for r,m in press(z):
                yield r,m.apply_transform([[s,0,0,1.6*s],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
    for z in range(-18,6,4):
        for x in (-6,-2,2,6):
            yield from vat(x,z)
    for z in range(-32,33,4):
        yield from wedged_bent(8,z,.28,9.6)
        yield 'tie', block(-8.25,8.25,9.6,10,z-.18,z+.18)
        for x in range(-8,9,2):
            if not x:
                for s in (-1,1):
                    yield 'king', pitched_head(s,z)
                continue
            m = block(x-.13,x+.13,10,14.5,z-.13,z+.13)
            for v in m.vertices:
                if v[1]>10:
                    v[1] -= abs(v[0])/2
            yield 'strut', m
    for s in (-1,1):
        x = 8*s
        for z in range(-32,33,4):
            yield 'ishi', block(x-.36,x+.36,0,.28,z-.36,z+.36)
            if z==32:
                continue
            for j in range(18):
                a = z+.2+j*.2
                yield 'sill', block(x-.1,x+.1,0,3,a,a+.2)
            yield 'plaster', block(x-.09,x+.09,3,7,z+.2,z+3.8)
            yield 'plaster', block(x-.09,x+.09,8.6,9.6,z+.2,z+3.8)
            for j in range(15):
                a = z+.3+j*.24
                yield 'renji', block(x-.12,x+.12,7,8.6,a,a+.06)
        for j in range(5):
            yield 'purlin', pitched(s*max(0,2*j-.14),s*(2*j+.14),14.5,.24,-33,33)
        for j in range(-55,56):
            yield 'rafter', pitched(0,s*9,14.74,.16,j*.6-.06,j*.6+.06)
        for z in range(-33,33):
            for j in range(18):
                yield 'kawara', pitched(s*j/2,s*(j+1)/2,14.9,.14,z,z+1)
        c = 32.3*s
        for d in (-1,1):
            yield 'sill', block(*sorted((2*d,8*d)),0,4,c-.1,c+.1)
            yield 'plaster', block(*sorted((0,8*d)),4,10,c-.1,c+.1)
            for j in range(40):
                m = pitched(d*j*.2,d*(j+1)*.2,14.8,.1,c-.1,c+.1)
                m.vertices[m.vertices[:,1]+abs(m.vertices[:,0])*.5<14.85,1] = 10
                yield 'gable', m
            for h in (4,7,10):
                yield 'sill', block(*sorted((0,8*d)),h,h+.22,*sorted((c+s*.1,c+s*.22)))
    yield 'ridge', block(-.23,.23,15.04,15.42,-33.2,33.2)


def pitched_head(s,z):
    m = block(*sorted((0,s*.13)),10,14.5,z-.13,z+.13)
    high = m.vertices[:,1]>10
    m.vertices[high,1] -= abs(m.vertices[high,0])/2
    return m
