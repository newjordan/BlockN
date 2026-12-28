"""Asante-inspired royal court, four inward-facing halls. Metres, Y up."""
from .garan import place, slope
from .kigumi import block
from .stave import _pierced


def rectangle(x,y):
    return [(-x,-y),(x,-y),(x,y),(-x,y)]


def transom():
    """Square drift with a broad shoulder and a smaller tip locked by a cross pin."""
    yield 'rail',_pierced(rectangle(1.32,.12),rectangle(.075,.075),-.14,.14)
    yield 'stile',_pierced(rectangle(.12,.8),rectangle(.05,.05),0,.14)
    yield 'boss',block(-.115,.115,-.115,.115,-.2,-.14)
    yield 'neck',block(-.075,.075,-.075,.075,-.14,0)
    tip = _pierced([(-.24,-.05),(0,-.05),(0,.05),(-.24,.05)],
                   [(-.18,-.02),(-.14,-.02),(-.14,.02),(-.18,.02)],-.05,.1)
    tip.vertices[:] = tip.vertices[:,[2,1,0]]*[1,1,-1]
    yield 'tip',tip
    yield 'pin',block(-.17,.17,-.02,.02,.14,.18)


def screen():
    yield from transom()
    # Four open diamonds, one in each quadrant. Sheared strips meet at mitres.
    for cx in (-.72,.72):
        for cy in (-.46,.46):
            for s in (-1,1):
                for t in (-1,1):
                    m = block(0,1,0,1,-.055,.055)
                    u,v,_ = m.vertices.copy().T
                    m.vertices[:,0] = cx+s*(1-u)*(.48+.12*v)
                    m.vertices[:,1] = cy+t*u*(.272+.068*v)
                    if s*t==1:
                        m.invert()
                    yield 'diamond',m


def wing(height,gate):
    yield 'earth',block(-18.4,18.4,0,.75,20,31)
    for side in (-1,1):
        for i in range(5):
            z = 25.5+side*(5.5+.33*i)
            yield 'approach',block(-1.5,1.5,0,.15*(5-i),min(z,z+.33*side),max(z,z+.33*side))
    for x in range(-18,19,3):
        for z in (21,30):
            yield 'post',block(x-.18,x+.18,.75,5.5,z-.18,z+.18)
            for h in (1,1.25,3.2,3.45,5.24):
                yield 'gold',block(x-.21,x+.21,h,h+.08,z-.21,z+.21)
        yield 'tie',block(x-.16,x+.16,5.5,5.8,20.5,30.5)
        yield 'king',block(x-.14,x+.14,5.8,height-.3,25.36,25.64)
        for side in (-1,1):
            a,b = sorted((25.5,25.5+side*3.7))
            yield slope('brace',x-.1,x+.1,a,b,lambda _,z: 5.8+(3.7-abs(z-25.5))*1.1,.22)
    yield 'ridge',block(-19,19,height-.3,height,25.34,25.66)
    for x in range(-18,18,3):
        for z in (21,30):
            yield from raised_screen(x+1.5,z)
            for h in (3.55,5.3):
                yield 'sill',block(x+.18,x+2.82,h,h+.2,z-.14,z+.14)
            if x not in (-3,0) or (z==30 and not gate):
                yield 'clay',block(x+.18,x+2.82,.75,1.92,z-.15,z+.15)
                if z==30:
                    yield 'plaster',block(x+.18,x+2.82,1.92,3.55,z-.12,z+.12)
                for j in range(7):
                    for d in (-1,1):
                        m = block(-.07,.07,1.06,1.61,z-.19,z-.15)
                        m.vertices[:,0] += x+.42+.36*j+d*.33*(m.vertices[:,1]-1.61)
                        yield 'relief',m
    for x in (-18,18):
        yield 'plaster',block(x-.13,x+.13,.75,5.8,21.18,29.82)
        for j in range(45):
            d = 4.5-.1*j
            yield 'gable',block(x-.1,x+.1,6+j*(height-6)/45,6+(j+1)*(height-6)/45,25.5-d,25.5+d)
    for side in (-1,1):
        z0,z1 = sorted((25.5,25.5+side*6.4))
        def pitch(x,z):
            return height-(height-6)*abs(z-25.5)/4.5
        yield 'plate',block(-18.8,18.8,5.8,6,25.5+side*4.5-.14,25.5+side*4.5+.14)
        for i in range(-37,38):
            yield slope('rafter',i*.5-.08,i*.5+.08,z0,z1,pitch,.2)
        for j in range(32):
            a,b = sorted((25.5+side*.2*j,25.5+side*.2*(j+1)))
            for i in range(76):
                x = i*.5-19
                m = slope('reed' if (i+3*j)%7 else 'straw',x,x+.5,a,b,pitch,.51+.015*(i%4))
                m[1].vertices[:,1] += .2
                yield m
    yield 'crest',block(-19.1,19.1,height+.51,height+.85,25.22,25.78)


def raised_screen(x,z):
    for role,m in screen():
        yield role,m.apply_translation([x,4.55,z])


def members():
    yield 'court',block(-33,33,-.3,0,-33,33)
    for i,h in enumerate((15,13,14,13)):
        yield from place(wing(h,i==2),0,0,i)
