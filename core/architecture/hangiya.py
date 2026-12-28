"""Mountain print house. Z-travel rubbing beds, removable transverse stops."""
from .garan import place
from .kigumi import block, sori, tokyo
from .uto import bored
from .yakushi import tower


def track():
    # Local bore goes through Z. Turn to align it across the long rail.
    web = bored(-1.8,1.8,-.14,.14,-.09,.09,1.55)
    web.vertices[:] = web.vertices[:,[2,1,0]]*[1,1,-1]+[0,.68,0]
    yield 'web',web
    for a in (-.23,.09):
        leg = bored(1.38,1.72,-.68,.14,a,a+.14,1.55)
        leg.vertices[:] = leg.vertices[:,[2,1,0]]*[1,1,-1]+[0,.68,0]
        yield 'fork',leg
    yield 'drawkey',block(-.32,.32,.64,.72,-1.59,-1.51)
    yield 'heel',block(-.19,.19,0,.54,1.38,1.72)
    head = block(-.09,.09,.82,1,-1.8,1.8)
    head.vertices[head.vertices[:,1]>.9,0] *= 2
    yield 'swallow',head


def press(stroke):
    if not -.65 <= stroke <= .65:
        raise ValueError('Bed beyond full engagement')
    a,b = stroke-1.15,stroke+1.15
    for x in (-.64,.64):
        yield from place(track(),x,0)
        for s in (-1,1):
            jaw = block(.09,.29,.82,1,a,b)
            jaw.vertices[(jaw.vertices[:,1]>.9)&(jaw.vertices[:,0]<.2),0] += .09
            if s<0:
                jaw.apply_translation([0,0,-2*stroke])
            yield from place([('jaw',jaw)],x,0,1-s)
    yield 'bed',block(-1,1,1,1.14,a,b)
    yield 'matrix',block(-.84,.84,1.14,1.24,a+.12,b-.12)
    for i in range(16):
        x = -.79+i*.1
        yield 'ink',block(x,x+.064,1.24,1.255,a+.2,b-.2)


def shelves():
    for x in (-1.68,0,1.68):
        yield 'upright',block(x-.06,x+.06,0,3.6,-.52,.52)
    for j in range(8):
        y = .16+.44*j
        for c in (-.84,.84):
            yield 'shelf',block(c-.78,c+.78,y-.08,y,-.5,.5)
            for i in range(6):
                x = c-.75+i*.25
                yield 'woodcut',block(x,x+.21,y,y+.32,-.48,.48)
                yield 'label',block(x+.04,x+.17,y+.03,y+.12,-.49,-.48)


def archive():
    for level in range(3):
        y = 5*level
        for x in range(-12,13,4):
            for s in (-1,1):
                z = 6*s
                yield 'pillar',block(x-.26,x+.26,y,y+4,z-.26,z+.26)
                yield from tokyo(x,y+4,z,s)
            yield 'tie',block(x-.18,x+.18,y+4.64,y+4.88,-7,7)
        for i in range(56):
            z = -7+i*.25
            yield 'board',block(-12.5,12.5,y+4.88,y+5,z,z+.25)
        for j in range(6):
            x = -10+4*j
            for role,m in place(press(.58*(-1)**(level+j)),x,-2.5):
                yield role,m.apply_translation([0,y,0])
            for z in (1,4):
                for role,m in place(shelves(),x,z):
                    yield role,m.apply_translation([0,y,0])
        if level<2:
            for s in (-1,1):
                x = 13.6*s
                for k in range(25):
                    z = (-3.84+k*.32)*(-1)**level
                    yield 'tread',block(x-1.1,x+1.1,y+.2*k,y+.2*k+.2,z-.16,z+.16)
                    for t in (-1,1):
                        c = x+.8*t
                        if k or level:
                            yield 'stringer',block(c-.12,c+.12,max(0,y+.2*k-.4),y+.2*k,z-.16,z+.16)
                z = 4.96*(-1)**level
                yield 'landing',block(x-1.1,x+1.1,y+4.8,y+5,z-.96,z+.96)
                for t in (-1,1):
                    yield 'pile',block(x+.8*t-.12,x+.8*t+.12,0,y+4.8,z-.12,z+.12)
            for role,m in sori(14,8,1.6,1,y+4.3,3):
                if abs(m.vertices[:,2].mean())>6.4:
                    yield role,m
    for x in range(-7,8):
        yield 'king',block(x-.18,x+.18,15,20,-.22,.22)
    yield from sori(16,9,8.8,5,15,12)
    yield 'ridge',block(-7.3,7.3,20,20.46,-.28,.28)


def members():
    yield from archive()
    for s in (-1,1):
        yield from place(tower(),29*s,2)
    for j in range(12):
        w = 41+.65*j
        yield 'ishi',block(-w,w,-1-j,-j,-11-.5*j,14+.5*j)
