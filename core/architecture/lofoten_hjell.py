"""Hjell — speculative Lofoten drying cathedral on five pile fingers. Y up, metres."""
from .woolhall import block, cut_stock, brace


def shears(h=22,t=.105):
    """Staggered spruce legs share two straight bores despite opposing grain slopes."""
    for s in (-1,1):
        levels = [0,h-.8,h-.34-t,h-.34+t,h+.34-t,h+.34+t,h+.8,h+2.8]
        m = cut_stock([-.55,-t,t,.55],levels,sorted((0,s*.48)),
                      lambda i,j,k: not(i==1 and j in (2,4)))
        x,y,z = m.vertices.T
        edges = (abs(x)>.4)|(abs(y-h)>.7)
        x[edges] += s*.5*(y[edges]-h)
        yield 'spruce' if s==1 else 'heart',m
    for d in (-.34,.34):
        yield 'peg',block(-t,t,h+d-t,h+d+t,-.73,.73)


def catch(x,y,z):
    # Tail-up split pairs tied across each spar.
    yield 'twine',block(x-.24,x+.24,y+.12,y+.17,z-.035,z+.035)
    for s in (-1,1):
        m = block(-.07,.07,-1.35,.12,-.19,.19)
        u,v,w = m.vertices.T
        w[v>0] *= .26
        u[:] += x+s*(.21-.045*v)
        yield 'cod',m.apply_translation([0,y,z])
        yield 'tail',block(x+s*.21-.04,x+s*.21+.04,y+.17,y+.32,z-.11,z+.11)


def finger(h):
    frame = list(shears(h))
    yield 'ridge',block(-.25,.25,h+1.6,h+2.1,-38,38)
    for j in range(-6,7):
        z = j*6
        for role,m in frame:
            yield role,m.copy().apply_translation([0,0,z])
        yield "pile",block(-.42,.42,-5,-.83,z-.42,z+.42)
        yield 'tie',block(-h/2,h/2,3.5,4,z-.2,z+.2)
        for s in (-1,1):
            yield 'pile',block(s*h/2-.65,s*h/2+.65,-5,0,z-.65,z+.65)
            yield 'knee',brace(s*(h/2-1),2,z,-s*3,1.5)
            if j<6:
                m = block(-.13,.13,4,h-3,z-.11,z+.11)
                x,y,w = m.vertices.T
                x[:] += s*((h-y)/2-.64)
                w[:] += (y-4)*6/(h-7)
                yield 'wind',m
    for s in (-1,1):
        for k in range((h-4)//2):
            y = 4.5+k*2
            x = s*((h-y)/2+.68)
            yield 'rail',block(x-.13,x+.13,y-.12,y+.12,-37,37)
            for j in range(-6,6):
                for i in range(7):
                    yield from catch(x,y,6*j+.9+i*.7)
    for j in range(241):
        z = -36+j*.3
        yield 'deck',block(-h/2-1,h/2+1,-.25,0,z-.148,z+.148)
    for x in (-h/2,0,h/2):
        yield 'beam',block(x-.33,x+.33,-.83,-.25,-36,36)
    # Ochre and oxblood net loft at the quay end
    yield 'floor',block(-6,6,0,.32,38,50)
    for s in (-1,1):
        for i in range(40):
            yield 'red',block(5.8*s-.12,5.8*s+.12,.32,7,38+i*.3,38.29+i*.3)
        for i in range(18):
            x = s*(i+.5)*.32
            for z in (38,50):
                yield 'ochre',block(x-.155,x+.155,3.8 if i<5 else .32,11-abs(x)*.7,z-.11,z+.11)
        for i in range(56):
            m = block(*sorted((0,s*6.6)),11,11.3,37+i*.25,37.245+i*.25)
            m.vertices[:,1] -= abs(m.vertices[:,0])*.7
            yield 'slate',m


def members():
    yield 'sea',block(-68,68,-6,-4,-49,56)
    yield 'quay',block(-60,60,-1,0,36.15,52)
    for i in range(-12,13):
        for z in (38,45,51):
            yield 'pile',block(i*4.9-.36,i*4.9+.36,-5,-1,z-.36,z+.36)
    for x,h in ((-46,14),(-26,18),(0,22),(26,18),(46,14)):
        for role,m in finger(h):
            yield role,m.apply_translation([x,0,0])
