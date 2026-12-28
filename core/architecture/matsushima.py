"""Matsushima bay: three temple islands and a four-way suspended causeway (Y up)."""
from . import kondo, yumedono
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


AXES = (-2.5,2.5)


def bent():
    """Pier heads carry the upper yoke; neither pile touches the hanging floor cap."""
    for x in (-3.5,3.5):
        yield 'pile',block(x-.27,x+.27,-7,3.6,-.27,.27)
    for role,y,end in [('sling',-1.2,3),('yoke',3.6,4.15)]:
        yield role,cut_stock([-end,-2.7,-2.3,2.3,2.7,end],[y,y+.6],
                            [-.37,-.16,.16,.37],lambda i,j,k: not (i%2 and k==1))
    for x in AXES:
        hanger = cut_stock([x-.2,x-.085,x+.085,x+.2],
                           [-1.78,-1.41,-1.2,4.2,4.41,4.78],[-.16,.16],
                           lambda i,j,k: not (i==1 and j%2))
        # Opposed tapers: horizontal bearing faces on both crosspieces.
        v = hanger.vertices
        for s,y in [(-1,-1.2),(1,4.2)]:
            mask = abs(v[:,1]-y-s*.21)<1e-6
            v[mask,1] += .1*v[mask,2]
        yield 'hanger',hanger
        for s,y in [(-1,-1.2),(1,4.2)]:
            key = block(x-.085,x+.085,*sorted((y,y+s*.21)),-.62,.62)
            v = key.vertices
            mask = abs(v[:,1]-y)>.1
            v[mask,1] += .1*v[mask,2]
            yield 'cotter',key


def crossing():
    for i in range(6):
        yield from place(bent(),0,6.5+5*i)
    for x in range(-2,3):
        yield 'runner',block(x-.13,x+.13,-.6,-.14,4,34)
    for i in range(120):
        z = 4+i*.25
        yield 'plank',block(-2.25,2.25,-.14,0,z,z+.25)
        for x in (-2,2):
            yield 'picket',block(x-.04,x+.04,0,1.05,z+.08,z+.17)
    for x in (-2,2):
        for y in (.23,.76,1.05):
            yield 'rail',block(x-.12,x+.12,y,y+.11,4,34)
        for i in range(7):
            z = 4.15+4.95*i
            yield 'newel',block(x-.115,x+.115,1.16,1.42,z-.115,z+.115)
            yield 'gilt',block(x-.14,x+.14,1.42,1.52,z-.14,z+.14)


def island(radius):
    for i in range(7):
        r = radius-.14*min(i,6-i)
        yield 'moss' if i==6 else 'ishi',yumedono.drum(r,i-7,i-6)


def members():
    yield 'ishi',block(-4,4,-7,0,-4,4)
    yield 'ishi',block(-7,7,-7,0,-39,-34)
    for turn in range(4):
        yield from place(crossing(),0,0,turn)
    yield from place(island(18),0,52)
    yield 'ishi',block(-16.8,16.8,-7,0,39.2,64.8)
    yield from place(kondo.members(),0,52)
    for s in (-1,1):
        yield from place(island(13),47*s,0)
        yield from place(yumedono.members(),47*s,0,scale=.78)
