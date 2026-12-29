"""Sumba-inspired hill village. Conjectural double rattan cinches, not fibre physics.
The square roof is laid in nested shells; all four fields share mitred hips.
"""
from itertools import product
from .garan import place
from .kigumi import block, solid
from .woolhall import cut_stock


CORNERS = (-3,3)
LEVELS = [(10,5),(8,6),(5,8),(4,11.3),(2,16),(1.45,22),(.8,29)]


def frame():
    """Seat slotted lower beams, drop complementary upper laps, thread two bands."""
    bands = [-.3,-.21,-.11,.11,.21,.3]
    for x,z in product(CORNERS,repeat=2):
        post = cut_stock([-.4,.4],[0,9.6,9.7,10],[-.4,*bands[1:-1],.4],
                         lambda i,j,k: j!=1 or k not in (1,3))
        yield 'trunk',post.apply_translation([x,0,z])
        for a in (-.21,.11):
            strap = cut_stock([-.5,-.4,.4,.5],[9.6,9.7,11,11.1],[a,a+.1],
                              lambda i,j,k: i!=1 or j!=1)
            yield 'cane',strap.apply_translation([x,0,z])
    xs = [-3.75]+[x+d for x in CORNERS for d in (-.5,-.4,-.3,.3,.4,.5)]+[3.75]
    for p in CORNERS:
        lower = cut_stock(xs,[10,10.5,11],bands,lambda i,j,k:
                          not (i in (3,9) and j or i in (1,5,7,11) and k in (1,3)))
        upper = cut_stock([-.3,.3],[10,10.5,11],[-3.75,-3.3,-2.7,2.7,3.3,3.75],
                          lambda i,j,k: j or k not in (1,3))
        yield 'warp',lower.apply_translation([0,0,p])
        yield 'weft',upper.apply_translation([p,0,0])


def field():
    for n,((r,h),(R,H)) in enumerate(zip(LEVELS,LEVELS[1:])):
        def sector(a,b,u,v,d,e):
            return solid([(t*q,h+(H-h)*f,-q) for t in (a,b) for f in (u,v)
                          for w in (e,d) for q in [r+(R-r)*f+w]])
        # Separate longitudinal ribs from the outer courses and inner purlin rings.
        for j in range(-8,9):
            yield 'rib',sector(max(-1,j/8-.022),min(1,j/8+.022),0,1,0,.18)
        for j in range(4):
            yield 'ring',sector(-1,1,j/4,j/4+.045,-.15,0)
        for j in range(7):
            for k in range(24):
                role = ('rush','reed','straw')[(k*7+k//4+j+n)%3]
                yield role,sector(k/12-1,(k+1)/12-1,j/7,(j+1)/7,.18,.52+.04*(k%2))


def facade():
    yield 'rail',block(-8.18,7.82,5.6,6,-8.18,-7.82)
    for j in range(-4,4):
        if not j:
            continue
        x = j*2
        yield 'pile',block(x-.18,x+.18,0,5.6,-8.18,-7.82)
    for j in range(-24,24):
        x = j/4
        if -4<=j<4:
            continue
        yield 'screen',block(x,x+.24,2,5.2,-6,-5.86)
        yield 'bar',block(x,x+.08,5.2,6.5,-6,-5.86)
        for k in range(6):
            role = ('red','ivory','coal','coal')[(min(j%8,7-j%8)+abs(k-3))%4]
            yield role,block(x,x+.25,2.6+.24*k,2.84+.24*k,-6.08,-6)
    for j in range(10):
        yield 'tread',block(-1,1,j*.2,j*.2+.2,-10.4+j*.3,-10.1+j*.3)
    for s in (-1,1):
        m = block(.8*s-.09,.8*s+.09,-.22,0,-10.4,-7.4)
        m.vertices[:,1] += (m.vertices[:,2]+10.4)*2/3
        yield 'string',m


def house():
    yield from frame()
    for turn in range(4):
        yield from place(field(),0,0,turn)
        yield from place(facade(),0,0,turn)
        # Raised bearing blocks between the straps, under the innermost ring.
        yield from place([('seat',block(-2.45,2.45,11,11.3,-4.12,-2.8))],0,0,turn)
    yield 'cap',block(-1.36,1.36,29,29.6,-1.36,1.36)
    for x in (-1,1):
        m = block(x-.16,x+.16,29.6,31,-.2,.2)
        m.vertices[:,0] += x*.42*(m.vertices[:,1]-29.6)
        yield 'ivory',m
    for j in range(-37,37):
        x = j*.2
        spans = [(-7.4,-3.4),(-2.6,2.6),(3.4,7.4)] if 13<=abs(j+.5)<17 else [(-7.4,7.4)]
        for a,b in spans:
            yield 'board',block(x,x+.2,1.8,2,a,b)
    for z in (-7,-5,-2,0,2,5,7):
        yield 'joist',block(-7.4,7.4,1.5,1.8,z-.14,z+.14)
        for x in (-7,0,7):
            yield 'foot',block(x-.18,x+.18,0,1.5,z-.18,z+.18)
    yield 'hearth',block(-1,1,2,2.32,-1,1)
    for s in (-1,1):
        for j in range(7):
            yield 'mat',block(*sorted((s*3.6,s*5.7)),2,2.06,j*1.4-4.9,j*1.4-3.6)


def members():
    yield 'ground',block(-43,43,-1,0,-55,14)
    stock = list(house())
    # Export recentres each emitted mesh in place. Keep the prototype immutable.
    def clone():
        return ((role,m.copy()) for role,m in stock)
    yield from place(clone(),0,0)
    for s in (-1,1):
        for j in range(3):
            yield from place(clone(),s*26,-2-19*j,2+s,.9-.08*j)
    for z in (-18,-30,-42):
        for a,b in product((-1,1),repeat=2):
            yield 'ishi',block(a*3-.48,a*3+.48,0,2,b*2+z-.48,b*2+z+.48)
        yield 'sangi',block(-4.6,4.6,2,2.9,z-3.4,z+3.4)
