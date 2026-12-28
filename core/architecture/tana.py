"""Lake Tana inspired rotunda. Three polygonal plates around a square maqdas.
Concept, metres Y up. Local bay faces -Z, with positive radius towards the lake.
"""
from math import pi, tan, cos, sin
from .kigumi import block
from .stave import _pierced, _round_stock

BAYS = 24
K = tan(pi/BAYS)


def ceiling(r):
    return 22-.8*r


def scarf(r):
    """Matched oblique leaves with a plumb square drift; radial mitres at ends."""
    outline = [(s*K*d,d) for s,d in ((-1,r-.3),(1,r-.3),(1,r+.3),(-1,r+.3))]
    hole = [(-.1,r-.1),(.1,r-.1),(.1,r+.1),(-.1,r+.1)]
    h = ceiling(r)-.24
    for role,y in [('heel',h-.8),('toe',h-.4)]:
        m = _pierced(outline,hole,y,.4)
        # profile axes tangent and outward, extrusion axis vertical
        m.vertices[:] = m.vertices[:,[0,2,1]]
        m.vertices[:,2] *= -1
        mask = abs(m.vertices[:,1]-(h-.4))<1e-8
        m.vertices[mask,1] += .23*m.vertices[mask,0]/(K*r)
        if role == 'toe':
            top = abs(m.vertices[:,1]-h)<1e-8
            m.vertices[top,1] = ceiling(-m.vertices[top,2])
        yield role,m
    drift = block(-.1,.1,h-.8,h,-r-.1,-r+.1)
    top = drift.vertices[:,1]==h
    drift.vertices[top,1] = ceiling(-drift.vertices[top,2])
    yield 'drift',drift


def panel(a,b,u,v,h,t,pitch=0):
    """Trapezoidal course between apothems a,b and fractional bay limits u,v."""
    m = block(u,v,h,h+t,-b,-a)
    m.vertices[:,0] *= -K*m.vertices[:,2]
    m.vertices[:,1] += pitch*(m.vertices[:,2]+a)
    return m


def bay(i):
    for j in range(46):
        d = .25+.5*j
        yield 'ishi',panel(d,d+.5,-1,1,-.5, .5)
    for r in (7,13,19):
        h = ceiling(r)-1.04
        yield 'pad',block(-.46,.46,0,.45,-r-.46,-r+.46)
        yield 'post',_round_stock((0,.45,-r),(0,h-.34,-r),.31)
        yield 'capital',block(-.63,.63,h-.34,h,-r-.3,-r+.3)
        for y in (.45,h-.55,h-.88):
            yield 'gold',_round_stock((0,y,-r),(0,y+.14,-r),.36)
        yield from scarf(r)
    # Painted enclosure inside the outer walk, four processional openings.
    if i%6:
        yield 'plaster',panel(15,15.2,-1,1,0,6.4)
        for j in range(15):
            x = (j-7)*.25
            yield 'screen',block(x-.065,x+.065,6.4,8.7,-15.17,-15.03)
            for y in (.7,5.7):
                yield 'ochre' if j%2 else 'blue',block(x-.12,x+.12,y,y+.38,-15.25,-15.2)
    for j in range(5):
        u = (j-2)*.4
        yield 'rafter',panel(.5,22,u-.055,u+.055,ceiling(.5),.3,.8)
    for j in range(45):
        d = .5+j*.48
        yield 'batten',panel(d,d+.09,-1,1,ceiling(d)+.3,.12,.8)
        for k in range(20):
            role = ('straw','reed','honey')[(k*7+j*11+i)%3]
            yield role,panel(d,d+.48,k/10-1,(k+1)/10-1,ceiling(d)+.42,.31,.8)


def shrine():
    for j in range(-4,5):
        x = j*1.05
        if not j:
            continue
        yield 'blue',block(max(-4.475,x-.525),min(4.725,x+.525),0,10,-4.725,-4.475)
        yield 'ochre',block(x-.46,x+.46,.45,8.9,-4.8,-4.725)
        for y in (2,5,8):
            yield 'gold',block(x-.1,x+.1,y-.66,y+.66,-4.87,-4.8)
            for s in (-1,1):
                a,b = sorted((x+s*.1,x+s*.4))
                yield 'gold',block(a,b,y+.1,y+.3,-4.87,-4.8)
    yield 'lintel',block(-.525,.525,3,10,-4.725,-4.475)


def members():
    for i in range(BAYS):
        a = 2*pi*i/BAYS
        for role,m in bay(i):
            x,z = m.vertices[:,[0,2]].T
            m.vertices[:,0] = x*cos(a)+z*sin(a)
            m.vertices[:,2] = z*cos(a)-x*sin(a)
            yield role,m
    for i in range(4):
        for role,m in shrine():
            for _ in range(i):
                m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[1,-1]
            yield role,m
    yield 'board',block(-4.725,4.725,10,10.4,-4.725,4.725)
    yield 'mast',_round_stock((0,10.4,0),(0,22.4,0),.5)
    for y,r in [(22.4,1),(22.7,.74),(23,.48)]:
        yield 'gold',_round_stock((0,y,0),(0,y+.3,0),r)
    yield 'gold',block(-.16,.16,23.3,26.7,-.16,.16)
    for s in (-1,1):
        for y,w in ((24,.76),(25.4,1.25),(26.4,.54)):
            yield 'gold',block(*sorted((s*.16,s*w)),y,y+.3,-.16,.16)
