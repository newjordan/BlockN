"""Bandjoun-inspired great house, Cameroon. Interpretive joinery, metres Y up.
A square veranda carries the flared skirt below a 32-sided thatch cone.
"""
import math
from math import pi, tan, cos, sin
from trimesh.transformations import rotation_matrix
from .kigumi import block
from .woolhall import cut_stock

STEP = pi/16
K = tan(STEP/2)
RINGS = (5, 10, 14)


def seat(m):
    # Shear the entire lap together. Drift widens uphill in the local depth axis.
    x,y,z = m.vertices.T
    edge = abs(abs(x)-.07)<1e-8
    x[edge] *= 1+.45*y[edge]
    y += 34+1.5*z
    return m


def frame():
    """One uninterrupted rafter, three housed purlins and three tapered drifts."""
    zs = [-15]+[d-r for r in reversed(RINGS) for d in (-.3,-.09,.09,.3)]+[-2]
    spar = cut_stock([-.17,-.07,.07,.17],[-.3,0,.3],zs,
                     lambda i,j,k: k%4==0 or (j==1 and not (i==1 and k%4==2)))
    yield 'spar',seat(spar)
    for r in RINGS:
        rail = cut_stock([-r*K,-.17,-.07,.07,.17,r*K],[-.3,0,.3],
                         [-r-.3,-r-.09,-r+.09,-r+.3],
                         lambda i,j,k: i in (0,4) or (j==0 and not (i==2 and k==1)))
        x,_,z = rail.vertices.T
        ends = abs(x)>.2
        x[ends] *= -z[ends]/r
        yield 'ring',seat(rail)
        yield 'drift',seat(cut_stock([-.07,.07],[-.44,-.3,0,.3,.44],[-r-.09,-r+.09],
                                     lambda *_: True))


def cone():
    for j in range(60):
        d = .3+.245*j
        for i in range(9):
            m = block(2*i/9-1,2*(i+1)/9-1,.3,.67+.045*((i+j)%3),-d-.245,-d)
            x,y,z = m.vertices.T
            x *= -z*K
            y += 34+1.5*z
            yield ('straw','reed','rush')[(i+5*j+j//5)%3],m
    for i in range(5):
        r = .3+.34*i
        m = block(-1,1,-.3,.3,-r-.34,-r)
        m.vertices[:,0] *= -K*m.vertices[:,2]
        m.vertices[:,1] += 34+1.5*m.vertices[:,2]
        yield 'rush',m


def skirt(angle):
    # Ruled strips interpolate between polygon corners and the square eave.
    ends = [20/max(abs(cos(a)),abs(sin(a)))*cos(STEP/2) for a in (angle+STEP/2,angle-STEP/2)]
    def strip(u,v,a,b,lo,hi):
        m = block(u,v,lo,hi,-b,-a)
        x,y,z = m.vertices.T
        left,right = [15-z*(e-15) for e in ends]
        y += 11.8+4*z
        z[:] = -(left*(1-x)+right*(1+x))/2
        x[:] = K*(right*(1+x)-left*(1-x))/2
        return m
    for i in range(9):
        u = 2*i/9-1
        yield 'rib',strip(u+.06,u+.16,0,1,-.3,0)
        for j in range(22):
            yield ('reed' if i%2 else 'straw'),strip(u,u+2/9,j/22,(j+1)/22,0,.47+.05*(j%2))


def column(r,h):
    yield 'pad',block(-.42,.42,0,.34,-r-.42,-r+.42)
    yield 'ebony',block(-.24,.24,.34,h,-r-.24,-r+.24)
    for j in range(6):
        y = .5+j*1.06
        for s in (-1,1):
            for t in (-1,1):
                m = block(-.05,.05,0,.4,-r-.36,-r-.24)
                m.vertices[:,0] += s*.26*m.vertices[:,1]/.4
                if t<0:
                    m.apply_transform(rotation_matrix(pi,[0,0,1],[0,.4,0]))
                yield ('ochre' if j%2 else 'ivory'),m.apply_translation((0,y,0))
        yield 'ochre',block(-.27,.27,y+.86,y+.98,-r-.27,-r+.27)


def members():
    yield 'earth',block(-21,21,-.65,0,-21,21)
    yield 'spire',block(-.3,.3,33,36,-.3,.3)
    for i in range(32):
        a = STEP*(i+.5)
        rot = rotation_matrix(a,[0,1,0])
        for stream in (frame(),cone(),skirt(a)):
            for role,m in stream:
                yield role,m.apply_transform(rot)
        for r in RINGS:
            for role,m in column(r,34-1.5*r-.3):
                if role=='ebony':
                    x,y,z = m.vertices.T
                    top = y>1
                    y[top] += 1.5*(z[top]+r)
                yield role,m.apply_transform(rot)
    for side in range(4):
        rot = rotation_matrix(side*pi/2,[0,1,0])
        for i in range(-6,7):
            # Short packers rise from the continuous lintel to the skirt ribs.
            x = i*2.8
            a = (math.floor(math.atan2(x,18)/STEP)+.5)*STEP
            inner = 15*cos(math.atan2(x,18))/cos(math.atan2(x,18)-a)
            height = 7.5+8/(20-inner)
            yield 'packer',block(x-.32,x+.32,8.15,height,-18.2,-17.8).apply_transform(rot)
            for role,m in column(18,7.5):
                yield role,m.apply_translation((i*2.8,0,0)).apply_transform(rot)
        yield 'lintel',block(-18,18,7.5,8.15,-18.28,-17.72).apply_transform(rot)
        for j in range(-80,80):
            if -8<=j<8:
                continue
            x = j*.2
            yield ('ochre' if j%4 else 'ebony'),block(x,x+.19,0,9,-16,-15.82).apply_transform(rot)
        for y in (1,4,7,9):
            for x in (-16,1.6):
                yield 'lintel',block(x,x+14.4,y,y+.18,-16.17,-16).apply_transform(rot)
