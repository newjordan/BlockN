"""Jinju Geommu — speculative sword-dance courts. Y up, metres."""
from math import pi, tan, cos, sqrt
from trimesh.transformations import rotation_matrix
from .akita import rod
from .kigumi import block
from .woolhall import cut_stock

TURN = pi/4
T = tan(TURN/2)
Q = sqrt(2)


def lap(r, bore=.105):
    """One tangent of the reciprocal ring. Cut in the two intersecting
    strips' normal coordinates, so even the through-pin is a rhombus.
    Positive end carries the lower cheek, negative the upper.
    """
    a = T*r
    strip = [-.36,-bore,bore,.36]
    xs = [-a-1.26,*[-a+Q*d for d in strip],*[a+Q*d for d in strip],a+1.26]

    def keep(i,j,k):
        if i in (2,6) and k==1:
            return False
        return not (1<=i<=3 and j==0 or 5<=i<=7 and j==1)

    beam = cut_stock(xs,[0,.42,.84],strip,keep)
    for p in beam.vertices:
        if abs(p[0])<a+1:
            p[0] += -p[2] if p[0]>0 else p[2]
        p[2] += r
    yield beam
    pin = block(-bore,bore,0,.84,-bore,bore)
    x,_,z = pin.vertices.T
    x[:] = a+Q*x-z
    z[:] += r
    yield pin


def sector(a,b,u,v,y,h):
    """Radial plank between mitres; u,v are fractions of the half-face."""
    m = block(u,v,0,h,a,b)
    x,level,z = m.vertices.T
    level[:] += y(x,z) if callable(y) else y
    x[:] *= z*T
    return m


def eave(r,y,top):
    end = .16 if top else r+.32
    start = r+3.15
    def surface(u,z):
        t = (start-z)/(start-end)
        return y+(.84 if not top else 1.47)+(.42*r if top else 1.32)*t*t+.96*(1-t)**2*u**6
    # Radial outriggers stop at a tile seam; their sloping heads carry
    # the fan rafters. Leave the middle open for the next storey post.
    for i in (-9,-5,-3,3,5,9):
        u = i/12
        outer = start-(start-end)*(2 if top else 6)/10
        m = sector(r-.28,outer,u-.044,u+.044,y+.84,1)
        for v in m.vertices:
            if v[1]>y+1:
                v[1] = surface(u,max(end,v[2]))-.24
        yield 'red',m
    for j in range(10):
        z = start+(end-start)*j/10
        a = start+(end-start)*(j+1)/10
        for i in range(-12,12):
            yield ("gold" if not j else "kawara"),sector(a,z,i/12,(i+1)/12,surface,.16)
        for i in range(-11,12,2):
            yield 'jade',sector(a,z,(i-.29)/12,(i+.29)/12,lambda u,z:surface(u,z)-.24,.24)
        yield 'ridge',sector(a,z,.94,1,surface,.37)


def sector_court(n):
    h = 10+3*n
    yield 'ishi',sector(.05,13.05,-1,1,-1,.52)
    for j in range(25):
        yield 'board',sector(.05+.52*j,.57+.52*j,-1,1,-.48,.48)
    for x in (-3,0,3):
        yield 'ishi',block(x-.73,x+.73,0,.6,10.27,11.73)
        yield 'red',block(x-.46,x+.46,.6,h-.9,10.54,11.46)
        for j in range(6):
            w = .56+.14*j
            yield 'jade' if j%2 else 'gold',block(x-w,x+w,h-.9+.15*j,h-.75+.15*j,10.48,11.52)
    for j in range(4):
        for i in range(-6,6):
            yield 'seat',sector(7+.73*j,7.66+.73*j,(i+.06)/6,(i+.94)/6,0,.46+.32*j)
    # Buk and a pair of crossed short swords on a display rack.
    yield 'dais',block(-1.42,1.42,0,.32,4.55,6.38)
    for a,b,r,c in [(.32,.5,.83,'gold'),(.5,1.7,.78,'red'),(1.7,1.83,.83,'plaster')]:
        yield c,rod((0,a,5.5),(0,b,5.5),r)
    for s in (-1,1):
        yield 'rack',block(1.1*s-.07,1.1*s+.07,.32,2.72,5.26,5.74)
        for a,b,w,c in [(-1.64,-1,.08,'red'),(-1,-.87,.25,'gold'),(-.87,1.68,.106,'blade')]:
            m = block(a,b,-w,w,-.04,.04)
            yield c,m.apply_transform(rotation_matrix(.45*s,[0,0,1])).apply_translation((0,2.68,5.5+.1*s))


def court(n):
    last = 4+2*n
    for side in range(8):
        base = side*TURN
        for role,m in sector_court(n):
            yield role,m.apply_transform(rotation_matrix(base,[0,1,0]))
        for k in range(last+1):
            r = 11*cos(TURN/2)**k
            y = 10+3*n+2.5*k
            spin = rotation_matrix(base+k*TURN/2,[0,1,0])
            beam,pin = lap(r)
            yield 'pine' if side%2 else 'ochre',beam.apply_translation((0,y,0)).apply_transform(spin)
            yield 'pin',pin.apply_translation((0,y,0)).apply_transform(spin)
            if k<last:
                yield 'red',block(-.32,.32,y+.84,y+2.5,r-.32,r+.32).apply_transform(spin)
            if k%2==0 and k:
                for role,m in eave(r,y,k==last):
                    yield role,m.apply_transform(spin)
    peak = 10+3*n+2.5*last+1.47+.42*r
    yield 'gold',rod((0,peak-.2,0),(0,peak+3,0),.28)
    for i in range(6):
        yield 'gold',rod((0,peak+.4*i,0),(0,peak+.4*i+.2,0),1-.13*i)
    yield 'board',block(-.05,.05,-.48,0,-.05,.05)


def members():
    for i in range(-2,3):
        n = 2-abs(i)
        for role,m in court(n):
            yield role,m.apply_translation((28*i,0,8*n))
        for j in range(4):
            yield 'tread',block(28*i-4,28*i+4,-1,0-.25*j,8*n-13.5-.45*j,8*n-13.05-.45*j)
