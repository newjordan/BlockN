"""Savonlinna-inspired lake opera. Five spruce fans around one stage; metres, Y up."""
from math import tau, sin, cos
from trimesh.transformations import rotation_matrix
from .woolhall import cut_stock
from .hida_school import sector
from .kigumi import block
from .akita import rod


def heel():
    """Split socket, housed blade and a pair of counter-driven folding wedges."""
    grid = [-.6,-.32,-.13,.13,.32,.6],[0,.18,.4,.64,.9,1.2],[-.48,-.18,.18,.48]
    def blade(i,j,k):
        return j==4 or (k==1 and j>=1 and 1<=i<=3)
    for role,inside in [('socket',False),('blade',True)]:
        yield role,cut_stock(*grid,lambda i,j,k: blade(i,j,k)==inside and not (i==2 and j==2))
    for role,a,b in [('wedge',.4,.52),('reverse',.52,.64)]:
        key = block(-.13,.13,a,b,-.72,.72)
        _,y,z = key.vertices.T
        mid = y==.52
        y[mid] += .1*z[mid]
        yield role,key


def crown(u,z):
    return 12.2+(6+.39*(z-16))*(1-u*u)


def skin(i,j):
    m = block(0,1,0,.16,0,1)
    x,y,z = m.vertices.T
    z[:] = 16+.5*(j+z)
    u = (i+x)/40-1
    x[:] = .52*z*u
    y += crown(u,z)
    return m


def frame(z):
    w = .52*z
    for x in (-w,w):
        yield 'mast',block(x-.48,x+.48,-4,9,z-.45,z+.45)
        for role,m in heel():
            yield role,m.apply_translation([x,9,z])
    for i in range(-10,10):
        u,v = i/10,(i+1)/10
        for offset in (0,1.62):
            m = block(w*u,w*v,-.38,0,z-.18,z+.18)
            x,y,_ = m.vertices.T
            y += crown(x/w,z)-offset
            yield 'chord',m
        a,b = (u,v) if i%2 else (v,u)
        yield 'web',rod((w*a,crown(a,z)-1.62,z),(w*b,crown(b,z)-.38,z),.115)
        if i%2==0 and z<56:
            yield 'purlin',rod((w*u,crown(u,z)-.54,z),(.52*(z+2)*u,crown(u,z+2)-.54,z+2),.16)
    for side in (-1,1):
        yield 'end',block(side*w-.16,side*w+.16,10.58,11.82,z-.16,z+.16)


def wing():
    for z in range(16,57,2):
        yield from frame(z)
    for i in range(80):
        for j in range(80):
            yield ('gilt' if i in (0,79) or j in (0,79) else 'copper' if i%5 else 'seam'),skin(i,j)
    for j in range(40):
        z,h = 16+j,.18*j
        w = .52*z-1
        yield 'tier',block(-w,w,h-.42,h,z if j else 16.04,z+1)
        for s in (-1,1):
            for x in (1.6,w-.4):
                yield 'pile',rod((s*x,-4,z+.5),(s*x,h-.42,z+.5),.19)
            for k in range(int((w-2)/.72)):
                x = s*(1.6+.72*k)
                yield 'seat',block(x-.31,x+.31,h,h+.44,z+.25,z+.78)
                yield 'velvet',block(x-.31,x+.31,h+.44,h+.94,z+.69,z+.78)


def members():
    for k in range(5):
        turn = rotation_matrix(k*tau/5,[0,1,0])
        for role,m in wing():
            yield role,m.apply_transform(turn)
        # Bridge from the inscribed stage polygon to the first straight tier.
        for j in range(-6,6):
            m = block(0,1,-.42,0,0,1)
            x,_,z = m.vertices.T
            for n in range(len(x)):
                a = (j+x[n])*tau/80
                x[n] = (j+x[n])*7.32/6 if z[n] else 16*sin(a)
                z[n] = 16.04 if z[n] else 16*cos(a)
            yield 'apron',m.apply_transform(turn)
    for i in range(80):
        a,b = i*tau/80,(i+1)*tau/80
        for r in range(1,16):
            yield 'board',sector(r,r+1,-.42,.42,a,b)
        for r in (5,10,15):
            x,z = r*cos(a),r*sin(a)
            yield 'pile',rod((x,-4,z),(x,-.42,z),.18)
        if i%16==12:
            x,z = 14*cos(a),14*sin(a)
            yield 'spire',rod((x,0,z),(x,25,z),.38)
            yield 'gilt',rod((x,25,z),(0,35,0),.27)
        for j in range(24):
            r = .4+j*.6
            panel = sector(r,r+.6,0,.15,a,b,-10/14)
            yield 'gilt' if i%16==12 else 'seam',panel.apply_translation([0,35.27-r*10/14,0])
    yield 'hub',rod((0,-4,0),(0,0,0),1)
    yield 'gilt',rod((0,34.8,0),(0,39,0),.42)
