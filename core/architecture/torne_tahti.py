"""Tähti — speculative Torne Valley pine cathedral, pleated midsummer star."""
from math import cos, sin, pi, tan
from .kigumi import block
from .woolhall import cut_stock

W = tan(pi/24)


def crown(s):
    """Two sliding butterflies. Entire mortise profile constant along plumb Y."""
    xs = [-.5,-.32,-.18,.18,.32,.5]
    def fold(m):
        x,y,z = m.vertices.T
        for c in (-.25,.25):
            mask = abs(x-c)<.08
            x[mask] = c+(x[mask]-c)*(1+2*abs(z[mask]-10))
        y[:] += 32-.7*z+s*x
        return m
    for role,zs in [('head',[5,9.6,10]),('heel',[10,10.4,26.5])]:
        yield role,fold(cut_stock(xs,[-1,0],zs,
            lambda i,j,k: i%2==0 or k==int(role=='heel')))
    for j in (1,3):
        yield 'key',fold(cut_stock(xs[j:j+2],[-1,0],[9.6,10,10.4],lambda *a: True))


def panel(l,r,a,b,u,v,skew=0,pitch=0):
    m = block(l*W,r*W,a,b,u,v)
    x,y,z = m.vertices.T
    x[:] *= z
    y[:] += skew*x-pitch*z
    return m


def bay(i):
    s = (-1)**i
    yield from crown(s)
    for j in range(7):
        yield 'ishi',panel(-1,1,-2.3+j*.3,-2+j*.3,.25,30-j*.8)
    for j in range(48):
        yield 'tread' if j%2 else 'board',panel(-1,1,-.2,0,.25+j*.5,.75+j*.5)
    for u in (5,23.5):
        h = 30-.7*(u+.8)-W*(u+.8)
        yield 'post',panel(-.5 if u==5 else -.12,.5 if u==5 else .12,0,h-1,u,u+.8)
        ring = panel(-1,1,h,h+1,u,u+.8)
        x,y,z = ring.vertices.T
        top = y>h
        y[top] = 31-.7*z[top]+s*x[top]
        yield 'ring',ring
        for j in range(5):
            yield 'gold' if j%2 else 'red',panel(-.55 if u==5 else -.15,.55 if u==5 else .15,
                h-1+j*.2,h-.8+j*.2,u,u+.8)
    # Red weatherboards with paired amber lights; four processional doors.
    for j in range(20):
        l,r = j/10-1,(j+1)/10-1
        door = i%6==0 and 3<=j<17
        light = j in (3,4,6,7,12,13,15,16)
        if light:
            yield 'glass',panel(l,r,5,10,23,23.22)
            if not door:
                yield 'red',panel(l,r,0,5,23,23.22)
        a = 10 if light else 5 if door else 0
        wall = panel(l,r,a,16,23,23.22)
        x,y,z = wall.vertices.T
        t = y>a
        y[t] = 31-.7*z[t]+s*x[t]
        yield 'red' if j%2 else 'rust',wall
    for u in range(7,21):
        if i%6:
            yield 'board',panel(-.83,.83,.48,.58,u,u+.36)
            yield 'oak',panel(-.83,.83,0,1,u+.36,u+.46)
            yield 'oak',panel(-.83,.83,0,.48,u,u+.1)
    for j in range(44):
        u = 5+j*.5
        yield 'deck',panel(-1,1,32,32.14,u,u+.5,s,.7)
        for k in range(12):
            role = 'gold' if (k==0 and s<0) or j in (9,42) else ('pine','tar','cap')[(i+j+2*k)%3]
            yield role,panel(k/6-1,(k+1)/6-1,32.14,32.32+.05*(j%2),u,u+.5,s,.7)
    # Lantern carried on inner ring, glazed facets.
    wall = panel(-1,1,32.32,35,5,5.5,s,.7)
    y = wall.vertices[:,1]
    y[y>30] = 29.8
    yield 'ring',wall
    for j in range(6):
        yield 'glass' if j in (1,2,3,4) else 'red',panel(j/3-1,(j+1)/3-1,29.8,35,5,5.5)
    yield 'ring',panel(-1,1,35,35.6,.25,6.5)
    for j in range(25):
        u = .25+j*.25
        for k in range(6):
            yield 'gold' if k==0 else 'tar' if j%2 else 'pine',panel(
                k/3-1,(k+1)/3-1,55.1,55.5,u,u+.25,0,3)


def members():
    yield 'mast',block(-.175,.175,35,59,-.175,.175)
    for a,b in [(-1.4,-.175),(.175,1.4)]:
        yield 'gold',block(a,b,57,57.35,-.16,.16)
    for i in range(24):
        t = i*pi/12
        for role,m in bay(i):
            x,_,z = m.vertices.T
            x[:],z[:] = cos(t)*x-sin(t)*z,sin(t)*x+cos(t)*z
            yield role,m
