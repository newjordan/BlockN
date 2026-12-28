"""Contemporary BC coast canoe courts, not a traditional house reconstruction.
Metres, Y up. Flat spliced bands pass through four slots in each crown.
"""
from math import cos, sin, pi
from .kigumi import block
from .woolhall import cut_stock
from .garan import place
from .akita import rod


def saddle():
    xs = [-1.5,-.84,-.75,.75,.84,1.5]
    zs = [-.6,-.38,-.22,.22,.38,.6]
    yield 'crown',cut_stock(xs,[-.8,0],zs,lambda i,j,k: not(i%2 and k%2))
    for s in (-1,1):
        half = cut_stock([0,.4,.75],[0,.28,.94],[-.55,.55],lambda i,j,k:i or not j)
        yield 'jaw',half.apply_scale([s,1,1])
    yield 'spine',block(-.4,.4,.28,1.08,-2,2)
    for z in (-.38,.22):
        yield 'binding',cut_stock(xs[1:-1],[-.89,-.8,1.08,1.17],[z,z+.16],
                                  lambda i,j,k:i!=1 or j!=1)


def rise(x,h):
    return h-(h-9)*((abs(x)-1.5)/14.5)**2


def braid(s,h):
    # Two rectangular laminations exchange front and back three times.
    for i in range(48):
        m = block(i,i+1,-.28,.28,-.19,.19)
        for p in m.vertices:
            t,y,z = p
            a = pi*t/16
            x = 1.5+14.5*t/48
            p[:] = x,rise(x,h)-.4+y+s*.6*sin(a),z+s*.35*cos(a)
        yield 'ochre' if s==1 else 'cedar',m


def canoe():
    for j in range(-36,36):
        for i in range(-6,6):
            m = block(i,i+1,0,.11,j,j+1)
            for p in m.vertices:
                u,y,t = p
                u,t = u/6,t/36
                p[:] = u*1.65*(1-.96*t*t),.7+u*u+2.4*t**6+y,17*t
            yield 'lip' if i in (-6,5) else 'hull',m
    for j in range(-6,7):
        t = j/8
        w = 1.5*(1-.96*t*t)
        y = 1.6+2.4*t**6
        yield 'thwart',block(-w,w,y,y+.12,17*t-.18,17*t+.18)
    for z in (-6,0,6):
        yield 'cradle',block(-2,2,0,.7,z-.22,z+.22)


def court(h,n):
    for j in range(-n,n+1):
        z = 4*j
        for role,m in saddle():
            yield role,m.apply_translation([0,h,z])
        for side in (-1,1):
            for strand in (-1,1):
                for role,m in braid(strand,h):
                    yield role,m.apply_scale([side,1,1]).apply_translation([0,0,z])
            x = 16*side
            yield 'ishi',block(x-.88,x+.88,0,.6,z-.88,z+.88)
            yield 'pillar',block(x-.5,x+.5,.6,8.32,z-.56,z+.56)
            yield 'shoe',block(*sorted((x,x+.5*side)),8.32,8.88,z-.56,z+.56)
            yield 'brace',rod((x,5,z),(side*13,rise(13,h)-.4,z),.24)
            for k in range(7):
                y = 6+.3*k
                yield 'lip',block(x-.54,x+.54,y,y+.13,z-.6,z+.6)
            for i in range(9):
                u = 1.5+14.5*i/9
                y = rise(u,h)
                yield 'packer',block(side*u-.1,side*u+.1,y-.4+.6*abs(sin(pi*i/3))+.28,y+1,z-.56,z+.56)
                yield 'purlin',block(side*u-.13,side*u+.13,y+1,y+(1.17 if i==0 else 1.3),z-2,z+2)
            for i in range(27):
                for k in range(8):
                    m = block(i,i+1,1.3,1.46,z-2+k/2,z-1.5+k/2)
                    for p in m.vertices:
                        u = 1.5+14.5*p[0]/27
                        p[:] = u,p[1]+rise(u,h),p[2]
                    role = 'trim' if i in (0,26) or abs(z-1.75+k/2)>4*n else 'shake'
                    yield role,m.apply_scale([side,1,1])
        yield 'lantern',block(-1.5,1.5,h+1.17,h+1.3,z-2,z+2)
    for x in (-9,0,9):
        for z in (-20,20):
            yield from place(canoe(),x,z)
    for j in range(-8*n-4,8*n+4):
        yield 'board',block(-18,18,-.24,0,j/2,j/2+.5)
    for side in (-1,1):
        for i in range(5):
            x = side*(11.5+.8*i)
            yield 'tier',block(x-.4,x+.4,0,.42*(i+1),-4*n,4*n)
            for j in range(-4*n,4*n):
                yield 'seat',block(x-.3,x+.3,.42*(i+1),.42*(i+1)+.1,j,j+.96)


def members():
    yield from court(36,13)
    for x in (-36,36):
        yield from place(court(25,10),x,0)
