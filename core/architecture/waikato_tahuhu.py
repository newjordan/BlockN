"""Imagined Māori-inspired meeting ground; invented tōtara splice and abstract relief. Y up."""
from math import sin, cos
from .garan import place, slope
from .hida import timber
from .kigumi import block
from .woolhall import cut_stock


def joint(taper=.05):
    """A single transverse wedge occupies both lap rebates and both fork cheeks."""
    def drift(m):
        x,y,z = m.vertices.T
        z[z==.16] += x[z==.16]*taper
        return m
    ys = [13,13.46,13.65,13.84,14.3]
    yield 'fork',drift(cut_stock([-1,-.55,.55,1],[11,*ys],[-.8,-.16,.16,.8],
        lambda i,j,k: j==0 or (i!=1 and not (j in (2,3) and k==1))))
    for side in (-1,1):
        ends = [-4,-.65,-.16,.16,.65] if side<0 else [-.65,-.16,.16,.65,4]
        def solid(i,j,k):
            return k==(0 if side<0 else 3) or ((j<2)==(side<0) and
                    not (j in (1,2) and k==(2 if side<0 else 1)))
        yield 'heel' if side<0 else 'nose',drift(cut_stock([-.55,.55],ys,ends,solid))
    yield 'cotter',drift(block(-1.45,1.45,13.46,13.84,-.16,.16))


def relief(cx,cy,z,r):
    def point(i):
        a = .35*i
        d = r*(1-.026*i)
        return cx+d*cos(a),cy+d*sin(a),z
    for i in range(32):
        yield 'shell',timber(point(i),point(i+1),.054*r)


def roof(x,z):
    return 14.3-.64*(abs(x)-.55).clip(min=0)


def house():
    for z in range(-20,21,8):
        yield from place(joint(),0,z)
        yield 'heart',block(-.78,.78,.3,11,z-.74,z+.74)
        for y in range(1,11):
            yield 'ochre',block(-.8,.8,y,y+.24,z-.78,z+.78)
    for i in range(-48,48):
        yield 'board',block(-10,10,0,.3,i/2,i/2+.5)
    for s in (-1,1):
        a,b = sorted([s*.55,s*12])
        for j in range(-23,24,2):
            yield slope('rib',a,b,j-.19,j+.19,lambda x,z:roof(x,z)-.55,.55)
            yield 'post',block(s*10-.31,s*10+.31,0,7.702,j-.27,j+.27)
            for k in range(10):
                x = s*(1.1+k)
                yield slope(('shell','ink','ochre')[k%3],x-.23,x+.23,j-.2,j+.2,
                            lambda x,z:roof(x,z)-.61,.06)
        for i in range(24):
            a,b = sorted([s*i/2,s*(i+1)/2])
            for j in range(-48,48):
                yield slope(('reed','flax','rush','reed')[(j+i//6)%4],a,b,j/2,j/2+.5,roof,.24)
        for i in range(-34,46):
            z = i/2
            yield 'lining',block(10*s-.1,10*s+.1,.3,7.7,z,z+.5)
            for k in range(12):
                x = s*9.85
                h = 1+.5*k
                yield ('ink','ochre','shell','ink')[(k+abs(i%8-4))%4],block(x-.05,x+.05,h,h+.32,z,z+.5)
        for j in range(-8,11):
            for x in (3,5,7):
                yield 'mat',block(s*x-.92,s*x+.92,.3,.38,j*2-.8,j*2+.8)
        # Deep projecting bargeboards, with separate spiral inlays in relief.
        a,b = sorted([0,s*12.6])
        yield slope('ochre',a,b,-24.48,-24,lambda x,z:12.7-.64*abs(x),2.2)
        for i in range(12):
            x = s*(i+.54)
            yield from relief(x,13.8-.64*abs(x),-24.49,.47)
        yield 'end',block(s*12-.62,s*12+.62,3.9,6.3,-24.65,-24)
        yield from relief(12*s,5,-24.66,.56)
    for z in (-17,23):
        for i in range(-20,20):
            lo = 4.6 if z<0 and (-9<=i<-3 or 4<=i<12) else .3
            if z<0 and 4<=i<12:
                yield 'lining',block(i/2,i/2+.5,.3,1.6,z-.1,z+.1)
            panel = block(i/2,i/2+.5,lo,15,z-.1,z+.1)
            x,y,w = panel.vertices.T
            y[y==15] = roof(x[y==15],w[y==15])-.55
            yield 'lining' if i%3 else 'amber',panel
    yield 'ochre',block(-5,-1,4.6,5.65,-17.4,-17.1)
    for i in range(4):
        yield from relief(i-4.5,5.12,-17.41,.45)
    yield 'end',block(-.8,.8,13,17,-24.7,-24)
    for i in range(3):
        yield from relief(0,13.8+1.2*i,-24.71,.56)


def members():
    yield 'grass',block(-76,76,-1,0,-60,70)
    yield 'court',block(-28,28,0,.04,-58,-10)
    for x,z,t,k in [(0,28,0,1.6),(-51,-30,1,.93),(51,-30,3,.93)]:
        yield from place(house(),x,z,t,k)
