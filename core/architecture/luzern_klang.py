"""Luzern Klang: five imaginary lakeside spruce concert shells. Y up, metres."""
import numpy as np
from .akita import rod
from .garan import place
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


def saddle():
    """Slide the opposed hooks together across Z, enclose and pin from above."""
    xs = [-2,-1.3,-.94,-.74,-.38,.38,.74,.94,1.3,2]
    ys = [-.72,-.36,-.18,0,.18,.36,.72]
    zs = [-.52,-.21,-.1,.1,.21,.52]

    def part(i,j,k):
        if i in (2,6) and k==2:
            return 'peg'
        if 1<=j<=4 and 1<=k<=3:
            return 'west' if i < (4 if j%2 else 5) else 'east'
        if 1<=i<=7:
            return 'shoe' if j<3 else 'cap'

    for name in ('shoe','cap','west','east'):
        yield name,cut_stock(xs,ys,zs,lambda *p:part(*p)==name)
    for x in (-.84,.84):
        yield 'peg',block(x-.1,x+.1,-.84,.84,-.1,.1)


def crest(h,j):
    return h + 5*(j/10)**2 + 2.6*(j%2==0)


def shell(h):
    for j in range(-10,11):
        y,z = crest(h,j),2*j
        for role,m in saddle():
            yield role,m.apply_translation([0,y,z])
        for d in (-1,1):
            yield 'post',rod((11*d,1,z),(11*d,9,z),.31)
            yield 'knee',rod((11*d,5,z),(8*d,9+(y-9)*5/9,z),.2)
            def rib(t):
                return (d*(2+9*t),y-(y-9)*t*t,z)
            for i in range(12):
                yield 'rib',rod(rib(i/12),rib((i+1)/12),.23)
                x,b,_ = rib((i+1)/12)
                yield "packer",rod((x,b,z),(x,b+.95,z),.11)
            if j<10:
                yield 'rail',rod((11*d,9,z),(11*d,9,z+2),.24)
                for i in range(1,12):
                    x,b,_ = rib(i/12)
                    yield 'gold',rod((x,b,z),(x,b+(crest(h,j+1)-y)*(1-(i/12)**2),z+2),.081)
        if j==10:
            continue
        # Each bay is a ruled fold between two different parabolic frames.
        for i in range(-26,26):
            x = (i+_U)*.5
            t = np.maximum(0,(abs(x)-2)/9)
            for k in range(5):
                w = (k+_W)/5
                top = y+w*(crest(h,j+1)-y)
                b = top-(top-9)*t*t+.95+.13*_V
                color = 'gold' if i in (-26,25) or abs(i+.5)==4.5 else 'glass' if -4<=i<4 else ('lake','pine')[j%2]
                yield color,solid(np.column_stack((x,b,z+2*w)))


def hall(h):
    yield from shell(h)
    for i in range(-12,13,3):
        yield 'joist',block(i-.2,i+.2,.25,.8,-22,22)
        for z in range(-20,21,4):
            yield 'pile',rod((i,-2,z),(i,.25,z),.35)
    for i in range(-88,88):
        yield 'board',block(-13,13,.8,1,i/4,(i+1)/4)
    yield 'stage',block(-10,10,1,2,10,20)
    for i in range(-40,41):
        x = i*.22
        y = 5+(h-6)*(1-(x/10)**2)*(.6+.4*np.cos(x)**2)
        yield 'pipe',rod((x,2,18),(x,y,18),.105)
        yield 'gold',rod((x,y,18),(x,y+.28,18),.112)
    for z in range(-16,9):
        for d in (-1,1):
            for i in range(14):
                x = d*(1.5+.6*i)
                yield 'seat',block(x-.27,x+.27,1.4,1.5,z,z+.51)
                yield 'velvet',block(x-.27,x+.27,1,1.96,z-.09,z)


def members():
    yield 'pond',block(-74,74,-2.5,-2,-36,36)
    for i in range(-2,3):
        yield from place(hall(29-6*abs(i)),26*i,5*abs(i))
