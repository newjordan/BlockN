"""Merina-inspired audience hill. Invented diamond-pinned rosewood horn forks, metres Y up."""
from .woolhall import cut_stock
from .kigumi import block
from .garan import slope
from .hida import timber


def horns(end=2.8):
    # Simultaneous coordinates along both pitches; det d(x,y)/d(u,v) = 3.2.
    def form(m):
        u,v = m.vertices[:,:2].copy().T
        # Level both feet on the tie rather than bearing on an arris.
        u[u==-8] = -7.75-v[u==-8]
        v[v==-8] = -7.75-u[v==-8]
        m.vertices[:,0] = u-v
        m.vertices[:,1] = 1.6*(u+v)
        return m
    short = [-.25,-.075,.075,.25]
    long = [-8,*short] + ([end] if end>.25 else [])
    depth = [-.34,-.14,.14,.34]
    yield 'fork',form(cut_stock(long,short,depth,lambda i,j,k:
        i not in (1,2,3) or (k!=1 and (i,j)!=(2,1))))
    yield 'blade',form(cut_stock(short,long,depth,lambda i,j,k:
        j not in (1,2,3) or (k==1 and (i,j)!=(1,2))))
    yield 'pin',form(block(-.075,.075,-.075,.075,-.53,.53))


def hall(n,bays):
    h,d = 5*n,2*bays
    peak = h+12.4
    yield 'ishi',block(-10,10,-1,0,-d-2,d+2)
    for z in range(-d,d+1,4):
        for role,m in horns(2.8 if abs(z)==d else .25):
            yield role,m.apply_translation([0,peak,z])
        yield 'tie',block(-8.5,8.5,h-.55,h,z-.34,z+.34)
        for x in (-8,-4,4,8):
            yield 'post',block(x-.23,x+.23,0,h-.55,z-.23,z+.23)
            for s in (-1,1):
                yield 'brace',timber((x,h-2,z),(x+s*1.3,h-.55,z),.105)
        if abs(z)<d:
            for x in range(-6,7,2):
                yield 'mat',block(x-.95,x+.95,.01,.07,z-1.92,z+1.92)
    for s in (-1,1):
        x = s*8
        for j in range(32):
            a,b = sorted((s*j/4,s*(j+1)/4))
            for i in range(4*d):
                z = -d+i*.5
                yield slope(('hay','reed','ochre')[(j+i*7+i*j)%3],a,b,max(z,-d+.34),min(z+.5,d-.34),
                            lambda x,z:peak+.8-1.6*abs(x),.32+.03*(j%2))
        for j in range(n):
            y = 5*j
            yield 'beam',block(x-.19,x+.19,y,y+.42,-d,d)
            for i in range(4*d):
                z = -d+.5*i
                for lo,hi in ((.42,1.45),(3.75,4.45)):
                    yield 'red',block(x-.1,x+.1,y+lo,y+hi,z,z+.495)
                for k in range(3):
                    w = z+k/6
                    yield 'screen',block(x-.06,x+.06,y+1.45,y+3.75,w,w+.063)
            z = s*d
            for i in range(-16,16):
                if s<0 and j==0 and -3<=i<3:
                    continue
                u = i*.5
                yield 'board',block(u,u+.49,y,y+4.5,z-.1,z+.1)
                for k in range(4):
                    yield ('gold' if (i+k)%4==0 else 'red'),block(u+.04,u+.46,y+k+.32,y+k+.68,z-.16,z+.16)
            yield 'beam',block(-8,8,y+4.5,y+5,z-.23,z+.23)
        for i in range(-28,28):
            a = i/4
            yield 'gablewood',block(a,a+.245,h,peak-.8-1.6*max(abs(a),abs(a+.25)),z-.09,z+.09)
        for i in range(1,7):
            yield 'gold',timber((0,h+i*1.7,z+s*.15),(s*(7-i),h,z+s*.15),.09)
    yield 'ridge',block(-.24,.24,peak+1.12,peak+1.58,-d+.34,d-.34)
    yield 'deck',block(-3,3,.07,.75,d-5,d-1)
    yield 'gold',block(-1,1,.75,1.28,d-3,d-2)
    yield 'red',block(-1,1,1.28,3.7,d-2,d-1.8)
    for x in (-1,1):
        yield 'gold',block(x-.11,x+.11,.75,4,d-2.1,d-1.7)


def members():
    yield 'earth',block(-37,37,-2,-1,-40,31)
    for x,z,n,bays,y in [(0,8,4,9,5),(-24,14,2,6,3),(24,14,2,6,3),
                         (-24,-19,1,5,0),(24,-19,1,5,0)]:
        if y:
            yield 'clay',block(x-11,x+11,-1,y-1,z-2*bays-3,z+2*bays+3)
        for role,m in hall(n,bays):
            yield role,m.apply_translation([x,y,z])
        for i in range(5*(y+1)):
            front = z-2*bays-2-(i+1)*.4
            yield 'tread',block(x-3,x+3,-1,y-i*.2,front,front+.4)
