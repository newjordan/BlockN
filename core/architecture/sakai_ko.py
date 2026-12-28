"""Sakai kō guild: speculative mountain of thirteen vent lanterns. Metres, Y up."""
from math import pi, tan
from trimesh.transformations import rotation_matrix
from .garan import place
from .kigumi import block
from .woolhall import cut_stock
from .akita import rod


PITCH = pi/24


def sector(mesh, i):
    x, _, z = mesh.vertices.T
    x *= z*tan(PITCH/2)
    return mesh.apply_transform(rotation_matrix(i*PITCH,[0,1,0]))


def course(i, height, pierced):
    # Matched fan-shaped holes: wider at the outer face, not square bores.
    return sector(cut_stock([-1,-.38,.38,1],[height,height+.26],
                            [2,2.61,2.83,3],lambda x,y,z: not pierced or x!=1 or z!=1),i)


def drum(stop):
    """Withdraw eight dogs before turning. 0..3 exposes three to zero slots per 45 degrees."""
    if stop not in range(4) or not isinstance(stop,int):
        raise ValueError('unindexed shutter')
    for i in range(48):
        yield 'bed',course(i,0,i%6==0)
        yield 'race',course(i+stop,.26,True)
        if i%6==0:
            yield 'dog',sector(block(-.38,.38,-.14,.77,2.61,2.83),i)
        if i%6<3:
            yield 'screen',sector(block(-1,1,.52,4.12,2.32,2.46),i)
            yield 'vane',sector(block(-1,1,.52,3.96,2.08,2.24),i+stop)
        yield 'lintel',sector(block(-1,1,4.12,4.42,2,3),i)
        if i%6==1:
            yield 'stile',sector(block(-.6,.6,0,4.12,3,3.24),i)


def hip(inner, outer, h, rise, rows):
    def profile(f):
        return inner+(outer-inner)*f,h+rise*(1-f)**1.65
    for j in range(rows):
        a,y = profile(j/rows)
        b,end = profile((j+1)/rows)
        for k in range(32):
            u = k/16-1
            for role,w,lo,hi in [('gold' if k==0 or j==rows-1 else 'kawara',1/16,0,.15),
                                  ('rafter',.028,-.32,0)]:
                if role=='rafter' and k%2:
                    continue
                m = block(u,u+w,y+lo,y+hi,a,b)
                x,t,z = m.vertices.T
                t += (end-y)*(z-a)/(b-a)+1.18*x*x*(z-inner)/(outer-inner)
                x *= z
                yield role,m


def side(levels):
    for k in range(levels):
        r,h = 10-2*k,9+7*k
        base = 0 if not k else h-7
        for i in range(-3,3):
            x = i*r/3
            yield 'post',block(x-.24,x+.24,base,h,r-.24,r+.24)
            for j in range(3):
                w = .44+.21*j
                yield 'arm',block(x-w,x+w,h-1.5+.5*j,h-1+.5*j,r-.4,r+.8+j*.72)
            if abs(i+.5)>1:
                yield 'plaster',block(x+.24,x+r/3-.24,base+.5,h-1.6,r-.11,r+.11)
                for j in range(8):
                    p = x+j*r/24
                    yield 'renji',block(p,p+.07,base+.5,h-1.6,r+.11,r+.19)
        for t in (base+.3,h-1.6,h-.4):
            yield 'nuki',block(-r,r,t,t+.34,r-.22,r+.22)
        inner = r-2 if k+1<levels else 3.3
        yield from hip(inner,r+2.8,h+.32,3.68,14)
        for j in range(10):
            a = 3.3+j*(r-3.3)/10
            m = block(-1,1,h-.24,h,a,a+(r-3.3)/10)
            m.vertices[:,0] *= m.vertices[:,2]
            yield 'board',m
        yield 'tie',block(-r,r,h-.76,h-.24,3.04,3.56)
    yield 'mast',block(3.04,3.56,0,h+4,3.04,3.56)
    yield 'bearer',block(-3.56,3.56,h+3.56,h+4,2.85,3.56)
    yield 'header',block(-3.56,3.56,h+8.42,h+8.74,2.42,2.98)
    # Saddle blocks rise from the lintel headers to the curved cap rafters.
    for i in range(-5,6):
        u = i/8
        top = h+8.74+4*((5-2.6)/4.76)**1.65+1.18*u*u*2.36/4.76
        yield "arm",block(u*2.6-.11,u*2.6+.11,h+8.74,top,2.47,2.73)
    yield from hip(.24,5,h+9.06,4,10)


def tower(levels,stop):
    for j in range(44):
        yield 'board',block(-11,11,-.24,0,j*.5-11,j*.5-10.5)
    for i in range(4):
        yield from place(side(levels),0,0,i)
    y = 13+7*(levels-1)
    for role,m in drum(stop):
        yield role,m.apply_translation([0,y,0])
    for j in range(8):
        yield 'gold',rod((0,y+9+j*.48,0),(0,y+9.48+j*.48,0),.86-.1*j)
    for j in range(5):
        yield 'bronze',rod((0,j*.4,0),(0,j*.4+.4,0),1.1+.18*abs(j-2))
    for j in range(-6,7):
        yield 'incense',rod((j*.14,2,0),(j*.14,4-j*j*.035,0),.045)


def members():
    for i in range(-2,3):
        n = 2-abs(i)
        yield 'ishi',block(26*i-13,26*i+13,-1,-.24,-26*n-13,26*n+13)
        for j in range(-n,n+1):
            yield from place(tower(1+n-abs(j),(i+j+1)%4),26*i,26*j)
