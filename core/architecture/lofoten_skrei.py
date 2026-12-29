"""Skrei: speculative Norwegian winter feast hall, crossed keel bents. Metres, Y up."""
import numpy as np
from .garan import place, slope
from .kigumi import solid, block, _U, _V, _W
from .woolhall import cut_stock

BAYS = range(-36,37,6)


def springer():
    """Two separate mortises in the pier; a pair of folding wedges through both feet."""
    xs = [-.55,-.42,-.14,.14,.42,.55]
    ys = [1,4.2,4.66,4.94,5.5,6]
    zs = [-.48,-.2,-.1,.1,.2,.48]
    def tine(i,j,k):
        return j>0 and 1<=k<=3 and i in (1,3)
    yield 'pier',cut_stock(xs,ys[:-1],zs,lambda i,j,k: not (tine(i,j,k) or j==2 and k==2))
    yield 'fork',cut_stock(xs,ys,zs,lambda i,j,k: j==4 or (tine(i,j,k) and not (j==2 and k==2)))
    mid = 4.8+.16*(_U-.5)
    for role,a,b in [('draw',4.66,mid),('lock',mid,4.94)]:
        yield role,solid(np.column_stack((1.5*_U-.75,a+(b-a)*_V,.2*_W-.1)))


def crossing():
    """Map notch boundaries to z + s*x/5 = ±.2; only the common rhombus loses depth."""
    for s,role in [(1,'over'),(-1,'under')]:
        m = cut_stock([-2,-1,1,2],[18,18.5,19],[-.2,.2],
                      lambda i,j,k: i!=1 or j==(s>0))
        x,_,z = m.vertices.T
        x[:] = np.where(abs(x)==1,.5*x-2.5*s*z,x)
        z[:] += s*x/5
        yield role,m


def profile(x):
    d = np.maximum(abs(x)-2,0)
    return 18-.7*d-.05*d*d


def bent():
    yield from crossing()
    for side in (-1,1):
        for s in (-1,1):
            yield from place(springer(),12*side,2.4*s*side)
            yield 'pad',block(12*side-.58,12*side+.58,0,1,2.4*s*side-.52,2.4*s*side+.52)
            for i in range(20):
                x = (2+.5*i)*side
                a,b = sorted((x,x+.5*side))
                _,m = slope('rib',a,b,-.2,.2,lambda x,z: profile(x),1)
                m.vertices[:,2] += s*m.vertices[:,0]/5
                if i==19:
                    # Extend the heel down to a level half-metre bearing.
                    m.vertices[m.vertices[:,1]<7,1] = 6
                yield 'rib',m


def flank():
    for i in range(27):
        a = i*.5
        yield slope('lining',a,a+.5,-40,40,lambda x,z: profile(x)+1,.18)
        for j in range(400):
            z = -40+j*.2
            yield slope(('tar','iron','slate')[(i+j*j+j//5)%3],a,a+.5,z,z+.2,
                        lambda x,z: profile(x)+1.18,.12)
    for z in BAYS:
        for j in range(24):
            a = z-3+j*.25
            window = 6<=j<18
            yield 'red',block(12.56,12.74,1,3 if window else 5.85,a,a+.248)
            if window:
                yield 'red',block(12.56,12.74,5,5.85,a,a+.248)
                for k in range(8):
                    y = 3+.25*k
                    yield ('amber','ice')[(j+k)%4==0],block(12.6,12.68,y,y+.23,a,a+.226)
        for x in (4,7,10):
            yield 'board',block(x-.65,x+.65,1.84,2,z-2.7,z+2.7)
            for t in (-1,1):
                yield 'bench',block(x+t-.22,x+t+.22,1.46,1.58,z-2.7,z+2.7)
                for u in (-2,0,2):
                    yield 'leg',block(x+t-.14,x+t+.14,1,1.46,z+u-.14,z+u+.14)
                    yield 'leg',block(x+t*.42-.1,x+t*.42+.1,1,1.84,z+u-.1,z+u+.1)
    for j in range(52):
        x = j*.25
        h = profile(x+.125)+1
        yield 'red',block(x,x+.248,5 if j<10 else 1,h,-39.26,-39)
        yield 'red',block(-x-.248,-x,5 if j<10 else 1,h,-39.26,-39)
        if j%4==0:
            for s in (-1,1):
                yield 'trim',block(s*x-.08,s*x+.08,5 if j<10 else 1,h,-39.44,-39.26)
    # Rising carved prow, stepped back into the ridge beam.
    for j in range(28):
        z = -39-j*.22
        y = 19.3+.007*j*j
        yield 'prow',block(-.35,.35,y,y+1,z-.22,z)
        yield 'trim',block(-.4,.4,y+1,y+1.15,z-.22,z)
    yield 'gold',block(-.48,.48,24.7,25.25,-46,-44.8)


def members():
    yield 'snow',block(-19,19,-.4,0,-49,49)
    for z in BAYS:
        yield from place(bent(),0,z)
        for d in (-1,1):
            a = z+d*2.4
            yield 'joist',block(-11.45,11.45,0,.76,a-.28,a+.28)
    for i in range(114):
        x = -11.45+i*.2
        yield 'deck',block(x,x+.199,.76,1,-39,39)
    for turn in (0,2):
        yield from place(flank(),0,0,turn)
    yield 'ridge',block(-.35,.35,19.3,20.3,-39,39)
    for z in range(-30,31,12):
        yield 'hearth',block(-1,1,1,1.34,z-3,z+3)
        for j in range(22):
            a = z-2.75+j*.25
            yield 'ember',block(-.74,.74,1.34,1.49+.09*(j%3),a,a+.24)
