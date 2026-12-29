"""Winter fleet cathedral, speculative Lofoten launch halls. Y up, keel along Z."""
import numpy as np
from .kigumi import block
from .woolhall import brace, cut_stock
from .hardanger_opera import canopy

STEP = np.pi/96
R = 3
P, T = R*np.sin(STEP*np.array([1,7]))


def roll(theta):
    """Rock about successive arrises. Each change of pivot advances one chord."""
    n = np.rint(theta/STEP)
    phase = theta-n*STEP
    return R*(np.cos(phase)-1), R*np.sin(phase)+2*n*R*np.sin(STEP/2)


def shoe():
    """Faceted sole, through tongue, side-driven square peg and keel bearer."""
    z = R*np.sin(np.arange(-22,23)*STEP)
    y = [-R,-.55,-.37,-.37+2*P,0]
    sector = cut_stock([-.34,-.15,.15,.34],y,z,
                       lambda i,j,k: j==0 or (i==1 and 15<=k<29 and not (j==2 and 21<=k<23)))
    v = sector.vertices
    low = v[:,1]==-R
    v[low,1] = -np.sqrt(R**2-v[low,2]**2)
    yield 'sector',sector
    yield 'bearer',cut_stock([-.34,-.15,.15,.34],[*y[1:-1],0],[-7,-T,-P,P,T,7],
                             lambda i,j,k: not (i==1 and 1<=k<=3 or j==1 and k==2))
    yield 'peg',block(-.48,.48,y[2],y[3],-P,P)


def cradle():
    for x in (-1.6,1.6):
        for role,m in shoe():
            yield role,m.apply_translation([x,0,0])
    for j in range(-6,7):
        yield 'bolster',block(-2.5,2.5,0,.3,j-.17,j+.17)
        yield 'thwart',block(-(.14+1.75*(1-(j/8)**2)),(.14+1.75*(1-(j/8)**2)),2.1,2.24,j-.13,j+.13)
    yield 'keel',block(-.17,.17,.3,.68,-8,8)
    for s in (-1,1):
        for j in range(-16,16):
            for k in range(10):
                plank = block(-.06,.06,.6+.23*k,.83+.23*k,j/2,(j+1)/2)
                x,y,z = plank.vertices.T
                t = (y-.6)/2.3
                x += s*(.14+(3.05*t-.65*t*t)*(1-(z/8)**2))
                y += t*(z/8)**4
                yield ('gilt' if k==9 else 'clinker' if k%2 else 'larch'),plank
        yield 'stem',block(-.2,.2,.68,4.4,s*8-.1,s*8+.1)
        yield 'gilt',block(-.24,.24,4.4,4.74,s*8-.46,s*8+.46)


def hall(n,h):
    L = 10*n
    for j in range(n):
        z = 20*j+10-L
        for role,m in cradle():
            yield role,m.apply_translation([0,4,z])
        for x in (-1.6,1.6):
            yield 'way',block(x-.45,x+.45,.5,1,z-10,z+10)
    for i in range(-L,L,4):
        z = i+2
        for j in range(-24,24):
            yield 'board',block(.5*j,.5*j+.498,0,.5,i,i+4)
        for s in (-1,1):
            for x,top in [(6,h-7),(11,9.14)]:
                a = s*x
                yield 'mast',block(a-.4,a+.4,.5,top,z-.4,z+.4)
                yield 'knee',brace(a,top-4,z,-s*3,4)
            a,b = sorted([s*6.4,s*11.4])
            yield "aisle_tie",block(a,b,9.14,9.64,z-.25,z+.25)
            for j in range(10):
                a = i+j*.4
                yield 'stave',block(s*11.5-.1,s*11.5+.1,.5,9.5 if j%5 else 7,a,a+.38)
                yield 'amber',block(s*6-.1,s*6+.1,15,h-7,a,a+.38)
            for j in range(3):
                yield 'girt',block(s*6-.34,s*6+.34,13+j*4,13.4+j*4,i,i+4)
            yield 'scissor',brace(s*6,h-7,z+s*.15,-s*8,4.64)
        yield 'tie',block(-6.7,6.7,h-7,h-6.5,z-.34,z+.34)
        yield 'king',block(-.2,.2,h-6.5,h-.56,z-.2,z+.2)
    for s in (-1,1):
        for j in range(-29,30):
            x = .4*j
            yield 'face',block(x-.19,x+.19,11 if abs(x)<4.4 else .5,
                               (h if abs(x)<=6 else 21)-abs(x),s*L-.16,s*L+.16)
        for d in (-1,1):
            yield 'gilt',brace(0,11,s*(L+.3),d*5,5)
            for j in range(7):
                yield 'carving',brace(d*(j*.7),h-11,s*(L+.3),-d*(j*.7),9-j)
        for role,m in canopy(7,15,L+1):
            if s*m.bounds.mean(0)[0]>0:
                yield role,m.apply_translation([s*6,0,0])
    yield from canopy(7,h,L+2)


def members():
    for j in (0,-1,1,-2,2):
        for role,m in hall(5-abs(j),40-6*abs(j)):
            yield role,m.apply_translation([29*j,0,0])
