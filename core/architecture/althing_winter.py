"""Imagined Icelandic winter þing. Seven driftwood vaults on a shared strand, Y up."""
from math import cosh
import numpy as np
from .akita import rod
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


def lock():
    """Slide the double-headed dog through the paired crown rebates along Z."""
    xs = [-1,-.68,-.38,0,.38,.68,1]
    ys = [0,.2,.42,.78,1.,1.2]

    def dog(i,j):
        return j==2 and 1<=i<=4 or i in (1,4) and j in (1,3)

    for side,role in enumerate(('west','east')):
        yield role,cut_stock(xs,ys,[-.36,.36],lambda i,j,k: (i>=3)==side and not dog(i,j))
    yield 'dog',cut_stock(xs,ys,[-.54,.54],lambda i,j,k: dog(i,j))


def height(x,a):
    return 4+a*(cosh(12/a)-cosh(x/a))


def strip(x,b,a,y,d,z,w):
    low,high = height(x,a),height(b,a)
    return solid(np.column_stack((x+(b-x)*_U,low+(high-low)*_U+y+d*_V,z+w*_W)))


def vault(a,n):
    h = height(1,a)
    yield 'plinth',block(-13,13,-1,-.24,-n-1,n+1)
    for i in range(-4*n-4,4*n+4):
        yield 'board',block(-13,13,-.24,0,i/4,(i+1)/4)
    for s in (-1,1):
        x = 11.7*s
        yield 'sill',block(x-.5,x+.5,3.5,4,-n-.5,n+.5)
        for z in range(-n,n+1,4):
            yield 'post',block(x-.43,x+.43,0,3.5,z-.4,z+.4)
        for j in range(4):
            c = s*(4.5+1.55*j)
            yield 'tier',block(c-.775,c+.775,0,.42*(j+1),-n+3,n-3)
            for z in range(-n+4,n-3,2):
                y = .42*(j+1)
                yield 'bench',block(c-.42,c+.42,y,y+.45,z-.96,z+.96)
                yield 'wool' if (z//2+j)%3 else 'gold',block(c-.45,c+.45,y+.45,y+.53,z-.95,z+.95)
    spans = [(i,i+1) for i in range(-12,12) if i not in (-1,0)]
    for z in range(-n,n+1,4):
        for s in (-1,1):
            # Scribed springing block under the steep first chord.
            u = _U if s<0 else 1-_U
            yield "haunch",solid(np.column_stack((s*(11.98-.78*u),4+_V*((.02+.78*u)*(height(11,a)-4)),z+.72*(_W-.5))))
        for role,m in lock():
            yield role,m.apply_translation([0,h,z])
        for x,b in spans:
            yield 'arch',strip(x,b,a,0,1.2,z-.36,.72)
        for s in (-1,1):
            yield 'brace',rod((11.7*s,2,z),(9*s,height(9,a),z),.22)
            yield 'chain',rod((3*s,height(3,a),z),(3*s,5.5,z),.046)
            yield 'lamp',block(3*s-.26,3*s+.26,4.6,5.5,z-.26,z+.26)
    for x,b in spans+[(-1,1)]:
        yield 'deck',strip(x,b,a,1.2,.24,-n-.6,2*n+1.2)
        for i in range(-2*n-1,2*n+1):
            yield ('moss','peat','grass')[(x*x+7*i+i//3)%3],strip(x,b,a,1.44,.38,i/2,.49)
        for s in (-1,1):
            yield 'fascia',strip(x,b,a,1.2,.62,s*(n+.65)-.15,.3)
    for s in (-1,1):
        z = s*(n-.65)
        for i in range(-44,45):
            x = i/4
            yield 'gable' if i%4 else 'slat',block(x-.125,x+.125,5 if abs(x)<2 else 0,
                height(max(1,abs(x)+.125),a)-.05,z-.16,z+.16)
        yield 'lintel',block(-2.4,2.4,4.4,5,z-.28,z+.28)
        for t in (-1,1):
            yield 'jamb',block(t*1.8-.2,t*1.8+.2,0,4.4,z-.28,z+.28)
            yield 'horn',rod((t*3,h-.7,s*(n+.4)),(-t*2,h+4,s*(n+.4)),.18)
        yield "boss",rod((0,h*.64,z),(0,h*.64,s*(n+.2)),.31)
        for i in range(18):
            ang = i*np.pi/9
            yield 'sun',rod((0,h*.64,s*n),(3*np.cos(ang),h*.64+3*np.sin(ang),s*n),.11)


def members():
    yield 'strand',block(-100,100,-1.5,-1,-38,45)
    for i in range(-3,4):
        for role,m in vault(4.8+abs(i)*.85,32-4*abs(i)):
            yield role,m.apply_translation([28*i,0,0])
        for j in range(48):
            yield 'board',block(i*28-14,i*28+14,-.24,0,33+j/4,33+(j+1)/4)
        for x in (-10,0,10):
            yield 'sleepers',block(i*28+x-.4,i*28+x+.4,-1,-.24,33,45)
        if i:
            yield 'walk',block(i*28-3,i*28+3,-1,0,33-4*abs(i),33)
