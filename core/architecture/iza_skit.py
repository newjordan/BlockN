"""Imaginary Maramureș skete above the Iza. Y up, metres before scaling."""
import numpy as np
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock, brace


def crib(door=False):
    """One oak course. Four inclined beds, bored together for vertical pins."""
    def axis(r):
        return [-r-.75,-r-.25,-r-.06,-r+.06,-r+.25,r-.25,r-.06,r+.06,r+.25,r+.75]
    def bed(m):
        x,y,z = m.vertices.T
        seam = y==.2
        y[seam] += .16*(abs(x[seam])-6)+.12*(abs(z[seam])-16)
        return m
    for s in (-1,1):
        a = [6*s+t for t in (-.25,-.06,.06,.25)]
        b = [16*s+t for t in (-.25,-.06,.06,.25)]
        yield 'cheek',bed(cut_stock(a,[0,.2,.4],axis(16),lambda i,j,k:
            k not in (1,2,3,5,6,7) or j==1 and not (i==1 and k in (2,6))))
        lengths = [axis(6)]
        if door and s==-1:
            lengths = [axis(6)[:5]+[-1.6],[1.6]+axis(6)[5:]]
        for xs in lengths:
            yield 'saddle',bed(cut_stock(xs,[0,.2,.4],b,lambda i,j,k:
                i not in (1,2,3,5,6,7) or j==0 and not (k==1 and i in (2,6))))
        for t in (-1,1):
            yield 'pin',block(a[1],a[2],0,.4,16*t-.06,16*t+.06)


def needle(x,z,y,r,h,n):
    # Four hip rafters inside a skirt of diminishing shakes.
    for s in (-1,1):
        for t in (-1,1):
            m = brace(x+s*(r-.22),y,z+t*(r-.22),-s*(r-.22),h)
            m.vertices[:,2] -= t*(r-.22)*(m.vertices[:,1]-y)/h
            yield 'hip',m
    for side in range(4):
        for j in range(n):
            u = (j+_V)/n
            w = r*(1-u)+.11*u
            count = max(1,round(4*r*(1-j/n)))
            for i in range(count):
                a,b = w*(2*(i+_U)/count-1),w+.08*_W
                for _ in range(side):
                    a,b = b,-a
                yield 'copper' if j in (1,n-2) else 'slate',solid(np.column_stack((x+a,y+h*u,z+b)))
    yield 'cross',block(x-.11,x+.11,y+h-.4,y+h+2,z-.11,z+.11)
    yield 'cross',block(x-.75,x+.75,y+h+1,y+h+1.18,z-.1,z+.1)


def church(tall):
    yield 'foot',block(-6.6,6.6,-1,0,-16.6,16.6)
    for i in range(32):
        yield 'board',block(-5.75,5.75,0,.18,i-16,i-15.01)
    for j in range(20):
        for role,m in crib(j<11):
            yield role,m.apply_translation([0,j*.4,0])
    for s in (-1,1):
        yield 'portal',block(1.45*s-.15,1.45*s+.15,0,4.5,-16.48,-15.52)
        for j in range(30):
            w = 6-(j+.5)*.2
            yield 'gable',block(-w,w,8+j*.4,8.4+j*.4,16*s-.17,16*s+.17)
        for z in range(-16,17,2):
            yield 'post',block(s*7.7-.16,s*7.7+.16,-1,5,z-.16,z+.16)
            yield 'corbel',brace(s*7.7,3.3,z,-s*1.5,1.7)
            yield 'rafter',brace(s*6,8,z,-6*s,12)
            yield 'strut',brace(0,10,z,3*s,4)
            if s==1:
                yield 'king',block(-.16,.16,8.32,20,z-.15,z+.15)
                yield 'tie',block(-6.4,6.4,8,8.32,z-.15,z+.15)
        yield 'plate',block(s*7.7-.18,s*7.7+.18,5,5.34,-17,17)
        for j in range(40):
            skirt = j<8
            d = (j if skirt else j-8)+(1-_U if s==1 else _U)
            x = s*(8.6-.3*d if skirt else 8-.25*d)
            y = 4.7+.26*d if skirt else np.where(d<8,6+.25*d,4+.5*d)
            for i in range(-36,36):
                if tall and j>=24 and -30<=i<-14:
                    continue
                role = 'copper' if j in (0,8,15) else ('ash' if (i+3*j)%7<2 else 'slate')
                yield role,solid(np.column_stack((x,y+.18*_V,(i+_W)/2)))
    yield 'ridge',block(-.17,.17,20,20.35,-18,18)
    if not tall:
        yield "deck",block(-2,2,20.18,20.35,-12,-8)
        yield from needle(0,-10,20.35,1.8,7,12)
        return
    for s in (-1,1):
        for t in (-1,1):
            x,z = 3.7*s,-11+3.7*t
            yield 'mast',block(x-.28,x+.28,.18,34,z-.28,z+.28)
            yield from needle(4.2*s,-11+4.2*t,34,.8,6,12)
        for j in range(48):
            y = 10+j*.4
            yield 'shaft',block(3.9*s-.1,3.9*s+.1,y,y+.4,-15,-7)
            yield 'shaft',block(-3.8,3.8,y,y+.4,-11+3.9*s-.1,-11+3.9*s+.1)
        for i in range(-9,10):
            for x,z in ((i*.5,-11+s*4.6),(s*4.6,-11+i*.5)):
                yield 'pale',block(x-.07,x+.07,29.6,31,z-.07,z+.07)
                if i%3==0:
                    yield 'arcade',block(x-.11,x+.11,31,34,z-.11,z+.11)
        yield 'rail',block(-4.8,4.8,31,31.16,-11+4.6*s-.11,-11+4.6*s+.11)
        yield 'rail',block(4.6*s-.11,4.6*s+.11,31,31.16,-15.8,-6.2)
    for i in range(-10,10):
        yield 'deck',block(i*.5,i*.5+.5,29.2,29.6,-16,-6)
        yield 'deck',block(i*.5,i*.5+.5,33.7,34,-16,-6)
    yield from needle(0,-11,34,3.25,27,54)


def members():
    for s in range(5):
        w = 36-2*s
        yield 'hill',block(-w,w,-9+2*s,-7+2*s,-w,w)
    for x,z,k,y in [(0,0,1,1),(-21,9,.69,1),(21,9,.69,1),(-22,-17,.49,1),(22,-17,.49,1)]:
        for role,m in church(x==0):
            m.vertices[:] = m.vertices*k+[x,y,z]
            yield role,m
    for i in range(32):
        yield 'tread',block(-3,3,-9,1.18-max(0,i-18)*.50,-16.5-i*.6,-15.9-i*.6)
