"""Sa'dan highland assembly: speculative Toraja fan of tongkonan, metres Y up."""
from math import tau
import numpy as np
from .woolhall import block, cut_stock
from .hida_school import sector, rotation
from .garan import slope

BENTS = range(-12,13,4)


def trestle():
    """Cross behind one another, then straighten through the head. Outboard tusks."""
    xs = [-1.65,-1.15,-.65,.65,1.15,1.65]
    zs = [-.68,-.56,-.43,-.25,-.12,.12,.25,.43,.56,.68]
    yield 'head',cut_stock(xs,[0,.6],zs,lambda i,j,k: not (
        i==1 and 1<=k<=3 or i==3 and 5<=k<=7))
    for s,i,k in [(-1,1,1),(1,3,5)]:
        def taper(m):
            x,y,z = m.vertices.T
            y[y==.8] += .1*(s*x[y==.8]-.9)
            return m
        leg = cut_stock([xs[i]-.12,*xs[i:i+2],xs[i+1]+.12],[-6,0,.6,.8,1.1],zs[k:k+4],
                        lambda a,b,c: b==0 or a==1 and (b,c)!=(2,1))
        x,y,z = leg.vertices.T
        x[y<0] -= s*6
        yield 'blade',taper(leg)
        key = cut_stock(sorted([s*.38,*xs[i:i+2],s*1.54]),[.6,.8],zs[k+1:k+3],lambda *p:True)
        yield 'tusk',taper(key)


def level(z):
    return 15+8*(abs(z)/12)**3


def skin(x,z):
    a = np.clip(np.floor(z/4)*4,-12,8)
    return level(a)+(level(a+4)-level(a))*np.clip((z-a-.7)/2.6,0,1)+1.9-.68*abs(x)


def hall():
    kit = list(trestle())
    for z in BENTS:
        h = level(z)
        for role,m in kit:
            yield role,m.copy().apply_translation((0,h,z))
        yield 'tie',block(-6.8,6.8,h-6.48,h-6,z-.7,z+.7)
        yield 'joist',block(-6,6,3,3.22,z-.39,z+.39)
        for x in (-5.1,5.1):
            yield 'ishi',block(x-.8,x+.8,0,.45,z-.8,z+.8)
            yield 'pile',block(x-.43,x+.43,.45,3,z-.43,z+.43)
            yield 'mast',block(x-.43,x+.43,3.6,h-6.48,z-.43,z+.43)
            for j in range(4):
                y = 4+j*.34
                yield 'ochre',block(x-.46,x+.46,y,y+.12,z-.46,z+.46)
        for j in (-6,-5,-4,-3,-2,2,3,4,5,6):
            x = j*1.08
            m = block(x-.11,x+.11,h-6,h,z+.57,z+.69)
            top = m.vertices[:,1]==h
            m.vertices[top,1] = skin(m.vertices[top,0],z)
            yield 'rafter',m
    lands = [-13] + [v for z in BENTS for v in (z-.7,z+.7)] + [13]
    for a,b in zip(lands,lands[1:]):
        yield slope('ridge',-.32,.32,a,b,lambda x,t:skin(0,t)-1.3,1.3)
        for j in range(-48,48):
            x = j*.15
            yield slope(('bamboo','rush','rush')[j%3],x,x+.15,a,b,skin,.24)
        yield slope('crest',-.21,.21,a,b,lambda x,t:skin(0,t)+.24,.36)
    for x in range(-5,6):
        yield 'runner',block(x-.14,x+.14,3.22,3.42,-12.5,12.5)
    for j in range(100):
        z = -12.5+j*.25
        yield 'board',block(-6,6,3.42,3.6,z,z+.25)
    for s in (-1,1):
        for j in range(4):
            x = s*(2+j*.75)
            yield 'bench',block(x-.37,x+.37,3.6,4+.32*j,-11,11)
            for k in range(42):
                z = -10.5+k*.5
                yield 'mat',block(x-.31,x+.31,4+.32*j,4.06+.32*j,z,z+.45)
        # Paired gable mosaics hang from the terminal trusses.
        z = s*12.8
        yield 'sill',block(-7,7,16.74,17,z-.1,z+.1)
        for i in range(-14,14):
            for j in range(15-int(.7*abs(i+.5))):
                role = ('coal','ochre','coal','ivory','red','red')[int(abs(i+.5)+2*j)%6]
                yield role,block(i*.5,i*.5+.5,17+j*.5,17.5+j*.5,z-.09,z+.09)
        for i in range(96):
            z = -12+i*.25
            yield 'pale',block(s*5.72-.06,s*5.72+.06,3.6,6,z,z+.09)
        yield 'red',block(s*5.72-.12,s*5.72+.12,6,6.18,-12,12)
    for i in range(18):
        z = -12.5-i*.33
        yield 'tread',block(-1.6,1.6,0,3.6-.2*i,z-.33,z)


def members():
    house = list(hall())
    for i in range(-3,4):
        for role,m in house:
            yield role,m.copy().apply_translation((0,0,54)).apply_transform(rotation(i*tau/15))
    for i in range(120):
        a,b = i*tau/120,(i+1)*tau/120
        for j in range(26):
            yield 'board' if j<20 else 'tread',sector(.5+j,.5+j+1,0,1.4-max(0,j-19)*.2,a,b)
    yield 'heart',block(-.35,.35,0,1.4,-.35,.35)
