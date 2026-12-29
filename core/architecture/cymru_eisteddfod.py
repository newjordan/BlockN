"""Imagined Welsh bardic campus. Five cruck halls share a cross-processional aisle."""
import numpy as np
from .kigumi import block
from .woolhall import cut_stock, brace


def saddle(draw=0):
    """Twin blade heads through one oak bolster. Opposite thick ends withdraw along Z."""
    if draw < 0:
        raise ValueError('wedge driven past seat')
    xs = [-1.7,-1.28,-1.14,-.86,-.72,.72,.86,1.14,1.28,1.7]
    ys = [0,.32,.58,.92]
    zs = [-.55,-.22,.22,.55]
    def dress(m):
        x,y,z = m.vertices.T
        top = y==.58
        y[top] += .14*z[top]*np.sign(x[top])
        return m
    yield 'saddle',dress(cut_stock(xs,ys,zs,lambda i,j,k:
        i in (0,4,8) or (k!=1 and not (j==1 and i in (2,6)))))
    for s in (-1,1):
        head = cut_stock([s-.5,s-.28,s-.14,s+.14,s+.28,s+.5],[-.5,*ys,1.14],
                         [-.36,-.22,.22,.36],lambda i,j,k:
                         j==0 or (1<=i<=3 and k==1 and not (i==2 and j==2)))
        yield 'head',dress(head)
        key = dress(block(s-.14,s+.14,.32,.58,-.85,.85))
        yield 'wedge',key.apply_translation([0,0,s*draw])


def curve(h,t):
    return 12-11*t**1.6,.6+(h-1.1)*t


def bent(h):
    for role,m in saddle():
        yield role,m.apply_translation([0,h,0])
    for s in (-1,1):
        x = s*12
        yield 'ishi',block(x-.85,x+.85,0,.6,-.75,.75)
        levels = [curve(h,i/20) for i in range(21)]
        blade = cut_stock([-.5,.5],[y for x,y in levels],[-.36,.36],lambda *_:True)
        blade.vertices[:,0] += s*np.interp(blade.vertices[:,1],[y for x,y in levels],[x for x,y in levels])
        yield 'blade',blade
        x,y = levels[9]
        yield 'arch',brace(s*x,y,0,-s*5,levels[14][1]-y)
    x,y = curve(h,.7)
    yield 'collar',block(-x-.35,x+.35,y,y+.46,-.3,.3)
    yield 'king',block(-.24,.24,y+.46,h,-.24,.24)
    yield 'crown',block(-.47,.47,h+.92,h+2,-.35,.35)


def roof(h,a):
    yield 'ridge',block(-.42,.42,h+2,h+2.6,-a-2,a+2)
    for s in (-1,1):
        points = []
        for i in range(7,21):
            x,y = curve(h,i/20)
            yield 'rail',block(s*(x+.65)-.17,s*(x+.65)+.17,y-.18,y+.18,-a-1,a+1)
            points.append((x+.82,y))
        points = [(13.8,points[0][1]-2.1),*points,(0,h+2.28)]
        for j,((x,y),(u,v)) in enumerate(zip(points,points[1:])):
            for k in range(-a-1,a+1):
                z = k+.5
                for role,b,t,w in [('rafter',0,.26,.095),('slate' if j%4 else 'stripe',.26,.39,.499)]:
                    m = block(*sorted([s*x,s*u]),b,t,z-w,z+w)
                    m.vertices[:,1] += y+(v-y)*(x-s*m.vertices[:,0])/(x-u)
                    yield role,m


def hall(h,a):
    for z in range(-a,a+1,4):
        for role,m in bent(h):
            yield role,m.apply_translation([0,0,z])
    yield from roof(h,a)
    for i in range(-30,30):
        yield 'board',block(.4*i,.4*i+.397,0,.32,-a-1,a+1)
    for s in (-1,1):
        for j in range(10):
            x = s*(2.4+.8*j)
            y = .32+.3*j
            for lo,hi in [(-a+9,-2),(2,a-2)]:
                yield 'tier',block(x-.4,x+.4,.32,y+.3,lo,hi)
                for z in range(lo+1,hi,2):
                    yield 'leg',block(x-.13,x+.13,y+.3,y+.65,z-.12,z+.12)
                yield 'bench',block(x-.23,x+.23,y+.65,y+.78,lo,hi)
        # A gilded harp screen fills each open gable above the entry.
        z = s*(a+.6)
        yield 'lintel',block(-11.8,11.8,6,6.55,z-.19,z+.19)
        for d in (-1,1):
            x = d*5
            yield 'jamb',block(x-.3,x+.3,.32,6,z-.32,z+.32)
            yield 'rake',brace(d*10,6.55,z,-d*10,h-7)
            for i in range(1,24):
                x = d*i*.4
                yield 'string',block(x-.045,x+.045,6.55,6.55+(h-7)*(1-i/25),z-.06,z+.06)
        for j in range(6):
            yield 'tread',block(-4,4,0,.32*(6-j)/6,*sorted([s*(a+1+j*.36),s*(a+1+(j+1)*.36)]))
    for j in range(7):
        yield 'stage',block(-9,9,.32,.52+.2*j,-a+7-j,-a+8-j)


def members():
    for i in range(-2,3):
        for role,m in hall(32-5*abs(i),32-4*abs(i)):
            yield role,m.apply_translation([32*i,0,0])
        if i<2:
            x = 32*i+16
            for j in range(-6,6):
                yield 'board',block(x-4,x+4,0,.32,.3*j,.3*j+.296)
            for z in (-1.9,1.9):
                for dx in (-3,0,3):
                    yield 'post',block(x+dx-.18,x+dx+.18,0,5,z-.18,z+.18)
                yield 'beam',block(x-4,x+4,5,5.35,z-.18,z+.18)
            for j in range(-10,10):
                yield 'slate',block(x+.4*j,x+.4*j+.398,5.35,5.56,-2.4,2.4)
