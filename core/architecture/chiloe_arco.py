"""Arco — speculative Chiloé tide-basin pilgrimage church. Metres, Y up."""
from math import pi, tan
import numpy as np
from .chiloe_costilla import beacon
from .huanghe import turn
from .woolhall import block, cut_stock

STEP = pi/32
STATIONS = [-12,*range(-11,-1),-1.5,-.9,-.18,.18,.9,1.5,*range(2,13)]


def rise(x):
    return 18-x*x/18


def scarf(draft=.1):
    """Opposed return teeth, spread apart by a transverse tapered key.

    Cut in developed coordinates first. A flat crown land keeps all three
    mating surfaces planar even as the key widens through the rib.
    """
    if not .04 <= draft <= .2:
        raise ValueError('key taper')
    ys = [0,.32,.7,1.02]
    zs = [-.36,.36]
    def inner(i,j,k):
        x = STATIONS[i]
        return x<.9 if j==0 else x<-.9 or (j==1 and .18<=x<.9)
    def outer(i,j,k):
        return not inner(i,j,k) and not (j==1 and STATIONS[i]==-.18)
    for role,m in [('inner',cut_stock(STATIONS,ys,zs,inner)),
                   ('outer',cut_stock(STATIONS,ys,zs,outer)),
                   ('drift',cut_stock([-.18,.18],ys[1:3],[-.69,*zs,.69],lambda *_:True))]:
        x,y,z = m.vertices.T
        y += rise(np.where(abs(x)<1,0,x))
        x += np.where(abs(x)==.18,np.sign(x)*draft*z,0)
        yield role,m


def rib():
    for role,m in scarf():
        x,y,z = m.vertices.T.copy()
        m.vertices = np.column_stack((-z,y,28+x))
        yield role,m
    for r in (16,40):
        yield 'pile',block(-.46,.46,-6,-.55,r-.46,r+.46)
        yield 'mast',block(-.36,.36,0,9.5,r-.4,r+.4)
        yield 'capital',block(-.51,.51,9.5,10,r-.6,r+.6)
        m = block(-.21,.21,6,9.54,r-.18,r+.18)
        m.vertices[:,2] += np.sign(28-r)*(.58+.79*(m.vertices[:,1]-6))
        yield 'knee',m
    yield 'chord',block(-.36,.36,9.54,10,16.6,39.4)
    for x in (-8,-4,0,4,8):
        yield 'sling',block(-.14,.14,10,rise(x),27.86+x,28.14+x)


def stave(role,a,b,r,R,y,Y,h):
    m = block(a,b,0,h,r,R)
    u,v,w = m.vertices.T
    u *= w*tan(STEP/2)
    v += np.where(w==r,y,Y)
    return role,m


def bay(i):
    def ring(role,r,R,y,h,a=-1,b=1):
        return stave(role,a,b,r,R,y,y,h)
    yield ring('wharf',13,43,-.55,.55)
    yield ring('runner',26,30,0,.06)
    for r in (15,40.8):
        for k in range(10):
            a = k/5-1
            for j in range(14):
                role = ('blue','sea','jade')[(j+k+i)%3]
                if 4<=j<=10 and 2<=k<=7:
                    role = 'cream' if k in (2,7) or j in (4,10) else 'glass'
                yield ring(role,r,r+.2,j*.75,.75,a,a+.2)
        for y in (0,2.8,8.25,10.5):
            yield ring('gold',r-.1,r+.3,y,.2)
    # Segmented weather skin follows the frame, including its flat key bed.
    grid = [-13,*[x for x in STATIONS if abs(x)>.2],13]
    for j,(x,X) in enumerate(zip(grid,grid[1:])):
        y,Y = [rise(t if abs(t)>1 else 0)+1.02 for t in (x,X)]
        yield stave('lining',-1,1,28+x,28+X,y,Y,.16)
        for k in range(16):
            role = ('copper','verdigris','jade','verdigris')[(i+j+k)%4]
            yield stave(role,k/8-1,(k+1)/8-1,28+x,28+X,y+.16,Y+.16,.1)
    yield ring('gold',27.8,28.2,19.28,.25)
    for r in (19,31):
        for u in (-.6,.4):
            yield ring('seat',r,r+6,.5,.14,u,u+.2)
            for d in (1,5):
                yield ring('foot',r+d,r+d+.2,0,.5,u,u+.2)


def members():
    yield 'water',block(-56,56,-4.3,-4,-32,50)
    for i in range(-16,17):
        yield from turn(rib(),i*STEP)
        if i<16:
            yield from turn(bay(i), (i+.5)*STEP)
    for s in (-1,1):
        c = 28*s
        for role,m in beacon():
            yield role,m.apply_translation((c,0,37.5))
        for j in range(-48,48):
            x = j/4
            if abs(x+.125)>11.5: continue
            yield 'cream' if j%8==0 else 'sea',block(c+x,c+x+.25,11.5,rise(x+.125)+1.1,-.56,-.36)
        yield 'wharf',block(c-15,c+15,-.55,0,-18,0)
        for x in range(-12,13,4):
            for z in (-17,-7,-1):
                yield 'pile',block(c+x-.4,c+x+.4,-6,-.55,z-.4,z+.4)
        for d in (-3,3):
            beam = block(c+d-.18,c+d+.18,-.77,-.35,-25,-18)
            beam.vertices[:,1] += .5*(beam.vertices[:,2]+18)
            yield 'stringer',beam
        for j in range(10):
            step = block(c-4,c+4,-.35*j-.35,-.35*j,-18.7-.7*j,-18-.7*j)
            x,y,z = step.vertices.T
            y[y<-.35*j-.1] = .5*(z[y<-.35*j-.1]+18)-.35
            yield 'landing',step
