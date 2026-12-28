"""Twin-slip Nordic winter skeidheim. Y up, ship axes along Z, units metres."""
from math import pi, sin
import numpy as np
from .kigumi import block
from .woolhall import cut_stock


def keel():
    """Opposed hooked tables with a transverse square locking key."""
    ys = [.5,.65,.74,.86,.95,1.1]
    zs = [-20,-1.5,-1,-.15,.15,1,1.5,20]
    levels = [5,1,3,3,3,4,0]
    for lower, role in ((True,'fore'),(False,'aft')):
        yield role,cut_stock([-.23,.23],ys,zs,lambda i,j,k:
                             (j<levels[k])==lower and not (k==3 and j in (2,3)))
    yield 'lock',block(-.43,.43,.74,.95,-.15,.15)


def hull(x):
    for role,m in keel():
        yield role,m.apply_translation((x,0,0))
    for z in range(-20,21,2):
        yield 'crib',block(x-1,x+1,0,.5,z-.32,z+.32)
    for s in (-1,1):
        for j in range(12):
            for k in range(-22,22):
                m = block(0,.09,j/12,(j+1)/12,k,k+1)
                u,t,z = m.vertices.T.copy()
                # Each land projects below the preceding strake on its outside face.
                w = np.sqrt(1-(z/22)**2)
                a = .14+3.65*w*np.sin(1.4*t)
                m.vertices[:,0] = x+s*a+u-.045
                m.vertices[:,1] = .94+2.85*t+t*1.9*(z/22)**6
                top = t>j/12
                m.vertices[top,0] -= s*.012
                m.vertices[~top,0] += s*.012
                m.vertices[~top,1] -= .045
                yield ('wale' if j==11 else ('pine','tar')[j%2]),m
        for z in range(-16,17,2):
            w = .14+3.65*(1-(z/22)**2)**.5*sin(1.4*2.26/(2.85+1.9*(z/22)**6))
            yield 'rib',block(x+min(0,s*w),x+max(0,s*w),3.1,3.3,z-.16,z+.16)
        for k in range(7):
            m = block(x-.18,x+.18,0,1,0,.42)
            _,t,d = m.vertices.T.copy()
            m.vertices[:,1] = .7+k+t
            m.vertices[:,2] = s*(19.8+2.2*np.minimum(k+t,2)/2+.22*np.maximum(k+t-5,0))+d-.21
            yield 'stem',m


def knee(s,z,k):
    m = block(3.4,4,0,1,z-.24,z+.24)
    r,t,_ = m.vertices.T.copy()
    a = (k+t)*pi/24
    m.vertices[:,0] = s*(7+r*np.cos(a))
    m.vertices[:,1] = 4+r*np.sin(a)
    if s<0:
        m.invert()
    return m


def pitch(m,s):
    m.vertices[:,1] += 19-.84*s*m.vertices[:,0]
    return m


def members():
    for s in (-1,1):
        yield from hull(s*5.5)
        for z in range(-28,29,4):
            yield 'pad',block(s*11.4-.72,s*11.4+.72,0,.6,z-.72,z+.72)
            yield 'mast',block(s*11.4-.4,s*11.4+.4,.6,8,z-.4,z+.4)
            for k in range(12):
                yield 'knee',knee(s,z,k)
        for i in range(224):
            yield 'wall',block(s*11.94-.14,s*11.94+.14,0,8,-28+i/4,-27.75+i/4)
        for x in (3,7,10.5):
            yield 'plate',pitch(block(s*x-.17,s*x+.17,-.94,-.5,-30,30),s)
        for i in range(-60,61):
            yield 'spar',pitch(block(min(0,s*13),max(0,s*13),-.5,0,i/2-.09,i/2+.09),s)
        for i in range(39):
            x = s*(i+.5)/3
            for j in range(-100,100):
                yield ('split','shake')[(i*7+j*3)%5<2],pitch(
                    block(x-.166,x+.166,0,.105,j*.3,j*.3+.299),s)
        for i in range(-44,44):
            x = (i+.5)/4
            yield 'gable',block(x-.125,x+.125,8.6,18.5-.84*abs(x),s*28-.12,s*28+.12)
        for d in (-1,1):
            m = block(-.22,.22,0,12,s*28.5-.22,s*28.5+.22)
            m.vertices[:,0] += d*(m.vertices[:,1]-10)/.84
            yield 'barge',m.apply_translation((0,9,0))
    for z in range(-28,29,4):
        yield 'tie',block(-11.8,11.8,8,8.6,z-.32,z+.32)
        yield 'king',block(-.3,.3,8.6,18.5,z-.3,z+.3)
    yield 'plate',block(-.2,.2,18.1,18.5,-30,30)
    yield 'ridge',block(-.25,.25,19,19.55,-31,31)
