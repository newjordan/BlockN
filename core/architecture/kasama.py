"""Kasama study: ten-chamber noborigama beneath one climbing cedar hall."""
import numpy as np
from .garan import place, slope
from .kigumi import block
from .woolhall import cut_stock


def heel():
    """Half tie split from above; a transverse taper locks the principal's toe."""
    xs = [0,.68,1.12,3.36]
    ys = [.32,.53,.79]
    tie = cut_stock([-.8,*xs,12],[0,*ys,1],[-.52,-.24,.24,.52],
                    lambda i,j,k: not (1<=i<=3 and j and k==1 or i==j==2))
    spar = cut_stock([*xs,12],[*ys,1,1.36],[-.24,.24],
                     lambda i,j,k: (i!=1 or j!=1) and (i<3 or j==3))
    v = spar.vertices
    top = v[:,1]>1
    v[top,1] += .5*v[top,0]
    v[~top,1] += .5*np.maximum(v[~top,0]-3.36,0)
    key = block(.68,1.12,.53,.79,-.85,.85)
    for role,m in [('tie',tie),('spar',spar),('wedge',key)]:
        v = m.vertices
        v[v[:,1]==.79,1] -= .12*v[v[:,1]==.79,2]
        yield role,m


def bent(z):
    for s in (-1,1):
        x = 12*s
        yield 'ishi',block(x-.95,x+.95,z/4-2,z/4,z-.9,z+.9)
        post = block(x-.55,x+.55,0,10,-.5,.5)
        v = post.vertices
        v[v[:,1]>0,1] += v[v[:,1]>0,2]/4
        yield 'pillar',post.apply_translation([0,z/4,z])
        for role,m in place(heel(),x,z,0 if s<0 else 2):
            m.vertices[:,1] += 10+m.vertices[:,2]/4
            yield role,m
        for i in (6,9):
            a,b = sorted((x-s*(i-.22),x-s*(i+.22)))
            m = block(a,b,11,12,z-.2,z+.2)
            v = m.vertices
            top = v[:,1]==12
            v[top,1] = 10.32+.5*(12-abs(v[top,0])-2)
            v[:,1] += v[:,2]/4
            yield 'strut',m


def roof(x,z):
    return 17.36-.5*abs(x)+z/4


def canopy():
    for z in range(0,81,4):
        yield from bent(z)
    for s in (-1,1):
        for i in range(10):
            a,b = sorted((s*(1.25*i+.2),s*(1.25*i+.56)))
            yield slope('purlin',a,b,-2,82,roof,.42)
        for i in range(141):
            z = .6*i-2
            yield slope('rafter',min(0,15*s),max(0,15*s),z-.09,z+.09,
                        lambda x,z:roof(x,z)+.42,.26)
        for i in range(30):
            a,b = sorted((s*i/2,s*(i+1)/2))
            for j in range(210):
                z = .4*j-2
                yield slope('kawara',a,b,z,z+.394,lambda x,z:roof(x,z)+.68,.115)
    yield slope('ridge',-.32,.32,-2,82,lambda x,z:18.155+z/4,.46)


def chamber():
    # Wedge bricks: local X is radius, Y is angle from the right springing.
    for j in range(16):
        for i in range(28):
            m = block(4,4.52,i*np.pi/28,(i+.99)*np.pi/28,j/2,j/2+.496)
            r,t = m.vertices[:,:2].copy().T
            m.vertices[:,0] = r*np.cos(t)
            m.vertices[:,1] = 3+r*np.sin(t)
            yield ('clay' if (i+j)%3 else 'burnt'),m
    for s in (-1,1):
        a,b = sorted((s*4,s*4.52))
        for i in range(6):
            for j in range(8):
                if i<4 and j in (3,4):
                    continue
                yield 'burnt',block(a,b,i/2,(i+1)/2,j,j+.99)
    # Leave a bank of low draught ports above the next hearth level.
    for i in range(-8,8):
        h = 3+np.sqrt(16-max(i*i,(i+1)**2)/4)
        yield 'clay',block(i/2,(i+1)/2,1 if i%2 else 0,h,0,.45)
    for x in (-2,0,2):
        for z in (2,4,6):
            for y in range(3):
                yield 'saggar',block(x-.64,x+.64,y*.8,y*.8+.78,z-.64,z+.64)


def members():
    yield from canopy()
    for i in range(10):
        y,z = 2*i,8*i
        yield 'earth',block(-13.5,13.5,-3,y,z,z+8)
        for role,m in chamber():
            yield role,m.apply_translation([0,y,z])
        for s in (-1,1):
            for j in range(10):
                yield 'tread',block(s*9-1,s*9+1,y,y+.2*(j+1),z+.8*j,z+.8*(j+1))
            for j in range(6):
                for k in range(5):
                    yield 'billet',block(s*6-.85,s*6+.85,y+.22*k,y+.22*k+.21,z+.8+.25*j,z+1.04+.25*j)
    yield 'earth',block(-9,9,-3,18,80,89)
    for x in (-2,2):
        yield 'burnt',block(x-1.5,x+1.5,18,22,80,86.5)
        for j in range(32):
            d = 1.5-j*.02
            for turn in range(4):
                m = block(-d,d-.38,22+j,23+j,d-.38,d)
                yield from place([('soot' if j%5 else 'clay',m)],x,85,turn)
