"""Bhutanese fortress monastery: stepped courts beneath a five-floor utse."""
from math import pi
from trimesh.transformations import rotation_matrix
from .kigumi import block
from .woolhall import cut_stock


def corbel():
    """Three progressively longer beaks drawn together by a tapered hardwood pin."""
    for n,role in enumerate(('heel','middle','nose')):
        m = cut_stock([-.22,-.07,.07,.22],[n*.3,(n+1)*.3],
                      [-.84-.46*n,-.4,-.24,.5],lambda i,j,k: (i,k)!=(1,1))
        x,y,z = m.vertices.T
        x[abs(x)<.1] *= 1+.38*y[abs(x)<.1]
        z[z<-.5] += .65*((n+1)*.3-y[z<-.5])
        yield role,m
    pin = block(-.07,.07,-.09,.9,-.4,-.24)
    pin.vertices[:,0] *= 1+.38*pin.vertices[:,1]
    yield 'pin',pin


def rabsel():
    for x in (-1.35,1.35):
        for role,m in corbel():
            yield role,m.apply_translation([x,0,0])
    yield 'sill',block(-2,2,.9,1.14,-1.68,0)
    yield 'vermilion',block(-2,2,1.14,1.68,-1.6,-1.42)
    yield 'renji',block(-2,2,1.68,3.74,-1.5,-1.42)
    for side in (-1,1):
        x = side*1.9
        yield 'panel',block(x-.1,x+.1,1.14,3.74,-1.42,0)
    for j in range(5):
        x = .92*(j-2)
        yield 'vermilion',block(x-.09,x+.09,1.68,3.74,-1.7,-1.5)
        yield 'gold',block(x-.14,x+.14,3.52,3.71,-1.76,-1.7)
        if j<4:
            for u in (.24,.46,.68):
                yield 'jade',block(x+u-.03,x+u+.03,1.68,3.74,-1.6,-1.5)
            jewel = block(-.14,.14,-.14,.14,-1.7,-1.6)
            yield 'gold',jewel.apply_transform(rotation_matrix(pi/4,[0,0,1])).apply_translation([x+.46,1.41,0])
    for y in (2.86,3.25):
        yield 'gold',block(-2,2,y,y+.06,-1.74,-1.7)
    yield 'vermilion',block(-2,2,3.74,4,-1.85,0)


def facade(a,b,levels):
    for n in range(levels):
        y = 5*n
        yield 'plaster',block(-a,a,y,y+1,-b,-b+.5)
        for x in range(-a+2,a,4):
            if n==levels-1 or (n>0 and abs(x)<5):
                yield "plaster",block(x-2,x+2,y+1.9,y+2.14,-b,-b+.5)
                for role,m in rabsel():
                    yield role,m.apply_translation([x,y+1,-b])
            else:
                for u,v in ((-2,-.28),(.28,2)):
                    yield 'plaster',block(x+u,x+v,y+1,y+5,-b,-b+.5)
                yield 'plaster',block(x-.28,x+.28,y+1,y+2,-b,-b+.5)
                yield 'plaster',block(x-.28,x+.28,y+3.4,y+5,-b,-b+.5)
                yield 'sill',block(x-.46,x+.46,y+1.8,y+2,-b-.18,-b)
    h = levels*5
    yield 'vermilion',block(-a,a,h,h+.6,-b-.3,-b+.5)
    for x in range(-a,a):
        yield 'gold',block(x+.1,x+.55,h+.14,h+.46,-b-.4,-b-.3)
        yield 'post',block(x+.34,x+.66,h+.6,h+1.8+12/(b+1.5),-b,-b+.36)
    # Four ruled slopes converge on a square lantern curb.
    for j in range(16):
        for i in range(4*a):
            m = block(i,i+1,0,.12,j,j+1)
            x,y,z = m.vertices.T
            t = z/16
            x[:] = (x/(2*a)-1)*((a+3)*(1-t)+1.5*t)
            y += h+1.8+4*t
            z[:] = -(b+3)*(1-t)-1.5*t
            yield 'shake',m


def tower(a,b,levels):
    yield 'ishi',block(-a-.7,a+.7,-2,0,-b-.7,b+.7)
    for i in range(4):
        turn = rotation_matrix(i*pi/2,[0,1,0])
        for role,m in facade(*((b,a) if i%2 else (a,b)),levels):
            yield role,m.apply_transform(turn)
    for n in range(levels):
        y = n*5
        for i in range(4*a-2):
            x = -a+.5+i*.5
            yield 'board',block(x,x+.5,y,y+.15,-b+.5,b-.5)
        for x in range(4-a,a,4):
            yield 'nuki',block(x-.24,x+.24,y+4.55,y+5,-b+.5,b-.5)
            for z in range(4-b,b,4):
                yield 'shinbashira',block(x-.22,x+.22,y+.15,y+4.25,z-.22,z+.22)
                yield 'vermilion',block(x-.24,x+.24,y+4.25,y+4.55,z-.88,z+.88)
    h = levels*5+5.8
    yield 'gold',block(-1.5,1.5,h,h+.42,-1.5,1.5)
    for j,r in enumerate((.96,.7,.46,.28,.12)):
        yield 'gold',block(-r,r,h+.42+j*.6,h+1.02+j*.6,-r,r)


def members():
    for x,z,a,b,n,h in [(0,10,12,12,5,6),(0,-22,8,6,2,0)]+[
            (26*s,z,8,10,n,h) for s in (-1,1) for z,n,h in [(-12,2,0),(12,3,3)]]:
        if h:
            yield 'ishi',block(x-a-1,x+a+1,-2,h-2,z-b-1,z+b+1)
        for role,m in tower(a,b,n):
            yield role,m.apply_translation([x,h,z])
    yield 'approach',block(-36,36,-3,-2,-30,26)
    for i in range(32):
        z = -15+i*.38
        yield 'tread',block(-5,5,-2,-2+.25*(i+1),z,z+.38)
