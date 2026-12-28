"""Aki tide theatre. Interpretive Itsukushima Noh stage, metres Y up."""
import numpy as np
import trimesh
from .kigumi import block, mitesaki, sori
from .koya import light
from .woolhall import cut_stock


def cradle(depth=1.2):
    """Flanged earthen jar drops through a pierced sill locked to two piles."""
    yield 'sill',cut_stock([-1,-.88,-.72,-.42,.42,.72,.88,1],[-1.6,-1.4],
                          [-.6,-.42,-.1,.1,.42,.6],
                          lambda i,j,k: not ((i==3 and 1<=k<=3) or (i in (1,5) and k==2)))
    for x in (-.8,.8):
        yield 'stub',cut_stock([x-.17,x-.08,x-.04,x+.04,x+.08,x+.17],
                              [-5,-1.6,-1.4,-1.3,-1.16],[-.17,-.1,.1,.17],
                              lambda i,j,k: j==0 or (1<=i<=3 and k==1 and (i,j)!=(2,2)))
        yield 'key',block(x-.04,x+.04,-1.4,-1.3,-.34,.34)
    profile = [(0,-depth),(.23,-depth),(.4,-.48),(.4,0),(.51,0),(.51,.09),
               (.31,.09),(.24,.23),(.26,.27),(.19,.27),(.17,.23),(.33,-.08),
               (.33,-.48),(.18,.08-depth),(0,.08-depth)]
    jar = trimesh.creation.revolve(profile,sections=40)
    jar.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
    yield 'jar',jar.apply_translation([0,-1.4,0])


def stage():
    for i,x in enumerate(np.arange(-4.8,5,2.4)):
        for j,z in enumerate(np.arange(-4.8,5,2.4)):
            for role,m in cradle(1+.1*((i+j)%5)):
                yield role,m.apply_translation([x,0,z])
    # Flexible spans over transverse bearers; jars clear the moving deck.
    for z in np.linspace(-6,6,6):
        yield 'bearer',block(-6.3,6.3,-.76,-.4,z-.17,z+.17)
        for x in (-6,0,6):
            yield 'pile',block(x-.2,x+.2,-5,-.76,z-.2,z+.2)
    for x in np.linspace(-6,6,21):
        yield 'spring',block(x-.08,x+.08,-.4,-.12,-6.3,6.3)
    for i in range(63):
        z = -6.3+i*.2
        yield 'board',block(-6.3,6.3,-.12,0,z,z+.2)
    # Pine relief on the mirror wall.
    for x in np.arange(-6,6,.25):
        yield 'cedar',block(x,x+.25,0,6,5.84,6)
    for j in range(20):
        x = np.sin(j*.44)
        y = j*.28
        yield 'trunk',block(x-.48,x+.48,y,y+.28,5.6,5.84)
        if j in (6,10,14,18):
            for k in range(-7,8):
                a = x+k*(26-j)*.03
                yield 'pine',block(a-.45,a+.45,y,y+.38+.13*(k%3),5.42,5.84)
    yield from roof(6,6,6,28)


def roof(a,b,h,rows):
    for x in np.linspace(-a,a,2 if a==6 else a//2+1):
        yield 'tie',block(x-.19,x+.19,h,h+.45,-b,b)
        for s in (-1,1):
            yield 'post',block(x-.28,x+.28,0,h,s*b-.28,s*b+.28)
            yield from mitesaki(x,h,s*b,s)
    for s in (-1,1):
        yield 'plate',block(-a-2,a+2,h+1.8,h+2.46,s*(b+1.8)-.23,s*(b+1.8)+.23)
        yield 'lintel',block(-a,a,h-.44,h,s*b-.2,s*b+.2)
        for x in range(1-a,a,2):
            yield from light(x,h-.44,s*b,True)
    yield from sori(a+3,b+3,b+2.9,5,h+2,rows=rows)
    yield 'ridge',block(b-a-.4,a-b+.4,h+7,h+7.47,-.26,.26)


def hall(a,h):
    for i in range(56):
        z = -7+i*.25
        yield 'board',block(-a-1,a+1,-.15,0,z,z+.25)
    for x in range(-a,a+1,2):
        yield 'joist',block(x-.2,x+.2,-.64,-.15,-7,7)
        for z in (-6,0,6):
            yield 'pile',block(x-.2,x+.2,-5,-.64,z-.2,z+.2)
        yield 'coffer',block(x-.1,x+.1,h+.6,h+.75,-4,4)
    for z in (-4,-2,0,2,4):
        yield 'coffer',block(-a,a,h+.45,h+.6,z-.09,z+.09)
    for i in range(a*10):
        x = -a+i*.2
        yield 'paper',block(x,x+.2,0,h-.44,5.9,6)
        yield 'renji',block(x,x+.04,0,h-.44,5.84,6)
    for j in range(6):
        yield 'dais',block(-a+1,a-1,0,.3*(j+1),j*.84,j*.84+.84)
    yield from roof(a,6,h,25)


def bridge():
    for i in range(120):
        x = -36.3+i*.25
        yield 'walk',block(x,x+.25,-.14,0,-2,2)
    for s in (-1,1):
        z = s*1.6
        yield 'joist',block(-36.3,-6.3,-.6,-.14,z-.19,z+.19)
        yield 'plate',block(-36.3,-6.3,3.76,4,z-.19,z+.19)
        for x in np.linspace(-36,-6.6,11):
            yield 'pile',block(x-.18,x+.18,-5,-.6,z-.18,z+.18)
            yield 'post',block(x-.14,x+.14,0,3.76,z-.14,z+.14)
            yield 'arm',block(x-.08,x+.08,3.76,3.88,z-.45,z+.45)
            yield from light(x,3.76,z+s*.36,True)
        for y in (.28,.86):
            yield 'rail',block(-36.3,-6.3,y,y+.1,z-.08,z+.08)
        for j in range(10):
            for i in range(100):
                x = -36.3+i*.3
                m = block(x,x+.3,0,.14,*sorted([s*j*.25,s*(j+1)*.25]))
                m.vertices[:,1] += 4+.54*(1.6-abs(m.vertices[:,2]))
                yield 'kawara',m
    yield 'ridge',block(-36.3,-6.3,5,5.24,-.13,.13)


def members():
    yield 'bay',block(-61,27,-5,-3.5,-32,30)
    yield from stage()
    for role,m in bridge():
        m.vertices[:,2] += 2-.4*(m.vertices[:,0]+6.3)
        yield role,m
    for a,h,x,z in [(8,7,-45.3,14),(18,5,-3,-20)]:
        for role,m in hall(a,h):
            if z<0:
                m.apply_transform(trimesh.transformations.rotation_matrix(np.pi,[0,1,0]))
            yield role,m.apply_translation([x,0,z])
