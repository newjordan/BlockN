"""Imagined Andong processional theatre: a suspended ceiling over a mask runway."""
from itertools import product
import numpy as np
from .woolhall import block, cut_stock

BENTS = range(-32,33,4)


def saddle(reach, draft=.12):
    """Paired flaring seats: lower each transverse cap vertically into its bed."""
    if not 0 <= draft <= .25 or reach < 1:
        raise ValueError('saddle geometry')
    a = reach-.5
    stations = [-reach,-a-.25,-a+.25,a-.25,a+.25,reach]
    arm = cut_stock([-.32,.32],[0,.45,.6],stations,
                    lambda i,j,k: not j or k%2==0)
    y,z = arm.vertices.T[1:]
    edge = abs(z)<reach
    z[edge] += draft*(y[edge]-.45)*np.sign(abs(z[edge])-a)*np.sign(z[edge])
    yield 'wing',arm
    for side in (-1,1):
        cap = cut_stock([-1.65,-.32,.32,1.65],[.15,.45,.9],[-.25,.25],
                        lambda i,j,k: i!=1 or j==1)
        y,z = cap.vertices.T[1:]
        z += side*a+draft*(y-.45)*np.sign(z)
        yield 'cap',cap


def bent(x):
    for s in (-1,1):
        z = s*12
        yield 'ishi',block(x-.72,x+.72,0,.68,z-.72,z+.72)
        yield 'pine',block(x-.48,x+.48,.68,10,z-.48,z+.48)
        for i in range(3):
            for role,m in saddle(1.5+i):
                yield role,m.apply_translation((x,10+.9*i,z))
    yield 'tie',block(x-.38,x+.38,12.7,13.5,-16,16)
    for z in range(-15,16,3):
        yield 'strut',block(x-.22,x+.22,13.5,height(x,z)-.6,z-.24,z+.24)
    for s in (-1,1):
        z = s*4.65
        # Continuous wooden loop around the tie, with a shelf under the runner.
        yield 'loop',cut_stock([x-.52,x-.38,x+.38,x+.52],
            [8.4,8.55,13.5,13.65],[z-.18,z+.18],lambda i,j,k: i!=1 or j!=1)
    yield 'runner',block(x-.36,x+.36,8.55,9,-5,5)


def height(x,z):
    return 15+.032*(18-abs(z))**2+.023*max(0,abs(x)-26)**2


def roof():
    for z in range(-15,16,3):
        for x in range(-36,36,2):
            m = block(x,x+2,-.6,-.24,z-.19,z+.19)
            for p in m.vertices:
                p[1] += height(p[0],z)
            yield 'purlin',m
    for i,j in product(range(144),range(72)):
        x,z = i/2-36,j/2-18
        for role,w,b,t in [('rafter',.16,-.24,0),('kawara',.5,0,.13),('roll',.1,.13,.23)]:
            m = block(x+.25-w/2,x+.25+w/2,b,t,z,z+.5)
            for p in m.vertices:
                p[1] += height(p[0],p[2])
            yield role,m
    for x in range(-36,36):
        m = block(x,x+1,.23,.88,-.25,.25)
        for p in m.vertices:
            p[1] += height(p[0],0)
        yield 'ridge',m


def mask(x):
    # Discrete chin, cheeks and brows on a standing carving blank.
    for i,w in enumerate((.57,.84,1,1.12,1.17,1.14,1,.76)):
        h = 2.2+.34*i
        yield 'ochre',block(x-w,x+w,h,h+.34,2.5,2.83)
    for d in (-1,1):
        a = x+d*.54
        yield 'eye',block(a-.29,a+.29,3.64,3.82,2.38,2.5)
        m = block(a-.42,a+.42,4,4.14,2.32,2.5)
        m.vertices[:,1] += .28*d*(m.vertices[:,0]-a)
        yield 'eye',m
    yield 'nose',block(x-.19,x+.19,3.15,3.96,1.98,2.5)
    yield 'lip',block(x-.55,x+.55,2.62,2.85,2.25,2.5)
    yield 'stem',block(x-.12,x+.12,1,4,2.83,3.07)


def members():
    yield 'court',block(-39,39,-.6,0,-20,20)
    for x in BENTS:
        yield from bent(x)
    yield from roof()
    for z in range(-4,5):
        yield 'rib',block(-33,33,9,9.33,z-.08,z+.08)
    for x,z in product(range(-33,33),range(-4,4)):
        yield 'gold',block(x,x+.12,9,9.33,z+.08,z+.92)
        yield ('jade' if (x+z)%2 else 'lip'),block(x+.12,x+1,9.17,9.27,z+.08,z+.92)
    for i in range(136):
        x = i/2-34
        yield 'board',block(x,x+.495,.81,1,-4,4)
    for z in range(-3,4):
        yield 'sleeper',block(-34,34,0,.81,z-.15,z+.15)
    for x in range(-30,31,6):
        yield from mask(x)
    for s,i in product((-1,1),range(8)):
        z = s*(5+i*.8)
        for x in range(-32,32,4):
            if x in (-16,12):
                continue
            h = .5+i*.4
            yield 'riser',block(x,x+4,0,h,z-.4,z+.4)
            for a in (x+.4,x+3.6):
                yield 'leg',block(a-.1,a+.1,h,h+.38,z-.18,z+.18)
            yield 'seat',block(x,x+4,h+.38,h+.5,z-.26,z+.26)
