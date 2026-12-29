"""Honō: imagined Tokoname climbing kiln festival palace. Metres, Y up."""
from math import pi
from .kigumi import block, mitesaki
from .kyozo import hall, seated_roof, turn
from .woolhall import cut_stock
from .yumedono import sector, drum


def register(index):
    """Quarter pitch detents. Lift the headed dog before sliding the rack."""
    if index not in (0,1,2):
        raise ValueError('outside register')
    xs = [-3.24]+[x+d for x in (-.24,-.12,0) for d in (-.03,.03)]+[3.0]
    rack = cut_stock(xs,[0,.16,.28],[-.12,.12],lambda i,j,k: not j or not i%2)
    yield 'rack',rack.apply_translation([index*.12,0,0])
    yield 'guide',cut_stock([-3.4,-.03,.03,3.4],[.28,.5],[-.24,-.08,.08,.24],
                            lambda i,j,k: i!=1 or k!=1)
    yield 'dog',cut_stock([-.1,-.03,.03,.1],[.16,.5,.6],[-.08,.08],
                          lambda i,j,k: i==1 or j==1)


def screen(index):
    yield from register(index)
    yield 'runner',block(-3.24+.12*index,3+.12*index,-4.2,-4,-.12,.12)
    yield 'sill',block(-3.4,3.4,-4.5,-4.2,-.24,.24)
    for i in range(13):
        x = -.24*12+i*.48
        yield 'fixed',block(x-.12,x+.12,-4.2,.28,.12,.22)
        x += index*.12
        yield 'slide',block(x-.12,x+.12,-4,0,-.1,.1)
    for j in range(9):
        y = -4+.48*j
        yield 'weft',block(-3.4,3.4,y,y+.08,-.22,-.12)


def lantern(index):
    yield "mast",block(-3.82,-3.4,1,21,-3.82,-3.4)
    for role,m in screen(index):
        yield role,m.apply_translation([0,19,-3.61])
    for x in (-2.9,0,2.9):
        yield 'stub',block(x-.18,x+.18,19.5,21,-3.8,-3.42)
        yield from mitesaki(x,21,-3.61,-1)
    for z in (-3.61,-5.41):
        yield 'plate',block(z,-z,22.8,23.12,z-.18,z+.18)
    for y in (5,9,14.16):
        yield 'tie',block(-3.4,3.4,y,y+.34,-3.8,-3.42)


def furnace():
    # Stagger half a brick per course, leave the firing mouth open below.
    for j in range(42):
        r = 2.9-min(1.35,max(0,j-8)*.15)
        y = 1+j*.32
        for k in range(8):
            for i in range(8):
                if k==0 and j<7 and 2<=i<6:
                    continue
                u = i/4-1
                brick = sector(r-.34,r,y,y+.32,u,u+.25)
                role = 'clay' if (i+j+k)%3 else 'ash'
                yield from turn([(role,brick)],k*pi/4+(j%2)*pi/64)


def pavilion(index):
    yield from hall()
    yield from furnace()
    yield from seated_roof(12,8,5,9.15,19,(9,10.8),9.12)
    for i in range(4):
        # One corner post per face (the opposite belongs to the next face).
        yield from turn(lantern(index),i*pi/2)
    yield from seated_roof(6.4,6,5,23.15,14,(3.61,5.41),23.12)
    yield "crown",block(-.6,.6,28.31,28.4,-.6,.6)
    yield 'spire',drum(.4,28.4,31.4)
    for i in range(7):
        yield 'gilt',drum(.85-.06*i,28.4+.4*i,28.6+.4*i)


def members():
    for i in range(-3,4):
        x,y,z = 26*i,6*(3-abs(i)),-12*abs(i)
        yield 'bank',block(x-13,x+13,-1,y,-54,16)
        for role,m in pavilion((3-abs(i))%3):
            yield role,m.apply_translation([x,y,z])
        if i:
            s = 1 if i>0 else -1
            for j in range(30):
                a = x-s*(1.2+j*.4)
                yield 'ascent',block(a-.2,a+.2,y,y+.2*(j+1),z-17,z-13.6)
