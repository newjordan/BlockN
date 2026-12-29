"""Nishiki river fire watch. Imagined ukai flotilla, Y up in metres."""
import numpy as np
import trimesh
from .akita import rod
from .garan import place
from .iwakuni_kagetsu import bridge, island
from .mino import sleeve
from .woolhall import block, cut_stock

SITES = [(16*i,-32-5*(i%2)) for i in range(-4,5)]
TIP = np.array([5.,0.,0.])


def base(i):
    x,z = SITES[i]
    return np.array([x,-1.,z])


def angle(i,t):
    return .46+.48*np.sin(np.pi*t/4+i*np.pi/4)


def bearing(width,key,r):
    m = sleeve(width,key,r,True)
    m.vertices[:] = m.vertices[:,[1,2,0]]
    return m


def fork(w=.14):
    """Twin cheeks driven together at both ends, two different square broaches."""
    for s in (-1,1):
        yield 'boom',cut_stock([-2.4,-w,w,4.91,5.09,5.4],[-.32,-w,-.09,.09,w,.32],
            [s*.51-.12,s*.51+.12],lambda i,j,k:not(i==1 and 1<=j<=3 or i==3 and j==2))
    for x,key,r in [(0,w,.27),(5,.09,.16)]:
        yield 'spindle',block(x-key,x+key,-key,key,-.74,.74)
        yield 'bush',bearing(.78,key,r).apply_translation([x,0,0])
    yield 'weight',block(-2.4,-1.65,-.48,.48,-.39,.39)


def basket():
    yield 'eye',trimesh.creation.annulus(.165,.29,height=.38,sections=48)
    for s in (-1,1):
        yield 'bail',rod([0,-.26,0],[0,-1.4,s*.76],.045)
    for h,r in [(1.4,.76),(1.8,.63),(2.2,.5)]:
        yield 'hoop',trimesh.creation.annulus(r-.045,r+.045,sections=32,segment=[[0,-h-.04,0],[0,-h+.04,0]])
    yield 'pan',rod([0,-2.28,0],[0,-2.2,0],.53)
    for j in range(20):
        a = np.pi*j/10
        u = np.array([np.cos(a),0,np.sin(a)])
        yield 'cage',rod(.5*u+[0,-2.2,0],.76*u+[0,-1.4,0],.031)
        flame = trimesh.creation.cone(.135,.9+.6*np.cos(7*a)**2,sections=8)
        flame.vertices[:] = flame.vertices[:,[1,2,0]]
        yield ('ember','fire')[j%2],flame.apply_translation((.23+.14*(-1)**j)*u+[0,-2.2,0])


def moving():
    for i in range(len(SITES)):
        for r,m in fork():
            yield r,m.apply_translation(base(i))
        for r,m in basket():
            yield r,m.apply_translation(base(i)+TIP)


def skiff():
    # Stem lift and beam taper applied to every shared plank station.
    for j in range(-20,20):
        def plank(y,h,a,b):
            m = block(j/4-2,(j+1)/4-2,y,h,a,b)
            v = m.vertices
            t = np.maximum(0,abs(v[:,0]+2)-2)/3
            v[:,1] += t*t
            v[:,2] *= 1-.88*t*t
            return m
        yield 'keel',plank(-4.35,-4.1,-1.25,1.25)
        for s in (-1,1):
            for k in range(5):
                y = -4.1+.2*k
                yield 'strake' if k<4 else 'rail',plank(y,y+.2,s*1.16-.09,s*1.16+.09)
    for x in (-6.99,2.99):
        yield 'stem',block(x-.01,x+.01,-3.1,-2.1,-.14,.14)
    yield 'mast',block(-.5,.5,-4.1,-.5,-.35,.35)
    m = sleeve(.7,.275,.5,False,True)
    m.vertices[:] = m.vertices[:,[1,2,0]]
    yield 'pillow',m
    for i in range(4):
        x = -4.6+i*.85
        yield 'bench',block(x,x+.23,-3.42,-3.28,-1.08,1.08)
        # Perched birds looking downstream
        for s in (-1,1):
            z = s*.64
            yield 'wing',rod([x,-3.14,z],[x+.38,-3.04,z],.15)
            yield 'neck',rod([x+.34,-3.04,z],[x+.42,-2.69,z],.08)
            yield 'bill',rod([x+.42,-2.69,z],[x+.66,-2.72,z],.048)


def members():
    yield 'water',block(-106,106,-6,-5,-44,25)
    for i,rise in enumerate((4,8,4)):
        yield from place(bridge(rise),60*i-60,0)
    for i,n in enumerate((1,5,5,1)):
        yield from place(island(n,(None,4,8,4)[i],(4,8,4,None)[i]),60*i-90,0)
    for i in range(len(SITES)):
        for r,m in skiff():
            yield r,m.apply_translation(base(i))
    yield from moving()
