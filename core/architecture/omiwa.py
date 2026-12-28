"""Ōmiwa-inspired ascent to the sacred grove. Speculative ribbed kusabi, metres Y up."""
import trimesh
from .kigumi import block
from .woolhall import cut_stock
from .yoshimizu import stair, gallery


def wedges():
    """Opposite drives. A sliding dovetail along the incline prevents lateral walk."""
    for upper in (False,True):
        m = cut_stock([-.98,.98],[0,.16,.24,.4],[-.36,-.09,.09,.36],
                      lambda i,j,k: (j==0 or (j==1 and k==1)) != upper)
        x,y,z = m.vertices.T
        z[(y==.24)&(abs(z)<.1)] *= 1.5
        mask = (y>0)&(y<.4)
        y[mask] += .1*x[mask]
        yield ('socket' if upper else 'feather'),m


def jamb(inner):
    levels = [7,12] if inner else [7]
    ys = [.6,*[a for h in levels for a in (h,h+1.3)],16 if inner else 10]
    yield 'pillar',cut_stock([-.7,.7],ys,[-.7,-.36,.36,.7],lambda i,j,k: not(j%2 and k==1))
    for h in levels:
        for role,m in wedges():
            yield role,m.apply_translation([0,h+.9,0])


def crown(a,b,h,wing=False):
    for i in range(b-a):
        for role,y,t,w in [('shimaki',0,.6,.74),('kasagi',.6,.6,.93),('copper',1.2,.16,1.04)]:
            m = block(a+i,a+i+1,h+y,h+y+t,-w,w)
            x = m.vertices[:,0]
            curl = x-b+3 if wing else abs(x-(a+b)/2)-(b-a)/2+3
            m.vertices[:,1] += .095*curl.clip(min=0)**2
            yield role,m


def mitsutorii():
    for x in (-17,-7,7,17):
        yield 'ishi',block(x-1.15,x+1.15,0,.6,-1.15,1.15)
        for role,m in jamb(abs(x)==7):
            yield role,m.apply_translation([x,0,0])
    yield 'sash',block(-19,19,7,7.9,-.36,.36)
    yield 'sash',block(-9,9,12,12.9,-.36,.36)
    yield from crown(-11,11,16)
    for sign in (-1,1):
        for role,m in crown(8,21,10,wing=True):
            # Stop the wing at the central pier, with a flat end.
            x = m.vertices[:,0]
            x[x==8] = 7.7
            if sign<0:
                m.apply_scale([-1,1,1])
            yield role,m
    yield 'tablet',block(-1,1,12.9,16,-.24,.24)
    for x in (-13,13):
        yield 'tablet',block(x-.37,x+.37,7.9,10,-.24,.24)


def cedar(h):
    yield 'trunk',block(-.36,.36,0,h*.78,-.36,.36)
    for j in range(5):
        cone = trimesh.creation.cone(radius=3.6-.44*j,height=.32*h,sections=9)
        cone.apply_transform(trimesh.transformations.rotation_matrix(-1.5707963267948966,[1,0,0]))
        yield ('pine' if j%2 else 'fir'),cone.apply_translation([0,(.28+.1*j)*h,0])


def members():
    yield 'court',block(-38,38,-5,0,-48,-24)
    for role,m in mitsutorii():
        yield role,m.apply_translation([0,0,-34])
    for i in range(3):
        y,z = 6*i,32*i
        yield 'bank',block(-38,38,-5,y-2,z-24,z+8)
        for x in (-9,9):
            for role,m in stair():
                if role=="pier":
                    m.vertices[m.vertices[:,1]<-5,1] = -2
                yield role,m.apply_translation([x,y,z-24])
        for role,m in gallery(i+1):
            yield role,m.apply_translation([0,y+6,z])
        for s in (-1,1):
            for j in range(5):
                for k in range(2):
                    for role,m in cedar(18+(j*7+k*3+i*5)%14):
                        yield role,m.apply_translation([s*(30+6*k),y-2,z-22+j*6+2*k])
