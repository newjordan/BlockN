"""Imagined Maramureș bell citadel. Y up, metres; fixed bronze bells."""
from math import cos, sin, tan, tau
from .hida_school import rotation, sector
from .kigumi import block
from .woolhall import cut_stock

A = tau/8
T = tan(A/2)


def facet(mesh, i):
    """Map the normalized side coordinate to a flat octagon face, folding returns."""
    for p in mesh.vertices:
        r,h,s = p
        step = 1 if s>1 else -1 if s < -1 else 0
        z = r*T*(s-2*step)
        a = (i+step)*A
        p[:] = r*cos(a)-z*sin(a),h,r*sin(a)+z*cos(a)
    return mesh


def ring():
    """Four lower rails with bent returns; drop four complementary caps then oak pins."""
    x = [3,3.29,3.51,3.8]
    for i in range(8):
        z = [-1,-.82,-.68,-.5,.5,.68,.82,1] if i%2 else [-1.5,-1.32,-1.18,-1,1,1.18,1.32,1.5]
        m = cut_stock(x,[0,.4,.8],z,lambda u,v,w:
                      (w==3 or v==i%2) and not (u==1 and w in (1,5)))
        yield 'caprail' if i%2 else 'heel',facet(m,i)
        if i%2:
            for s in (-.75,.75):
                yield 'drift',facet(block(3.29,3.51,-.15,.99,s-.07,s+.07),i)


def roof(inner,outer,top,drop,rows):
    for i in range(8):
        for k in range(rows):
            r = inner+(outer-inner)*k/rows
            h = top-drop*k/rows
            for j in range(8):
                s = j/4-1
                m = block(r,r+(outer-inner)/rows,h,h+.16,s,s+.25)
                m.vertices[:,1] -= (m.vertices[:,0]-r)*drop/(outer-inner)
                yield 'ridge' if j==0 else 'kawara',facet(m,i)
        for s in (-.94,0,.94):
            m = block(inner,outer,top-.38,top,s-.05,s+.05)
            m.vertices[:,1] -= (m.vertices[:,0]-inner)*drop/(outer-inner)
            yield 'rafter',facet(m,i)


def belfry(h,spire):
    for role,m in ring():
        yield role,m.apply_translation([0,h,0])
    yield 'yoke',block(-3.8,3.8,h+.8,h+1.55,-.36,.36)
    yield 'stem',block(-.24,.24,h-4.55,h+.8,-.24,.24)
    profile = [(.16,.35),(.28,1),(.72,1.32),(2.9,1.65),(3.56,2.1),(3.82,2.14)]
    for j in range(48):
        u,v = tau*j/48,tau*(j+1)/48
        for (y,r),(b,d) in zip(profile,profile[1:]):
            m = sector(r-.15,r,h-b,b-y,u,v)
            m.vertices[m.vertices[:,1]<h-(y+b)/2,::2] *= d/r
            yield 'bronze',m
    for i in range(8):
        def plank(r,d,y,b,u=-1,v=1):
            return facet(block(r,d,y,b,u,v),i)
        yield 'post',plank(3.1,3.7,0,h,-.21,.21)
        yield 'pier',plank(4.6,5.1,0,h+3,-.96,-.72)
        yield 'plate',plank(4.5,5.2,h+3,h+3.52)
        for y in range(0,h-6,6):
            yield 'tie',plank(3.7,5.1,y,y+.46,-.16,.16)
            yield 'sill',plank(4.55,5.15,y,y+.46)
            if i!=6 or y:
                for j in range(17):
                    yield 'log',plank(4.72,5.02,y+.46+j*.325,y+.77+j*.325,-.72,1)
        for j in range(14):
            s = j/7-1
            yield 'deck',plank(.08,6,h-6.3,h-6,s,s+1/7)
            yield 'pale',plank(5.7,5.84,h-6,h-4.8,s,s+.05)
        yield 'rail',plank(5.62,5.92,h-4.8,h-4.61)
        yield 'joist',plank(.08,6,h-6.72,h-6.3,-.09,.09)
    yield from roof(5.12,7,h-6.32,2,9)
    yield from roof(3.8,7,h+5,3,12)
    yield from roof(.19,3.8,h+5+spire,spire,36)
    top = h+5+spire
    yield 'gold',block(-.19,.19,top-1,top+3,-.19,.19)
    yield 'gold',block(-1,1,top+1.8,top+2.1,-.16,.16)


def members():
    for j in range(48):
        a,b = tau*j/48,tau*(j+1)/48
        for k in range(6):
            yield 'ishi',sector(.1,34+k,-2*k-2,2,a,b)
    yield from belfry(36,31)
    for i in range(6):
        q = i*tau/6
        for role,m in belfry(18+6*(i%2),18):
            yield role,m.apply_translation([25*cos(q),0,25*sin(q)])
        # Covered walk on the chord between neighbouring towers.
        def walk(x,d,y,b,z,v):
            return block(x,d,y,b,z,v).apply_transform(rotation(q+tau/12))
        r = 25*cos(tau/12)
        for j in range(64):
            z = -8+j/4
            yield 'deck',walk(r-2,r+2,0,.2,z,z+.25)
            for s in (-1,1):
                for k in range(8):
                    x = r+s*k*.32
                    m = block(min(x,x+s*.32),max(x,x+s*.32),7,7.18,z,z+.25)
                    m.vertices[:,1] -= abs(m.vertices[:,0]-r)
                    yield 'kawara',m.apply_transform(rotation(q+tau/12))
        for z in range(-8,9,2):
            for x in (r-1.8,r+1.8):
                yield 'pier',walk(x-.14,x+.14,.2,5.2,z-.14,z+.14)
