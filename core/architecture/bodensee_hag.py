"""Lake Constance, late Neolithic pile settlement study (not a site reconstruction).
Squared fork heads, tapered hardwood fasteners and split hazel bands. Y up, metres.
"""
from functools import lru_cache
from .woolhall import block, cut_stock
from .stave import _round_stock as rod


@lru_cache(None)
def bent(w=.08):
    """Three forks clasp one continuous cross bearer. Each through key
    loses a third of its depth between entry and exit at the two cheeks."""
    if not .05 <= w <= .12:
        raise ValueError('key outside allowance')
    a = w/2
    ys = [2.7,2.9-a,2.9+a,3.1]
    def draft(m):
        x,y,z = m.vertices.T
        inside = abs(y-2.9)<.1
        y[inside] -= (y[inside]-2.9)*x[inside]*.8
        return m
    parts = []
    zs = [-4.45]
    for z in (-3,0,3):
        zs.extend((z-a,z+a))
        pile = cut_stock([-.25,-.15,.15,.25],[-1,*ys],[z-.23,z-a,z+a,z+.23],
                         lambda i,j,k: not (i==1 and j or j==2 and k==1))
        parts += [('fork',draft(pile)),('key',draft(block(-.4,.4,*ys[1:3],z-a,z+a)))]
    parts.append(('bearer',draft(cut_stock([-.15,.15],ys,zs+[4.45],
                                           lambda i,j,k: not(j==1 and k%2)))))
    return parts


def panel(length):
    """Hazel follows both flat faces of alternate stakes before crossing.
    Reverse every other course; seams are continuous within each band."""
    xs = [0]
    shifts = [0]
    for i in range(length*4):
        x = .125+i*.25
        yield 'stake',block(x-.03,x+.03,3.5,6.3,-.03,.03)
        xs.extend([x-.03,x+.03])
        shifts.extend([.043*(-1)**i]*2)
    xs.append(length)
    shifts.append(0)
    offsets = dict(zip(xs,shifts))
    for j in range(28):
        y = 3.5+.1*j
        m = cut_stock(xs,[y,y+.092],[-.013,.013],lambda *args: True)
        m.vertices[:,2] += [offsets[x]*(-1)**j for x in m.vertices[:,0]]
        yield ('hazel','willow')[j%2],m


def hut(rise):
    for x in range(-8,9,4):
        for role,m in bent():
            yield role,m.copy().apply_translation((x,0,0))
        for z in (-3,3):
            yield 'upright',block(x-.11,x+.11,3.5,6.3,z-.11,z+.11)
        yield 'collar',block(x-.11,x+.11,6.5,6.7,-3.38,3.38)
        yield 'king',block(x-.09,x+.09,6.7,6.7+rise-.2,-.09,.09)
        for s in (-1,1):
            yield 'strut',rod((x,6.7,s*2),(x,6.7+rise*.67,0),.08)
    for j in range(-7,8):
        z = j*.6
        yield 'joist',block(-9,9,3.1,3.38,z-.09,z+.09)
    for i in range(90):
        x = -9+i*.2
        yield 'board',block(x,x+.194,3.38,3.5,-4.45,4.45)
    yield 'ridge',block(-8.9,8.9,6.5+rise,6.7+rise,-.12,.12)
    for s in (-1,1):
        z = s*3
        yield 'plate',block(-8.3,8.3,6.3,6.5,z-.12,z+.12)
        for x in (-8,-4,0,4):
            for role,m in panel(4):
                yield role,m.apply_translation((x,0,s*3.17))
        # Central two-metre door at both ends.
        for start in (-3,1):
            for role,m in panel(2):
                m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]+[s*8.17,0,start]
                yield role,m
        for j in range(31):
            z = (j-15)*.2
            yield 'gable',block(s*8.17-.04,s*8.17+.04,6.3,6.68+rise*(1-abs(z)/3),z-.095,z+.095)
        def slope(x,b,h,t,u,v):
            m = block(x,b,h,h+t,*sorted((s*u,s*v)))
            m.vertices[:,1] += 6.7+rise*(1-abs(m.vertices[:,2])/3)
            return m
        for i in range(-21,22):
            yield 'rafter',slope(i*.4-.065,i*.4+.065,0,.15,0,3.96)
        for i in range(12):
            u = i*.33
            yield 'lath',slope(-8.85,8.85,.15,.09,u+.1,u+.2)
            for j in range(36):
                x = -9+j*.5
                yield ('reed','straw','rush')[(j*j+i+j)%3],slope(x,x+.498,.24,.35+.04*((i+j)%3),u,u+.33)
    for side in (-1,1):
        for x in range(-7,8,2):
            z = side*2.26
            for dx in (-.78,.78):
                yield 'foot',block(x+dx-.08,x+dx+.08,3.5,3.89,z-.47,z+.47)
            for i in range(5):
                yield 'bunk',block(x-.998,x+.998,3.89,4,z-.5+i*.2,z-.31+i*.2)


def members():
    yield 'lake',block(-34,34,-.25,0,-34,34)
    for i in range(-2,3):
        for s in (-1,1):
            for role,m in hut(3.6+.45*((i+s)%3)):
                yield role,m.apply_translation((s*11,0,i*12))
    for s in (-1,1):
        x = s*1.55
        for z in range(-30,31,3):
            yield 'pier',block(x-.16,x+.16,-1,3.1,z-.16,z+.16)
        yield 'joist',block(x-.13,x+.13,3.1,3.38,-30.2,30.2)
    for j in range(300):
        z = j*.2-30
        yield 'walk',block(-2,2,3.38,3.5,z,z+.19)
    for z in (29.5,30.2):
        for i in range(-90,91):
            x = i*.3
            if abs(x)>2.5:
                yield 'palisade',rod((x,-1,z),(x,4.5+i%5*.23,z),.14)
