"""Imagined Hida carpenter school. Two independent three-turn stairs, Y up, metres."""
from math import sin, cos, tau
from .kigumi import block
from .woolhall import cut_stock

BAY = tau/24


def jig():
    """Two unequal indexing feet, the wider one draw-pinned. Pitch and plan skew."""
    x = [-1.6,-1.2,-1.04,-.91,-.75,.8,1.1,1.6]
    y = [0,.14,.24,.36,.52,.76]
    z = [-.44,-.14,.14,.44]
    def foot(i,j,k):
        return k==1 and i in (1,2,3,5) and j>=1
    def hole(i,j,k):
        return i==2 and j==2
    bed = cut_stock(x,y,z,lambda i,j,k: j<4 and not (foot(i,j,k) or hole(i,j,k)))
    blade = cut_stock(x,y,z,lambda i,j,k: (j==4 or foot(i,j,k)) and not hole(i,j,k))
    for role,m in [('cradle',bed),('pattern',blade),('pin',block(-1.04,-.91,.24,.36,-.65,.65))]:
        m.vertices[:,1] += .38*m.vertices[:,0]
        m.vertices[:,2] += .24*m.vertices[:,0]
        yield role,m


def sector(a,b,h,t,u,v,slope=0):
    """Radially ruled stock; adjacent ends share the same ray."""
    m = block(a,b,h,h+t,u,v)
    for p in m.vertices:
        r,y,q = p
        p[:] = r*cos(q), y+slope*(r-a), r*sin(q)
    return m


def gallery():
    for i in range(72):
        u = i*BAY
        h = .56*i
        # Four rises follow a half-bay practice landing.
        for j in range(5):
            a = u+BAY*(0 if not j else (3+j)/8)
            b = u+BAY*(4+j)/8
            y = h+.14*j
            for k in range(24):
                r = 10+k*.375
                yield 'board' if k%3 else 'tread',sector(r,r+.375,y-.18,.18,a,b)
            for f in (.22,.78):
                q = a+f*(b-a)
                yield 'joist',sector(10,19,y-.32,.14,q-.005,q+.005)
            for r in (10.3,14.3,18.3):
                yield 'string',sector(r,r+.4,y-.66,.34,a,b)
            for r in (10.1,18.8):
                for level in (.26,1.17):
                    yield 'rail',sector(r,r+.1,y+level,.15,a,b)
                for k in range(4 if not j else 1):
                    q = a+BAY*(k+.5)/8
                    yield 'pale',sector(r,r+.1,y,1.17,q-.004,q+.004)
        for q in (u,u+BAY/2):
            yield 'nuki',sector(9.3,19.7,h-.99,.33,q-.011,q+.011)
        for dx in (-1.3,1.3):
            leg = block(dx-.13,dx+.13,0,1.1,-.24,.24)
            top = leg.vertices[:,1]>0
            leg.vertices[top,1] += .38*leg.vertices[top,0]
            leg.vertices[:,2] += .24*leg.vertices[:,0]
            yield 'bench',leg.apply_translation([12.6,h,.77]).apply_transform(rotation(u))
        for role,m in jig():
            yield role,m.apply_translation([12.6,h+1.1,.77]).apply_transform(rotation(u))


def rotation(q):
    return [[cos(q),0,-sin(q),0],[0,1,0,0],[sin(q),0,cos(q),0],[0,0,0,1]]


def canopy(inner,outer,base,pitch):
    dr = (outer-inner)/32
    for i in range(288):
        u,v = i*BAY/12,(i+1)*BAY/12
        yield "soffit",sector(inner,outer,base-.08,.08,u,v,pitch)
        if i%2==0:
            yield 'rafter',sector(inner,outer,base-.38,.30,u,u+.007,pitch)
        for j in range(32):
            r = inner+j*dr
            h = base+pitch*(r-inner)
            yield 'cap' if i%12==0 else 'kawara',sector(r,r+dr,h,.31 if i%12==0 else .16,u,v,pitch)


def members():
    for i in range(24):
        a = i*BAY
        yield 'ishi',sector(.8,22,-1.5,.46,a,a+BAY)
        for r,top in ((9.6,48),(19.4,43.1)):
            yield 'mast',sector(r-.29,r+.29,-1.04,top+1.04,a-.29/r,a+.29/r)
            plate = sector(r-.31,r+.31,top,.93,a,a+BAY,-.5)
            plate.vertices[plate.vertices[:,1]<top+.1,1] = top
            yield 'plate',plate
        if i in (0,12):
            for k in range(6):
                yield 'approach',sector(15,18,-1.04,(k+1)*1.04/7,a+(k-6)*.024,a+(k-5)*.024)
        for level in range(6):
            h = (i%12)*.56+level*6.72
            if h < .37:
                continue
            for r in (9.6,19.4):
                yield 'arm',sector(r-.26,r+.26,h-1.36,.37,a,a+BAY/2+.012)
        yield 'sill',sector(7.9,8.7,49.55,.15,a,a+BAY)
        yield 'plate',sector(7.9,8.7,56,.32,a,a+BAY)
        yield 'lantern',sector(8,8.5,49.7,6.3,a-.017,a+.017)
        yield 'nuki',sector(.6,9.5,55.4,.6,a-.012,a+.012)
        for k in range(8):
            q = a+k*BAY/8
            yield 'renji',sector(8.5,8.6,49.7,6.3,q,q+.009)
    yield 'shinbashira',block(-.64,.64,-1.5,65,-.64,.64)
    for h in range(62,66):
        yield 'gold',block(-.86,.86,h,h+.18,-.86,.86)
    yield from canopy(7,23,50.455,-.5)
    yield from canopy(.65,12,60.6,-.55)
    for role,m in gallery():
        yield role,m.copy()
        yield role,m.apply_transform(rotation(tau/2))
