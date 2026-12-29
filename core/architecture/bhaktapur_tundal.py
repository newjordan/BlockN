"""Bhaktapur Tundal — speculative Newar five-roof shrine and festival stair. Y up."""
from math import pi
import trimesh
from .huanghe import turn
from .woolhall import block, cut_stock


def saddle(draft=.08):
    """A pair of pierced sal struts spreading to the eave. Drive from opposite ends."""
    if not .03 <= draft <= .13:
        raise ValueError('tusk slope')
    z = [-.44,-.18,.18,.44]
    x = [-.26,-.15,-.08,.08,.15,.26]
    sockets = [c+t for c in (-.46,.46) for t in x[1:-1]]
    yield 'seat',cut_stock([-.91,*sockets,.91],[-.56,0],z,
                          lambda i,j,k: k!=1 or i in (0,4,8))
    for s in (-1,1):
        # Three elongated lights with a solid shoulder and head.
        ys = [-1.04,-.79,-.56,0,.42,1.16,1.43,2.17,2.44,3.18,3.6]
        leg = cut_stock(x,ys,[-.23,-.18,.18,.23],lambda i,j,k:
                        (k==1 and 1<=i<=3 and (i,j)!=(2,1)) if j<3
                        else not(i==2 and j in (4,6,8)))
        key = cut_stock([-.08,.08],[-.79,-.56],[-.72,*z,.72],lambda *_:True)
        for role,m in [('tundal',leg),('tusk',key)]:
            u,v,w = m.vertices.T
            slot = v==-.79
            v[slot] += s*draft*w[slot]
            rise = v.clip(min=0)/3.6
            u += s*(.46+.45*rise)
            w += 2.65*rise
            yield role,m
        for y in (1.295,2.305):
            for i in range(8):
                a = i*pi/4
                m = block(-.026,.026,.023,.124,0,.07)
                m.apply_transform(trimesh.transformations.rotation_matrix(a,[0,0,1]))
                m.vertices[:,1] += y
                m.vertices[:,0] += s*(.46+.45*m.vertices[:,1]/3.6)
                m.vertices[:,2] += .23+2.65*m.vertices[:,1]/3.6
                yield 'petal',m


def course(a,b,r,R,y,Y,h):
    """Hip sector: fractional widths keep neighbouring roof faces mitred."""
    m = block(a,b,0,h,r,R)
    x,v,z = m.vertices.T
    x *= z
    v += y+(Y-y)*(z-r)/(R-r)
    return m


def face(level):
    r,y = 10-2*level,12+7*level
    n = 9-2*level
    inner = r-1.65 if level<4 else .12
    yield 'floor',course(-1,1,.04,r+.32,y,y,.28)
    yield 'brick',course(-1,1,r-.65,r-.26,y+.28,y+.28,4.82) if level else course(-1,1,r-.65,r-.26,y+4,y+4,1.1)
    yield 'beam',course(-1,1,r-.26,r+.26,y+4.7,y+4.7,.4)
    yield 'nose',course(-1,1,r+2.37,r+2.93,y+5.02,y+5.02,.4)
    for j in range(n):
        x = (j-n//2)*2.1
        yield 'post',block(x-.24,x+.24,y+.28,y+4.7,r-.26,r+.26)
        for role,m in saddle():
            yield role,m.apply_translation((x,y+1.42,r+.7))
        yield 'foot',block(x-.25,x+.25,y+.28,y+.86,r+.26,r+1.14)
        if level or j!=n//2:
            for k in range(13):
                a = x-.81+k*1.62/13
                yield 'lattice',block(a,a+.062,y+.28,y+4,r+.26,r+.36)
            for k in range(10):
                h = y+.38+k*.37
                yield 'rail',block(x-.81,x+.81,h,h+.08,r+.36,r+.43)
    # Rafter fan bridges the outer ring to the inner curb.
    end = r+3.55
    drop = (8.25-5.42)*(end-inner)/(r+2.93-inner)
    for i in range(36):
        a = i/18-1
        yield 'rafter',course(a,a+.026,inner,end,y+8.25,y+8.25-drop,.24)
    for j in range(16):
        a,b = j/16,(j+1)/16
        l,h = inner+(end-inner)*a, inner+(end-inner)*b
        p,q = y+8.49-drop*a,y+8.49-drop*b
        yield 'deck',course(-1,1,l,h,p,q,.11)
        count = round((l+h)*4)
        for k in range(count):
            yield ('clay','ember','rust')[(k+2*j)%3],course(2*k/count-1,2*(k+1)/count-1,l,h,p+.11,q+.11,.095)
    yield 'gold',course(-1,1,end,end+.1,y+8.29-drop,y+8.29-drop,.4)
    for i in range(1,24):
        x = (i/12-1)*end
        yield 'chain',block(x-.018,x+.018,y+7.9-drop,y+8.29-drop,end+.03,end+.07)
        bell = trimesh.creation.cone(.14,.31,sections=10)
        bell.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))
        yield 'brass',bell.apply_translation((x,y+7.59-drop,end+.05))


def members():
    yield 'square',block(-31,31,-.5,0,-31,31)
    for j in range(5):
        r = 26.44-3.36*j
        y = j*2.4
        yield 'plinth',block(-r,r,y,y+2.4,-r,r)
        for side in range(4):
            yield from turn(face(j),side*pi/2)
        for i in range(12):
            z = 29.8-(12*j+i)*.28
            yield 'tread',block(-2.55,2.55,0,y+.2*(i+1),z-.28,z)
        for s in (-1,1):
            x = s*3.6
            yield 'ishi',block(x-.83,x+.83,y+2.4,y+3.14,r-1.84,r-.16)
            for i in range(6):
                w = .66-.085*i
                yield 'lamp',block(x-w,x+w,y+3.14+.33*i,y+3.47+.33*i,r-1-w,r-1+w)
    for x in (-1.6,1.6):
        for z in (-1.6,1.6):
            yield 'spine',block(x-.21,x+.21,12.28,45.1,z-.21,z+.21)
    for i in range(12):
        m = trimesh.creation.cylinder(1.1-.09*i,.38,sections=24)
        m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
        yield 'gold',m.apply_translation((0,48.68+.38*i,0))
