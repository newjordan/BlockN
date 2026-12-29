"""Imagined Andong mask arena. Five waves of giwa over a pine horseshoe, Y up."""
from math import cos, pi, sqrt, tan
import trimesh
from trimesh.transformations import rotation_matrix
from .woolhall import block, cut_stock
from .thingvellir_logberg import fan, STEP


def truss(rake=.12):
    """Two outward drifting cross keys pass through cheeks and pendant tenon."""
    if not 0 <= rake <= .2:
        raise ValueError('key rake')
    xs = [-.45,-.21,.21,.45]
    ys = [10,10.39,10.61,11]
    zs = [27.4,27.66,27.84,28.16,28.34,28.6]
    tie = cut_stock(xs,ys,[18,*zs,38],lambda i,j,k: not (
        i==1 and 1<=k<=5 or j==1 and k in (2,4)))
    king = cut_stock(xs,[9.45,*ys,19],sorted([*zs,28]),lambda i,j,k: j==4 or
                     i==1 and not (j==2 and k in (1,4)))
    parts = [('tie',tie),('pendant',king)]
    for k in (1,3):
        parts.append(('key',cut_stock([-.8,*xs,.8],ys[1:3],zs[k:k+2],lambda *p: True)))
    for role,m in parts:
        x,_,z = m.vertices.T
        for s in (-1,1):
            q = (s*(z-28)>.1)&(s*(z-28)<.4)
            z[q] += s*rake*x[q]
        yield role,m


def lift(t):
    return 2.4*(1-cos(2*pi*t/9))


def profile(r):
    return 12+7*((12-abs(r-28))/12)**2


def roof(t):
    # Subdivide each bay at the same angular knots, including the bearing line.
    for j in range(24):
        r = 16+j
        pitch = profile(r+1)-profile(r)
        yield 'blade',fan(-.12,.12,profile(r)+lift(t),.42,r,r+1,pitch)
        for k in range(16):
            a,b = k/8-1,(k+1)/8-1
            def skin(offset, depth):
                m = fan(a,b,profile(r)+offset,depth,r,r+1,pitch)
                x,y,z = m.vertices.T
                u = x/(z*tan(STEP/2))
                # Flat seat at each blade; ramp to shared eave elevation.
                for n,v in enumerate(u):
                    seam = lift(t+(.5 if v>0 else -.5))
                    y[n] += lift(t)+(seam-lift(t))*max(0,abs(v)-.125)/.875
                return m
            yield 'kawara',skin(.42,.18)
            if j in (0,23):
                yield 'jade',skin(-.38,.38)
            if j in (11,12):
                yield 'ridge',skin(.6,.52)


def mask(i):
    """Strip-carved face, arched brows, projecting nose and crescent mouth."""
    for j in range(-14,15):
        u = j/15
        w = .92*sqrt(1-u*u)*(1+.19*u)
        yield ('ochre','rouge','ivory')[i%3],block(-w,w,j*.09-.045,j*.09+.045,-.18-.13*w,0)
    for s in (-1,1):
        yield 'ink',block(*sorted([s*.18,s*.62]),.09,.22,-.36,-.28)
        for k in range(7):
            y = .48-.019*(k-3)**2
            yield 'ink',block(*sorted([s*(.11+k*.09),s*(.2+k*.09)]),y,y+.1,-.36,-.27)
    yield 'nose',block(-.13,.13,-.32,.33,-.57,-.29)
    for k in range(-5,6):
        y = -.69+.007*k*k
        yield 'ink',block(k*.08-.04,k*.08+.04,y,y+.15,-.35,-.26)


def bay(i):
    h = lift(i)
    for j in range(12):
        r = 20+1.3*j
        if i%5==2:
            for k in range(3):
                yield 'tread',fan(-1,1,0,.45*j+.15*(k+1),r+1.3*k/3,r+1.3*(k+1)/3)
        else:
            yield 'ishi',fan(-1,1,0,.45*(j+1),r,r+1.3)
            for k in range(5):
                yield 'board',fan(-1,1,.45*(j+1),.1,r+k*.26,r+(k+1)*.26)
    for r in (19,37):
        yield 'ishi',block(-.68,.68,0,.65,r-.68,r+.68)
        yield 'pine',block(-.37,.37,.65,8.8+h,r-.37,r+.37)
        for k in range(4):
            w = .46+.14*k
            yield ('jade','rouge')[k%2],block(-w,w,8.8+h+.3*k,9.1+h+.3*k,r-.46,r+.46)
    for role,m in mask(i):
        yield role,m.apply_translation([0,7.4+h,18.63])
    for role,m in truss():
        if role=='pendant':
            _,y,z = m.vertices.T
            y[y==19] -= (19-profile(29))*abs(z[y==19]-28)
        yield role,m.apply_translation([0,h,0])
    for s in (-1,1):
        for d in (3,6,9):
            r = 28+s*d
            m = block(-.15,.15,11,profile(r),r-.18,r+.18)
            _,y,z = m.vertices.T
            z += s*(.4+.16*d-d)*(profile(r)-y)/(profile(r)-11)
            y[y>11] = [profile(r)+(profile(r+(1 if p>r else -1))-profile(r))*abs(p-r) for p in z[y>11]]
            yield 'ray',m.apply_translation([0,h,0])
    yield from roof(i)


def members():
    yield 'earth',block(-45,45,-1,0,-45,45)
    disk = trimesh.creation.cylinder(radius=.5/cos(STEP/2),height=.09,sections=60)
    disk.apply_transform(rotation_matrix(pi/2,[1,0,0]))
    disk.apply_transform(rotation_matrix(STEP/2,[0,1,0]))
    yield "ochre",disk.apply_translation([0,.045,0])
    for i in range(60):
        turn = rotation_matrix(i*STEP,[0,1,0])
        for j in range(16):
            yield ('apron','ochre','jade','rouge')[j-12 if j>=12 else 0],fan(-1,1,0,.09,.5+j,.5+j+1).apply_transform(turn)
        if i<=22 or i>=38:
            for role,m in bay(i if i<=22 else i-60):
                yield role,m.apply_transform(turn)
