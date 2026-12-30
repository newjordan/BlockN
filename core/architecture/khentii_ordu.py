"""Khentii ordu, interpretive thirteenth-century Mongol travelling court.
Metres, Y up. Rawhide pivots shown packed in their diamond punches.
"""
from math import cos, sin, tan, pi, sqrt
from .woolhall import block, cut_stock
from .stave import _round_stock

T = tan(pi/24)
H = 20*T
STEP = H/6
D = STEP*sqrt(2)
COURT = [(0,0,1),(-19,4,.72),(19,4,.72),(-11,-15,.68),(11,-15,.68)]


def diagonal(n, side, w=.018):
    """One unbroken lath; punches at equal pitch along the grain."""
    if not 1<=n<=6 or not .012<=w<=.024:
        raise ValueError('khana stock')
    edges = [-D/2]+[j*D+s*w for j in range(n) for s in (-1,1)]+[(n-.5)*D]
    m = cut_stock([-.052,-w,w,.052],edges,[0,.045],lambda i,j,k:i!=1 or not j%2)
    x,y,z = m.vertices.T
    # Chamfer ends at the panel boundary.
    y[y< -w*2] += abs(x[y< -w*2])
    y[y>(n-.7)*D] -= abs(x[y>(n-.7)*D])
    x[:],y[:] = (x+side*y)/sqrt(2),(y-side*x)/sqrt(2)
    z += 10+(.045 if side==1 else 0)
    return m


def pivot(w=.018):
    m = block(-w,w,-w,w,9.98,10.11)
    x,y,_ = m.vertices.T
    x[:],y[:] = (x+y)/sqrt(2),(y-x)/sqrt(2)
    return m


def khana():
    pin = pivot()
    for i in range(6):
        for j in range(6):
            at = ((i-2.5)*STEP,(j+.5)*STEP,0)
            yield 'hide',pin.copy().apply_translation(at)
            for side in (-1,1):
                if not j or i-side not in range(6):
                    n = min(6-j,6-i if side==1 else i+1)
                    yield 'willow' if side==1 else 'birch',diagonal(n,side).apply_translation(at)


def roof(z):
    return H+.22+.53*(10-z)


def socket(t=0,w=.053):
    """Through-mortise and shouldered uni; shear both along the roof pitch."""
    if not .04<=w<=.065:
        raise ValueError('tenon')
    xs = [-.084,-w,w,.084]
    ys = [-.16,.03,.13,.24]
    ring = cut_stock(xs,ys,[2.4,2.85],lambda i,j,k:i!=1 or j!=1)
    x,_,z = ring.vertices.T
    ends = abs(x)>.08
    x[ends] *= T*z[ends]/(.084*3)
    uni = cut_stock(xs,[0,.03,.13,.16],[2.34,2.85,10.24],lambda i,j,k:k or i==j==1)
    for role,m in [('toono',ring),('uni',uni)]:
        x,y,z = m.vertices.T
        x += t*z
        y += roof(z)
        yield role,m


def panel(a,b,r,s,h,d,pitched=False):
    m = block(a,b,h,h+d,r,s)
    x,y,z = m.vertices.T
    x *= T*z
    if pitched:
        y += roof(z)
    return m


def facet(i,wall):
    if i:
        for role,m in wall:
            yield role,m.copy()
        yield 'felt',panel(-1,1,10.12,10.21,0,H)
        for h in (.18,1.86,2.36):
            yield 'indigo',panel(-1,1,10.21,10.24,h,.115)
    else:
        for a in (-1,.76):
            yield 'lacquer',panel(a,a+.24,9.86,10.38,0,H)
            for j in range(12):
                yield 'gold',panel(a+.06,a+.18,10.38,10.41,.09+.21*j,.12)
        yield 'gold',panel(-.76,.76,9.86,10.38,H-.27,.27)
    rail = panel(-1,1,9.88,10.24,H,.22)
    _,y,z = rail.vertices.T
    y[y>H] = roof(z[y>H])
    yield 'rail',rail
    for t in (-2*T/3,0,2*T/3):
        yield from socket(t)
    if i in (3,9,15,21):
        yield 'lacquer',panel(-.45,.45,2.41,2.84,0,roof(2.84)-.16)
        for j in range(9):
            yield 'gold',panel(-.49,.49,2.38,2.87,.45+j*.65,.064)
    yield 'cream' if i%3 else 'felt',panel(-1,1,2.85,10.4,.16,.09,True)
    for r in (2.85,3.36,9.52,10.12):
        yield 'indigo',panel(-1,1,r,r+.19,.25,.048,True)
    for j in range(16):
        a = j/8-1
        yield 'gold' if j%2 else 'lacquer',panel(a,a+.125,9.71,10.12 if j%2 else 9.91,.25,.034,True)
        if i:
            yield 'indigo',panel(a,a+.125,10.21,10.25,.295,.12*min(j%8+1,8-j%8))


def members():
    yield 'steppe',_round_stock((0,-.45,-3),(0,0,-3),30)
    wall = list(khana())
    for i in range(24):
        a = i*pi/12
        for role,m in facet(i,wall):
            x,y,z = m.vertices.T
            x[:],z[:] = cos(a)*x+sin(a)*z,cos(a)*z-sin(a)*x
            for dx,dz,k in COURT:
                yield role,m.copy().apply_scale(k).apply_translation((dx,0,dz))
