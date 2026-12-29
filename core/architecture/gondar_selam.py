"""Selam: speculative Ethiopian festival sanctuary, twelve folded rays. Metres Y up."""
from math import sin, cos, tau, tan
import numpy as np
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock

A = tau/24
T = tan(A/2)
SLOPES = (.52,.88)


def turn(m,i):
    c,s = cos(A*i),sin(A*i)
    m.vertices[:,[0,2]] = m.vertices[:,[0,2]] @ [[c,-s],[s,c]]
    return m


def crown(pitch,p=.07):
    """Double through tongue with staggered transverse juniper pins in a mitred ring."""
    if not .04<=p<=.095:
        raise ValueError('pin half-width')
    ys = [19,19.15,19.35-p,19.35+p,19.55,19.85,20.05-p,20.05+p,20.25,20.4]
    zs = [5.5,5.8-p,5.8+p,6.2-p,6.2+p,6.5]
    def bore(j,k):
        return (j,k) in ((2,1),(6,3))
    def tongue(j):
        return 1<=j<=3 or 5<=j<=7
    ring = cut_stock([-6*T,-.21,.21,6*T],ys,zs,
                     lambda i,j,k:not (i==1 and tongue(j) or bore(j,k)))
    x,_,z = ring.vertices.T
    edge = abs(x)>.5
    x[edge] *= z[edge]/6
    yield 'ring',ring
    ray = cut_stock([-.37,-.21,.21,.37],ys,[5.3,*zs,24],lambda i,j,k:
                    k==6 or i==1 and tongue(j) and not bore(j,k-1))
    ray.vertices[:,1] -= pitch*np.maximum(0,ray.vertices[:,2]-6.5)
    yield 'ray',ray
    for j,k in ((2,1),(6,3)):
        pin = block(-1,1,*ys[j:j+2],*zs[k:k+2])
        pin.vertices[:,0] *= pin.vertices[:,2]*T
        yield 'pin',pin


def fold(i,t,r,h,d):
    """Ruled patch from one principal to the next, with a vertical thickness."""
    p,q = SLOPES[::1 if i%2==0 else -1]
    y = 20.4+h+d*_V-(r-6.5)*(p+t*(q-p))
    return solid(np.column_stack((r*t*sin(A),y,r*(1-t+t*cos(A)))))


def band(a,b,y,h,l=-1,r=1):
    z = a+(b-a)*_W
    return solid(np.column_stack((z*T*(l+(r-l)*_U),y+h*_V,z)))


def bay(i):
    pitch = SLOPES[i%2]
    yield from crown(pitch)
    for j in range(50):
        r = 6.5+.35*(j+_W)
        yield 'lining',fold(i,_U,r,0,.14)
        for k in range(10):
            role = ('reed','honey','reed','straw')[(j+3*k+i)%4]
            if j in (2,44,47) or k==(9 if i%2 else 0):
                role = 'copper'
            yield role,fold(i,(k+_U)/10,r,.14,.31+.055*(j%2))
    # Lantern over the central well, with painted clerestory slats.
    yield 'mast',band(5.6,6.4,0,19,-.48,.48)
    yield 'drum',band(5.65,6.35,20.4,4,-.32,.32)
    for k in range(9):
        yield 'gold' if k%2 else 'red',band(6.35,6.41,20.4,4,-1+k/4.5,-.9+k/4.5)
    yield 'beam',band(5.5,6.5,24.4,.6)
    for j in range(25):
        for k in range(6):
            m = band(.25+.29*j,.54+.29*j,25,.46,k/3-1,(k+1)/3-1)
            m.vertices[:,1] += (6.5-m.vertices[:,2])*1.46
            yield ('gold' if j%6==0 else 'green'),m
    # Bevel the capital tops to seat the descending principals.
    for r in (12,21):
        y = 19-pitch*(r-6.5)-1.2
        yield 'post',block(-.42,.42,0,y,r-.42,r+.42)
        m = block(-.67,.67,y,y+1.2,r-.8,r+.8)
        m.vertices[:,1] -= _V*pitch*(m.vertices[:,2]-r)
        yield 'beam',m
        for k in range(6):
            yield ('red','gold','green')[k%3],block(-.44,.44,y-.24*k-.16,y-.24*k,r+.42,r+.48)
    # Painted screen pierced on the four axes; lozenges enclosing stepped crosses.
    if i%6:
        yield 'blue',band(11.3,11.5,0,12)
        for j in range(4):
            for u in range(-5,6):
                for v in range(-5,6):
                    if abs(u)+abs(v)==5 or (min(abs(u),abs(v))<=1 and max(abs(u),abs(v))<=2):
                        role = 'gold' if u*v==0 else 'red' if abs(u)+abs(v)==5 else 'ivory'
                        yield role,band(11.5,11.56,1.38+3*j+.24*v,.24,(u-.5)/6,(u+.5)/6)
                        yield role,band(11.24,11.3,1.38+3*j+.24*v,.24,(u-.5)/6,(u+.5)/6)
    for k in range(52):
        yield 'board',band(.5+.5*k,1+.5*k,-.34,0.34)
    for j in range(9):
        yield 'tread' if i%6==0 else 'bench',band(26.5+j,27.5+j,-.6,.6+j*.31)


def members():
    for i in range(24):
        for role,m in bay(i):
            yield role,turn(m,i)
    yield 'dais',block(-1,1,0,1,-1,1)
    yield 'gold',block(-.29,.29,33.7,40,-.29,.29)
    for s in (-1,1):
        for y,w in ((37,2),(39,1)):
            a,b = sorted((s*.29,s*w))
            yield 'gold',block(a,b,y,y+.47,-.25,.25)
