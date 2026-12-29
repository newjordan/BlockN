"""Rain mandala, imagined Shan-shan festival palace. Metres, Y up.
A sliding tusk bar indexes the runner against twist. Pin centres idealised;
pleats conserve transverse cloth length, not longitudinal strain.
"""
from math import cos, sin, sqrt, tau, tan
from .akita import rod
from .gojunoto import members as pagoda
from .hida_school import sector
from .kigumi import block
from .woolhall import cut_stock
from trimesh.transformations import rotation_matrix

P = tau/24
H = 21


def height(a):
    if not .2 <= a <= 1.1:
        raise ValueError('outside mast travel')
    # Five metres out along the rib, a six metre strut meets it.
    return H-5*sin(a)-sqrt(36-25*cos(a)**2)


def runner(a):
    y = height(a)-.5
    yield 'guide',cut_stock([-.55,.55],[0,height(1.1)-.68,height(.2)-.32,H+1],
                            [-.55,-.14,.14,.55],lambda i,j,k: not j==k==1)
    axes = [-1.1,-.55,.55,1.1]
    shell = cut_stock(axes,[-.45,-.18,.18,.78],[-1.1,-.55,-.14,.14,.55,1.1],
                      lambda i,j,k: not (i==1 and 1<=k<=3 or j==1 and k==2))
    yield 'collar',shell.apply_translation([0,y,0])
    bar = cut_stock([-1.45,-1.29,-1.1,1.1,1.29,1.45],[-.18,.18],[-.14,-.08,.08,.14],
                    lambda i,j,k: not (i in (1,3) and k==1))
    x,b,_ = bar.vertices.T
    for s in (-1,1):
        mask = x==s*1.29
        x[mask] += s*b[mask]*.2
        key = block(1.1,1.29,-.36,.36,-.08,.08)
        u,v,_ = key.vertices.T
        u[u>1.2] += .2*v[u>1.2]
        if s<0:
            key.apply_scale([-1,1,1])
        yield 'tusk',key.apply_translation([0,y,0])
    yield 'shuttle',bar.apply_translation([0,y,0])


def pleat(a,d):
    r = 1.1+d*cos(a)
    return r,H+.15-d*sin(a),2*sin(P/4)*sqrt((1.1+d)**2-r*r)


def canopy(a,n):
    yield from runner(a)
    yield 'boss',cut_stock([-1.1,-.55,.55,1.1],[H-.32,H+.15],[-1.1,-.55,.55,1.1],
                          lambda i,j,k: not i==k==1)
    yield 'gold',rod((0,H+1,0),(0,H+2.6,0),.32)
    for i in range(24):
        u = P*i
        def point(d):
            r,h,_ = pleat(a,d)
            return r*cos(u),h-.15,r*sin(u)
        yield 'rib',rod(point(0),point(12),.115)
        yield 'stay',rod((1.1*cos(u),height(a),1.1*sin(u)),point(5),.09)
        x,h,z = point(12)
        yield 'gold',rod((x,h-.72,z),(x,h,z),.17)
        for j in range(36):
            role = ('gold' if j in (5,26,34) else 'pearl' if j in (6,25,33) or
                    abs(j-16)+2*abs(i%6-3)<5 else ('ai','beni','jade')[(n+i//6)%3])
            for k in range(2):
                m = block(j/3,(j+1)/3,0,.055,k,k+1)
                for p in m.vertices:
                    d,t,q = p
                    r,y,f = pleat(a,d)
                    v = u+q*P/2
                    p[:] = r*cos(v),y+t+(f if q==1 else 0),r*sin(v)
                yield role,m


def fan():
    yield 'ishi',sector(.01,8/cos(tau/16),-4,4,-tau/16,tau/16)
    for i in range(160):
        x = 8+i/4
        m = block(x,x+.25,-.25,0,-1,1)
        m.vertices[:,2] *= m.vertices[:,0]*tan(tau/16)
        yield 'board',m
    for j in range(-4,5):
        z = j*4
        start = max(8,(abs(z)+.2)/tan(tau/16))
        yield 'summer',block(start,48,-.85,-.25,z-.2,z+.2)
        for x in range(46,int(start),-4):
            yield 'pile',block(x-.26,x+.26,-4,-.85,z-.26,z+.26)
    for i in range(6):
        x,h = 42+i,.52*(i+1)
        for s in (-1,1):
            l,r = sorted((2*s,17*s))
            yield 'tier',block(x,x+1,0,h,l,r)
            for j in range(20):
                z = l+.75*j
                yield 'seat',block(x+.25,x+.98,h,h+.27,z,z+.71)
        for j in range(3):
            yield 'tread',block(x+j/3,x+(j+1)/3,0,h-(2-j)*.52/3,-2,2)


def members():
    yield from pagoda()
    yield 'ishi',block(-.01,.01,-4,0,-.01,.01)
    for i in range(8):
        turn = rotation_matrix(i*tau/8,[0,1,0])
        for role,m in fan():
            yield role,m.apply_transform(turn)
        for role,m in canopy((.25,.55,1.04,.38)[i%4],i):
            yield role,m.apply_translation([33,0,0]).apply_transform(turn)
