"""Imagined Shizuoka kite palace. Indexed lifting parasols, metres Y up."""
from math import pi, tan
import numpy as np
from .garan import place, gallery
from .kigumi import block, solid, _U, _V, _W
from .uji_fune import pavilion
from .woolhall import cut_stock

T = tan(pi/8)
LEVELS = (14,18,22,26)


def staff():
    ys = [0]+[v-d for v in LEVELS for d in (1.2,.7)]+[30]
    m = cut_stock([-1,-T,T,1],ys,[-1,-T,-.2,.2,T,1],
                  lambda i,j,k: not (j%2 and k==2))
    # Fan both end caps from the inside corner before collapsing each chamfer.
    for i in range(0,len(m.faces),2):
        a,b,c = m.faces[i]
        d = m.faces[i+1,2]
        q = m.vertices[[a,b,c,d]]
        if np.ptp(q[:,1])==0 and np.all(np.abs(q[:,[0,2]]).max(axis=0)==1) and abs(q[0,0])!=abs(q[0,2]):
            m.faces[i:i+2] = [(b,c,d),(d,a,b)]
    for p in m.vertices:
        if abs(p[0])==abs(p[2])==1:
            p[[0,2]] *= (1+T)/2
    return m


def socket():
    """One octant: hinoki cheek pair traps a shouldered rib on a driven oak peg."""
    x = 1+.6*_U
    yield 'collar',solid(np.column_stack((x,1.4*_V-.7,x*T*(2*_W-1))))
    for role,z in [('fork',[-.6,-.22]),('fork',[.22,.6]),('rib',[-.22,.22])]:
        rib = role=='rib'
        xs = [1.6,2.07,2.43,2.9]+([12] if rib else [])
        h = .4 if rib else .58
        m = cut_stock(xs,[-h,-.15,.15,h],z,lambda i,j,k: (i,j)!=(1,1))
        m.vertices[:,1] -= .38*np.maximum(0,m.vertices[:,0]-2.9)
        yield role,drive(m)
    yield 'peg',drive(cut_stock([2.07,2.43],[-.15,.15],[-.8,-.6,-.22,.22,.6,.8],lambda *a: True))


def drive(m):
    for p in m.vertices:
        if abs(p[0]-2.25)<.2:
            p[0] += .08*p[2]*np.sign(p[0]-2.25)
    return m


def sail(color):
    """Bamboo diamond weave over the ribs, alternating washi kite fields."""
    def strip(a,b,u,v,w,q,y,h):
        r = a+(b-a)*_U
        t = (u+(v-u)*_W)*(1-_U)+(w+(q-w)*_W)*_U
        return solid(np.column_stack((r,.4-.38*(r-2.9)+y+h*_V,r*T*t)))
    for j in range(18):
        a = 3+j/2
        yield 'hoop',strip(a,a+.075,-1,1,-1,1,0,.08)
        for i in range(-6,6):
            u,v = i/6,(i+1)/6
            for k,(s,t) in enumerate(((u,v),(v,u))):
                yield 'bamboo',strip(a,a+.5,s-.009,s+.009,t-.009,t+.009,.08+.04*k,.04)
            if j>=2:
                diamond = abs(i+.5)+abs(j-10)/2
                role = 'gold' if diamond<2 or j==17 else color if diamond<5 or j<4 else 'paper'
                yield role,strip(a,a+.5,u,v,u,v,.16,.035)
    yield 'cord',block(11.8,11.86,-5,-3.35,-.03,.03)
    yield 'lantern',block(11.5,12.16,-6,-5,-.33,.33)


def umbrella(level,color='red'):
    if level not in LEVELS:
        raise ValueError('unbored stop')
    yield 'mast',staff()
    yield 'stop',block(-1.59,1.59,level-1.2,level-.7,-.2,.2)
    yield 'gold',block(-.52,.52,30,31,-.52,.52)
    for i in range(8):
        a = i*pi/4
        c,s = np.cos(a),np.sin(a)
        for stock in (socket(),sail(color if i%2 else 'indigo')):
            for role,m in stock:
                m.vertices[:] = m.vertices@np.array([[c,0,s],[0,1,0],[-s,0,c]])+[0,level,0]
                yield role,m


def members():
    yield 'ishi',block(-55,55,-1,0,-31,35)
    for x in (-28,0,28):
        for side in (-1,1):
            z = side*14
            h = (22 if x==0 else 14)+(side+1)*2
            yield from place(umbrella(h,'red' if side<0 else 'jade'),x,z)
            for r in (-9,9):
                for j in range(-30,30):
                    yield 'board',block(x+r-2,x+r+2,0,.3,z+j*.3,z+(j+1)*.3)
    for side in (-1,1):
        for z in (-14,14):
            yield from place(pavilion(2),46*side,z,1-side)
    yield from place(gallery(-36,36),0,31)
