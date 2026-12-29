"""Inari — speculative monumental lávvu gathering, not a historic replica. Y up."""
from math import pi, sin, cos, tan, sqrt
from .garan import place
from .kigumi import block
from .woolhall import cut_stock


def fork():
    """Splayed leg ends in paired ears. Two staggered dogs lock the smoke triangle."""
    X = [-.65,-.42,-.2,.2,.42,.65]
    Y = [18,18.24,18.46,18.74,18.96,19.2]
    Z = [-.73,-.35,.35,.73]
    def solid(i,j):
        return (i,j) not in ((1,1),(3,3))
    leg = cut_stock(X,[0,*Y],Z,lambda i,j,k: j==0 or k!=1 and solid(i,j-1))
    _,y,z = leg.vertices.T
    z[:] += -2+.5*(y.clip(max=18)-18)
    yield 'fork',leg
    rail = cut_stock([-4,*X,4],Y,Z[1:3],lambda i,j,k: solid(i-1,j))
    x,_,z = rail.vertices.T
    z[:] -= 2
    ends = abs(x)>1
    x[ends] *= -z[ends]*sqrt(3)/4
    yield 'mitre',rail
    for i in (1,3):
        yield 'dog',block(*X[i:i+2],*Y[i:i+2],-3,-1)


def rotate(parts,a):
    for role,m in parts:
        x,_,z = m.vertices.T
        x[:],z[:] = x*cos(a)-z*sin(a),z*cos(a)+x*sin(a)
        yield role,m


def gore(a,b,u,v,h,H,s=0):
    m = block(u,v,h,H,-b,-a)
    x,y,z = m.vertices.T
    z[:] += s*y
    x[:] *= -z*tan(pi/48)
    return m


def bay(i):
    # Cantilevered radial planks carry a polygonal compression hoop.
    yield 'deck',gore(1.55,5.2,-1,1,19.2,19.6)
    yield 'hoop',gore(14.6,15,-1,1,19.6,20.1,.5)
    yield 'rim',gore(1.55,1.8,-1,1,19.6,20.7)
    yield 'hearth',gore(1.3,1.85,-1,1,0,.58)
    yield 'coal',gore(.08,1.3,-1,1,0,.26+i%5*.08)
    if i not in (0,1,47):
        yield 'pole',gore(15,15.26,-.24,.24,0,26+i%4*.6,.5)
    for j in range(25):
        if min(i,48-i)<2 and j<6:
            continue
        h = j*.8
        yield 'welt',gore(15.26,15.33,-1,1,h,h+.08,.5)
        for k in range(2):
            d = abs((2*i+k)%12-6)
            role = ('bone','hide','flax')[(i+j//6)%3]
            if j in (0,1,16,22,24):
                role = 'blue'
            elif j in (2,15,17,21,23):
                role = 'scarlet'
            elif abs(j-9)+d in (4,5):
                role = 'gold' if d%2 else 'scarlet'
            yield role,gore(15.33,15.42,k-1,k,h,h+.8,.5)
    for j in range(3):
        if i%8 in (0,1,7):
            continue
        r = 4+1.75*j
        for u in (-.85,.65):
            yield 'foot',gore(r,r+.85,u,u+.2,0,.52)
        yield 'seat',gore(r,r+.85,-1,1,.52,.68)
        for k in range(6):
            yield ('blue','scarlet','gold','green','scarlet','blue')[k],gore(r,r+.85,k/3-1,(k+1)/3-1,.68,.73)


def lodge():
    for j in range(3):
        yield from rotate(fork(),pi+j*2*pi/3)
    for i in range(48):
        yield from rotate(bay(i),i*pi/24)


def members():
    yield 'snow',block(-98,98,-1,0,-95,95)
    yield from place(lodge(),0,0,scale=2.25)
    for j in range(12):
        a = (j+1)*2*pi/13
        yield from place(rotate(lodge(),a+pi),68*sin(a),-68*cos(a),scale=.93)
    for side in (-1,1):
        for j in range(25):
            x,z = side*10,-40-2*j
            yield 'stake',block(x-.2,x+.2,0,3,z-.2,z+.2)
            yield 'lamp',block(x-.45,x+.45,3,4,z-.45,z+.45)
            yield 'cap',block(x-.56,x+.56,4,4.2,z-.56,z+.56)
