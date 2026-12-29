"""Zema — speculative Gondarine choir mountain. Metres, Y up."""
from math import pi, tan, sin, cos
from .kigumi import block
from .woolhall import cut_stock
from .garan import place

T = tan(pi/16)
L = 12*T


def splice():
    """Alternating high/low juniper leaves share a post and radial wedge."""
    X = [-L,-.9,-.31,-.13,.13,.31,.9,L]
    Y = [8,8.45,8.6,8.75,9.2]
    Z = [-.6,-.29,.29,.6]
    def taper(m):
        x,_,z = m.vertices.T
        bore = abs(x)<.14
        x[bore] *= 1-.32*z[bore]
        x[:] *= 1-z/12
        return m.apply_translation([0,0,-12])
    for high in (False,True):
        def leaf(i,j,k):
            if i in (0,6):
                return i==6 if high else i==0
            return (j>=2)==high and not (k==1 and 2<=i<=4 or i==3 and j in (1,2))
        yield ('upper' if high else 'lower'),taper(cut_stock(X,Y,Z,leaf))
    post = cut_stock([-.5,*X[2:6],.5],[1,*Y],[-.5,-.29,.29,.5],
                     lambda i,j,k: j==0 or k==1 and 1<=i<=3 and not(i==2 and j in (2,3)))
    yield 'juniper',taper(post)
    yield 'wedge',taper(cut_stock(X[3:5],Y[1:4],[-1,*Z,.8],lambda *p: True))


def panel(a,b,u,v,h,d,s=0):
    m = block(u,v,h,h+d,-b,-a)
    x,y,z = m.vertices.T
    x[:] *= -z*T
    y[:] += s*(12.6+z)
    return m


def choir(i):
    yield from splice()
    yield 'apron',panel(.4,14,-1,1,0,1)
    yield 'shoe',panel(11.4,12.6,-1,1,9.2,.12)
    shoe = panel(11.4,12.6,-1,1,9.32,.2)
    _,y,z = shoe.vertices.T
    y[y>9.32] += .65*(12.6+z[y>9.32])
    yield 'slope',shoe
    # A stepped clerestory bridges the two conical shells.
    yield 'pier',panel(5,5.6,-.2,.2,1,13.07)
    yield 'drum',panel(5,5.6,-1,1,13.07,4.13)
    cap = panel(5,5.6,-1,1,17.2,.8)
    _,y,z = cap.vertices.T
    y[y>17.2] += 1.25*(5+z[y>17.2])
    yield 'capbeam',cap
    for j in range(10):
        u = j/5-1
        for k in range(9):
            role = ('lapis','gold','red','milk')[(abs(j-5)+abs(k-4)+i)%4]
            yield role,panel(5.6,5.68,u,u+.2,14.4+.31*k,.31)
        for a,b,h,s,n in [(5.6,15,9.52,.65,14),(.4,7,18-7.6*1.25,1.25,10)]:
            yield 'rib',panel(a,b,u,u+.09,h,.23,s)
            for k in range(n):
                r = a+(b-a)*k/n
                role = 'umber' if k in (1,n-2) else ('straw','honey','reed')[(i+j+k)%3]
                yield role,panel(r,a+(b-a)*(k+1)/n,u,u+.2,h+.23,.26,s)
    if i%4:
        for j in range(15):
            yield 'milk',panel(8.8,9,-1+j/7.5,-1+(j+1)/7.5,1,8)
        for j in range(6):
            for k in range(9):
                yield ('lapis','red','gold')[min(k,8-k)%3],panel(9,9.13,j/3-1,(j+1)/3-1,1+k*.85,.14)
        for j in range(7):
            for k in range(11):
                yield ('lapis','gold','red','milk')[(abs(j-3)+abs(k-5))%4],panel(8.72,8.8, j/3.5-1,(j+1)/3.5-1,1.5+k*.6,.6)
        yield 'bench',panel(9.4,10.2,-.86,.86,1.58,.16)
        for u in (-.75,.65):
            yield 'foot',panel(9.4,10.2,u,u+.1,1,.58)
    yield 'lintel',panel(8.8,9,-1,1,9,.55)
    for j in range(8):
        yield ('gold','red','lapis','milk')[j%4],panel(12.5,12.62,-.18,.18,1+j*.86,.31)


def sanctuary():
    for i in range(16):
        a = i*pi/8
        for role,m in choir(i):
            x,_,z = m.vertices.T
            x[:],z[:] = x*cos(a)-z*sin(a),z*cos(a)+x*sin(a)
            yield role,m
    yield 'mast',block(-.4,.4,0,26,-.4,.4)
    yield 'gold',block(-.19,.19,26,30,-.19,.19)
    for y,w in [(27,.85),(28.5,1.5),(29.6,.65)]:
        for s in (-1,1):
            yield 'gold',block(*sorted((s*.19,s*w)),y,y+.27,-.16,.16)


def members():
    yield 'earth',block(-72,72,-1,0,-80,65)
    for i in range(5):
        r = 33-i
        yield 'clay',block(-r,r,3*i,3*i+3,-r,r)
        for j in range(15):
            z = -29-(74-15*i-j)*.44
            yield 'tread',block(-5,5,0,3*i+.2*(j+1),z-.44,z)
    for role,m in place(sanctuary(),0,0,scale=2):
        yield role,m.apply_translation([0,15,0])
    for j in range(10):
        yield 'tread',block(-5,5,15,15+.2*(j+1),-29+.1*j,-28.9+.1*j)
    for side in (-1,1):
        for i in range(4):
            yield from place(sanctuary(),side*(51 if i else 26),-58+34*i)
