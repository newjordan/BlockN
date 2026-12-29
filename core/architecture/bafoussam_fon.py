"""Grassfields-inspired royal court study, not a reconstruction. Y up, metres."""
from math import pi, cos, sin, tan
from .garan import place
from .kigumi import block
from .woolhall import cut_stock

T = tan(pi/20)


def frame(p=.37):
    """Two separate through fingers, each transfixed by a radial iroko pin."""
    if not .29 <= p <= .46:
        raise ValueError('finger pitch')
    X = [s*p+d for s in (-1,1) for d in (-.18,-.075,.075,.18)]
    Y = [8,8.42,8.58,9]
    Z = [-.56,-.31,.31,.56]
    ring = cut_stock([-10*T,*X,10*T],Y,Z,lambda i,j,k: not (
        k==1 and i in (1,2,3,5,6,7) or i in (2,6) and j==1))
    x,_,z = ring.vertices.T
    edge = abs(x)>1
    x[edge] *= 1-z[edge]/10
    yield 'ring',ring
    yield 'iroko',cut_stock([-.75,*X,.75],[1,*Y,9.28],[-.46,-.31,.31,.46],
        lambda i,j,k: j==0 or k==1 and i in (1,2,3,5,6,7) and not (j==2 and i in (2,6)))
    for s in (-1,1):
        yield 'pin',block(s*p-.075,s*p+.075,8.42,8.58,-.82,.7)


def sector(i):
    for role,m in frame():
        yield role,m.apply_translation([0,0,-10])
    # Relief lozenges built up in contrasting stepped courses.
    for j in range(5):
        for k in range(9):
            w = .66-.128*abs(k-4)
            h = 1.3+j*1.32+k*.13
            yield ('bone','coal','rust')[min(k,8-k)%3],block(-w,w,h,h+.13,-10.61,-10.46)
    def slope(a,b,u,v,h,d):
        m = block(u,v,h,h+d,-b,-a)
        x,y,z = m.vertices.T
        x[:] *= -z*T
        y[:] += (10.56+z)*1.48
        return m
    seat = cut_stock([-1.48,-.55,-.19,.19,.55,1.48],[9,9.28,9.38],
                     [-10.56,-10.31,-9.69,-9.44],
                     lambda i,j,k: not (j==0 and k==1 and i in (1,3)))
    x,y,z = seat.vertices.T
    y[y>9.3] += (10.56+z[y>9.3])*1.48
    yield "seat",seat
    for j in range(8):
        u = j/4-1
        yield 'spar',slope(.35,13,u,u+.12,9.38,.32)
        for k in range(19):
            r = .35+k*.67
            color = ('reed','wheat','amber')[(i*7+j*5+k*k)%3]
            if k in (2,3,12,17):
                color = 'coal' if k!=12 else 'rust'
            yield color,slope(r,r+.67,u,u+.25,9.70,.6+.055*(k%2))


def facade(furnished):
    for i in range(-6,7):
        x = i*1.05
        if abs(i)>1:
            for j in range(7):
                a = x-.525+j*.15
                yield 'cane',block(a,a+.15,1,7,-6.8,-6.55)
            for j in range(10):
                h = 1.1+j*.57
                yield ('coal','rust','bone')[(abs(i)+j)%3],block(x-.52,x+.52,h,h+.24,-6.88,-6.8)
        yield 'beam',block(x-.525,x+.525,7,7.6,-6.8,-6.4)
    for s in (-1,1):
        yield 'jamb',block(s*1.58-.17,s*1.58+.17,1,7,-7,-6.34)
        for j in range(10):
            z = -11.5-j*.38
            yield 'tread',block(min(0,s*1.1),max(0,s*1.1),0,1-j*.1,z-.38,z)
        if not furnished:
            continue
        for j in range(4):
            x = s*(2.4+j*.96)
            for k in range(6):
                z = -4+k*1.45
                yield 'mat',block(x-.44,x+.44,1,1.08,z-.66,z+.66)


def hall():
    for i in range(20):
        a = i*pi/10
        for role,m in sector(i):
            x,_,z = m.vertices.T
            x[:],z[:] = x*cos(a)-z*sin(a),z*cos(a)+x*sin(a)
            yield role,m
        deck = block(-T,T,0,1,-11.5,-.01)
        x,_,z = deck.vertices.T
        x[:] *= -z
        x[:],z[:] = x*cos(a)-z*sin(a),z*cos(a)+x*sin(a)
        yield 'clay',deck
    for i in range(4):
        yield from place(facade(i==0),0,0,i)
    yield 'spire',block(-.36,.36,24.4,29,-.36,.36)
    for i in range(7):
        w = .91-i*.085
        yield 'bone' if i%2 else 'rust',block(-w,w,26+i*.42,26.3+i*.42,-w,w)
    for i in range(4):
        w = 2-.23*i
        yield 'dais',block(-w,w,1+i*.21,1.21+i*.21,3-w,3+w)
    yield 'throne',block(-1,1,1.84,2.61,2.2,3.8)
    for i in range(-6,7):
        yield 'crest',block(i*.15-.07,i*.15+.07,2.61,5.1-abs(i)*.25,3.5,3.8)


def members():
    yield 'earth',block(-68,68,-1,0,-68,68)
    yield 'court',block(-27,27,0,.08,-34,16)
    yield from place(hall(),0,36,scale=1.7)
    for s in (-1,1):
        for z in (-42,-8,26):
            yield from place(hall(),44*s,z)
