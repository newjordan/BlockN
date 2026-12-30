"""Buganda royal hall study after Kasubi, late C19 tradition, not a survey.
Y up in metres. Palm bundles and bark ties represented as packed sections.
"""
from math import pi, tan, sin, cos
from .woolhall import block, cut_stock
from .stave import _round_stock as pole

T = tan(pi/24)


def crown(r):
    return 17-.028*r*r


def fork(r,h,w=.09):
    """A lap centred in an open fork. Two bark hoops pass under the seat."""
    if r<5 or h<2 or not .06<=w<=.14:
        raise ValueError('fork stock')
    xs = [-.38,-.22,-.22+w,.22-w,.22,.38]
    ys = [0,h-.24-w,h-.24,h,h+.18]
    zs = [r-.42,r-.22,r+.22,r+.42]
    yield 'fork',cut_stock(xs,ys,zs,lambda i,j,k:not (j==3 and k==1 or j==1 and i%2))
    for side,role in ((1,'upper'),(-1,'lower')):
        m = cut_stock([-r*T,-.34,.34,r*T],[h,h+.2,h+.4],zs[1:3],
                      lambda i,j,k:i==1+side or i==1 and j==(side>0))
        x,_,z = m.vertices.T
        ends = abs(x)>.35
        x[ends] = z[ends]*T*side
        yield role,m
    for i in (1,3):
        yield 'bark',cut_stock(xs[i:i+2],[*ys[1:3],h+.4,h+.4+w],
            [r-.42-w,r-.42,r+.42,r+.42+w],lambda a,b,c:b!=1 or c!=1)


def wedge(a,b,r,s,y,h,end=None):
    m = block(a,b,y,y+h,r,s)
    x,v,z = m.vertices.T
    x *= T*z
    if end is not None:
        v += (end-y)*(z-r)/(s-r)
    return m


def bay(n):
    for r in (6,12,18):
        # Seat the descending ribs at the outboard lip of the ring.
        h = crown(r)+.11*(crown(r+2)-crown(r))-.4
        yield from fork(r,h)
        for j in range(11):
            y = .35+.18*j
            yield ('ivory','charcoal','henna','charcoal')[j%4],block(-.41,.41,y,y+.15,r-.45,r+.45)
    # Reed enclosure interrupted by a broad entrance and rear service door.
    if n not in (0,12):
        for j in range(40):
            a = -1+j/20
            yield 'reed',wedge(a,a+.049,19.3,19.44,0,6.37)
            for k in range(4):
                y = .35+k*.64
                role = ('charcoal','henna','ivory','henna')[(k+abs(j%10-5))%4]
                yield role,wedge(a,a+.049,19.44,19.49,y,.62)
        for y in (.25,3,5.7):
            yield 'rail',wedge(-1,1,19.18,19.3,y,.14)
    else:
        for a in (-.94,.94):
            yield 'jamb',wedge(a-.06,a+.06,19,19.6,0,4.2)
        yield 'lintel',wedge(-1,1,19,19.6,4.2,.36)
        yield 'reed',wedge(-1,1,19.3,19.44,4.56,1.81)
    for r in range(2,22,2):
        a,b = crown(r),crown(r+2)
        for t in (-.78,-.47,.47,.78):
            yield 'rib',wedge(t-.034,t+.034,r,r+2,a,.26,b)
        for j in range(5):
            u = r+.4*j
            y = a+.26+(b-a)*j/5
            yield 'palm',wedge(-1,1,u,u+.16,y,.14,y+.08*(b-a))
            for i in range(10):
                tint = ('grass','straw','honey','grass','honey')[(n*7+i*i+j+r)%5]
                yield tint,wedge(i/5-1,(i+1)/5-1,u,u+.4,y+.14,.61-.05*j,y+.14+.2*(b-a))
    yield "socket",wedge(-1,1,2,2.2,crown(2)-.46,.46,crown(2)-.46+.1*(crown(4)-crown(2)))
    for j in range(2):
        u = 1.2+j*.4
        yield 'palm',wedge(-1,1,u,u+.4,crown(2)-.46,.46)
        yield 'grass',wedge(-1,1,u,u+.4,crown(2),1.05-.13*j)


def members():
    yield 'earth',pole((0,-.65,0),(0,0,0),27)
    for n in range(24):
        a = pi*n/12
        for role,m in bay(n):
            x,y,z = m.vertices.T
            x[:],z[:] = cos(a)*x+sin(a)*z,cos(a)*z-sin(a)*x
            yield role,m
    yield 'straw',pole((0,crown(2),0),(0,18.25,0),1.32)
    for i in range(4):
        yield 'henna',pole((0,18.25+i*.24,0),(0,18.49+i*.24,0),.78-.17*i)
