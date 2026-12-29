"""Malae — speculative Samoan council crescent, breadfruit crown and sennit rebates."""
from math import pi, tan, sin, cos
from .kigumi import block
from .garan import place
from .woolhall import cut_stock

W = tan(pi/24)


def flare(m):
    # Normalised tangential coordinates keep neighbouring sectors exactly mitred.
    m.vertices[:,0] *= m.vertices[:,2]
    return m


def socket():
    x = [-W,-.105,-.053,.053,.105,W]
    y = [12,12.4,12.75,13.2]
    z = [3,3.6,3.8,3.94,4.15,4.55,4.69,5]
    def tongue(i,j,k):
        return i==2 and k>=1 and j >= (2 if k<4 else 1)
    yield 'socket',flare(cut_stock(x,y,z,lambda i,j,k:
        not tongue(i,j,k) and not (k in (2,5) and i in (0,4))))
    yield 'hook',flare(cut_stock(x,y,z,tongue))
    for k in (2,5):
        yield 'sennit',flare(cut_stock([-W,-.105,.105,W],
            [11.9,12,13.2,13.3],z[k:k+2],lambda i,j,k:i!=1 or j!=1))


def height(r):
    return 13.2-.09*(r-5)**2


def strip(a,b,r,s,h,d,slope=False):
    m = flare(block(a,b,h,h+d,r,s))
    if slope:
        m.vertices[:,1] += height(m.vertices[:,2])
    return m


def sector(i):
    yield from socket()
    yield 'drum',strip(-W,W,3,3.6,11.45,.55)
    if i%3==0:
        yield 'mast',strip(-.09,.09,3,3.6,0,11.45)
        for j in range(18):
            yield 'braid',strip(-.094,.094,3.6,3.64,.5+j*.6,.16)
    yield 'cap',strip(-W,W,.12,5,13.3,.32)
    for j in range(6):
        yield 'straw',strip(-W,W,.12,4.8-.77*j,13.62+.34*j,.34)
    for j in range(22):
        r = 5+j*.5
        rib = strip(-.053,.053,r,r+.5,-.8,.8,True)
        rib.vertices[:,0] *= 5/rib.vertices[:,2]
        yield 'rib',rib
        yield 'batten',strip(-W,W,r,r+.5,0,.14,True)
        for k in range(6):
            role = ('reed','palm','palm','straw','palm')[(i+2*j+k)%5]
            yield role,strip(W*(k/3-1),W*((k+1)/3-1),r,r+.5,.14,.32+.06*(j%2),True)
    lintel = strip(-W,W,14.5,15,2.98,.42)
    x,y,z = lintel.vertices.T
    y[y>3] = height(z[y>3])-.8
    yield 'lintel',lintel
    yield 'post',strip(-.018,.018,14.5,15,0,2.98)
    for j in range(9):
        yield 'braid',strip(-.019,.019,15,15.04,.26+j*.3,.1)
    for j in range(14):
        yield 'weave' if (i+j)%2 else 'rush',strip(-W,W,.25+j,.25+j+1,-.08,.08)
    for j in range(4):
        for k in range(8):
            yield 'ink' if (j+k)%4 else 'braid',strip(W*(k/4-1),W*((k+1)/4-1),12+j*.18,12.18+j*.18,0,.02)
    yield 'coral',strip(-W,W,.2,16,-.6,.52)


def hall():
    yield 'coral',block(-.19,.19,-.6,0,-.19,.19)
    yield 'mast',block(-.11,.11,0,16.8,-.11,.11)
    for i in range(24):
        a = pi*i/12
        for role,m in sector(i):
            x,_,z = m.vertices.T
            x[:],z[:] = cos(a)*x-sin(a)*z,sin(a)*x+cos(a)*z
            yield role,m


def members():
    yield 'sand',block(-52,52,-2,-.86,-51,26)
    for x,z,s in [(0,0,1.42),(-37,-7,.8),(37,-7,.8),(-26,-34,.94),(26,-34,.94)]:
        yield 'coral',block(x-12*s,x+12*s,-.86,-.6*s,z-12*s,z+12*s)
        yield from place(hall(),x,z,scale=s)
