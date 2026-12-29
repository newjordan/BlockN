"""Kartli Bani — speculative Georgian five-hearth gathering hall, metres Y up.
Four half-scale porches flank a twisting open darbazi lantern.
"""
from math import cos, sin, pi
from .woolhall import block, cut_stock, brace

TURN = pi/45
LEVELS = 18


def rotate(m,a):
    x,_,z = m.vertices.T.copy()
    m.vertices[:,0] = x*cos(a)-z*sin(a)
    m.vertices[:,2] = x*sin(a)+z*cos(a)
    return m


def course(r,w=.18):
    """Clockwise lap: low at -X, high at +X on the north (+Z) member.
    A flush square oak drift widens toward the sky through both half beds.
    """
    if not .1 <= w <= .26 or r<2:
        raise ValueError('corner stock')
    cross = [-.6,-w,w,.6]
    run = [-r-1]+[s+d for s in (-r,r) for d in cross]+[r+1]
    beam = cut_stock(run,[0,.5,1],[r+d for d in cross],lambda i,j,k:
        i in (0,4,8) or j==int(i>4) and not (i in (2,6) and k==1))
    drift = block(r-w,r+w,0,1,r-w,r+w)
    for m in (beam,drift):
        x,y,z = m.vertices.T.copy()
        hole = (abs(abs(x)-r)<.3)&(abs(z-r)<.3)
        for d,u,c in [(0,x,abs(x)/x*r),(2,z,r)]:
            m.vertices[hole,d] += ((u-c)*(y-.5)*.4)[hole]
    for i in range(4):
        yield 'cedar' if i%2 else 'heart',rotate(beam.copy(),i*pi/2)
        yield 'drift',rotate(drift.copy(),i*pi/2)


def skirt(r,t0,t1):
    """Ruled shingle from one square eave to the next, indexed along a side."""
    m = block(t0,t1,0,.14,0,1)
    t,h,k = m.vertices.T.copy()
    a = k*TURN
    from numpy import sin,cos
    radius = 1.18*r*(1-.1*k)+1.4
    m.vertices[:,0] = radius*(t*cos(a)-sin(a))
    m.vertices[:,1] = h+k
    m.vertices[:,2] = radius*(t*sin(a)+cos(a))
    # The local k-axis points inward, reversing the box winding.
    m.invert()
    return m


def crown():
    for j in range(LEVELS):
        r = 16*.9**j
        for role,m in course(r):
            yield role,rotate(m,j*TURN).apply_translation((0,12+j,0))
        for i in range(4):
            a = i*pi/2+j*TURN
            for l in range(32):
                role = ('slate','slate','ash','slate')[l%4] if j%5 else 'copper'
                yield role,rotate(skirt(r,l/16-1,(l+1)/16-1),a).apply_translation((0,12+j,0))
            for x in range(-int(r)+1,int(r),2):
                yield 'tail',rotate(block(x-.13,x+.13,11.76+j,12+j,r+.6,1.18*r+1.4),a)


def side():
    for x in range(-16,16,4):
        yield 'foot',block(x-.72,x+.72,0,.7,15.28,16.72)
        yield 'post',block(x-.44,x+.44,.7,10.8,15.56,16.44)
        for j in range(4):
            d = .55+.12*j
            yield 'red' if j%2 else 'gold',block(x-d,x+d,10.8+j*.3,11.1+j*.3,16-d,16+d)
        for s in (-1,1):
            if -16 < x+s < 16:
                yield 'knee',brace(x+s*.44,8,16,s*1.52,2.8)
        if x not in (-4,0):
            for k in range(12):
                u = x+.5+k*.25
                yield 'screen',block(u,u+.18,0,8,15.9,16.1)
                for j in range(5):
                    y = 1+j*1.4+.13*abs(k-5.5)
                    yield ('red','blue','gold')[j%3],block(u,u+.18,y,y+.35,16.1,16.18)
    for j in range(8):
        z = 6+j
        for x in range(-5-j,5+j):
            if -2<=x<2:
                continue
            for u in (.12,.76):
                yield 'leg',block(x+u,x+u+.1,0,.45,z,z+.55)
            yield 'seat',block(x,x+.99,.45,.56,z,z+.55)
            yield 'blue' if j%2 else 'red',block(x,x+.99,.45,1,z+.55,z+.63)
    for k in range(40):
        x = k*.2-4
        yield 'ember',block(x,x+.2,0,.7+.42*cos(k*1.7),3.8,4)
        yield 'ishi',block(x,x+.2,0,.42,4,4.5)


def hall():
    yield from crown()
    for i in range(4):
        for role,m in side():
            yield role,rotate(m,i*pi/2)
    for k in range(128):
        x = k*.3125-20
        yield 'floor',block(x,x+.3125,-.4,0,-20,20)


def members():
    yield 'rock',block(-45,45,-1,-.4,-45,45)
    yield from hall()
    for i in range(4):
        for role,m in hall():
            yield role,rotate(m.apply_scale(.5).apply_translation((0,0,30)),i*pi/2)
        yield 'base',rotate(block(-10,10,-.4,-.2,20,40),i*pi/2)
