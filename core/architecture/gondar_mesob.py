"""Mesob — speculative Ethiopian highland feast canopy. Y up, metres."""
from math import pi, tan, sin, cos
from .kigumi import block
from .woolhall import cut_stock

T = tan(pi/32)


def crown(r,h,p=.18):
    """Eucalyptus shoulder and mitred drum; skew keys diverge toward the eave."""
    if not .1 <= p <= .24:
        raise ValueError('skew')
    X = [-.39,-.1,.1,.39]
    Y = [h,h+.23,h+.41,h+.68,h+.86,h+.98,h+1.15]
    Z = [-.6,-.34,.34,.6]
    beam = cut_stock([-r*T,*X,r*T],Y,Z,lambda i,j,k: not (
        1<=i<=3 and k==1 and j<5 or i==2 and j in (1,3)))
    post = cut_stock([-.57,*X,.57],[1,*Y[:-1]],[-.51,-.34,.34,.51],
        lambda i,j,k: j==0 or (1<=i<=3 and k==1 and not (i==2 and j in (2,4))))
    for role,m in [('drum',beam),('eucalyptus',post)]:
        x,y,z = m.vertices.T
        if role=='drum':
            edge = abs(x)>.8
            x[edge] *= 1-z[edge]/r
            top = y>h+1
            y[top] += .55*(z[top]+.6)
        for j,s in [(1,-1),(3,1)]:
            bore = (abs(x)==.1)&((y==Y[j])|(y==Y[j+1]))
            x[bore] += s*p*z[bore]
        yield role,m
    for j,s in [(1,-1),(3,1)]:
        key = block(-.1,.1,Y[j],Y[j+1],-.99,.99)
        key.vertices[:,0] += s*p*key.vertices[:,2]
        yield 'key',key


def bay(level,i):
    r,h = 36-level*9,8+level*8
    for role,m in crown(r,h):
        yield role,m.apply_translation([0,0,-r])
    def wedge(a,b,u,v,y,t,slope=0):
        m = block(u,v,y,y+t,-b,-a)
        x,Y,z = m.vertices.T
        x[:] *= -z*T
        Y[:] += slope*(r+.6+z)
        return m
    inner = r-8.36 if level<3 else .4
    for j in range(10):
        u = j*.2-1
        yield 'rib',wedge(inner,r+2,u+.04,u+.16,h+1.15,.29,.55)
        step = (r+2-inner)/22
        for k in range(22):
            a = inner+k*step
            role = ('straw','honey','flax')[(i+j*7+k*k)%3]
            if k in (2,16,20):
                role = 'madder' if k==16 else 'coffee'
            yield role,wedge(a,a+step,u,u+.2,h+1.44,.38+.07*(k%2),.55)
    # Painted clerestory above the preceding apron; leave cardinal gates open.
    low = h-1.15 if level else 1
    for side in (-1,1):
        for j in range(6):
            x = .57+(r*T-.57)*j/6
            w = (r*T-.57)/6
            a,b = sorted((side*x,side*(x+w)))
            if level or i%8 not in (0,7):
                yield 'screen',block(a,b,low,h,-r-.08,-r+.08)
                for k in range(5):
                    y = low+(h-low)*k/5
                    yield ('jade','madder','ivory','coffee')[(k+abs(j-3))%4],block(
                        a,b,y,y+(h-low)*.16,-r-.16,-r-.08)
    for k in range(8):
        y = 1.3+k*.26
        yield ('jade','gold','madder','ivory')[k%4],block(-.57,.57,y,y+.21,-r-.56,-r-.51)
    if level==0:
        yield 'floor',wedge(.01,38,-1,1,0,1)
        if i%8 in (0,7):
            for j in range(8):
                yield 'tread',wedge(38+j*.42,38.42+j*.42,*((0,1) if i%8==0 else (-1,0)),0,1-j/8)


def banquet(r):
    # Woven hourglass stands with flared trays and two benches.
    for j in range(10):
        for k in range(7):
            w = .31+.105*abs(k-2)
            m = block(-w,w,1+k*.12,1.12+k*.12,-w,-.02)
            m.vertices[:,0] *= tan(pi/10)
            m.vertices[:,0] *= -m.vertices[:,2]/w
            yield ('madder','gold','jade')[(j+k)%3],turn(m,j*pi/5).apply_translation([0,0,-r])
    for s in (-1,1):
        z = -r+s*1.36
        yield 'bench',block(-1,1,1.42,1.55,z-.27,z+.27)
        for x in (-.78,.78):
            yield 'leg',block(x-.1,x+.1,1,1.42,z-.25,z+.25)


def turn(m,a):
    x,_,z = m.vertices.T
    x[:],z[:] = x*cos(a)-z*sin(a),z*cos(a)+x*sin(a)
    return m


def members():
    for i in range(32):
        for level in range(4):
            for role,m in bay(level,i):
                yield role,turn(m,i*pi/16)
        if i%8 not in (0,7):
            for r in (13.5,22.5,31.5):
                for role,m in banquet(r):
                    yield role,turn(m,i*pi/16)
    yield 'mast',block(-.4,.4,1,43,-.4,.4)
    for j in range(13):
        w = 1.6-j*.11
        yield 'gold' if j%2 else 'jade',block(-w,w,39+j*.32,39.32+j*.32,-w,-.02)
