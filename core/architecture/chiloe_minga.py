"""Minga — speculative Chiloé festival nave. Alerce boat frames, metres, Y up."""
from math import pi
import numpy as np
from .chiloe_costilla import beacon
from .woolhall import block, cut_stock

STATIONS = range(-34,35,4)
FACETS = 24


def springer(draft=.07):
    """Cap on twin cheeks. The tusk bears on its soffit and draws down the heel."""
    if not 0 < draft < .16:
        raise ValueError('wedge draft')
    yield 'cap',cut_stock([-1,-.21,.21,1],[10,11],[-.65,-.2,.2,.65],
                          lambda i,j,k: i!=1 or k!=1)
    def taper(m):
        x,y,z = m.vertices.T
        low = np.isclose(y,9.72)
        y[low] += draft*z[low]
        return m
    heel = cut_stock([-.4,-.21,-.13,.13,.21,.4],[9.4,9.72,10,11,12],[-.2,.2],
                     lambda i,j,k: j==3 or (0<i<4 and not (i==2 and j==1)))
    yield 'heel',taper(heel)
    yield 'tusk',taper(block(-.13,.13,9.72,10,-.87,.87))
    for x in (-.85,.45):
        yield 'mast',block(x,x+.4,0,10,-.48,.48)


def bend(m,n):
    r,a,_ = m.vertices.T
    theta = pi*(n+a)/FACETS
    r[:],a[:] = r*np.cos(theta),12+r*np.sin(theta)
    return m


def crossing(n,w=.12):
    """Saw a radial rebate from outside the rib and inside the stringer."""
    d = [9,9.4,9.8]
    a = [.5-w,.5+w]
    z = [-.2,.2]
    yield 'rib',bend(cut_stock(d,[0,*a,1],z,lambda i,j,k: not i or j!=1),n)
    yield 'stringer',bend(cut_stock(d,a,[-2,*z,2],lambda i,j,k: i or k!=1),n)


def bay():
    for n in range(FACETS):
        yield from crossing(n)
        for i,(a,b) in enumerate(zip((0,.38,.62),(.38,.62,1))):
            yield ('honey','cream')[(i+n)%2],bend(block(9.8,9.94,a,b,-2,2),n)
    for s in (-1,1):
        for role,m in springer():
            yield role,m.apply_translation([9.4*s,0,0])
        yield 'ishi',block(9.4*s-1,9.4*s+1,-1,-.4,-.9,.9)
        post = block(14*s-.28,14*s+.28,0,25.6,-.15,.15)
        x,y,_ = post.vertices.T
        y[y>0] -= .68*abs(x[y>0])
        yield 'plate',post
        for i in range(16):
            z = i/4-2
            for j in range(16):
                c = 'blue' if (i+j)%3 else 'sea'
                if 3<=i<=12 and 5<=j<=12:
                    c = 'glass' if i not in (3,7,12) and j not in (5,9,12) else 'cream'
                yield c,block(s*14.4-.1,s*14.4+.1,j,j+1,z,z+.25)
        for i in range(32):
            a,b = sorted([s*i/2,s*(i+1)/2])
            for j in range(10):
                z = j*.4-2
                m = block(a,b,26,26.13,z,z+.4)
                m.vertices[:,1] -= .68*abs(m.vertices[:,0])
                yield ('slate','kawara','fog')[(i+j//3)%3],m
        m = block(*sorted([0,s*16]),25.6,26,-.15,.15)
        m.vertices[:,1] -= .68*abs(m.vertices[:,0])
        yield 'rafter',m


def members():
    yield 'sea',block(-26,26,-1.4,-1,-54,42)
    for z in range(-48,37):
        yield 'deck',block(-16,16,-.4,0,z,z+1)
        if -47<=z<31:
            yield 'runner',block(-1.9,1.9,0,.04,z,z+1)
    yield from beacon()
    stock = list(bay())
    for z in STATIONS:
        for role,m in stock:
            yield role,m.copy().apply_translation([0,0,z])
    for z in (-36.1,36.1):
        for i in range(-48,48):
            x = i*.3
            base = 6 if z<0 and abs(x+.15)<2.4 else 0
            yield 'cream' if i%8==0 else 'sea',block(x,x+.3,base,26-.68*abs(x+.15),z-.1,z+.1)
    for z in range(-31,28,2):
        for s in (-1,1):
            a,b = sorted([s*2,s*7.6])
            yield 'seat',block(a,b,.5,.65,z,z+.6)
            yield 'mast',block(a,b,.65,1.2,z,z+.1)
            for x in (a+.2,b-.4):
                yield 'foot',block(x,x+.2,0,.5,z,z+.6)
            yield 'gold',block(s*7.8-.04,s*7.8+.04,0,3,z,z+.08)
            yield 'flame',block(s*7.8-.18,s*7.8+.18,3,3.6,z-.14,z+.22)
    yield 'gold',block(-.2,.2,0,14,34,34.4)
    yield 'gold',block(-3,3,10,10.4,34,34.4)
