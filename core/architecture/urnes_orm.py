"""Orm — imaginary Norwegian fjord stave sanctuary, not an Urnes survey. Y up, m."""
import numpy as np
from .woolhall import block, cut_stock

ROOT = np.sqrt(2)
L = 2.6*ROOT


def cross(d=.08):
    """Reciprocal half laps, square-headed drawbolt and sloping transverse tusk."""
    if not .04 <= d <= .12:
        raise ValueError('tusk slope')
    short = [-.32,-.14,.14,.32]
    long = [-L,*short,L]
    for n,role in enumerate(('sun','moon')):
        a,b = (short,long) if n else (long,short)
        m = cut_stock(a,b,[-.26,0,.26],lambda i,j,k:
                      (j if n else i) in (0,4) or (k==n and (i,j)!=((1,2) if n else (2,1))))
        axis = m.vertices[:,n]
        end = np.isclose(abs(axis),L)
        axis[end] += m.vertices[end,1-n]
        yield role,m
    bolt = cut_stock([-.26,-.14,-.065,.065,.14,.26],[-.26,-.14,.14,.26],
                     [-.44,-.26,.26,.44,.64],lambda i,j,k:
                     not k or (1<=i<=3 and j==1 and (i,k)!=(2,2)))
    for role,m in [('bolt',bolt),('tusk',block(-.065,.065,-.54,.54,.26,.44))]:
        _,v,w = m.vertices.T
        face = np.isclose(w,.44)
        w[face] += d*v[face]
        yield role,m


def roof(a,b,h,pitch,length):
    """Paired slopes; shingle courses butt on the same sloped plane as the rafters."""
    for s in (-1,1):
        def slope(i,j,y,t,z,w):
            m = block(*sorted((s*i,s*j)),y,y+t,z,z+w)
            m.vertices[:,1] += h+(b-abs(m.vertices[:,0]))*pitch
            return m
        for z in range(1-length,length,2):
            yield 'rafter',slope(a,b,-.42,.42,z-.12,.24)
        for i in np.arange(a,b,.5):
            for j in range(-2*length,2*length):
                yield ('tar','slate','tar','blue')[(j*7+int(i*6))%4],slope(i,i+.497,0,.13,j/2,.495)
        for z in (-length-.14,length):
            yield 'ochre',slope(a,b,-.45,.72,z,.14)
    if not a:
        top = h+b*pitch
        yield 'ridge',block(-.24,.24,top,top+.48,-length-.3,length+.3)
        for s in (-1,1):
            for i in range(9):
                z = s*(length+i*.14)
                yield 'ochre',block(-.18,.18,top+i*.26,top+i*.26+.42,z-.24,z+.24)
            yield 'beast',block(-.23,.23,top+2.1,top+2.56,z-.86,z+.86)


def portal(z,s):
    for side in (-1,1):
        x = side*2.5
        yield 'jamb',block(x-.75,x+.75,1,6,z-.31,z+.31)
        for strand in (-1,1):
            for i in range(48):
                t = np.pi*i/12
                p,q = (.51*strand*np.sin(u) for u in (t,t+np.pi/12))
                y = 1+i*.095
                depth = z+s*(.39+.065*strand*np.cos(t))
                m = block(x-.09,x+.09,y,y+.095,depth-.10,depth+.10)
                m.vertices[:,0] += p+(q-p)*(m.vertices[:,1]-y)/.095
                yield 'beast' if strand>0 else 'ochre',m
        yield 'ochre',block(x-.48,x+.48,5.56,5.94,z-.56,z+.56)
        yield 'eye',block(x-.08,x+.08,5.67,5.83,z-.59,z+.59)
    yield 'jamb',block(-1.75,1.75,5.5,6,z-.31,z+.31)


def members():
    joint = list(cross())
    for j in range(-72,72):
        yield 'board',block(-14,14,.76,1,j/2,j/2+.498)
    for s in (-1,1):
        for x,h in [(7,17.58),(14,6.58)]:
            x *= s
            yield 'sill',block(x-.48,x+.48,.44,.76,-36.5,36.5)
            for z in range(-36,37,6):
                yield 'ishi',block(x-.66,x+.66,0,.44,z-.66,z+.66)
                yield 'mast',block(x-.4,x+.4,1,h,z-.4,z+.4)
        for z in range(-33,34,6):
            for role,m in joint:
                m = m.copy()
                u,v,w = m.vertices.copy().T
                m.vertices[:] = np.column_stack((7*s+w,13.5+(u+v)/ROOT,z+(v-u)/ROOT))
                yield role,m
            for i in range(13):
                t = z-2.6+.4*i
                yield 'wall',block(14*s-.14,14*s+.14,1,6.58,t,t+.397)
                yield 'amber',block(7*s-.06,7*s+.06,16.8,17.58,t,t+.397)
            for j in range(4):
                t = z-2+j*1.25
                yield 'seat',block(*sorted((s*1.7,s*6)),1.4,1.57,t,t+.47)
                for x in (2,5.7):
                    yield 'foot',block(s*x-.1,s*x+.1,1,1.4,t,t+.47)
        for y in (9.7,16.56,17.58):
            yield 'tie',block(7*s-.38,7*s+.38,y,y+.24,-36.4,36.4)
        yield from portal(s*36,s)
        for i in range(-28,28):
            x = i*.5
            r = abs(x+.25)
            h = 26-1.2*r if r<7 else 14-r*.5
            yield 'wall',block(x,x+.497,6 if r<3.25 else 1,h,36*s-.14,36*s+.14)
    for z in range(-35,36,2):
        yield 'tie',block(-7,7,17.16,17.58,z-.14,z+.14)
        yield 'king',block(-.16,.16,17.58,25.38,z-.14,z+.14)
        for s in (-1,1):
            m = block(-.18,.18,17.58,23,z-.11,z+.11)
            m.vertices[:,0] += s*(23-m.vertices[:,1])*.96
            yield 'scissor',m
    yield from roof(7,15,6.5,.5,38)
    yield from roof(0,8,16.8,1.2,38)
    # Open bell lantern straddles the ridge on two saddle frames.
    for z in (-5,5):
        yield 'tie',block(-4,4,26.9,27.4,z-.25,z+.25)
        for x in (-4,4):
            yield 'mast',block(x-.29,x+.29,21.6,32.28,z-.29,z+.29)
        for x in (-2,0,2):
            yield 'post',block(x-.13,x+.13,27.4,32.28,z-.13,z+.13)
    for x in (-4,4):
        for y in (27,28,32):
            yield 'tie',block(x-.26,x+.26,y,y+.28,-5,5)
        for z in (-3,-1,1,3):
            yield 'post',block(x-.13,x+.13,28.28,32,z-.13,z+.13)
    yield from roof(0,5,31.5,1.2,6)
    yield 'yoke',block(-4,4,31.7,32, -.25,.25)
    yield 'post',block(-.17,.17,30.6,31.7,-.17,.17)
    for i in range(12):
        radius = .44+.005*i*i
        for j in range(24):
            m = block(radius-.13,radius,30.6-.16*(i+1),30.6-.16*i,-1,1)
            x,_,z = m.vertices.copy().T
            a = (j+.5*z)*np.pi/12
            m.vertices[:,0] = x*np.cos(a)
            m.vertices[:,2] = x*np.sin(a)
            yield 'bronze',m
    yield 'bronze',block(-.38,.38,30.6,30.7,-.38,.38)
    yield 'iron',block(-.09,.09,28.42,30.6,-.09,.09)
    for s in (-1,1):
        for x,y in ((14,6.58),(7,17.58)):
            yield 'plate',block(x*s-.32,x*s+.32,y-.38,y,-38,38)
        for i in range(5):
            z = s*(36.25+i*.5)
            yield 'tread',block(-1.75,1.75,0,1-.2*i,z-.25,z+.25)
        yield 'tie',block(-4,4,32,32.28,s*5-.22,s*5+.22)
