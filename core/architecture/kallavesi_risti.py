"""Risti — imagined Finnish lake pilgrimage church. Four valleys, one open crossing."""
from math import pi, tan, sin, cos
import numpy as np
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


def valley(taper=.15):
    """Pine raker and pierced strut in slope coordinates. Two opposed pairs
    of folding wedges pack the eyes tight to the strut's plumb faces.
    """
    if not 0 < taper < .24:
        raise ValueError('wedge slope')
    x = [3,5.5,5.75,6,7,7.25,7.5,10]
    y = [21.6,21.9,22.5,22.8]
    z = [-.6,-.27,.27,.6]
    def slope(m):
        for p in m.vertices:
            p[1] = 11 if p[1]==17 else p[1]-p[0]
        return m
    yield 'strut',slope(cut_stock([6,7],[17,*y,23.6],z,
                        lambda i,j,k:k!=1 or j in (0,4)))
    yield 'raker',slope(cut_stock(x,y,z[1:3],lambda i,j,k:
                        j!=1 or i not in (1,2,4,5)))
    for i,d in ((1,1),(4,-1)):
        for j in (i,i+1):
            m = cut_stock(x[j:j+2],y[1:3],[-.87,*z,.87],lambda *_:True)
            for p in m.vertices:
                if p[0]==x[i+1]:
                    p[0] += d*taper*p[2]
            yield ('birch','ash')[j-i],slope(m)


def diagonal():
    yield from valley()
    yield 'sole',block(3,10,10.3,11,-.6,.6)
    for a,b in [(3,3.5),(9.5,10)]:
        m = block(a,b,11,21.6,-.27,.27)
        m.vertices[:,1] -= _V*m.vertices[:,0]
        yield 'heel',m
    m = cut_stock([3,10],[23.6,24],[-.5,0,.5],lambda *_:True)
    m.vertices[:,1] -= m.vertices[:,0]+abs(m.vertices[:,2])/2**.5*(m.vertices[:,1]>23.9)
    yield 'valley',m


def window(x,z,y):
    yield 'glass',block(x-1,x+1,y,y+4,z-.05,z+.05)
    for i in range(-2,3):
        yield 'trim',block(x+i*.5-.06,x+i*.5+.06,y,y+4,z-.13,z+.13)
    for j in range(7):
        yield 'trim',block(x-1.1,x+1.1,y+j*2/3-.06,y+j*2/3+.06,z-.13,z+.13)


def arm():
    for r,m in diagonal():
        u,_,v = m.vertices.T.copy()
        m.vertices[:,0] = u-v/2**.5
        m.vertices[:,2] = u+v/2**.5
        yield r,m
    for a in (3,10):
        yield 'ishi',block(a-.84,a+.84,0,.65,a-.84,a+.84)
        yield 'mast',block(a-.53,a+.53,.65,10.3,a-.53,a+.53)
        for h in (1,2,9,9.8):
            yield 'gold',block(a-.59,a+.59,h,h+.17,a-.59,a+.59)
    yield 'tower',block(2.6,3.4,11,26,2.6,3.4)
    yield 'pine',block(9.55,10.45,11,13,9.55,10.45)
    for i in range(40):
        x = -10+i*.5+.5*_U
        yield 'board',solid(np.column_stack((x,.48+.17*_V,abs(x)*(1-_W)+30*_W)))
    for z in range(10,31,4):
        yield 'tie',block(-10.4,10.4,13,13.6,z-.22,z+.22)
        yield 'king',block(-.2,.2,13.6,23.3,z-.2,z+.2)
        for s in (-1,1):
            x = s*10
            if z>10:
                yield 'ishi',block(x-.6,x+.6,0,.65,z-.6,z+.6)
                yield 'pine',block(x-.32,x+.32,.65,13,z-.32,z+.32)
            for k in range(2):
                m = block(-.16,.16,13.6,18,z-.15,z+.15)
                m.vertices[:,0] += s*(k*9+(4.5-k*9)*_V)
                yield 'brace',m
            m = block(min(x,0),max(x,0),23.4,24,z-.19,z+.19)
            m.vertices[:,1] -= abs(m.vertices[:,0])
            yield 'rib',m
    for s in (-1,1):
        for i in range(22):
            for j in range(62):
                # Each course fans from the exact diagonal valley to the verge.
                x = (i+_U)/2
                a = np.maximum(3,x)
                z = a+(31-a)*(j+_W)/62
                m = solid(np.column_stack((x,24-x+.18*_V,z)))
                if s<0:
                    m.apply_scale([-1,1,1])
                yield ('tar','slate','tar','pitch')[(i*13+j*7+j//3)%4],m
        for j in range(5):
            z = 12+4*j
            for r,m in window(z,-s*10,5):
                m.vertices = m.vertices @ np.array([[0,0,1],[0,1,0],[-1,0,0]])
                yield r,m
            for i in range(40):
                y = 1+i*.3
                for a,b in ([(z-2,z-1),(z+1,z+2)] if 4.9<=y<9 else [(z-2,z+2)]):
                    yield 'ochre',block(s*10-.1,s*10+.1,y,y+.29,a,b)
        for j in range(22):
            z = 5+j
            yield 'seat',block(s*5-3.2,s*5+3.2,1.1,1.23,z,z+.54)
            yield 'back',block(s*5-3.2,s*5+3.2,1.2,1.85,z+.48,z+.58)
            for x in (s*5-2.9,s*5+2.9):
                yield 'foot',block(x-.1,x+.1,.65,1.1,z,z+.54)
    for i in range(-40,40):
        x = i/4
        yield 'ochre',block(x,x+.245,5 if abs(x+.125)<2 else .65,23.8-abs(x+.125),29.9,30.1)
    for j in range(-4,5):
        x = j*2.2
        yield 'trim',block(x-.09,x+.09,5,23.7-abs(x),30.1,30.27)
    for h in (5,13,14):
        yield 'trim',block(-10,10,h,h+.25,30.1,30.34)
    for i in range(4):
        yield 'tread',block(-2.4,2.4,0,.65-.16*i,30+i*.4,30.4+i*.4)
    yield 'ridge',block(-.23,.23,24,24.48,3,31.3)
    yield 'drum',block(-3.4,3.4,23.9,26,2.6,3.4)


def lantern():
    f = tan(pi/8)
    for y,h,a,b,n in [(26,4,5.4,3,10),(37,5,4.6,1.8,12),(44,12,2.6,.12,24)]:
        for j in range(n):
            t = (j+1-_W)/n
            r = a+(b-a)*t
            for i in range(18):
                yield ('pitch','tar','slate')[(i+j)%3],solid(np.column_stack((
                    r*f*((i+_U)/9-1),y+h*t+.18*_V,r)))
    for y,r in ((36.5,3),(43.5,1.8)):
        yield 'cap',solid(np.column_stack(((2*_U-1)*f*(.1+r*_W),y+.5*_V,.1+r*_W)))
    for y,h,r in ((26,11,3),(37,7,1.8)):
        yield 'pine',block(-r*f-.14,-r*f+.14,y,y+h,r-.14,r+.14)
        for j in range(7):
            x = r*f*(j-3)/4
            yield 'trim',block(x-.04,x+.04,y,y+h,r-.07,r+.07)
        for k in range(6):
            yield 'gold',block(-r*f,r*f,y+h-1.6+k*.27,y+h-1.46+k*.27,r-.1,r+.1)


def members():
    for count,stream in ((4,arm),(8,lantern)):
        stock = list(stream())
        for j in range(count):
            a = 2*pi*j/count
            c,s = cos(a),sin(a)
            for role,m in stock:
                part = m.copy()
                part.vertices = m.vertices @ np.array([[c,0,s],[0,1,0],[-s,0,c]])
                yield role,part
    yield 'gold',block(-.12,.12,55,59,-.12,.12)
    yield 'gold',block(-1,1,57.6,57.84,-.12,.12)
