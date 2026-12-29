"""Binder — speculative Swiss twin-road gorge bridge. Metres, Y up."""
import numpy as np
from .garan import slope
from .woolhall import block, brace, cut_stock

STATIONS = range(-56,57,4)
SIDES = (-5.6,5.6)


def soffit(x):
    # Piecewise linear; keep every ply and the hanger heads on the same facets.
    a = np.floor(x)
    return 1+29*(1-(a*a+(x-a)*(2*a+1))/3600)


def laminations():
    for z in SIDES:
        for layer in range(12):
            seams = [-60,*range(-59+layer%6,60,6),60]
            for a,b in zip(seams,seams[1:]):
                m = cut_stock(range(a,b+1),[layer*.2,(layer+1)*.2],
                              [z-.6,z+.6],lambda *_: True)
                m.vertices[:,1] += soffit(m.vertices[:,0])
                yield ('fir' if layer%2 else 'heart'),m


def hanger(x,draft=.04):
    """Closed oak forks threaded onto ribs; one cross-sill with two draw tusks."""
    if x not in STATIONS or not 0<=draft<=.08:
        raise ValueError('hanger layout')
    def shape(m):
        u,v,w = m.vertices.T
        bore = np.isclose(abs(u),.12) & (v<2)
        u[bore] += draft*(v[bore]-.3)*np.sign(u[bore])
        head = v>=2
        v[head] += soffit(x+u[head])+.4
        u[:] += x
        return m
    y = [-.3,0,.6,.9,2,2.42]
    for z in SIDES:
        fork = cut_stock([-.5,-.3,-.12,0,.12,.3,.5],y,
                         [z-.94,z-.6,z-.12,z+.12,z+.6,z+.94],
                         lambda i,j,k: not (j==3 and 1<=k<=3 or
                                            j==1 and 1<=i<=4 or
                                            j<3 and i in (2,3) and k==2))
        yield 'fork',shape(fork)
        yield 'tusk',shape(block(-.12,.12,-.42,1.02,z-.12,z+.12))
    yield 'sill',shape(cut_stock([-.3,-.12,.12,.3],[0,.6],
                                [-7,-5.72,-5.48,5.48,5.72,7],
                                lambda i,j,k: not (i==1 and k in (1,3))))


def passage():
    for x in range(-60,61,4):
        if x in STATIONS:
            yield from hanger(x)
        else:
            yield 'sill',block(x-.3,x+.3,0,.6,-7,7)
        for s in (-1,1):
            z = s*3.32
            yield 'mast',block(x-.22,x+.22,1.16,5.4,z-.22,z+.22)
            yield 'mast',block(x-.22,x+.22,6.56,10.8,z-.22,z+.22)
            for y in (1.16,6.56):
                for direction in (-1,1):
                    if abs(x+direction)<60:
                        yield 'brace',brace(x,y+2.74,z,direction*1.46,1.5)
        for y in (5.4,10.8):
            yield 'tie',block(x-.27,x+.27,y,y+.6,-4.18,4.18)
        for s in (-1,1):
            a,b = sorted((s*.15,s*3.68))
            yield slope('barge',x-.16,x+.16,a,b,lambda u,w:14.0488-.72*np.abs(w),.26)
            for i in range(1,7):
                z = s*.5*i
                yield 'strut',block(x-.08,x+.08,11.4,14.0488-.72*(abs(z)+.08),z-.08,z+.08)
        yield 'king',block(x-.15,x+.15,11.4,14.54,-.15,.15)
    for y in (.6,6):
        for x in range(-60,60,4):
            for i in range(-5,6):
                yield 'joist',block(x,x+4,y,y+.4,.72*i-.13,.72*i+.13)
            for s in (-1,1):
                z = s*3.32
                yield 'rail',block(x+.22,x+3.78,y+1.73,y+1.9,z-.12,z+.12)
                for i in range(15):
                    a = x+.32+.24*i
                    yield 'pale',block(a-.056,a+.056,y+.56,y+1.73,z-.06,z+.06)
        for i in range(600):
            x = -60+i*.2
            yield 'board',block(x,x+.2,y+.4,y+.56,-4,4)
    for s in (-1,1):
        for i in range(8):
            z = s*(.12+i*.56)
            yield 'purlin',block(-61,61,14.3088-.72*abs(z),14.54-.72*(abs(z)+.12),z-.12,z+.12)
        for i in range(305):
            x = -61+i*.4
            def pitch(u,w):
                return 14.54-.72*np.abs(w)
            a,b = sorted((0,s*4.56))
            yield slope('rafter',x,x+.12,a,b,pitch,.18)
            for j in range(38):
                a,b = sorted((s*j*.12,s*(j+1)*.12))
                yield slope('kawara',x,x+.4,a,b,lambda u,w:pitch(u,w)+.18,.085)
    yield 'ridge',block(-61,61,14.805,15.15,-.2,.2)


def members():
    yield from laminations()
    yield from passage()
    for x in range(-36,37,4):
        if x < 36:
            for s in (-1,1):
                wind = block(-.13,.13,0,.28,-5.6,5.6)
                u,v,w = wind.vertices.T
                u[:] += x+2+s*w*1.7/5.6
                v[:] += soffit(x)+(soffit(x+4)-soffit(x))*(u-x)/4+3.18+(.28 if s>0 else 0)
                yield 'wind',wind
        yield slope('cross',x-.5,x,-6.54,6.54,lambda u,w:soffit(u)+2.82,.36)
        yield slope('cross',x,x+.5,-6.54,6.54,lambda u,w:soffit(u)+2.82,.36)
    for s in (-1,1):
        for i in range(24):
            for j in range(10):
                a,b = sorted((s*(59.6-.14*i),s*68))
                yield 'ishi',block(a,b,-i-1,-i,-8+1.6*j,-6.4+1.6*j)
        for z in SIDES:
            a,b = sorted((s*59,s*60))
            shoe = block(a,b,0,1,z-.6,z+.6)
            shoe.vertices[:,1] *= soffit(shoe.vertices[:,0])
            yield 'shoe',shoe
