"""Funie — imagined Maramureș processional hill, oak spire cages. Metres Y up."""
from math import cos, sin, pi, tan
import numpy as np
from .woolhall import cut_stock, block, brace

T = tan(pi/8)
R = 5/cos(pi/8)


def splice(draft=.06):
    """Fork scarf; opposing drifts driven through both cheeks and the tongue."""
    if not .01 <= draft <= .1:
        raise ValueError('drift slope')
    ys = [0,6,6.4,6.6,7.4,7.6,8,15]
    for upper in (False,True):
        def keep(i,j,k):
            tongue = j==6 or (j>0 and i==1)
            return tongue==upper and not (k==1 and j in (2,4))
        m = cut_stock([-.4,-.17,.17,.4],ys,[-.4,-.11,.11,.4],keep)
        x,y,z = m.vertices.T
        for s in (-1,1):
            edge = np.isclose(y,7+s*.5+.1)
            y[edge] += s*draft*x[edge]
        yield ('fork','tongue')[upper],m
    for s in (-1,1):
        a = 7+s*.5
        m = block(-.66,.66,a-.1,a+.1,-.11,.11)
        x,y,z = m.vertices.T
        edge = y>a
        y[edge] += s*draft*x[edge]
        yield 'drift',m


def turn(parts,a):
    for role,m in parts:
        x,y,z = m.vertices.T.copy()
        m.vertices = np.column_stack((x*cos(a)-z*sin(a),y,x*sin(a)+z*cos(a)))
        yield role,m


def panel(a,b,y,h,lo,hi,depth):
    """One radial slice, normalized width parameters -1..1."""
    m = block(a,b,y,y+h,-depth,0)
    x,v,z = m.vertices.T
    z -= lo+(hi-lo)*(v-y)/h
    x *= -z*T
    return m


def face():
    for y in (0,5,10):
        yield 'belt',panel(-1,1,y,.36,4,4,.66)
        for s in (-1,1):
            yield 'strut',brace(s*1.54,y+.36,-4.28,-s*(.75 if not y else 1.43),4.64)
    for j in range(18):
        for s in (-1,1):
            a,b = sorted((s*(.23 if j<8 else 0),s*.8))
            yield 'log',panel(a,b,.5*j,.5,4.66,4.66,.32)
    for j in range(-6,7):
        x = j*.24
        yield 'rail',block(x-.066,x+.066,10.36,11.56,-4.96,-4.8)
    yield 'hand',panel(-.8,.8,11.56,.18,4.75,4.75,.27)
    yield 'deck',panel(-1,1,15,.4,.01,.01,5.94)
    for base,low,high,rise,n in [(8.95,6.6,5.48,1,4),(15.4,7,3,5,14),(20.4,3.55,.11,15,30)]:
        for j in range(n):
            u,v = j/n,(j+1)/n
            a,b = [high+(low-high)*(1-t)**1.25 for t in (u,v)]
            count = max(1,round(2*a))
            for k in range(count):
                yield ('slate','silver','smoke')[(j*7+k*k+k//2)%3],panel(
                    2*k/count-1,2*(k+1)/count-1,base+rise*u,rise/n,a,b,.13)
            for s in (-1,1):
                yield 'rib',panel(*sorted((s*.65,s*.75)),base+rise*u,rise/n,a-.09,b-.09,.09)
    yield 'crown',panel(-1,1,20.18,.22,2.56,2.56,1.04)
    yield 'eave',panel(-1,1,9.75,.20,4.65,4.65,.85)
    yield 'eave',panel(-1,1,15.4,.3,5.5,5.5,1.5)


def tower():
    for i in range(8):
        yield from turn(((r,m.apply_translation([0,0,-R])) for r,m in splice()),i*pi/4)
        yield from turn(face(),(i+.5)*pi/4)
    yield "spire",block(-.11,.11,15.4,35.4,-.11,.11)
    for i in range(4):
        yield from turn([("tie",block(-.12,.12,19.38+.2*i,19.58+.2*i,-2.99,2.99))],i*pi/4)
    yield 'gold',block(-.09,.09,35.4,38,-.09,.09)
    yield 'gold',block(-.88,.88,37,37.16,-.08,.08)


def portal():
    for x in (-6,-3,3,6):
        yield 'oak',block(x-.44,x+.44,0,6,-.44,.44)
        for i in range(3):
            m = cut_stock([-.105,.105],np.linspace(.2,5.8,97),[-.105,.105],lambda *_:True)
            u,y,v = m.vertices.T
            a = 2*pi*(i/3+y/1.4)
            u += x+.17*np.sin(a)
            v += -.68+.17*np.cos(a)
            yield ('hand','gold','log')[i],m
        for y in (0,5.8):
            yield 'hand',block(x-.46,x+.46,y,y+.2,-1,-.44)
    yield 'hand',block(-7,7,6,6.6,-.55,.55)
    for s in (-1,1):
        for i in range(44):
            m = block(i*.34-7.48,i*.34-7.14,6.6,6.76,*sorted((0,s*1.8)))
            m.vertices[:,1] += 2-abs(m.vertices[:,2])*2/1.8
            yield 'silver',m


def members():
    for j in range(3):
        y,z = j*4,j*24
        yield 'hill',block(-29,29,-2,y,z-8,z+16)
        for x in ((-19,19) if j<2 else (-19,0,19)):
            scale = 1.35 if not x else .74+.1*j
            for role,m in tower():
                yield role,m.apply_scale(scale).apply_translation([x,y,z+3])
        if j<2:
            for k in range(20):
                yield 'tread',block(-4,4,y,y+.2*(k+1),z+8+.4*k,z+8.4+.4*k)
            for role,m in portal():
                yield role,m.apply_translation([0,y,z])
        for s in (-1,1):
            for k in range(12):
                a = z-8+2*k
                for x in (26.3,28.6):
                    yield 'oak',block(s*x-.14,s*x+.14,y,y+3.4,a,a+.28)
                yield 'oak',block(*sorted((s*26.18,s*28.72)),y+3.4,y+3.58,a,a+.28)
                yield 'oak',block(s*27.45-.09,s*27.45+.09,y+3.58,y+4.6,a,a+.28)
                for i in range(6):
                    yield 'board',block(*sorted((26.2*s,28.7*s)),y,y+.15,a+i/3,a+(i+1)/3)
                for t in (-1,1):
                    for i in range(8):
                        for l in range(4):
                            m = block(*sorted((s*27.45+t*i*.2,s*27.45+t*(i+1)*.2)),y+3,y+3.15,a+l*.5,a+(l+1)*.5)
                            m.vertices[:,1] += 1.6-abs(m.vertices[:,0]-s*27.45)
                            yield ('smoke','silver')[(i+l)%2],m
