"""Uwa Sea arena study. Twenty-four folded roof sails around an open king ring.
Metres, Y up; local radial distance is -Z. Not a historical reconstruction.
"""
from math import cos, sin, pi
from .kigumi import block
from .woolhall import cut_stock
from .tana import K, BAYS, panel
import trimesh


def shoe():
    """Mitred segment trapped between spoke shoulders and a vertical draw tusk."""
    ring = cut_stock([-.9,-.24,.24,.9],[17,17.5,18.1,18.6],[-7,-6],
                     lambda i,j,k: i!=1 or j!=1)
    x,y,z = ring.vertices.T
    ends = abs(x)>.8
    x[ends] *= -K*z[ends]/.9
    yield 'ring',ring
    arm = cut_stock([-.36,-.24,-.1,.1,.24,.36],[17.3,17.5,18.1,18.3],
                    [-8,-7,-6,-5.76,-5.4],
                    lambda i,j,k: not k or (0<i<4 and j==1 and not(i==2 and k==2)))
    tusk = block(-.1,.1,17.12,18.48,-6,-5.76)
    for role,m in [('shoe',arm),('tusk',tusk)]:
        x,y,z = m.vertices.T
        edge = z==-5.76
        z[edge] += .14*(y[edge]-17.8)
        yield role,m


def sail(a,b,u,v,h,t):
    m = panel(a,b,u,v,h,t)
    x,y,z = m.vertices.T
    y += .32*(z+6)+.8*(-K*z-abs(x))
    return m


def truss():
    yield from shoe()
    def low(r): return 18.3-.41*(r-8)
    def high(r): return 20+.8*(K*r-.24)-.32*(r-6)-.52
    for role,fn,start,depth in [('tie',low,8,1),('chord',high,6,.48)]:
        m = block(-.24,.24,-depth,0,-29,-start)
        m.vertices[:,1] += fn(-m.vertices[:,2])
        yield role,m
    for j in range(11):
        a = 8+j*2
        m = block(-.18,.18,0,1,-a-.2,-a)
        x,y,z = m.vertices.T
        y[:] = low(-z)*(1-y)+(high(-z)-.48)*y
        yield 'strut',m
        if j<10:
            m = block(-.15,.15,0,1,-a-2,-a-.2)
            x,y,z = m.vertices.T
            q = (-z-a-.2)/1.8
            if j%2:
                q = 1-q
            y[:] = (1-q)*low(-z)+q*(high(-z)-.48)+.24*(y-q)
            yield 'web',m
    yield 'pad',block(-.68,.68,0,.5,-27.68,-26.32)
    yield 'pillar',block(-.42,.42,.5,8.9,-27.42,-26.58)
    m = block(-.86,.86,8.9,9.5,-27.6,-26.4)
    top = m.vertices[:,1]>9
    m.vertices[top,1] = low(-m.vertices[top,2])-1
    yield 'capital',m


def bay(i):
    yield from truss()
    for j in range(48):
        a = 6+.5*j
        for s in (-1,1):
            yield 'batten',sail(a,a+.12,*sorted((0,s)),19.48,.52)
            for k in range(10):
                edges = sorted((s*k/10,s*(k+1)/10))
                yield 'cap' if k==0 else 'kawara',sail(a,a+.5,*edges,20,.16)
    for s in (-1,1):
        yield 'fascia',sail(30,30.16,*sorted((0,s)),19.44,.72)
    yield 'apron',panel(10,29,-1,1,-.28,.28)
    for j in range(18):
        r = 11+.8*j
        h = .36*(j+1)
        yield 'riser',panel(r+.41,r+.53,-1,1,0,h-.14)
        if i%4:
            for k in range(4):
                yield 'board',panel(r+.2*k,r+.2*(k+1),-1,1,h-.14,.14)
        else:
            for k in range(2):
                yield 'tread',panel(r+.4*k,r+.4*(k+1),-1,1,h-.18*(1-k)-.14,.14)
    if i%12:
        for j in range(9):
            yield 'pale',panel(9.8,10,-1+j*2/9,-.84+j*2/9,0,1.55)
        yield 'rail',panel(9.8,10,-1,1,1.55,.18)
    if i%4:
        for j in range(19):
            yield 'screen',panel(28,28.15,-1+j*2/19,-.94+j*2/19,0,8.5)
        for h in (.4,4,8.5):
            yield 'nuki',panel(28.15,28.36,-1,1,h,.26)
    yield 'lintel',panel(28,28.4,-1,1,8.76,.42)


def members():
    yield 'sand',trimesh.creation.cylinder(10/cos(pi/BAYS), segment=[(0,-.28,0),(0,0,0)], sections=BAYS).apply_transform(trimesh.transformations.rotation_matrix(pi/BAYS,[0,1,0]))
    for i in range(BAYS):
        a = i*2*pi/BAYS
        for role,m in bay(i):
            x,z = m.vertices[:,[0,2]].T
            m.vertices[:,0] = x*cos(a)+z*sin(a)
            m.vertices[:,2] = z*cos(a)-x*sin(a)
            yield role,m
