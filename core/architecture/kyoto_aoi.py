"""Aoi procession court — speculative Kyoto gissha galleries, Y up in metres."""
import numpy as np
import trimesh
from .kigumi import block, sori, mitesaki
from .woolhall import cut_stock, brace

PITCH = np.pi/6
T = np.tan(PITCH/2)


def sector(draw=0):
    """One twelfth of a wheel. Axial draw key pierces both cheeks and tongue."""
    if draw < 0:
        raise ValueError('key seated')
    xs = [-1,-.092,-.04,.04,.092,1]
    ys = [.24,.42,.52,.60,.72]
    zs = [-.32,-.11,.11,.32]
    hub = cut_stock(xs,ys,zs,lambda i,j,k: not (j==2 and i==2 or
                                               j>0 and k==1 and 1<=i<=3))
    x,y,_ = hub.vertices.T
    edge = abs(x)==1
    x[edge] *= T*y[edge]
    spoke = cut_stock(xs[1:-1],ys[1:]+[1.78],zs[1:-1],lambda i,j,k: i!=1 or j!=1)
    key = block(-.04,.04,.52,.60,-.42,.42)
    for m in (hub,spoke,key):
        _,y,z = m.vertices.T
        y[y==.60] += .08*z[y==.60]
    yield 'hub',hub
    yield 'spoke',spoke
    yield 'key',key.apply_translation([0,0,draw])
    rim = block(-T,T,1.78,2,-.17,.17)
    rim.vertices[:,0] *= rim.vertices[:,1]
    yield 'rim',rim


def sleeve():
    """Split bearing: 32-flat clearance bore inside a square bolster."""
    for s in (-1,1):
        m = cut_stock(range(17),[.25,.46],[-.38,.38],lambda *_: True)
        a,r,_ = m.vertices.T.copy()
        c,b = np.cos(a*np.pi/16),np.sin(a*np.pi/16)
        radius = np.where(r==.25,r,r/np.maximum(abs(c),abs(b)))
        m.vertices[:,0] = -s*c*radius
        m.vertices[:,1] = s*b*radius
        yield 'cap' if s>0 else 'bed',m


def running_gear(angle=0):
    shaft = trimesh.creation.cylinder(.24/np.cos(PITCH/2),5.4,sections=12)
    shaft.apply_transform(trimesh.transformations.rotation_matrix(angle+PITCH/2,[0,0,1]))
    yield 'axle',shaft
    parts = list(sector())
    for s in (-1,1):
        for role,m in sleeve():
            yield role,m.apply_translation([0,0,s*1.45])
        for i in range(12):
            turn = trimesh.transformations.rotation_matrix(angle+i*PITCH,[0,0,1])
            for role,m in parts:
                yield role,m.copy().apply_transform(turn).apply_translation([0,0,s*2.3])


def cart():
    for role,m in running_gear():
        yield role,m.apply_translation([0,2,0])
    for s in (-1,1):
        z = s*1.45
        yield 'shaft',block(-3,7,2.46,2.7,z-.18,z+.18)
        yield 'paper',block(-2.15,2.15,2.94,5,z-.05,z+.05)
        for i in range(-10,11):
            x = i*.2
            yield 'verm',block(x-.04,x+.04,2.94,5,1.56*s-.06,1.56*s+.06)
        for t in (-1,1):
            x = t*2.25
            yield 'verm',block(x-.1,x+.1,2.94,5,z-.12,z+.12)
            yield 'gold',block(x-.09,x+.09,2.94,5,s*.85-.05,s*.85+.05)
    yield 'gold',block(-2.6,2.6,2.7,2.94,-1.72,1.72)
    yield 'ridge',block(-2.55,2.55,5,5.34,-1.8,1.8)
    yield from sori(2.85,2,1.92,1,5.24,3)
    yield 'gold',block(-1,1,6.24,6.5,-.12,.12)


def gallery(bays,height):
    a = 6*bays
    for j in range(-a,a):
        yield 'board',block(j,j+.99,.7,1,-6,6)
    for x in range(-a,a+1,6):
        yield 'nuki',block(x-.32,x+.32,0,.7,-6,6)
        yield 'tie',block(x-.28,x+.28,height-2.5,height-1.8,-5.5,5.5)
        if abs(x)<=a-6:
            yield 'king',block(x-.24,x+.24,height-1.8,height+6,-.24,.24)
            for side in (-1,1):
                strut = brace(0,height-1.8,0,side*4,3.75)
                strut.vertices[:] = strut.vertices[:,[2,1,0]]*[-1,1,1]
                yield 'knee',strut.apply_translation([x,0,0])
        for s in (-1,1):
            z = s*5
            yield 'ishi',block(x-.62,x+.62,1,1.48,z-.62,z+.62)
            yield 'mast',block(x-.35,x+.35,1.48,height-2.5,z-.35,z+.35)
            yield from mitesaki(x,height-1.8,z,s)
            if x<a:
                for t in (-1,1):
                    yield 'knee',brace(x+3-3*t,height-5,z,t*2,2.5)
                for j in range(9):
                    u = x+1+j*.5
                    yield 'lantern',block(u-.17,u+.17,height-3.6,height-2.5,z-.16,z+.16)
    for s in (-1,1):
        yield 'verm',block(-a-.4,a+.4,height-2.5,height-1.8,s*5.45-.18,s*5.45+.18)
        yield 'sill',block(-a-.6,a+.6,height,height+.94,s*6.2-.2,s*6.2+.2)
        for j in range(5):
            yield 'tread',block(s*(a-3)-1,s*(a-3)+1,0,1-.2*j,6+.4*j,6.4+.4*j)
    for x in range(-a+6,a,12):
        for role,m in cart():
            yield role,m.apply_translation([x,1,0])
    yield from sori(a+3,8,7.8,6,height,7)
    yield 'ridge',block(-a+4.6,a-4.6,height+6,height+6.6,-.32,.32)
    for s in (-1,1):
        for j in range(6):
            u = s*(a-5+j*.32)
            yield 'gold',block(u-.23,u+.23,height+6.6+.23*j,height+6.83+.23*j,-.22,.22)


def members():
    for i in range(-3,4):
        for role,m in gallery(9-2*abs(i),22-3*abs(i)):
            yield role,m.apply_translation([0,0,19*i])
