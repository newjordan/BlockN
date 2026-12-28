"""Ambositra-inspired highland court; speculative three-ray veranda locks. Y up, m."""
from math import pi
from trimesh.transformations import rotation_matrix
from .woolhall import cut_stock
from .kigumi import block
from .hida import timber
from .garan import slope


def fan():
    # Cut in radial distance, elevation and slope. Pull the transverse bar
    # toward +Z: its upper face rises toward the thick driving end.
    x = [.42,.8,1.12,1.36,1.7,3.05]
    y = [-.88,-.63,-.45,-.2,0]
    z = [-.49,-.39,-.25,-.07,.07,.25,.39,.49]
    def form(m):
        v = m.vertices
        v[:,2] *= v[:,0]
        v[v[:,1]==y[3],1] += .065*v[v[:,1]==y[3],2]
        return m
    yield 'socket',form(cut_stock(x[:-1],y,z,lambda i,j,k:
        i==0 or (j==0 or k%2==0) and not (i==2 and j==2)))
    for k in (1,3,5):
        yield 'ray',form(cut_stock(x[1:],y[1:],z[k:k+2],lambda i,j,k:(i,j)!=(1,1)))
    # A continuous cross-bore traverses all three rays and four cheeks.
    key = block(1.12,1.36,-.45,-.2,-1,1)
    v = key.vertices
    v[v[:,1]==-.2,1] += .065*v[v[:,1]==-.2,2]
    yield 'drift',key


def front(entry):
    for x in range(-6,7,3):
        if x:
            yield "post",block(x-.19,x+.19,0,4.8,5.81,6.19)
        yield 'joist',block(x-.13,x+.13,4.3,4.8,5.8,9)
        if x:
            yield "pillar",block(x-.11,x+.11,0,4.3,8.59,8.81)
        for s in (-1,1):
            yield 'brace',timber((x,3.25,8.7),(x+s,4.31,8.7),.078)
    for x in range(-5,6):
        if x==0:
            continue
        yield 'panel',block(x-.5,x+.5,0,1,5.91,6.09)
        yield 'panel',block(x-.5,x+.5,3.1,4.4,5.91,6.09)
        for i in range(5):
            u = x-.4+i*.2
            yield 'screen',block(u-.04,u+.04,1,3.1,5.96,6.04)
    yield 'lintel',block(-6,6,4.4,4.8,5.84,6.16)
    yield 'rim',block(-9,9,4.08,4.32,8.58,8.82)
    for y in (.18,1.36):
        for a,b in ([(-9,-1.2),(1.2,9)] if entry else [(-9,9)]):
            yield "rail",block(a,b,y,y+.14,8.6,8.8)
    for i in range(30):
        x = -8.7+i*.6
        if entry and abs(x)<1.2:
            continue
        for s in (-1,1):
            for a,b in [(.32,.84),(.84,1.36)]:
                u,w = (0,.29*s) if a<.8 else (.29*s,0)
                yield 'lozenge',timber((x+u,a,8.7),(x+w,b,8.7),.045)
        yield 'boss',block(x-.07,x+.07,.7,.98,8.63,8.82)
    for role,m in fan():
        yield role,m.apply_transform(rotation_matrix(-pi/4,[0,1,0])).apply_translation([6,4.8,6])
    yield 'corbel',block(6,7.36,3.61,3.92,6,7.36)
    yield 'brace',timber((6,2.25,6),(7.15,3.65,7.15),.17)


def tower(n):
    yield 'plinth',block(-10,10,-1,0,-10,10)
    for j in range(n+1):
        h = j*5
        for i in range(60):
            x = -9+i*.3
            for a,b in ([(-9,-4),(4,9)] if j and 30<=i<36 else [(-9,9)]):
                yield 'board',block(x,x+.3,h,h+.2,a,b)
        if j==n:
            break
        for q in range(4):
            for role,m in front(j==0 and q==0):
                if role=='post' and m.bounds[0,0]>5:
                    continue
                yield role,m.apply_transform(rotation_matrix(q*pi/2,[0,1,0])).apply_translation([0,h+.2,0])
        for x in (-4,4):
            for z in (-4,0,4):
                yield 'mast',block(x-.24,x+.24,h+.2,h+4.8,z-.24,z+.24)
            yield 'tie',block(x-.21,x+.21,h+4.48,h+5,-8.7,8.7)
        for z in (-4.25,4.25):
            yield 'tie',block(-8.7,8.7,h+4.5,h+5,z-.18,z+.18)
        for x in (.1,1.7):
            yield 'string',timber((x,h+.2,-4),(x,h+5,4),.09)
        for i in range(25):
            yield 'tread',block(0,1.8,h+.27+i*.2,h+.4+i*.2,-4+i*.32,-3.68+i*.32)
    def pitch(x,z):
        return h+14.2-1.5*abs(x)
    for s in (-1,1):
        for i in range(48):
            x = i*.2 if s>0 else -(i+1)*.2
            for k in range(58):
                z = -10.15+k*.35
                yield slope('shingle' if (i+2*k)%5 else 'ochre',x,x+.2,z,z+.35,pitch,.14)
            if i<45:
                yield 'gable',block(x,x+.2,h+.2,float(pitch(x+.1,0)),8.86,9)
                yield 'gable',block(x,x+.2,h+.2,float(pitch(x+.1,0)),-9,-8.86)
        for z in range(-10,11):
            yield 'rafter',timber((0,h+14,z),(9.6*s,h-.4,z),.11)
            if not z%3:
                yield 'truss',timber((0,h+.2,z),(s*4.6,h+7.1,z),.14)
        for z in (-10,10):
            yield 'horn',timber((9.6*s,h-.2,z),(-2*s,h+17.2,z),.17)
    yield 'ridge',block(-.21,.21,h+14,h+14.6,-10.4,10.4)


def members():
    for x,y,z,n in [(-23,1,6,3),(0,7,0,5),(23,4,3,4)]:
        yield 'terrace',block(x-11,x+11,-1,y-1,z-11,z+11)
        for role,m in tower(n):
            yield role,m.apply_translation([x,y,z])
        for i in range(y*5+1):
            yield 'step',block(x-2,x+2,-1,y+.2-i*.2,z+10+i*.32,z+10.32+i*.32)
