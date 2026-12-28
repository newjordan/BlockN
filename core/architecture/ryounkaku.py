"""Asakusa cloud tower: conjectural all-timber alternative to the brick Ryōunkaku.
Twelve octagonal floors; metres, Y up. Not a historical reconstruction.
"""
from math import pi
import numpy as np
from trimesh.transformations import rotation_matrix
from .kigumi import block
from .nishijin import joined
from .woolhall import cut_stock
from .yumedono import SPLAY as T, sector


def belt(r):
    """Eight mitres. Each butterfly bends at the seam to follow BOTH face tangents."""
    end = r*T
    rail = cut_stock([-end,.48-end,0,end-.48,end],[0,.24,.68],
                     [r-.46,r-.12,r+.12,r+.46],
                     lambda i,j,k: not (i in (0,3) and j and k==1))
    x,_,z = rail.vertices.T
    shoulder = np.isclose(abs(x),end-.48) & (abs(z-r)<.2)
    z[shoulder] += .10*np.sign(z[shoulder]-r)
    x += np.sign(x)*(z-r)*T
    halves = []
    for sign in (-1,1):
        m = block(*sorted((0,.48*sign)),.24,.68,r-.12,r+.12)
        u,_,v = m.vertices.T
        v[u!=0] += .10*np.sign(v[u!=0]-r)
        halves.append(m)
    key = joined(halves,0)
    u,_,v = key.vertices.T
    right = u>0
    u += v*T
    # Reflect the negative tongue about the radial seam for the adjacent seat.
    d = np.array([1.,0.,-T])
    pts = key.vertices[right].copy()
    pts[:,0] = 2*T*pts[:,2]-pts[:,0]
    key.vertices[right] = pts-2*np.outer(pts@d,d)/(d@d)
    for i in range(8):
        rot = rotation_matrix(i*pi/4,[0,1,0])
        yield 'belt',rail.copy().apply_transform(rot)
        yield 'butterfly',key.copy().apply_transform(rot)


def flight(level):
    sign = (-1)**level
    y = level*4.5
    a,b = sorted((0,sign*1.6))
    for i in range(24):
        x = sign*(i*.25-3)
        top = y+(i+1)*.1875
        yield 'tread',block(*sorted((x,x+sign*.25)),top-.16,top,a,b)
    for z in (a+.1,b-.1):
        m = block(-3,3,y-.32,y-.12,z-.09,z+.09)
        m.vertices[:,1] += .75*(3+sign*m.vertices[:,0])
        yield 'stringer',m


def facade(r,y,level,side):
    # Octagonal planking leaves a through stair well; paired columns bear each belt.
    for j in range(round((r-4)*5)):
        a = 4+j*.2
        yield 'board',sector(a,a+.2,y-.18,y)
    if level:
        bearing = r+2 if level in (8,10) else r
        for x in (-1.32,1.32):
            yield 'joist',block(x-.12,x+.12,y-.58,y-.18,-bearing+.46,-3.74)
            yield 'core',block(x-.15,x+.15,y-4.68,y-.58,-4.04,-3.74)
    w = r*T-.52
    for x in (-w,w):
        yield 'post',block(x-.2,x+.2,y,y+3.64,-r-.2,-r+.2)
        yield 'capital',block(x-.31,x+.31,y+3.36,y+3.64,-r-.32,-r+.32)
        for j in range(3):
            yield 'gold',block(x-.22,x+.22,y+3+j*.1,y+3.05+j*.1,-r-.23,-r+.23)
    if level<10 and (side or level):
        for j in range(9):
            h = y+j*.12
            yield 'cedar',sector(r-.08,r+.08,h,h+.119)
        for i in range(4):
            x = (i-2)*w/2
            yield 'glass',block(x,x+w/2,y+1.08,y+3.14,-r-.03,-r+.03)
            for k in range(4):
                u = x+k*w/8
                yield 'sash',block(u-.026,u+.026,y+1.08,y+3.14,-r-.09,-r-.03)
        for j in range(6):
            h = y+1.08+j*.4
            yield 'sash',block(-w,w,h,h+.05,-r-.12,-r-.09)
    else:
        if level:
            for i in range(-10,11):
                x = w*i/11
                yield 'gold',block(x-.035,x+.035,y,y+1,-r-.04,-r+.04)
            yield 'rail',sector(r-.1,r+.1,y+1,y+1.13)
    for i in range(20):
        yield ('gold' if i%2 else 'cedar'),sector(r-.12,r+.13,y+3.14,y+3.36,i/10-1,i/10-.9)
    # Deep apron roofs bridge both upper setbacks.
    inner = r-2 if level in (7,9) else r
    if level==11:
        inner = .4
    outer = r+(2 if level in (7,9,11) else .8)
    if level==11:
        for i in range(-2,3):
            u = i*.38
            spar = sector(inner,outer,-.26,0,u-.036,u+.036)
            spar.vertices[:,1] += y+3.9+.93*(outer+spar.vertices[:,2])
            yield 'rafter',spar
            knee = sector(r-.16,r+.16,y+4.32,y+5.50,u-.036,u+.036)
            top = knee.vertices[:,1]>y+5
            knee.vertices[top,1] += .93*(r+knee.vertices[top,2])
            yield 'strut',knee
    rows = round((outer-inner)*5)
    for j in range(rows):
        a = inner+j*(outer-inner)/rows
        b = inner+(j+1)*(outer-inner)/rows
        for k in range(20):
            tile = sector(a,b,0,.12+.035*(k%2),k/10-1,k/10-.9)
            radius = -tile.vertices[:,2]
            tile.vertices[:,1] += y+4.5+(outer-radius)*(.93 if level==11 else .32)-.6
            yield ('copper' if k%2 else 'jade'),tile


def members():
    yield 'ishi',block(-10,10,-1,-.18,-10,10)
    yield 'board',block(-3,3,-.18,0,-1.6,1.6)
    for level in range(12):
        r = 9 if level<8 else 7 if level<10 else 5
        y = level*4.5
        if level<11:
            yield from flight(level)
        for s in (-1,1):
            yield 'landing',block(*sorted((3*s,4*s)),y-.18,y,-1.6,1.6)
            for z in (-1.6,1.6):
                yield 'mast',block(3.1*s-.1,3.1*s+.1,y,y+4.5,z-.1,z+.1)
        for role,m in belt(r):
            yield role,m.apply_translation((0,y+3.64,0))
        for side in range(8):
            rot = rotation_matrix(side*pi/4,[0,1,0])
            for role,m in facade(r,y,level,side):
                yield role,m.apply_transform(rot)
    yield 'finial',block(-.4,.4,54,62,-.4,.4)
