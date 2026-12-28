"""Irrawaddy procession study, not a vessel reconstruction. Y up, metres."""
from math import pi
import numpy as np
import trimesh
from .kigumi import block, solid, sori, _U, _V, _W
from .woolhall import cut_stock, brace


def scarf():
    """Long half lap with two divergent square drifts. Origin at lap centre."""
    grid = [-6.5,-1,-.6,-.4,.4,.6,1,2.9]
    for name,inside in [('inboard',True),('boom',False)]:
        m = cut_stock(grid,[-.32,0,.32],[-.3,-.1,.1,.3],
                      lambda i,j,k: (i==0 or (i<6 and j==0))==inside
                      and not (k==1 and i in (2,4)))
        x,y,_ = m.vertices.T
        mask = np.isin(x,grid[2:6])
        x[mask] += np.sign(x[mask])*y[mask]*.28
        yield name,m
    for s in (-1,1):
        pin = block(.5*s-.1,.5*s+.1,-.5,.5,-.1,.1)
        pin.vertices[:,0] += s*.28*pin.vertices[:,1]
        yield 'drift',pin


def hull(cx):
    # Common station lines for the floor, flared strakes and sheer rail.
    for i in range(76):
        z = (i+_W)*.5-19
        t = np.maximum(0,(abs(z)-10)/9)
        w = 1-.91*t*t
        h = 4*t**3
        yield 'bottom',solid(np.column_stack((cx+(_U-.5)*2*w,h+.2*_V,z)))
        for s in (-1,1):
            for j in range(11):
                v = (j+_V)/11
                x = cx+s*w*(1+.86*v)+(.16*_U-.08)*w
                yield 'gilt' if j in (3,10) else 'strake',solid(np.column_stack((x,h+.2+2*v,z)))
            if i%2==0:
                yield 'rib',solid(np.column_stack((cx+s*w*(.84+.86*_V)+.14*(_U-.5),
                                                  h+.2+2*_V,z-.34*_W)))
    for s in (-1,1):
        for j in range(16):
            v = (j+_V)/16
            yield 'gilt',solid(np.column_stack((cx+(_U-.5)*(.8-.68*v),
                           4+6*v,s*(19+4*v-2*v**3)+(_W-.5)*.62)))


def palace(n):
    for x in (-4,4):
        for z in range(-8,9,4):
            yield 'pillar',block(x-.24,x+.24,3,8,z-.24,z+.24)
            for s in (-1,1):
                yield 'brace',brace(x,6.1,z,1.45*s,1.9)
            for y in (3,3.5,7.34,7.8):
                yield 'gilt',block(x-.29,x+.29,y,y+.16,z-.29,z+.29)
        yield 'plate',block(x-.25,x+.25,8,8.4,-9,9)
    for z in range(-8,9,2):
        yield 'tie',block(-5,5,8.4,8.8,z-.18,z+.18)
    for s in (-1,1):
        yield "plate",block(4.6*s-.25,4.6*s+.25,8.8,9.92,-9,9)
    for level in range(n):
        y = 8.8+level*2.55
        a = 6-level*4.5/(n-1)
        b = a+(4.5 if not level else 0)
        run = a-.25 if level==n-1 else 1.65
        yield from sori(a,b,run,1.72,y,8)
        for turn in range(4):
            r,d = (a,b) if turn%2==0 else (b,a)
            rot = trimesh.transformations.rotation_matrix(turn*pi/2,[0,1,0])
            count = round(6*r)
            for i in range(count):
                u = (2*i+1)/count-1
                h = .42+.31*(i%2)+1.65*abs(u)**12
                blade = solid(np.column_stack((u*r+(_U-.5)*(.29-.26*_V),
                              y-.16+h*_V,-d-.1+.1*_W-.24*_V)))
                yield 'gilt',blade.apply_transform(rot)
            if level<n-1:
                for i in range(count):
                    x = ((2*i+1)/count-1)*(r-run)
                    yield 'screen',block(x-.06,x+.06,y+1.72,y+2.35,run-d,run-d+.14).apply_transform(rot)
                yield 'plate',block(run-r,r-run,y+2.35,y+2.55,run-d,run-d+.18).apply_transform(rot)
        if level<n-1:
            for x in np.linspace(run-a+.15,a-run-.15,7):
                yield 'transfer',block(x-.1,x+.1,y+2.15,y+2.55,run-b,b-run)
    yield 'spire',block(-.24,.24,y,y+6,-.24,.24)
    for i in range(11):
        r = 1-.08*i
        yield 'gilt',block(-r,r,y+1.9+.35*i,y+2.02+.35*i,-r,r)


def barge(n):
    for s in (-1,1):
        yield from hull(4*s)
        yield 'float',block(9*s-.45,9*s+.45,.65,2.2,-11,11)
        rot = trimesh.transformations.rotation_matrix(pi if s<0 else 0,[0,1,0])
        for z in range(-10,11,2):
            for role,m in scarf():
                yield role,m.apply_transform(rot).apply_translation([6.5*s,2.52,z])
        for j in range(80):
            z = j/4-10
            yield 'rail',block(5.31*s-.05,5.31*s+.05,3,4,z,z+.08)
        yield 'gilt',block(5.31*s-.09,5.31*s+.09,4,4.14,-10,10)
    for i in range(44):
        yield 'board',block(i/4-5.5,i/4-5.25,2.84,3,-10.3,10.3)
    yield from palace(n)


def members():
    yield from barge(7)
    escort = list(barge(5))
    for s in (-1,1):
        for role,m in escort:
            yield role,m.copy().apply_translation([23*s,0,-15])
