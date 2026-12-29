"""Baltic crane palace, imagined Motława skyline. Oak stock, Y up, metres."""
from math import cos, sin, sqrt
import numpy as np
from trimesh.transformations import rotation_matrix
from .bonsho import rod
from .kigumi import block
from .woolhall import cut_stock, brace


def bored(xs, ys, zs, keep):
    """Ream the square pilot to an octagon, retaining the middle of each flat."""
    m = cut_stock(xs,ys,zs,lambda i,j,k: keep(i,j,k) and not
                  (ys[j]>=3.75 and ys[j+1]<=4.25 and zs[k]>=-.25 and zs[k+1]<=.25))
    v = m.vertices
    corners = (abs(v[:,1]-4)==.25)&(abs(v[:,2])==.25)
    v[corners,1:] = [4,0]+(v[corners,1:]-[4,0])/sqrt(2)
    return m


def hoist(angle=0, draw=0):
    """A continuous cleft post; rising cross-key extracts to port (-X)."""
    if not 0<=angle<=.19 or not 0<=draw<=2:
        raise ValueError('out of stroke')
    ys = [3.75,4,4.25]
    zs = [-.25,0,.25]
    post = bored([-.8,-.32,.32,.8],[0,.8,1.12,3,*ys,4.8],[-.72,*zs,.72],
                 lambda i,j,k: not (j==1 and k in (1,2) or j>=3 and i==1))
    key = block(-1.1,1.1,.8,1.12,-.25,.25)
    for m in (post,key):
        v = m.vertices
        top = v[:,1]==1.12
        v[top,1] -= .12*v[top,0]
    yield 'king',post
    yield 'key',key.apply_translation([-draw,0,0])
    yield 'sill',cut_stock([-2.7,-.8,.8,2.7],[0,.8],[-1.1,-.72,.72,1.1],
                           lambda i,j,k: i!=1 or k!=1)
    yield 'pivot',rod((-1,4,0),(1,4,0),.23)
    beam = bored([-.31,.31],[3.55,*ys,4.45],[-3.8,*zs,12],lambda *p: True)
    turn = rotation_matrix(-angle,[1,0,0],[0,4,0])
    yield 'jib',beam.apply_transform(turn)
    yield 'ballast',block(-.82,.82,2.45,3.55,-3.8,-2).apply_transform(turn)
    z = 11.6*cos(angle)+.45*sin(angle)
    y = 4+11.6*sin(angle)-.45*cos(angle)
    yield 'hawser',rod((0,y,z),(0,y-3,z),.065)
    yield 'cargo',block(-.75,.75,y-4,y-3,z-.75,z+.75)


def tower(rank):
    levels = 4+rank
    h = levels*8
    for j in range(levels):
        y = j*8
        for i in range(-20,20):
            yield 'board',block(i*.5,i*.5+.497,y-.3,y,-10,8.51)
        for x in (-6,0,6):
            for role,m in hoist(.04+.025*j):
                yield role,m.apply_translation([x,y,4])
        for x in range(-10,11,5):
            for z in (-10,-6,-2,2,6):
                if z in (2,6) and abs(x)<10:
                    continue
                yield 'mast',block(x-.26,x+.26,y,y+7.25,z-.26,z+.26)
                if not j:
                    yield 'ishi',block(x-.6,x+.6,-1,-.3,z-.6,z+.6)
            yield 'summer',block(x-.3,x+.3,y+7.25,y+7.7,-10.4,6.4)
        for s in (-1,1):
            x = s*10
            for z in (-10,-6,-2,2):
                for k in range(16):
                    a = z+.26+k*.2175
                    yield 'glass' if j%2 else 'plaster',block(x-.06,x+.06,y,y+7.25,a,a+.215)
                for d in (-1,1):
                    b = brace(z+2-d*1.62,y,x+s*(.2+d*.125),d*3.24,7.25)
                    b.vertices[:,[0,2]] = b.vertices[:,[2,0]]
                    b.invert()
                    yield 'cross',b
            yield 'oriel',block(x-.3,x+.3,y+7.25,y+7.7,6.4,9)
            b = brace(6.26,y+3.25,x,2.5,4)
            b.vertices[:,[0,2]] = b.vertices[:,[2,0]]
            b.invert()
            yield 'knee',b
        for z in (-10.5,8.7):
            yield 'belt',block(-10.4,10.4,y+7.7,y+8,z-.19,z+.19)
        for i in range(-40,40):
            yield 'shutter',block(i*.25,i*.25+.245,y,y+7.7,-10.3,-10.26)
    yield 'deck',block(-10.4,10.4,h-.3,h,-10,8.51)
    for s in (-1,1):
        for j in range(28):
            w = 9.7*(1-j/28)
            yield 'gable',block(-w,w,h+j*.5,h+j*.5+.495,s*9-1.36,s*9-1.14)
        for i in range(41):
            z = -11+i*.5
            b = brace(9.71*s,h,z,-9.71*s,13.594)
            yield 'rafter',b
        for j in range(32):
            for i in range(64):
                a = s*(11-j*11/32)
                z = -11.5+i*.328125
                tile = block(-.171,.171,0,14*11/320,z,z+.326)
                tile.vertices[:,0] += a-s*tile.vertices[:,1]/1.4
                yield 'tile',tile.apply_translation([0,h+(10-abs(a))*1.4,0])
    yield 'ridge',block(-.27,.27,h+13.594,h+14.42,-11.5,9.5)
    for z in (-10,8):
        yield 'spire',rod((0,h+14.42,z),(0,h+18,z),.11)
        yield 'vane',block(0,2,h+16.6,h+17.6,z-.05,z+.05)


def members():
    for i in range(-2,3):
        rank = 2-abs(i)
        for role,m in tower(rank):
            yield role,m.apply_translation([i*25,0,rank*4])
