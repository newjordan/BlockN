"""Osaka Sensu — conjectural river theatre with folding sunrise scenery. Y up."""
import numpy as np
import trimesh
from .kigumi import block
from .gion_ogi import box_gallery
from .mino import sleeve
from .woolhall import cut_stock

STAGES = (-32,0,32)
HEIGHT = 2.6


def root():
    # Hinoki eye, square outside. A blind socket and flush transverse key
    # keep the rib replaceable without withdrawing the common axle.
    yield 'eye',sleeve(.2,.304,.6,False,True).apply_transform(
        [[0,1,0,0],[0,0,1,0],[1,0,0,0],[0,0,0,1]])
    xs = [-.32,-.1,.1,.32]
    ys = [.6,.74,.92,1.02,1.2]
    zs = [-.1,-.04,.04,.1]
    yield 'socket',cut_stock(xs,ys,zs,lambda i,j,k:not (i==1 and j or j==2 and k==1))
    yield 'rib',cut_stock([-.16,-.1,.1,.16],ys[1:]+[15],zs,
                         lambda i,j,k:j==3 or i==1 and not(j==1 and k==1))
    yield 'key',cut_stock(xs,ys[2:4],zs[1:3],lambda *p:True)


def leaf(i):
    yield from root()
    for j in range(22):
        a = 4+j*.5
        for s in (-1,1):
            m = block(*sorted((s*.16,s)),a,a+.5,-.084,-.024)
            x,y,z = m.vertices.T
            x[abs(x)>.5] = s*y[abs(x)>.5]*np.tan(np.radians(5))
            # Half sun surrounded by alternating rays and a chevron border.
            yield ('gold' if j in (0,7,18+abs(i)%2,21) else 'sun' if j<7 else
                   ('silk','coral')[i%2]),m


def motion():
    for x in STAGES:
        for i in range(-7,8):
            turn = trimesh.transformations.rotation_matrix(np.radians(10*i),[0,0,1])
            for r,m in leaf(i):
                yield r,m.apply_transform(turn).apply_translation([x,HEIGHT,.24*i])


def stage():
    yield 'axle',trimesh.creation.cylinder(.3,5,sections=48).apply_translation([0,HEIGHT,0])
    for i in range(-7,7):
        yield 'washer',trimesh.creation.annulus(.304,.54,.04,sections=48).apply_translation([0,HEIGHT,.24*i+.12])
    for s in (-1,1):
        z = 2.08*s
        yield 'cheek',sleeve(.6,.3,.76,False,True).apply_transform(
            [[0,1,0,0],[0,0,1,HEIGHT],[1,0,0,z],[0,0,0,1]])
        yield 'pedestal',block(-.76,.76,0,HEIGHT-.76,z-.3,z+.3)
        for j in range(12):
            x = (j+3)*s
            yield 'lamp',block(x-.31,x+.31,0,.66,-7,-6.38)
            yield 'hood',block(x-.38,x+.38,.66,.77,-7.07,-6.31)


def members():
    yield 'river',block(-57,57,-5,-4,-21,37)
    for x in range(-48,49,4):
        for z in range(-8,33,4):
            yield 'pile',block(x-.32,x+.32,-5,-.92,z-.32,z+.32)
        yield 'girder',block(x-.28,x+.28,-.92,-.24,-9,33)
    for j in range(168):
        yield 'board',block(-49,49,-.24,0,j/4-9,j/4-8.75)
    for r,m in box_gallery(50,12,3):
        yield r,m.apply_translation([0,0,21])
    for k in range(3):
        for j in range(4):
            h = 7*k+.8
            z = 16+2*j
            for x in range(-40,41,8):
                for a in (x-2,x+2):
                    yield 'leg',block(a-.14,a+.14,h,h+.46,z-.2,z+.2)
                yield 'bench',block(x-3,x+3,h+.46,h+.6,z-.34,z+.34)
                for a in range(x-2,x+3):
                    yield 'cushion',block(a-.39,a+.39,h+.6,h+.71,z-.31,z+.31)
    for x in STAGES:
        for r,m in stage():
            yield r,m.apply_translation([x,0,0])
    yield from motion()
