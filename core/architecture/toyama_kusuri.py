"""Toyama Kusuri — imagined medicine guild, three parallel tiled exchanges. Y up."""
from math import pi
import numpy as np
import trimesh
from .woolhall import block, cut_stock, brace
from .kigumi import sori, tokyo
from .bonsho import rod
from .mino import sleeve
from .yamagata_hana import spin


AXES = [(x,0,z) for z in (-18,0,18) for x in range(-20,21,10)]


def bridge(p=.055):
    """Square removable journal between two transverse pinned post tenons."""
    xs = [-3.4,-3.16,-3-p,-3+p,-2.84,-.32,.32,2.84,3-p,3+p,3.16,3.4]
    ys = [6,6.32-p,6.32+p,6.64]
    zs = [-.48,-.32,-.18,.18,.32,.48]
    yield 'bridge',cut_stock(xs,ys,zs,lambda i,j,k: not (
        i==5 and 1<=k<=3 or k==2 and i in (1,2,3,7,8,9) or j==1 and i in (2,8)))
    m = sleeve(.64,.185,.32,False,True)
    m.vertices[:] = m.vertices[:,[2,0,1]]
    yield 'journal',m.apply_translation([0,6.32,0])
    for x in (-3,3):
        m = cut_stock([-.34,-.16,-p,p,.16,.34],[0,*ys],[-.34,-.18,.18,.34],
                      lambda i,j,k: not j or k==1 and 1<=i<=3 and (i,j)!=(2,2))
        yield 'post',m.apply_translation([x,0,0])
        yield 'pin',block(x-p,x+p,6.32-p,6.32+p,-.62,.62)
    yield 'foot',block(-.4,.4,0,.18,-.4,.4)


def drawer(y):
    yield 'case',block(-.59,.59,y,y+.34,-2.06,-1.48)
    yield 'lacquer',block(-.79,.79,y,y+.34,-2.15,-2.06)
    yield 'paper',block(-.38,.38,y+.05,y+.29,-2.16,-2.15)
    yield 'pull',block(-.12,.12,y+.12,y+.22,-2.25,-2.16)


def cabinet():
    yield 'spindle',rod([0,.18,0],[0,6.8,0],.18)
    for j in range(13):
        y = .6+.42*j
        m = trimesh.creation.annulus(r_min=.18,r_max=2.2,height=.06,sections=32)
        xy = m.vertices[:,:2]
        rim = np.linalg.norm(xy,axis=1)>1
        angle = np.arctan2(*xy[rim].T)
        xy[rim] *= (np.cos(pi/8)/np.cos((angle+pi/8)%(pi/4)-pi/8))[:,None]
        m.vertices[:] = m.vertices[:,[1,2,0]]
        yield 'shelf',m.apply_translation([0,y,0])
        if j<12:
            for k in range(8):
                if (j,k)!=(2,2):
                    yield from spin(drawer(y+.03),k*pi/4)
    yield from spin(drawer(1.47),pi/2)


def hall(h):
    yield 'plinth',block(-26,26,-1,-.14,-9,9)
    for j in range(60):
        yield 'board',block(-26,26,-.14,0,-9+.3*j,-8.7+.3*j)
    for x in range(-25,26,5):
        for s in (-1,1):
            z = s*6.8
            yield 'ishi',block(x-.62,x+.62,0,.5,z-.62,z+.62)
            yield 'red',block(x-.38,x+.38,.5,h-1.2,z-.38,z+.38)
            yield from tokyo(x,h-.56,z,s)
            if abs(x)<25:
                yield 'brace',brace(x, h-3,z,2*s,1.8)
        yield 'tie',block(x-.32,x+.32,h-1.2,h-.56,-7.4,7.4)
        if abs(x)>18:
            continue
        yield 'king',block(x-.24,x+.24,h-.56,h+4,-.24,.24)
        for s in (-1,1):
            m = block(x-.15,x+.15,h-.56,h-.22,*sorted((s*.24,s*6)))
            m.vertices[:,1] += (6-abs(m.vertices[:,2]))*.64
            yield 'strut',m
    for s in (-1,1):
        z = 7*s
        yield 'keta',block(-25.5,25.5,h+.08,h+.42,z-.3,z+.3)
        for j in range(10):
            x = -22.5+5*j
            yield 'amber',block(x-2.12,x+2.12,h-3,h-1.2,z-.06,z+.06)
            for k in range(-10,11):
                u = x+.2*k
                yield 'renji',block(u-.034,u+.034,h-3,h-1.2,z-.14,z-.06)
    yield from sori(27,9,8.5,4,h,rows=26)
    yield 'ridge',block(-18.5,18.5,h+4,h+4.55,-.5,.5)
    for s in (-1,1):
        for j in range(12):
            u = s*(18+.012*j*j)
            yield 'shachi',block(u-.32,u+.32,h+4.55+.15*j,h+4.7+.15*j,-.25,.25)


def rotors():
    for axis in AXES:
        for r,m in cabinet():
            yield r,m.apply_translation(axis)


def members():
    for z in (-18,0,18):
        for r,m in hall(16 if not z else 9):
            yield r,m.apply_translation([0,0,z])
    for axis in AXES:
        for r,m in bridge():
            yield r,m.apply_translation(axis)
    yield from rotors()
