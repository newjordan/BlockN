"""Tottori Tako — imagined dune festival, gimballed rokkaku standards. Y up."""
import numpy as np
import trimesh
from .kigumi import block
from .mino import sleeve
from .gion_ogi import box_gallery, sector, radial
from .woolhall import cut_stock

STATIONS = range(-54,55,18)
HEIGHT = 5


def pedestal():
    yield 'plinth',block(-1,1,-5,-3,-1,1)
    yield 'pivot',trimesh.creation.cylinder(.38,1.6,sections=48).apply_transform(
        [[0,1,0,0],[0,0,1,-2.2],[1,0,0,0],[0,0,0,1]])


def fork():
    yield 'swivel',sleeve(1.6,.385,.74,False,True).apply_transform(
        [[0,0,1,0],[1,0,0,-2.2],[0,1,0,0],[0,0,0,1]])
    yield 'bridge',block(-1.26,1.26,-1.4,-1,-.65,.65)
    for s in (-1,1):
        yield 'arm',block(s-.26,s+.26,-1,-.5,-.5,.5)
        yield 'ear',sleeve(.52,.25,.5,False,True).apply_translation([s,0,0])
    yield 'pin',trimesh.creation.cylinder(.25,2.8,sections=48).apply_transform(
        [[0,0,1,0],[1,0,0,0],[0,1,0,0],[0,0,0,1]])


def spar():
    yield 'hub',sleeve(1.48,.254,.5,False,True)
    # Twin fore-and-aft bamboo pegs through the blind mast heel.
    xs = [-.48,-.2,-.07,.07,.2,.48]
    ys = [.5,.62,.8,.94,1.16,1.3,1.5]
    zs = [-.4,-.17,.17,.4]
    yield 'shoe',cut_stock(xs,ys,zs,lambda i,j,k:not (
        j and k==1 and 1<=i<=3 or i==2 and j in (2,4)))
    yield 'mast',cut_stock([-.28,*xs[1:-1],.28],ys[1:]+[24],[-.22,-.17,.17,.22],
        lambda i,j,k:j==5 or k==1 and 1<=i<=3 and not(i==2 and j in (1,3)))
    for y in (.8,1.16):
        yield 'peg',block(-.07,.07,y,y+.14,-.56,.56)


def kite(n):
    yield from spar()
    for y in (8,14,20):
        yield 'batten',block(-6,6,y-.09,y+.09,-.33,-.22)
    # Paper gores with a sun disc, folded wings and gilded edging.
    for j in range(40):
        for i in range(-12,12):
            y = 4+.5*j
            m = block(i/2,(i+1)/2,y,y+.5,-.37,-.33)
            x,h,_ = m.vertices.T
            x *= np.minimum(1,(.25+np.minimum(h-4,24-h))/4.25)
            d = abs(i+.5)
            role = ('gold' if d>11 or j in (0,39) else
                    'sun' if d*d+(j-26)**2<32 else
                    'silk' if abs(j-13-d*.7)<2 or abs(j-6-d*.55)<1 else
                    ('indigo','coral','jade')[n%3])
            yield role,m


def motion():
    for n,x in enumerate(STATIONS):
        for parts in (fork(),kite(n)):
            for r,m in parts:
                yield r,m.apply_translation([x,HEIGHT,0])


def members():
    yield 'sand',block(-69,69,-2,0,-35,38)
    for x in STATIONS:
        for r,m in pedestal():
            yield r,m.apply_translation([x,HEIGHT,0])
    for j in range(-30,31):
        for k in range(12):
            d,h = 15+k,.29*(k+1)
            yield from radial([('dune',sector(d,d+1,0,h,2.5)),
                               ('seat',sector(d+.22,d+.8,h,.25,2.28))],2.5*j)
    for r,m in box_gallery(62,10,3):
        yield r,m.apply_translation([0,0,25])
    for level in range(3):
        for x in range(-56,57,4):
            for j in range(5):
                z = 20+2*j
                h = 7*level+.8
                yield 'dais',block(x-2,x+2,h,h+.24+j*.22,z-.9,z+1.1)
                for a in (-1,0,1):
                    yield 'mat',block(x+a-.44,x+a+.44,h+.24+j*.22,h+.32+j*.22,z-.42,z+.42)
    yield from motion()
