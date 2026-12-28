"""Daigakuryō: imperial lecture court and two manuscript wings, metres Y up."""
from trimesh.creation import cylinder
import numpy as np
from .kigumi import block, sori, mitesaki
from .woolhall import cut_stock


def rainbow(r, h):
    """Cambered kōryō, level through both mortises. Cross keys bear outside cheeks."""
    xs = [*np.linspace(-r+.4,r-.4,25),r+.4,r+.62,r+.92]
    xs = [-v for v in xs[:-4:-1]]+xs
    beam = cut_stock(xs,[h,h+.27,h+.51,h+.78],[-.18,.18],
                     lambda i,j,k: j!=1 or i not in (1,len(xs)-3))
    x = beam.vertices[:,0]
    beam.vertices[:,1] += .12*r*np.maximum(0,1-(x/(r-.4))**2)
    yield 'koryo',beam
    for s in (-1,1):
        a = s*r
        yield 'hashira',cut_stock([a-.4,a+.4],[.35,h,h+.78,h+1.5],[-.4,-.18,.18,.4],
                                  lambda i,j,k: j!=1 or k!=1)
        yield 'key',block(a+s*.51-.11,a+s*.51+.11,h+.27,h+.51,-.57,.57)


def hall(r,h):
    archive = r==5
    yield 'ishi',block(-r-1,r+1,-.7,-.14,-21,21)
    for j in range(-42,42):
        yield 'board',block(-r-1,r+1,-.14,0,j*.5,j*.5+.5)
    for z in range(-20,21,4):
        for role,m in rainbow(r,h):
            yield role,m.apply_translation((0,0,z))
        for s in (-1,1):
            x = s*r
            yield 'pad',block(x-.62,x+.62,0,.35,z-.62,z+.62)
            for role,m in mitesaki(0,h+1.5,0,s):
                m.vertices = m.vertices[:,[2,1,0]]*[1,1,-1]+[x,0,z]
                yield role,m
            if z==20:
                continue
            yield 'sill',block(x-.16,x+.16,h-.42,h,z+.4,z+3.6)
            if archive:
                yield 'plaster',block(x-.08,x+.08,0,h-.42,z+.4,z+3.6)
                for j in range(7):
                    y = .36+j*.58
                    a = x-s*.57
                    yield 'shelf',block(a-.45,a+.45,y-.09,y,z+.4,z+3.6)
                    for k in range(12):
                        b = z+.57+.26*k
                        yield 'scroll',cylinder(.1,.72,sections=8,segment=[[a-.36,y+.1,b],[a+.36,y+.1,b]])
    eave = h+3.7
    for s in (-1,1):
        yield 'keta',block(s*r-.28,s*r+.28,eave-.4,eave,-21,21)
    yield from sori(r+2.5,23,r+2.2,r*.54,eave,rows=16)
    length = 23-r-2.2
    top = eave+r*.54
    yield 'ridge',block(-.32,.32,top,top+.64,-length,length)
    for z in range(-4*int(length/4),4*int(length/4)+1,4):
        yield 'king',block(-.22,.22,h+.78+.12*r,top,z-.22,z+.22)


def members():
    yield from hall(12,9)
    for s in (-1,1):
        for role,m in hall(5,5):
            yield role,m.apply_translation((s*24,0,-6))
    # Raised scholar benches facing the northern teaching platform, split aisle.
    yield 'dais',block(-8,8,0,.84,13,20)
    for i in range(12):
        z = 10-2.4*i
        y = .18*(i+1)
        for s in (-1,1):
            a = s*5.75
            yield 'tier',block(a-4.25,a+4.25,0,y,z-1.2,z+1.2)
            for j in range(8):
                x = a+j-3.5
                yield 'mat',block(x-.49,x+.49,y,y+.06,z-1,z+.85)
                for d in (-.36,.36):
                    yield 'leg',block(x+d-.05,x+d+.05,y+.06,y+.42,z+.18,z+.62)
                yield 'desk',block(x-.46,x+.46,y+.42,y+.49,z+.1,z+.7)
    for j in range(4):
        yield 'tread',block(-1.5,1.5,0,.21*(j+1),11+.5*j,11.5+.5*j)
