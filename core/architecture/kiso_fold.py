"""Imagined Kiso river sorting palace. Y up, folding booms below seven watch walks."""
import numpy as np
import trimesh
from .kigumi import block, sori, tokyo
from .woolhall import cut_stock, brace


L = 5.6


def lock():
    """Square tenon through a removable thrust plate; sloping mortise roof."""
    head = cut_stock([-.12,.12],[.6,.74,.84,.95],[-.12,-.045,.045,.12],
                     lambda i,j,k:j!=1 or k!=1)
    x,y,z = head.vertices.T
    y[y==.84] += .1*x[y==.84]
    yield 'head',head
    grid = [-.4,-.12,.12,.4]
    yield 'washer',cut_stock(grid,[.6,.74],grid,lambda i,j,k:i!=1 or k!=1)
    key = block(-.53,.53,.74,.84,-.045,.045)
    x,y,z = key.vertices.T
    y[y==.84] += .1*x[y==.84]
    yield 'kusabi',key


def roundwood(x,y,r,bore=None):
    m = (trimesh.creation.annulus(bore,r,height=.44) if bore else
         trimesh.creation.cylinder(r,height=.44))
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
    if bore:
        p = m.vertices[:,::2]
        outside = np.linalg.norm(p,axis=1)>.24
        p[outside] *= r/abs(p[outside]).max(1)[:,None]
    return m.apply_translation([x,y,0])


def gate():
    yield 'root',roundwood(0,.38,.33,.19)
    yield 'boom',block(.33,L-.33,.16,.6,-.19,.19)
    yield 'knuckle',roundwood(L,.38,.33,.19)
    yield 'pin',roundwood(L,.38,.18)
    yield 'pin',roundwood(L,.82,.18)
    yield 'stop',block(L-.26,L+.26,1.04,1.13,-.26,.26)
    yield 'elbow',roundwood(L,.82,.33,.19)
    yield 'return',block(L+.33,2*L,.6,1.04,-.19,.19)
    for i in range(10):
        x = L+.8+i*.51
        yield 'tooth',block(x-.08,x+.08,-.15,.6,-.15,.15)
    yield 'pintle',roundwood(0,.38,.18)
    yield from lock()
    yield 'foot',block(-.37,.37,-2,.16,-.37,.37)


def gallery(n,h):
    a = n*12
    for x in range(-a,a,12):
        for role,m in gate():
            yield role,m.apply_translation([x,0,0])
    for x in range(-a,a+1,12):
        for s in (-1,1):
            z = s*3
            yield 'pile',block(x-.32,x+.32,-2,3.6,z-.32,z+.32)
            yield 'column',block(x-.26,x+.26,4.4,h,z-.26,z+.26)
            yield from tokyo(x,h,z,s)
            for d in (-1,1):
                if abs(x+d)<=a:
                    yield 'brace',brace(x+d*.37,1.55,z,d*2.4,2.05)
        yield 'sill',block(x-.33,x+.33,3.6,4,-4,4)
        yield 'tie',block(x-.23,x+.23,h+.64,h+.98,-4,4)
        yield 'king',block(x-.18,x+.18,h+.98,h+5.5,-.18,.18)
    for j in range(-4*a,4*a):
        yield 'board',block(j/4,j/4+.249,4.22,4.4,-4,4)
    for z in range(-3,4):
        yield 'joist',block(-a,a,4,4.22,z-.1,z+.1)
    for s in (-1,1):
        z = 3.7*s
        yield 'rail',block(-a,a,5.55,5.72,z-.1,z+.1)
        for x in range(-a,a+1):
            yield 'renji',block(x-.06,x+.06,4.4,5.55,z-.06,z+.06)
        yield 'keta',block(-a,a,h+.98,h+2.3,z-.16,z+.16)
    yield from sori(a+6,6,5,4.5,h+1,rows=6)
    yield 'ridge',block(-a-1,a+1,h+5.5,h+5.94,-1,1)
    for s in (-1,1):
        for i in range(10):
            x = s*(a+1+i*.21)
            yield 'shachi',block(x-.11,x+.11,h+5.5+.019*i*i,h+6+.019*i*i,-.2,.2)


def members():
    yield 'river',block(-61,61,-2,0,-62,62)
    for i in range(-3,4):
        n = 4-abs(i)//2
        for role,m in gallery(n,19-3*abs(i)):
            yield role,m.apply_translation([0,0,i*17])
        for x in range(-12*n,12*n,12):
            for j in range(6):
                log = trimesh.creation.cylinder(.24,height=5+j*.17,sections=12)
                yield 'log',log.apply_translation([x+3+.56*j,.07,i*17-7])
