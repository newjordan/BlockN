"""Gozan night ascent: speculative Kyoto beacon terraces, Y up, metres."""
import numpy as np
import trimesh
from .kigumi import block, sori, mitesaki
from .woolhall import brace, cut_stock

L = 8


def keeper():
    """Square axle extension, removable flange and two opposed half-width draws."""
    grid = [-.33,-.12,.12,.33]
    yield 'flange',cut_stock([1,1.14],grid,grid,lambda i,j,k:j!=1 or k!=1)
    yield 'stub',cut_stock([1,1.14,1.28,1.38],[-.12,-.065,.065,.12],[-.12,0,.12],
                          lambda i,j,k:i!=1 or j!=1)
    for s in (-1,1):
        m = block(1.14,1.28,-.065,.065,-.46,.46)
        x,y,z = m.vertices.T
        mid = .09*z
        x[:] = np.where(x==1.14,1.14 if s<0 else 1.21+mid,1.21+mid if s<0 else 1.28)
        yield 'draw' if s<0 else 'return',m


def drum(x,y,r,length,bored=False):
    m = (trimesh.creation.annulus(.201,r,height=length) if bored else
         trimesh.creation.cylinder(r,height=length))
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
    if bored:
        p = m.vertices[:,1:]
        mask = np.linalg.norm(p,axis=1)>.25
        p[mask] *= r/abs(p[mask]).max(1)[:,None]
    return m.apply_translation([x,y,0])


def ladder():
    yield 'heel',drum(0,0,.2,2.6)
    yield 'axle',drum(0,L,.2,2)
    for s in (-1,1):
        for y in (0,L):
            yield 'outer',drum(.86*s,y,.35,.28,True)
        yield 'stile',block(.86*s-.12,.86*s+.12,.35,L-.35,-.15,.15)
        for role,m in keeper():
            if s<0:
                m.apply_transform(trimesh.transformations.rotation_matrix(np.pi,[0,1,0]))
            yield role,m.apply_translation([0,L,0])
    for i in range(17):
        yield 'rung',block(-.74,.74,.72+.4*i,.84+.4*i,-.09,.09)
    yield 'wrist',drum(0,2*L,.2,1.42)
    for s in (-1,1):
        for y in (L,2*L):
            yield 'inner',drum(.56*s,y,.35,.28,True)
        yield 'stile',block(.56*s-.12,.56*s+.12,L+.35,2*L-.35,-.15,.15)
    for i in range(17):
        yield 'rung',block(-.44,.44,L+.72+.4*i,L+.84+.4*i,-.09,.09)
    yield 'cup',drum(0,2*L,.35,.81,True)
    yield 'bowl',block(-.78,.78,2*L+.35,2*L+.62,-.78,.78)
    for i in range(-2,3):
        h = 2.8-.46*abs(i)
        m = trimesh.creation.cone(.31,h,sections=9)
        m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
        yield 'flame',m.apply_translation([.25*i,2*L+.62,0])
    for s in (-1,1):
        yield 'bearing',drum(1.15*s,0,.35,.28,True)
        yield 'shoe',block(1.15*s-.14,1.15*s+.14,-1,-.35,-.35,.35)


def stage(h,n):
    for x in range(-16,17,4):
        for z in range(-10,11,5):
            yield 'ishi',block(x-.57,x+.57,0,.6,z-.57,z+.57)
            yield 'mast',block(x-.32,x+.32,.6,h-1,z-.32,z+.32)
            for y in range(3,h-1,5):
                for s in (-1,1):
                    if abs(x+4*s)<=16:
                        yield 'knee',brace(x+.32*s,y-2,z,1.55*s,2)
        yield 'summer',block(x-.34,x+.34,h-1,h-.52,-12,12)
        for y in range(3,h-1,5):
            yield 'cross',block(x-.14,x+.14,y+.32,y+.64,-10.7,10.7)
    for z in range(-11,12):
        yield 'joist',block(-16,16,h-.52,h-.2,z-.12,z+.12)
        if z%5==0:
            for y in range(3,h-1,5):
                yield 'nuki',block(-16.6,16.6,y,y+.3,z-.12,z+.12)
    for i in range(128):
        yield 'board',block(i/4-16,i/4-15.751,h-.2,h,-12,12)
    for x in range(-12,13,4):
        for role,m in ladder():
            yield role,m.apply_translation([x,h+1,-8])
    for j in range(n):
        y = h+9*j
        a = 12-4*j
        b = 5-j
        for x in range(-a,a+1,4):
            for s in (-1,1):
                z = 5+s*b
                yield 'hashira',block(x-.28,x+.28,y,y+5,z-.28,z+.28)
                yield from mitesaki(x,y+5,z,s)
            yield 'tie',block(x-.22,x+.22,y+6.8,y+7.2,4-b,6+b)
        for s in (-1,1):
            z = 5+s*b
            yield 'rail',block(-a,a,y+1.1,y+1.3,z-.13,z+.13)
            for k in range(-2*a,2*a):
                yield 'renji',block(k/2-.05,k/2+.05,y,y+1.1,z-.05,z+.05)
        top = j==n-1
        for role,m in sori(a+3,b+3,b+2 if top else 4,6 if top else 2,y+7,rows=6 if top else 3):
            yield role,m.apply_translation([0,0,5])
        if top:
            yield 'ridge',block(-a+b-1,a-b+1,y+13,y+13.6,4,6)
        else:
            yield 'loft',block(1-a,a-1,y+8.68,y+9,6-b,4+b)


def members():
    for i in range(-2,3):
        for role,m in stage(28-8*abs(i),3-abs(i)):
            yield role,m.apply_translation([40*i,0,-15*abs(i)])
