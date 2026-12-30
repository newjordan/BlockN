"""Shirasagi procession — imagined white heron automata, metres Y up.
Three serial sliding dovetails per bird. Stroke prescribed, not gravity driven.
"""
import numpy as np
import trimesh
from . import renritsu, yamahoko
from .woolhall import block, cut_stock

SITES = [(18+10*i,11.6,-25-.23*i*i) for i in range(-7,8)]


def slide(w=.14):
    """Open-ended socket with a blind stop chase behind its floor.
    Fit the dog through the floor before fastening the next carrier.
    """
    if not .11<=w<=.18:
        raise ValueError('insufficient shoulder')
    def draft(m):
        x,_,z = m.vertices.T
        edge = np.isclose(abs(x),w)&np.isclose(z,-.16)
        x[edge] -= .045*np.sign(x[edge])
        return m
    xs = [-.32,-w,-.05,.05,w,.32]
    yield 'socket',draft(cut_stock(xs,[0,.2,1.96,2.5],[-.16,0,.1,.32],
        lambda i,j,k: not (k==0 and 1<=i<=3 or (i,j,k)==(2,1,1))))
    yield 'tail',draft(block(-w,w,0,2.5,-.16,0))
    yield 'dog',block(-.05,.05,.2,.36,0,.1)


def oval(x,y,z,a,b,c):
    return trimesh.creation.icosphere(subdivisions=2).apply_scale([a,b,c]).apply_translation([x,y,z])


def head():
    yield 'ivory',block(-.26,.26,0,2.5,-.48,-.16)
    yield 'ivory',oval(0,2.78,-.38,.56,.53,.77)
    for s in (-1,1):
        yield 'gold',oval(s*.486,2.86,-.62,.08,.146,.15)
        yield 'ink',oval(s*.544,2.86,-.64,.04,.079,.08)
        for j in range(5):
            m = block(-.046,.046,0,.07,0,1.24-.12*j)
            m.vertices[:,1] += .25*m.vertices[:,2]
            yield 'ivory',m.apply_translation([s*.065*j,3.07,-.23])
    for y,color in [(2.61,'vermilion'),(2.74,'gold')]:
        m = block(-.18,.18,-.065,.065,-2,0)
        m.vertices[:,:2] *= 1+.477*m.vertices[:,2,None]
        yield color,m.apply_translation([0,y,-.95])


def plumage():
    yield 'platform',block(-1.5,1.5,-1.87,-1.62,-1.85,1.85)
    for s in (-1,1):
        yield 'gold',block(s*.46-.09,s*.46+.09,-1.62,-.49,.68,.86)
        for j in range(18):
            a = s*(.26+.063*j)
            feather = oval(0,1.73-.024*j,0,.21,1.96-.025*j,.16)
            feather.apply_transform(trimesh.transformations.rotation_matrix(-a,[0,0,1]))
            yield 'ivory' if j%4 else 'silk',feather.apply_translation([s*.51,0,.48+.067*j])
    yield "ivory",oval(0,-.06,1.59,.94,.85,1.26)
    yield 'ivory',block(-.32,.32,-.54,0,-.16,.58)


def fixed():
    yield from renritsu.members()
    yield 'street',block(-59,95,-.32,0,-42,-12)
    for j,site in enumerate(SITES):
        for role,m in yamahoko.float_frame(('jade','beni','indigo')[j%3]):
            if role=='crown':
                break
            yield role,m.apply_translation([site[0],0,site[2]])
        for role,m in [*plumage(),next(slide())]:
            yield role,m.apply_translation(site)


def carriage(k):
    _,tail,dog = slide()
    yield tail
    yield dog
    if k==2:
        yield from head()
    else:
        role,m = next(slide())
        yield role,m.apply_translation([0,0,-.48])


def groups(t):
    for j,site in enumerate(SITES):
        phase = 2*np.pi*(.3*t+(j-7)/15)
        lift = np.zeros_like(phase)
        for k in range(3):
            lift += .8*(1+np.cos(phase-.48*k))
            yield site+np.column_stack([0*t,lift,0*t-.48*k]),0,None,carriage(k)


def members():
    yield from fixed()
    for p,_,_,stock in groups(np.zeros(1)):
        for role,m in stock:
            yield role,m.apply_translation(p[0])
