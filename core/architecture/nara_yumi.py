"""Nara archery court study. Invented draw-keyed bowstrings, metres Y up."""
import numpy as np
import trimesh
from .garan import place
from .kigumi import block, sori, wedged_bent
from .woolhall import cut_stock


def crown():
    """Opposite reliefs leave only the tongue's left and fork's right wall loaded."""
    y = [10,10.32,10.68,11]
    z = [-.5,-.2,.2,.5]
    for fork in (True,False):
        xs = [-2,-1,-.24,.16,1] if fork else [-1,-.16,.2,1,2]
        def keep(i,j,k):
            if i==(0 if fork else 3):
                return True
            bore = j==1 and i==(2 if fork else 1)
            return not bore and (k!=1 if fork else k==1)
        m = cut_stock(xs,y,z,keep)
        x,_,depth = m.vertices.T
        x[np.isclose(x,-.16)] += .12*depth[np.isclose(x,-.16)]
        yield 'fork' if fork else 'tongue',m
    m = block(-.16,.16,10.32,10.68,-.8,.8)
    m.vertices[:4,0] += .12*m.vertices[:4,2]
    yield 'draw',m


def arc(x):
    return 10-3*((np.abs(x)-2)/6)**2


def roof(x,z):
    return 15-.95*np.abs(x)+.045*x*x+1.35*(z/42)**12


def bent():
    yield from crown()
    yield 'string',block(-8.5,8.5,6.4,7,-.5,.5)
    yield 'king',block(-.22,.22,7,10,-.24,.24)
    for side in (-1,1):
        for i in range(2,8):
            a,b = sorted((side*i,side*(i+1)))
            m = block(a,b,0,1,-.5,.5)
            m.vertices[:,1] += arc(m.vertices[:,0])
            yield 'bow',m
            if i in (3,5,7):
                m = block(a,a+.25,7,8,-.16,.16) if side>0 else block(b-.25,b,7,8,-.16,.16)
                top = m.vertices[:,1]>7
                m.vertices[top,1] = np.interp(m.vertices[top,0],[a,b],arc(np.array([a,b])))
                yield 'web',m
        x = side*7.75
        yield 'ishi',block(x-.68,x+.68,.5,1,-.68,.68)
        yield 'pillar',block(x-.43,x+.43,1,6.4,-.43,.43)


def sheet(a,b,c,d,lo,hi):
    m = block(a,b,lo,hi,c,d)
    x,y,z = m.vertices.T
    y += roof(x,z)
    return m


def gallery():
    for z in range(-36,37,3):
        yield from place(bent(),0,z)
        for i in range(-8,9,2):
            # Land on one complete soffit facet, matching both longitudinal seams.
            a = min(i,7.5)
            b = a+.5
            m = sheet(a,b,z,z+.5,-.8,-.35)
            base = np.floor(a)
            h = np.interp([a,b],[base,base+1],arc(base+np.arange(2))+1)
            if -2<=a<2:
                h[:] = 11
            m.vertices[[0,1,4,5],1] = np.repeat(h,2)
            yield 'stool',m
        if z==36:
            continue
        for j in range(2,11):
            u = z+.25*j
            yield 'renji',block(-7.87,-7.63,.5,6.4,u,u+.085)
        for h in (1,4,6):
            yield 'nuki',block(-7.92,-7.58,h,h+.21,z+.43,z+2.57)
        yield 'rail',block(7.64,7.86,6.15,6.4,z+.43,z+2.57)
        yield 'banner',block(7.7,7.8,5.1,6.15,z+.46,z+2.54)
        for h in (5.2,5.42):
            yield 'gold',block(7.8,7.84,h,h+.09,z+.46,z+2.54)
        # Concentric straw butts facing the opposite shooting platform.
        for j in range(6):
            m = trimesh.creation.cylinder(radius=.68-.11*j,height=.035,sections=32)
            m.vertices = m.vertices[:,[2,0,1]]+[8.6+.035*j,1.25,z+1.5]
            yield 'ink' if j%2 else 'ivory',m
        yield 'stand',block(8.4,8.5825,.5,1.5,z+1.35,z+1.65)
    yield 'base',block(-9,9,-.6,.2,-37,37)
    for i in range(-18,18):
        yield 'board',block(i/2,(i+1)/2,.2,.5,-37,37)
    for j in range(-84,84):
        c,d = j/2,(j+1)/2
        for i in range(-20,20):
            a,b = i/2,(i+1)/2
            yield 'kawara',sheet(a,b,c,d,0,.18)
            yield 'taruki',sheet(a,b,c,d,-.35,0)
        yield 'ridge',sheet(-.25,.25,c,d,.18,.85)
        for a in (-10,9.8):
            yield 'fascia',sheet(a,a+.2,c,d,-.72,-.35)


def pavilion():
    yield 'base',block(-17,17,-.6,0,-10,10)
    for z in range(-6,7,3):
        yield from wedged_bent(14,z,0,8)
        yield from wedged_bent(9,z,0,13)
        for x in (-5,5):
            yield 'pillar',block(x-.27,x+.27,0,17,z-.27,z+.27)
    for w,d,y,r in [(18,11,8,4),(13,9,13,3),(9,7,17,4)]:
        for side in (-1,1):
            yield 'rail',block(-w,w,y-.18,y,-side*d-.17,-side*d+.17)
            x = side*(w-4)
            yield 'capbeam',block(x-.21,x+.21,y,y+.36,-d,d)
        yield from sori(w,d,d-.5,r,y,10)
        yield 'ridge',block(-w+d-.8,w-d+.8,y+r,y+r+.6,-.5,.5)


def members():
    yield 'sand',block(-38,38,-1,-.6,-45,72)
    for s in (-1,1):
        yield from place(gallery(),23*s,0,1+s)
    yield from place(pavilion(),0,56)
