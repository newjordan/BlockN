"""Kanazawa Kasa — imagined winter garden, metres Y up.
Two rigid cord spans per stay; guided folds, not a rope dynamics model.
"""
import numpy as np
from trimesh.creation import cylinder, icosphere
from .garan import place
from .kigumi import block, mitesaki, sori, wedged_bent
from .woolhall import cut_stock

GROVE = [(s*x,z) for x,z in [(9,-25),(26,-21),(41,-12),(42,7)] for s in (-1,1)]
COUNT = 24


def crown(w=.2):
    """Forked mast with a dropped crosshead locked by two transverse drifts."""
    xs = [-.44,-w,w,.44]
    ys = [-1.6,-.42,-.12,.12,.42]
    zs = [-.44,-.31,-.17,.17,.31,.44]
    yield 'fork',cut_stock(xs,ys,zs,lambda i,j,k:not j or (i!=1 and not(j==2 and k in (1,3))))
    yield 'head',cut_stock(xs[1:3],ys[1:],[-.95,*zs[1:-1],.95],
                          lambda i,j,k:not(j==1 and k in (1,3)))
    for z in (-.24,.24):
        yield 'drift',block(-.56,.56,-.12,.12,z-.07,z+.07)
    yield 'wheel',pole([0,.42,0],[0,.68,0],1.12)


def pole(a,b,r):
    return cylinder(radius=r,segment=[a,b],sections=12)


def lines():
    for x,z in GROVE:
        for a in np.arange(COUNT)*2*np.pi/COUNT:
            r = np.array([np.cos(a),0,np.sin(a)])
            p = [x,18,z]+r*1.08
            yield p, p+3*r-[0,6.5,0], p+6*r-[0,13,0], r


def moving():
    for p,q,t,r in lines():
        yield 'upper',pole(p,q,.054)
        yield 'lower',pole(q,t,.054)
        yield 'knot',pole(t-[0,.13,0],t+[0,.13,0],.14)


def island():
    yield 'bank',pole([0,-1,0],[0,-.18,0],7.6)
    yield 'snow',pole([0,-.18,0],[0,0,0],7.5)
    yield 'mast',block(-.44,.44,0,15.85,-.44,.44)
    for role,m in crown():
        yield role,m.apply_translation([0,17.45,0])
    yield 'gold',pole([0,18.13,0],[0,19,0],.29)
    for i in range(COUNT):
        a = 2*np.pi*i/COUNT
        r = np.array([np.cos(a),0,np.sin(a)])
        b = np.array([-r[2],0,r[0]])
        yield 'branch',pole(.36*r+[0,1,0],1.36*r+[0,4.82,0],.14)
        yield 'branch',pole(1.36*r+[0,4.82,0],7.13*r+[0,4.82,0],.1)
        for j in range(5):
            c = (2.4+1.12*j)*r+[0,4.52+.15*np.cos(i+j),0]
            for s in (-1,1):
                tip = c+s*b*(.32+.07*j)
                yield 'twig',pole(c+[0,.3,0],tip,.066)
                for role,h in [('needle',0),('snow',.34)]:
                    m = icosphere(subdivisions=0)
                    m.vertices *= [.89,.58 if not h else .33,.9]
                    yield role,m.apply_translation(tip+[0,h,0])


def pavilion():
    for level in range(3):
        a,b,y = 24-4*level,16-4*level,9*level
        for x in range(-a,a+1,4):
            yield 'joist',block(x-.21,x+.21,y,y+.32,-b-1,b+1)
            for s in (-1,1):
                yield from mitesaki(x,y+5,s*b,s)
            yield from place(wedged_bent(b,0,y+.52,y+5),x,0,1)
            if not level:
                for z in range(-b,b+1,4):
                    yield 'pile',pole([x,-2,z],[x,0,z],.31)
            for z in range(4,b,4):
                if level<2 and abs(x)<=a-4:
                    yield from place(wedged_bent(z,0,y+.52,y+9),x,0,1)
        for j in range(8*b+8):
            z = -b-1+j*.25
            if level and -4<=z<4:
                yield 'board',block(-a-1,1,y+.32,y+.52,z,z+.249)
                yield 'board',block(3,a+1,y+.32,y+.52,z,z+.249)
            else:
                yield 'board',block(-a-1,a+1,y+.32,y+.52,z,z+.249)
        if level<2:
            for j in range(36):
                z = -5+.25*j
                yield 'tread',block(1,3,y+.52+j*.25,y+.77+j*.25,z,z+.25)
            for x in (1.08,2.92):
                yield 'string',pole([x,y+.52,-5],[x,y+9.52,4],.14)
        for s in (-1,1):
            z = s*(b+1.2)
            yield 'keta',block(-a-1,a+1,y+6.8,y+7.2,z-.2,z+.2)
            z = s*(b+.78)
            yield 'gold',block(-a-1,a+1,y+1.55,y+1.71,z-.12,z+.12)
            for j in range(-4*a-3,4*a+4):
                x = .25*j
                yield 'red',block(x-.045,x+.045,y+.52,y+1.55,z-.05,z+.05)
                if abs(x)%8>4:
                    yield 'renji',block(x-.05,x+.05,y+.52,y+5,z-s*.47-.04,z-s*.47+.04)
            x = s*(a+1.2)
            yield "keta",block(x-.2,x+.2,y+6.8,y+7.2,-b,b)
            for z in range(-b+4,b,4):
                yield 'hashira',block(s*a-.2,s*a+.2,y+.52,y+5,z-.2,z+.2)
                yield from place(mitesaki(z,y+5,-s*a,-s),0,0,1)
        yield from sori(a+2.4,b+2.4,4.8 if level<2 else b+2.3,1.64 if level<2 else 6,y+7.2,10)
    yield 'ridge',block(-8.5,8.5,31,31.8,-.24,.24)


def members():
    yield 'lake',block(-54,54,-2,-.6,-37,39)
    yield from place(pavilion(),0,15)
    for x,z in GROVE:
        yield from place(island(),x,z)
    yield from moving()
