"""Three sacred crossings: steep drum path and low flanking festival ways."""
from math import atan, cos, sin
import numpy as np
from .kigumi import block, sori, mitesaki
from .woolhall import cut_stock


def saddle():
    """A cross bearer drawn against two rail shoulders by tangential oak keys."""
    yield 'saddle', cut_stock([-.3,-.11,.11,.3],[-.45,0],
        [-4.6,-4.25,-3.95,3.95,4.25,4.6],lambda i,j,k: i!=1 or k not in (1,3))
    for z in (-4.1,4.1):
        post = cut_stock([-.2,-.11,.11,.2],[-.85,-.6,-.45,0,1.8],
                         [-.22,-.15,-.08,.08,.15,.22],
                         lambda i,j,k: j==3 or (i==1 and 0<k<4 and (j,k)!=(1,2)))
        key = block(-.46,.46,-.6,-.45,-.08,.08)
        for role,m in [('standard',post),('oak',key)]:
            x,y,_ = m.vertices.T
            mask = y==-.6
            y[mask] += .13*x[mask]
            yield role,m.apply_translation([0,0,z])
        yield 'gold',block(-.23,.23,1.8,1.92,z-.25,z+.25)
        yield 'cap',block(-.16,.16,1.92,2.12,z-.16,z+.16)


def arc(z,rise):
    radius = (32**2+rise**2)/(2*rise)
    step = 2*atan(rise/32)/96
    center = np.array([0,4+rise-radius,z])

    def ring(a,b,h,d,u,v):
        m = block(a,b,h,d,u,v)
        t,r,_ = m.vertices.T.copy()
        m.vertices[:,0] = (radius+r)*np.sin(step*t)
        m.vertices[:,1] = (radius+r)*np.cos(step*t)
        return m.apply_translation(center)

    # Batter each projecting skewback to the radial end face of all four ribs.
    for sign in (-1,1):
        shoe = block(-1,1,1.8,4,z-3.8,z+3.8)
        x,y,_ = shoe.vertices.T
        depth = np.where(y==4,.45,1.85)
        x[:] = sign*np.where(x*sign>0,32,32-depth*sin(96*step))
        y[y==4] = 4-.45*cos(96*step)
        # Extend the inclined bearing down to the intrados, return into the bank.
        y[(x*sign<32)&(y==1.8)] = 4-1.85*cos(96*step)
        yield 'skewback',shoe

    stock = list(saddle())
    for i in range(-96,96):
        if i%6==3:
            c,s = cos(step*i),sin(step*i)
            for role,m in stock:
                part = m.copy()
                part.vertices = m.vertices @ [[c,-s,0],[s,c,0],[0,0,1]] + center+[radius*s,radius*c,0]
                yield role,part
        if i%3==0:
            for u in (-3,-1,1,3):
                for j in range(4):
                    h = -.45-.35*j
                    yield ('rib' if j%2 else 'nuki'),ring(i,i+3,h-.35,h,u-.34,u+.34)
        yield 'board',ring(i,i+1,0,.16,-3.8,3.8)
        if rise>10:
            yield 'cleat',ring(i+.39,i+.61,.16,.24,-3.65,3.65)
        for u in (-4.1,4.1):
            for h in (.35,.94,1.57):
                yield 'rail',ring(i,i+1,h,h+.16,u-.1,u+.1)
            yield 'black',ring(i,i+1,1.73,1.79,u-.12,u+.12)
            if i%6!=3:
                yield 'spindle',ring(i-.12,i+.12,.51,1.57,u-.06,u+.06)


def gate():
    for x in (-4,0,4):
        for z in (-4,4):
            yield 'ishi',block(x-.7,x+.7,4.16,4.7,z-.7,z+.7)
            yield 'standard',block(x-.46,x+.46,4.7,12,z-.46,z+.46)
            yield from mitesaki(x,12,z,z/4)
            yield 'gold',block(x-.5,x+.5,11.76,12,z-.5,z+.5)
        yield 'nuki',block(x-.22,x+.22,10.6,11,-4.94,4.94)
    for z in (-4,4):
        yield 'rail',block(-5,5,11.1,11.65,z-.2,z+.2)
        for j in range(4):
            u = z*(1+.15*j)
            yield 'keta',block(-6.5,6.5,13.8,14.1,u-.18,u+.18)
    yield from sori(6.9,6.9,6.7,5,14,rows=13)
    yield 'gold',block(-.35,.35,19,20.5,-.35,.35)


def members():
    for z in (-15,0,15):
        yield from arc(z,5 if z else 14)
        for x in (-40,40):
            for role,m in gate():
                yield role,m.apply_translation([x,0,z])
    for x in (-40,40):
        for j in range(6):
            for k in range(24):
                z = 2*k-24
                yield 'ishi',block(x-8,x+8,j-2,j-1,z,z+2)
        for i in range(48):
            yield 'board',block(x-8+i/3,x-8+(i+1)/3,4,4.16,-24,24)
