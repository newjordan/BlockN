"""Kautokeino — speculative Sámi-inspired winter assembly nave, metres Y up."""
from math import pi, sin, cos
import numpy as np
from .woolhall import block, brace, cut_stock


def tripod(t=.18):
    """Three separate birch blades; a single diamond drift grows toward the tail."""
    for i in (-1,0,1):
        a,b = (-.36,.36) if not i else sorted((i*.36,i*.8))
        m = cut_stock([-.64,-t,t,.64], [0,17,18-t,18+t,19,23], [a,b],
                      lambda j,k,l: (j,k)!=(1,2))
        x,y,z = m.vertices.T
        edge = (abs(y-18)<.5) & (abs(x)>.5)
        y[edge] = 18+.08*np.sign(y[edge]-18)
        hole = (abs(y-18)<.5) & (abs(x)<.5)
        u,v = x[hole].copy(),y[hole]-18
        scale = 1+.18*z[hole]
        x[hole] = (u-v)*scale
        y[hole] = 18+(u+v)*scale
        foot = y==0
        x[foot] += -11 if i else 11
        z[foot] += i*1.55
        x[y==23] += 3 if i else -3
        z[y==23] += i*.85
        yield 'blade',m
    m = block(-t,t,-t,t,-1.17,1.17)
    x,y,z = m.vertices.T
    u,v = x.copy(),y.copy()
    x[:] = (u-v)*(1+.18*z)
    y[:] = 18+(u+v)*(1+.18*z)
    yield 'drift',m


def hall():
    frame = list(tripod())
    for j in range(-6,7):
        z = 6*j
        for role,m in frame:
            yield role,m.copy().apply_translation([0,0,z])
        for i in (-1,0,1):
            s = 1 if i else -1
            for k in range(3):
                h = 20+k*.92
                tine = brace(s*(h-19)*.75,h,0,-s*(1.5-.24*k),1.65)
                tine.vertices[:,2] += z+i*(.58+.85*(tine.vertices[:,1]-19)/4)
                yield 'tine',tine
        for s in (-1,1):
            yield 'mast',block(s*12-.24,s*12+.24,0,4,z-.24,z+.24)
            yield 'knee',brace(s*12,2,z,-s*3,5)
    for s in (-1,1):
        for k in range(8):
            x = s*(12-k*1.5)
            h = 4+k*1.75
            yield 'plate',block(x-.21,x+.21,h,h+.38,-39,39)
        for i in range(-52,52):
            z = i*.75
            yield 'spar',brace(s*13.5,2.63,z,-s*13.5,15.75)
            for k in range(18):
                # Vent slots either side of the projecting crown blades.
                if k<4 and i%8 in (0,7,1,6):
                    continue
                a = .75*k
                m = block(*sorted((s*a,s*(a+.75))),18.56,18.72,z,z+.747)
                m.vertices[:,1] -= s*m.vertices[:,0]*7/6
                d = (abs(i%8-4)+k)%8
                role = ['blue','red','gold','red','blue'][d] if d<5 and k in range(6,12) else 'hide'
                yield ('red' if k==17 else 'blue' if k in (2,16) else role),m
        for j in range(-6,6):
            z = j*6
            if j in (-1,0):
                continue
            for k in range(19):
                y = k*.207
                yield 'wall',block(s*12-.13,s*12+.13,y,y+.2,z+.24,z+5.76)
        for j in range(-6,6):
            z = j*6
            if j%3==0:
                continue
            for k in range(6):
                x = s*(3.4+k*.83)
                h = .41+k*.28
                for dz in (.4,2.9,5.4):
                    yield 'foot',block(x-.15,x+.15,0,h,z+dz,z+dz+.21)
                for d in (-1,1):
                    yield 'bench',block(x+d*.14-.138,x+d*.14+.138,h,h+.13,z,z+5.97)
    for j in range(-5,6):
        z = 6*j
        for i in range(-6,7):
            x = i*.26
            yield 'walk',block(x-.129,x+.129,0,.14,z-3,z+3)


def weave(side, row, n=80):
    """Flats bear against alternate faces. Each span ends on a common radial plane."""
    def station(j):
        a = (j/n-.5)*1.65*pi
        u = np.array([-side*16*sin(a),0,27*cos(a)])
        return np.array([side*(37+16*cos(a)),0,27*sin(a)]), u/np.linalg.norm(u)
    for j in range(n+1):
        p,u = station(j)
        v = np.array([u[2],0,-u[0]])
        p += row*v*4
        m = block(-.1,.1,0,2.7,-.1,.1)
        x,y,z = m.vertices.T.copy()
        m.vertices[:] = p+x[:,None]*v+z[:,None]*u+y[:,None]*[0,1,0]
        yield 'stake',m
        if j:
            for k in range(12):
                h = .18+.19*k
                s = (-1)**(k+j)
                for l in range(2):
                    m = block(-.032,.032,h,h+.136,0,1)
                    x,y,z = m.vertices.T.copy()
                    start = prev+(-.1 if not l else .1)*tangent+(-s*.132+x[:,None])*normal
                    end = p-.1*u+(s*.132+x[:,None])*v
                    if not l:
                        end = start+.2*tangent
                    m.vertices[:] = np.where(z[:,None]==0,start,end)+y[:,None]*[0,1,0]
                    yield 'willow' if k%2 else 'bark',m
        prev,tangent,normal = p,u,v


def members():
    yield 'snow',block(-62,62,-.6,0,-44,44)
    yield from hall()
    for s in (-1,1):
        for row in (-1,0,1):
            yield from weave(s,row)
