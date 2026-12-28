"""Pearl bath: nine chambers over a common furnace and fourteen fire races."""
from copy import copy
from math import cos, pi, sin

import numpy as np

from .coursed import Lights, hull

X, Z = 43, -23.4
RACES = range(-13, 14, 2)
CELLS = [(i,j) for i in (-1,0,1) for j in (-1,0,1)]


def pierced(i,j,k,r):
    return r == 14 and k%8 in (3,4) or (i,j)==(0,0) and r==10 and k%4 in (1,2)


def cupola(m,i,j):
    # Loft the square into a circular curb; both skins follow the same
    # vertical meridians so that omitted pairs leave open light wells.
    x,z = X+10*i,Z+10*j
    base = 9 if not (i or j) else 7.5
    rise = 6 if not (i or j) else 3.4

    def edge(k):
        u,v = cos(k*pi/24),sin(k*pi/24)
        sec = 1/max(abs(u),abs(v))
        for n in range(5):
            t = n/4
            scale = sec*(1-t)+t
            yield [(x+a*scale*u,base+1.6*t,z+a*scale*v) for a in (4.5,5)]
        for n in range(1,15):
            q = n*pi/30
            yield [(x+a*cos(q)*u,base+1.6+(rise+b)*sin(q),z+a*cos(q)*v)
                   for a,b in ((4.5,0),(5,.48))]

    for k in range(48):
        rows = [a+b for a,b in zip(edge(k),edge(k+1))]
        for r,(a,b) in enumerate(zip(rows,rows[1:])):
            if not pierced(i,j,k,r):
                role = 'wall' if r<4 else 'faience' if r in (4,13,17) else 'bath_cap'
                m.mesh(role,hull(a+b),pearl=(i,j,k,r))


def pearl(mosque):
    m = copy(mosque)
    m.T,m.pitch = 1,.42
    # Each race exhausts at the front. A transverse firing chamber feeds
    # all fourteen from one arched mouth in the rear retaining wall.
    for n in range(31):
        z = Z+n-15
        for u in RACES:
            m.arch('flue','x',X+u,z,.74,1.2,.26,f'race.{u}.{n}',thick=1)
    for u in range(-14,15,2):
        m.row('flue','z',Z,X+u,31,.52,0,1.2)
    for s in (-1,1):
        m.row('wall','z',Z,X+s*14.88,31,1.24,0,2.2)
        m.row('wall','z',Z+16.5,X+s*14.75,2,1.5,0,2.2)
    mouth = Lights(0)
    mouth.arch(0,.85,0,1,.28,'stoking','door_arch')
    m.wall('wall','x',X,Z+18,31,0,2.2,mouth)
    for n in range(28):
        m.arch('flue','z',Z+16.5,X-13.5+n,1,.94,.26,f'feed.{n}',thick=1)
    for n in range(34):
        m.row('paving','x',X,Z+n-15,31,1,2.2,2.5)
    for n in range(15):
        x = 22.86+.32*n
        top = .12+2.38*(n+1)/15
        m.row('wall','z',Z,x,3,.32,0,top-.15)
        for u in (-1,0,1):
            m.add('column_base',(x,top-.075,Z+u),(.32,.15,1),pearl_step=(n,u))
    for u in (-1,0,1):
        m.row('paving','x',21.85,Z+u,1.7,1,0,.12)
    for axis in ('x','z'):
        for d in (-15,-5,5,15):
            cross = (Z if axis=='x' else X)+d
            along = X if axis=='x' else Z
            for n in (-1,0,1):
                lights = Lights(2.5)
                if abs(d)==5 or (axis,d,n)==('z',-15,0):
                    lights.arch(0,1 if n else 1.75,2.5,5,.32,f'pearl.{axis}.{d}.{n}','door_arch')
                else:
                    for a in (-2,2):
                        lights.arch(a,.6,4.3,5.6,.26,f'bubble.{axis}.{d}.{n}.{a}','window_arch')
                m.wall('wall',axis,along+10*n,cross,9,2.5,7.5,lights)
            if axis=='x':
                for u in (-15,-5,5,15):
                    m.row('wall',axis,along+u,cross,1,1,2.5,7.5)
            if abs(d)==5:
                m.row('wall',axis,along,cross,10 if axis=='x' else 9,1,7.5,9)
    for i,j in CELLS:
        cupola(m,i,j)
        if not (i and j):
            continue
        x,z = X+10*i,Z+10*j
        for s in (-1,1):
            for a in (-2,2):
                m.row('column_base','x',x+a,z+s*3.9,1.9,1.2,2.5,3)
                m.row('faience','x',x+a,z+s*4.43,2,.14,3,4)
                for b in (-1,1):
                    m.add('column_base',(x+a+b*.46,3.25,z+s*3.8),(.16,.5,1.08))
                    m.add('column_base',(x+a,3.25,z+s*3.8+b*.46),(.76,.5,.16))
                m.add('finial',(x+a,3.85,z+s*4.1),(.1,.1,.52),tap=(i,j,s,a))
    for k in range(16):
        points = [(X+r*cos(q*pi/8),h,Z+r*sin(q*pi/8)) for q in (k,k+1)
                  for r in (0,2.3) for h in (2.5,3.17)]
        m.mesh('column_base',hull(list(dict.fromkeys(points))),navel=k)


def intact(ps):
    keys = {p.parameters['opening_id'] for p in ps if p.parameters.get('keystone')}
    required = {'pearl.gate','stoking','pearl.z.-15.0',*(f'feed.{n}' for n in range(28)),
                *(f'race.{u}.{n}' for u in RACES for n in range(31)),
                *(f'pearl.{axis}.{d}.{n}' for axis in 'xz' for d in (-5,5) for n in (-1,0,1))}
    if not required <= keys:
        return False
    for tag,expected in [('pearl_step',{(n,u) for n in range(15) for u in (-1,0,1)}),('navel',set(range(16))),
                         ('tap',{(i,j,s,a) for i,j in CELLS if i*j for s in (-1,1) for a in (-2,2)}),
                         ('pearl',{(i,j,k,r) for i,j in CELLS for k in range(48) for r in range(18)
                                   if not pierced(i,j,k,r)})]:
        if {p.parameters[tag] for p in ps if tag in p.parameters} != expected:
            return False
    return True


def faults(boxes):
    b = np.asarray(boxes)
    def hit(x,y,z,w,h,d):
        lo,hi = (X+x-w,y,Z+z-d),(X+x+w,y+h,Z+z+d)
        return np.any(np.all((b[:,0]<hi)&(b[:,1]>lo),axis=1))
    if hit(-27,.13,0,6.69,2,.55):
        yield 'gate'
    for n in range(15):
        if hit(-20.14+.32*n,.13+2.38*(n+1)/15,0,.15,2,.55):
            yield 'step',n
    for s in (-1,1):
        if hit(0,2.51,s*10,11,2,.56) or hit(s*10,2.51,0,.56,2,11):
            yield 'cells',s
        if hit(0,2.51,s*3.35,3.95,2,.55) or hit(s*3.35,2.51,0,.55,2,3.95):
            yield 'circuit',s
        if hit(0,2.51,s*6.5,.55,2,3.5):
            yield 'axial',s
    if hit(-9.5,2.51,0,6.5,2,.55) or hit(7,2.51,0,4,2,.55):
        yield 'entry'
    if hit(0,.1,16.5,13.5,.75,.5) or hit(0,.1,17.7,.5,.75,1.3):
        yield 'furnace'
    for u in RACES:
        if hit(u,.1,0,.5,.8,16.55):
            yield 'race',u
    for i,j in CELLS:
        if hit(i*10,4,j*10,.21,14,.21):
            yield 'oculus',i,j
