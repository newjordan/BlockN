"""Pharos — six circuits of a square oil road over the harbour throat."""
from collections import Counter
from math import pi, cos, sin
import numpy as np
from .historic import hull, sector_mesh


def turn(k,x,v):
    return ((x,v),(-v,x),(-x,-v),(v,-x))[k%4]


def lighthouse(c):
    z = c.z0-c.narthex-c.outer-50

    def bed(x,v,w,d,y,h,part='bed',role='pier'):
        c.ashlar(role,(x,y+h/2,z+v),(w,h,d),pharos=part)

    def arch(x,v,r,y,t,d,key,axis='x'):
        a,b = (x,z+v) if axis=='x' else (z+v,x)
        c.arch('window_arch',axis,a,b,r,y,t,'pharos.'+key,d)

    # Three parallel barrels share the level of the tower footing.
    for j in range(20):
        arch(0,j-9.5,3.4,6,.6,1,f'gate.{j}')
    for s in (-1,1):
        bed(3.7*s,0,.6,20,0,6)
        bed(7*s,0,6,20,0,3.6)
        bed(7*s,0,6,20,3.6,.3,'store','floor')
        bed(4.3*s,0,.6,20,3.9,3.1)
        bed(9.7*s,-2,.6,16,3.9,3.1)
        arch(9.7*s,8,1.5,5,.5,.6,f'door.{s}','z')
        for v in (6.25,9.75):
            bed(9.7*s,v,.6,.5,3.9,1.1)
        for j in range(20):
            arch(7*s,j-9.5,2.4,7,.6,1,f'oil.{s}.{j}')
        for j in range(10):
            x,v = 8.45*s,-8.8+1.5*j
            for y,r,R,h in [(3.9,.28,.54,.5),(4.4,.54,.54,.55),(4.95,.54,.23,.36),(5.31,.23,.23,.18)]:
                for i in range(8):
                    c.mesh('roof',sector_mesh(x,z+v,r-.08,r,i*pi/4,(i+1)*pi/4,y,y+h,R-.08,R),pharos='jar')
        # Quayside stairs bypass the barrel crowns.
        bed(11.5*s,8,3,4,0,3.9)
        bed(11.5*s,-8,3,4,0,10.5)
        for j in range(36):
            v,y = 6-(j+.5)/3,3.9+6.6*(j+1)/36
            bed(11.5*s,v,3,1/3,0,y-.16)
            for k in (-1,0,1):
                c.add('floor',(11.5*s+k,y-.08,z+v),(1,.16,1/3),pharos='step')
            bed(12.8*s,v,.4,1/3,y,1)
    c.slab('floor',-10,10,z-10,z+10,10,10.5,1,pharos='deck')
    c.shell('partition',-4,4,z-4,z+4,10.5,34,.8,pharos='core')
    c.slab('floor',-4,4,z-4,z+4,34,34.5,1,pharos='summit')

    # Each quarter turn climbs one metre. Flat corner platforms tie the
    # inclined courses into the outer arcade and the banded central shaft.
    for k in range(24):
        y = 10.5+k
        x,v = turn(k,5.25,5.25)
        c.slab('floor',x-1.25,x+1.25,z+v-1.25,z+v+1.25,y+.6,y+1,1.25,pharos='turn')
        for j in range(8):
            for r in (4,5.25,6.25):
                rail = r==6.25
                points = []
                for u in (j,j+1):
                    for w in (r,6.5 if rail else r+1.25):
                        x,v = turn(k,w,u-4)
                        for h in ((0,.94) if rail else (-.4,0)):
                            points.append((x,y+u/8+h,z+v))
                c.mesh('cornice' if rail else 'floor',hull(points),pharos='rail' if rail else 'grade',flight=k)
        a = 10.5+4*(k//4)
        for j in (-2,2):
            x,v = turn(k,6.85,j)
            arch(x,v,1.55,a+1.6,.45,.7,f'gallery.{k}.{j}','x' if k%2 else 'z')
            for t in (-1,1):
                x,v = turn(k,6.85,j+t*1.775)
                bed(x,v,*( (.45,.7) if k%2 else (.7,.45)),a,1.6)
        x,v = turn(k,6.85,0)
        bed(x,v,*((8,.7) if k%2 else (.7,8)),a+3.6,.4,'belt','cornice')
        for j in (-1,1):
            x,v = turn(k,6.85,j*(5.6 if j<0 else 5.25))
            width = 3.2 if j<0 else 2.5
            size = (width,.7) if k%2 else (.7,width)
            if k==0 and j==-1:
                bed(x,v,*size,a+3,1)
                bed(6.85,-6.85,.7,.7,a,3)
            else:
                bed(x,v,*size,a,4,'corner','partition')
    c.slab('floor',4,6.5,z-4,z+1,34.1,34.5,1,pharos='bridge')
    c.shell('cornice',-7.2,7.2,z-7.2,z+7.2,34.5,35.5,.7)
    bed(5.25,.85,2.5,.3,34.5,1)
    for x,v,w,d in [(0,3.85,8,.3),(0,-3.85,8,.3),(-3.85,0,.3,7.4),(3.85,2.35,.3,2.7)]:
        bed(x,v,w,d,34.5,1)
    # Octagonal baldachin above a flared fire basket, open smoke vent.
    for i in range(8):
        a = pi*i/4+pi/8
        x,v = 3.65*cos(a),3.65*sin(a)
        for y,w,h in [(34.5,.95,.5),(35,.65,4),(39,1.1,.5)]:
            bed(x,v,w,w,y,h,'post','column_shaft')
        for j in range(9):
            r = 4.6-.4*j
            c.mesh('roof',sector_mesh(0,z,r-.65,r,a,a+pi/4,39.5+j*.42,39.92+j*.42,
                                      r-1.05,r-.4,segments=1),pharos='hood')
        c.mesh('finial',sector_mesh(0,z,.62,.8,a,a+pi/4,34.5,36,1.18,1.36),pharos='basket')
    bed(0,0,1,1,34.5,1,'hearth','vault')


def intact(parts):
    counts = Counter(p.parameters.get('pharos') for p in parts)
    keys = {p.parameters['opening_id'] for p in parts if p.parameters.get('keystone')
            and str(p.parameters.get('opening_id')).startswith('pharos.')}
    return len(keys)==110 and all(counts[k]==n for k,n in dict(
        grade=384,rail=192,turn=96,step=216,hood=72,basket=8,jar=640,summit=64).items())


def route():
    for s in (-1,1):
        for v in np.arange(-9,11,.5):
            yield 6.5*s,v,3.9
        for x in np.arange(6.5,11.6,.5):
            yield x*s,8,3.9
        for v in (7.5,7,6.5):
            yield 11.5*s,v,3.9
        for j in range(36):
            yield 11.5*s,6-(j+.5)/3,3.9+6.6*(j+1)/36
        for x in np.arange(11.5,7.4,-.5):
            yield x*s,-7.5,10.5
    for v in np.arange(-7.5,-5,.25):
        yield 8,v,10.5
    for x in np.arange(8,5.1,-.25):
        yield x,-5.25,10.5
    for k in range(24):
        for u in np.arange(-5.25,5.26,.5):
            yield *turn(k,5.25,u),10.5+k+min(1,max(0,(u+4)/8))
    for v in np.arange(-5.25,.1,.25):
        yield 5.25,v,34.5
    for x in np.arange(5.25,1.9,-.25):
        yield x,0,34.5


def faults(tri,z):
    from .stone_routes import blocked
    tri = tri[tri[:,:,2].min(1)<z+11.1]-[0,0,z]
    if ((abs(tri[:,:,0]).min(1)<1.8)&(tri[:,:,1].min(1)<4.3)&(tri[:,:,2].min(1)<10)).any():
        yield 'sea gate'
    yield from blocked(tri,route())
