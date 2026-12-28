"""Horrea of Annonaria — screw roads cantilevered from six grain drums."""
from collections import Counter
from math import pi, cos, sin
import numpy as np
from .historic import sector_mesh
from .stone_routes import blocked

A = pi/24


def origin(c):
    return (c.z0-c.narthex-c.outer-c.z1-c.rb)/2-6


def silos():
    for side in (-1,1):
        for turns in (2,3,4):
            yield side,16-17*turns,turns


def horrea(c):
    start = len(c.placements)
    z = c.z0-c.narthex-c.outer-6

    def bed(x,v,w,d,a,b,part='revetment',role='pier'):
        c.ashlar(role,(x,(a+b)/2,z+v),(w,b-a,d),horrea=part)

    bed(0,-4.5,60,9,-3.3,-.4)
    c.slab('floor',-30,30,z-9,z,-.4,0,1,horrea='apron')
    for s in (-1,1):
        c.slab('floor',20*s-10,20*s+10,z-68,z-9,-.4,0,1,horrea='quay')
        bed(20*s,-38.5,20,59,-3.3,-.4)
        bed(29.5*s,-38.5,1,59,0,2.4)
        for j in range(29):
            bed(29.5*s,-10-2*j,1,1,2.4,3.45,'merlon')

    c.slab('floor',-10,10,z-68,z-9,-3.3,-3,1,horrea='basin')

    for s,v,n in silos():
        h = 4*n

        def stone(kind,i,r,t,y,Y,role='partition',top=None,rise=0):
            a = i*A + (pi if s<0 else 0)
            R = r if top is None else top
            mesh = sector_mesh(20*s,z+v,r,r+t,a,a+A,y,Y,R,R+t)
            if rise:
                # Match both radial seams exactly, including the middle chord.
                mesh.vertices[:,1] += rise*np.tile(np.repeat([0,.5,1],2),2)
            c.mesh(role,mesh,horrea=kind,silo=s*n,course=int(y/.5))

        for i in range(48):
            for j in range(2*h+9):
                if (2*h<=j<2*h+6 and i>=44) or (2*h+1<=j<2*h+5 and i%6==2):
                    continue
                band = j%8==7
                stone('drum',i,4,.99,j/2,(j+1)/2,
                      'cornice' if band else 'partition')
            for j in range(12):
                a,b = j*pi/26,(j+1)*pi/26
                stone('shell',i,4*cos(a),.68,h+4.5+4*sin(a),h+4.5+4*sin(b),
                      'cornice' if i%6==0 else 'roof',4*cos(b))
            stone('vent',i,4*cos(b),.68,h+4.5+4*sin(b),h+9,'cornice')
            # Open charging gallery looks down into a tapering stone funnel.
            stone('walk',i,2,2,h-.4,h,'floor')
            stone('curb',i,2,.25,h,h+.85,'cornice')
            for j in range(7):
                stone('hopper',i,.4+.46*j,.34,.6+.7*j,1.3+.7*j,'column_shaft',.86+.46*j)
            stone('outlet',i,.4,.34,0,.6,'cornice')
        for i in range(48*n):
            y = min(i,48*n-4)*h/(48*n-4)
            dy = h/(48*n-4) if i<48*n-4 else 0
            stone('grade',i,4.99,2.01,y-.32,y,'floor',rise=dy)
            stone('rail',i,6.76,.24,y,y+.92,'cornice',rise=dy)
            if y>=.9:
                stone('corbel',i,4.99,.22,y-.9,y-.32,'pier',6.49)

    # Water bridge at the harbour mouth. Three navigation arches and four
    # land arches under fourteen distributing bays and a continuous trough.
    for level,count,pitch,r,t,a,b in [(0,7,6,2.4,.6,-3,4),(1,14,3,1.1,.4,7.4,10)]:
        for j in range(count):
            x = -21+(j+.5)*pitch
            for end in (-1,1):
                X = x+end*(r+t/2)
                bed(X,-64,t,3,0 if level==0 and abs(X)>10 else a,b)
            for k in (-1,0,1):
                c.arch('window_arch','x',x,z-64+k,r,b,t,f'annona.{level}.{j}.{k}',1)
            bed(x,-64,pitch,3,b+r+t,b+r+t+.4,'string','cornice')
    bed(0,-64,42,3,11.9,12.2,'invert','floor')
    for s in (-1,1):
        bed(0,-64+s*1.25,42,.5,12.2,13,'lip')
        bed(24*s,-64,6,6,0,11.9)
        for i in range(6):
            for j in range(6):
                if i in (0,5) or j in (0,5):
                    if i==0 and j in (2,3):
                        continue
                    bed((21.5+i)*s,-66.5+j,1,1,11.9,14+(i+j)%2,'crown')

    for j in range(18):
        bed(0,5.25-.3*j,5,.3,-3.3,-3+(j+1)/6,'step','floor')
    bed(0,5.7,5,.6,-3.3,-3,'threshold','floor')
    for p in c.placements[start:]:
        x,y,Z = p.position
        p.position = x,y+3.3,Z


def intact(parts):
    counts = Counter((p.parameters.get('silo'),p.parameters.get('horrea')) for p in parts)
    keys = {p.parameters['opening_id'] for p in parts if p.parameters.get('keystone')
            and str(p.parameters.get('opening_id')).startswith('annona.')}
    return len(keys)==63 and counts[None,"invert"]>0 and all(counts[s*n,k]==m for s,v,n in silos() for k,m in dict(
        grade=48*n,rail=48*n,walk=48,curb=48,shell=576,vent=48,hopper=336,outlet=48,
        drum=48*(8*n+9)-52).items())


def local_route():
    for j in range(18):
        yield 0,5.25-.3*j,-3+(j+1)/6
    for v in np.arange(0,-5,-.25):
        yield 0,v,0
    for s in (-1,1):
        for x in np.arange(0,28.1,.4):
            yield s*x,-5,0
        for v in np.arange(-5,-61,-.25):
            yield s*28,v,0
    for s,v,n in silos():
        for x in np.arange(28,25.9,-.2):
            yield s*x,v-s*.25,0
        for i in range(n*48):
            a = (i+.5)*A
            yield s*(20+6*cos(a)),v+s*6*sin(a),4*n*min(i+.5,n*48-4)/(n*48-4)
        for r in np.arange(6,2.9,-.2):
            yield s*(20+r*cos(-2*A)),v+s*r*sin(-2*A),4*n
        for i in range(96):
            yield 20*s+3*cos(i*A/2),v+3*sin(i*A/2),4*n
    for x in (-6,0,6):
        for v in np.arange(-67.8,-9.2,.4):
            yield x,v,-3


def route():
    for x,v,y in local_route():
        yield x,v,y+3.3


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z+6]-[0,0,z],route())
