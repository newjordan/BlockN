"""Zeuxippos — a suspended hot room between castellated settling towers."""
from collections import Counter
from math import pi, sin, cos
import numpy as np
from .historic import sector_mesh
from .stone_routes import blocked


def origin(c):
    return (c.z0-c.narthex-c.outer-c.z1-c.rb)/2-18


def thermae(c):
    z = c.z0-c.narthex-c.outer-18

    def bed(x,v,w,d,a,b,part='wall',role='pier'):
        c.ashlar(role,(x,(a+b)/2,z+v),(w,b-a,d),thermae=part)

    def wedge(part,x,v,i,n,r,t,a,b,role='partition',top=None):
        R = r if top is None else top
        c.mesh(role,sector_mesh(x,z+v,r,r+t,2*pi*i/n,2*pi*(i+1)/n,a,b,R,R+t),
               thermae=part,course=round(((a+b)/2-c.y_f)/c.pitch))

    # Pilae carry square spring tables, then the two-way joints of the suspensura.
    c.slab('floor',-9,9,z-9,z+9,0,.3,1,thermae='sole')
    for x in range(-8,9,2):
        for v in range(-8,9,2):
            for j in range(8):
                w = 1.2 if j in (0,7) else .72
                c.add('pier',(x,.5+.4*j,z+v),(w,.4,w),thermae='pila')
            c.slab('floor',x-1,x+1,z+v-1,z+v+1,3.5,3.9,1,thermae='table')
    bed(0,17,5,2,0,.3)
    bed(0,15.5,5,1,0,.3)
    for j in range(20):
        bed(0,14.85-.3*j,4,.3,0,.3+.18*(j+1),'approach','floor')

    # Four open portals, sixteen clerestory slits and an unsealed steam eye.
    for i in range(64):
        for j in range(20):
            if (j<8 and i%16 in (0,1,14,15)) or (13<=j<18 and i%4==1):
                continue
            y = 3.9+.45*j
            band = j in (8,12,18,19)
            wedge('drum',0,0,i,64,7,1.25 if band else 1,y,y+.45,'cornice' if band else 'partition')
        for j in range(16):
            a,b = j*pi/35,(j+1)*pi/35
            wedge('cupola',0,0,i,64,7*cos(a),.86,12.9+7*sin(a),12.9+7*sin(b),
                  'cornice' if i%8==0 else 'roof',7*cos(b))
        wedge('eye',0,0,i,64,7*cos(16*pi/35),.86,12.9+7*sin(16*pi/35),20.35,'cornice')
        wedge('plunge',0,0,i,64,2.4,.44,3.9,4.7,'column_shaft')
    for s in (-1,1):
        # Twin praefurnia project from the exposed service face.
        for j in range(5):
            v = -9.5-j
            for t in (-1,1):
                bed(4*s+t*1.25,v,.5,1,0,1.9)
            c.arch('window_arch','x',4*s,z+v,1,1.9,.5,f'bath.fire.{s}.{j}',1)
            for t in (-1,1):
                bed(4*s+t*.7,v,.6,1,0,.5,'hearth','roof')
        # Access from either lateral portal, bypassing the tank on its outer walk.
        X = 13*s
        bed(X,4,8,12,0,3.9)
        bed(X,-6,8,8,0,9.5)
        c.slab('floor',X-4,X+4,z-10,z-2,9.5,9.9,1,thermae='walk')
        for j in range(32):
            h = 3.9+6*(j+1)/32
            v = 8-(j+.5)*10/32
            bed(X,v,2,10/32,3.9,h-.12)
            for k in (-.5,.5):
                c.add('floor',(X+k,h-.06,z+v),(1,.12,10/32),thermae='step')
            for t in (-1,1):
                bed(X+t*1.2,v,.4,10/32,3.9,h+1,'rail')
        for j in range(3):
            for i in range(24):
                wedge('tank',X,-6,i,24,1.85,.45,9.9+j*.5,10.4+j*.5,'column_shaft')
        for t in (-1,1):
            for j in range(6):
                bed(X+3.65*t,-9.4+j*1.35,.7,.8,9.9,11.5,'tooth')
            bed(X+3.65*t,-6,.7,8,9.9,10.6)
            bed(X+2.25*t,-9.65,2.1,.7,9.9,11.1)
        # Lead-lined outlet drops against tower, crosses the gap to a wall fountain.
        bed(X,-3.9,.5,.5,8.5,10.8,'drain','roof')
        bed(11*s,-3.9,4,.5,8.5,9,'drain','roof')
        bed(7*s,-3.9,4,.5,8.5,9,'drain','roof')
        bed(5*s,-3.9,.5,.5,5.7,8.5,'drain','roof')
        for i in range(16):
            wedge('basin',4.6*s,-3.5,i,16,.72,.38,3.9,4.85,'cornice')
        # Five lower spans divide into ten arches beneath each open specus.
        for level,count,pitch,r,t,a,b in [(0,5,6,2.4,.6,0,3.6),(1,10,3,1.1,.4,7,9.5)]:
            for j in range(count):
                v = -10-(j+.5)*pitch
                for end in (-1,1):
                    bed(X,v+end*(r+t/2),2,t,a,b)
                for offset in (-.5,.5):
                    c.arch('window_arch','z',z+v,X+offset,r,b,t,f'bath.{s}.{level}.{j}.{offset}',1)
                bed(X,v,2,pitch,b+r+t,b+r+t+.4,'string','cornice')
        for j in range(32):
            v = -39.5+j
            bed(X,v,2,1,11.4,11.7,'invert','floor')
            for t in (-1,1):
                c.add('pier',(X+t*.84,12,z+v),(.32,.6,1),thermae='lip')
        bed(X,-9,2,2,9.9,11.4)


def intact(parts):
    counts = Counter(p.parameters.get('thermae') for p in parts)
    keys = {p.parameters['opening_id'] for p in parts if p.parameters.get('keystone')
            and str(p.parameters.get('opening_id')).startswith('bath.')}
    return len(keys)==70 and all(counts[k]==n for k,n in dict(
        pila=648,table=324,drum=1072,cupola=1024,eye=64,plunge=64,step=128,
        invert=128,drain=30,tank=144,walk=128,lip=128,basin=32,sole=324).items())


def route():
    for j in range(20):
        yield 0,14.85-.3*j,.3+.18*(j+1)
    for v in np.arange(9,3.4,-.25):
        yield 0,v,3.9
    for a in np.arange(0,2*pi,.06):
        yield 3.5*cos(a),3.5*sin(a),3.9
    for s in (-1,1):
        for x in np.arange(3.5,10.6,.25):
            yield s*x,0,3.9
        for v in np.arange(0,8,.25):
            yield s*10.5,v,3.9
        for x in np.arange(10.5,13.1,.25):
            yield s*x,8.5,3.9
        for j in range(32):
            yield s*13,8-(j+.5)*10/32,3.9+6*(j+1)/32
        for x in np.arange(13,16.1,.25):
            yield x*s,-2.75,9.9
        for v in np.arange(-2.75,-9.1,-.25):
            yield 16*s,v,9.9
    for x in range(-7,8,2):
        for v in np.arange(-8.75,9,.25):
            yield x,v,.3


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z+17]-[0,0,z],route())
