"""The Golden Chain: tidal portal, twin watch galleries and a processional mole."""
import numpy as np
from .grammar import Bounds, paved_below


def harbour(c):
    z = c.z0 - c.narthex - c.outer

    def mass(x, v, width, depth, bottom, top, part, role='pier'):
        c.ashlar(role, (x, (bottom+top)/2, z+v), (width, top-bottom, depth), port=part)

    def ring(axis, along, cross, radius, spring, thickness, depth, name):
        c.arch('window_arch', axis, along, cross, radius, spring, thickness, 'port.'+name, depth)

    # The channel stays open to the seabed. Ten bonded transverse rings
    # carry a crenellated bridge between the two watch chambers.
    for i in range(10):
        ring('x', 0, z-39.6+.8*i, 3.4, 4.2, .6, .8, f'chain.{i}')
    mass(0,-36,8,8,8.2,8.6,'bridge','cornice')
    for v in (-39.7,-32.3):
        mass(0,v,8,.6,8.6,9.3,'parapet')
        for i in range(6):
            mass((i-2.5)*1.36,v,.85,.6,9.3,10.2,'merlon')

    for s in (-1,1):
        x = s*6
        mass(3.7*s,-36,.6,8,0,4.2,'abutment')
        mass(x,-36,4,8,0,3.7,'tower')
        c.slab('floor', x-2,x+2,z-40,z-32,3.7,3.9,1,port='guard')
        for t in (-1,1):
            mass(x+t*1.7,-36,.6,8,3.9,7.6,'cheek')
        # Narrow seaward shot slit and open landward end.
        if c.request.parameters.get('pharos'):
            mass(x,-39.6,2.8,.8,6.9,7.6,'lintel')
        else:
            for t in (-1,1):
                mass(x+t*.78,-39.6,1.24,.8,3.9,7.6,'loop')
            mass(x,-39.6,.32,.8,3.9,5,'sill')
            mass(x,-39.6,.32,.8,6.6,7.6,'lintel')
        for i in range(10):
            ring('x',x,z-39.6+.8*i,1.4,7.6,.6,.8,f'guard.{s}.{i}')
        mass(x,-36,4,8,9.6,12,'crown')
        mass(x,-36,4.5,8.5,12,12.4,'belt','cornice')
        for t in (-1,1):
            for i in range(6):
                mass(x+1.78*t,-36+(i-2.5)*1.46,.75,.95,12.4,13.8,'merlon')
            mass(x,-36+t*3.65,.95,.95,12.4,13.8,'merlon')

        mass(x,-21.5,4,21,0,3.7,'mole')
        c.slab('floor',x-2,x+2,z-32,z-11,3.7,3.9,1,port='walk')
        for t in (-1,1):
            for i in range(7):
                v = -30.5+3*i
                ring('z',z+v,x+t*1.65,1.15,6.3,.35,.7,f'walk.{s}.{t}.{i}')
                for end in (-1,1):
                    mass(x+t*1.65,v+end*1.325,.7,.35,3.9,6.3,'post')
                mass(x+t*1.65,v,.45,2.3,3.9,4.7,'rail')
        c.barrel('x',x,z-32,z-11,1.3,.7,spring=7.8,port='walk')

    mass(0,-9.5,16,3,0,3.7,'landing')
    c.slab('floor',-8,8,z-11,z-8,3.7,3.9,1,port='landing')
    for i in range(20):
        for v in (-16.85+.3*i,-2.15-.3*i):
            for x in (-1.5,-.5,.5,1.5):
                h = .48+.18*i
                mass(x,v,1,.3,0,h-.18,'bed')
                c.add('floor',(x,h-.09,z+v),(1,.18,.3),port='rise',course=i)
    c.slab('platform',-2,2,z-2,z-c.e,0,.2,1)
    c.slab('floor',-2,2,z-2,z,.2,.3,1)


def faults(c, boxes):
    """World-space boat envelope and continuous footways, also after GLB reload."""
    z = (c.z0-c.narthex-c.outer-c.z1-c.rb)/2
    lanes = [(-1.8,1.8,-40,-17,.3,4), (-.4,.4,-2,.5,.3,2),
             (-6.4,6.4,-10,-9,3.9,2), (-.4,.4,-11,-8,3.9,2)]
    for s in (-1,1):
        lanes.append((6*s-.4,6*s+.4,-39,-9,3.9,2))
    for i in range(20):
        for v in (-17+.3*i,-2.3-.3*i):
            lanes.append((-.4,.4,v,v+.3,.48+.18*i,2))
    lo, hi = np.asarray(boxes).transpose(1,0,2)
    for a,b,u,v,y,h in lanes:
        lane = Bounds((a,y,z+u),(b,y+h,z+v))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if any(lane.intersects(p) for p in near) or (h == 2 and not paved_below(lane,near)):
            yield lane
