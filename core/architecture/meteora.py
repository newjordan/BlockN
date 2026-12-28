"""Meteora — high lavra on a stepped scarp, with a draw court above three cisterns."""
from collections import Counter
import numpy as np
from .grammar import Bounds, paved_below


DATUM = 31.3


def west(c):
    return (c.z0-c.narthex-c.outer-c.z1-c.rb)/2


def lavra(c):
    z = c.z0-c.narthex-c.outer
    width = max(18, c.W/2+c.choir_radius+1)
    end = c.z1+c.rb-z+2

    def bed(x,v,w,d,a,b,part='rock',role='pier'):
        c.ashlar(role,(x,(a+b)/2,z+v),(w,b-a,d),lavra=part)

    def key(axis,x,v,r,y,t,d,name):
        a,b = (x,z+v) if axis=='x' else (z+v,x)
        c.arch('window_arch',axis,a,b,r,y,t,'lavra.'+name,d)

    # Outcrop represented by its exposed strata; retreat on three sides.
    for j in range(4):
        w = width+3-j
        top = -31.3+7.825*(j+1)
        c.shell('platform',-w,w,z-24,z+end+3-j,top-7.825,top,.8,lavra='scarp')
        if j<3:
            for s in (-1,1):
                bed(s*(w-1.3),(end-j-21)/2,1, end+1.4-j,top-.6,top)
            bed(0,end+1.7-j,2*w-3.6,1,top-.6,top)
    c.slab('platform',-width+.8,width-.8,z-23.2,z+end-.8,-.5,0,1.6,
           cutouts=[(-10,10,z-21,z-3)])
    c.slab('platform',-width,width,z-24,z-c.e,0,.2,1.5,cutouts=[(-1,1,z-13,z-11)])
    c.slab('floor',-width,width,z-24,z,.2,.3,1,cutouts=[(-1,1,z-13,z-11)])

    # Three communicating excavations: arched transverse openings in both septa.
    c.slab('floor',-10,10,z-21,z-3,-8.6,-8.1,1,lavra='lining')
    for s in (-1,1):
        bed(0,-12+8.5*s,20,1,-8.1,0)
        bed(9.5*s,-12,1,16,-8.1,0)
        bed(8.7*s,-12,.6,16,-8.1,-3.1)
        for j in range(4):
            v = -18+4*j
            for t in (-1,1):
                bed(3*s,v+t*1.75,1.2,.5,-8.1,-5.1)
            key('z',3*s,v,1.5,-5.1,.5,1.2,f'link.{s}.{j}')
    for x in (-6,0,6):
        for j in range(16):
            if not x and j in (7,8):
                for s in (-1,1):
                    bed(2*s,j-19.5,2,1,-3.1,-.1,'throat')
            else:
                key('x',x,j-19.5,2.4,-3.1,.6,1,f'tank.{x}.{j}')
    c.slab('platform',-9,9,z-20,z-4,-.1,0,1,cutouts=[(-1,1,z-13,z-11)])
    c.shell('cornice',-1.4,1.4,z-13.4,z-10.6,.3,1.2,.4,lavra='curb')

    # Paired cloister walks flanking the draw court.
    for s in (-1,1):
        x = 12*s
        for t in (-1,1):
            for j in range(5):
                v = -20+4*j
                for u in (-1,1):
                    bed(x+t*2.7,v+u*1.75,.6,.5,.3,3.3)
                key('z',x+t*2.7,v,1.5,3.3,.5,.6,f'walk.{s}.{t}.{j}')
        for j in range(20):
            key('x',x,j-21.5,2.4,5.3,.6,1,f'roof.{s}.{j}')
        bed(x,-12,6.4,20.4,8.3,8.6,'coping','cornice')

    # Ravine viaduct; common horizontal impost, stepped masonry above the crowns.
    for x in (-8,0,8):
        for s in (-1,1):
            bed(x+3.7*s,-28,.6,8,-31.3,-25.9)
        for j in range(8):
            key('x',x,j-31.5,3.4,-25.9,.6,1,f'gulf.{x}.{j}')
    for x,v,d,y in [(-14,-30,4,-21.3),(14,-28,8,-10.5),(-14,-26,4,.3)]:
        bed(x,v,4,d,-31.3,y-.3)
        bed(x,v,4,d,y-.3,y,'turn','floor')
        bed(x+np.sign(x)*1.8,v,.4,d,y,y+1)
    for j in range(2):
        v = -30+4*j
        for i in range(60):
            x = (1-2*j)*(.4*i-11.8)
            h = -21.3+.18*(60*j+i+1)
            bed(x,v,.4,4,-21.9,h-.18)
            for k in range(4):
                c.add('floor',(x,h-.09,z+v+k-1.5),(.4,.18,1),lavra='step')
            for s in (-1,1):
                bed(x,v+1.8*s,.4,.4,h,h+1,'rail')

    for p in c.placements:
        x,y,v = p.position
        p.position = (x,y+DATUM,v)


def intact(parts):
    counts = Counter(p.parameters.get('lavra') for p in parts)
    keys = {p.parameters['opening_id'] for p in parts if p.parameters.get('keystone')
            and str(p.parameters.get('opening_id')).startswith('lavra.')}
    return len(keys)==138 and counts['step']==480 and counts['lining']==360 and counts['curb']>0


def faults(c,boxes):
    z = west(c)
    lanes = [(-14.5,-13.5,-32,-30,-21.3),(-15,-12,-30.5,-29.5,-21.3),(12,15,-30.5,-29.5,-10.5),
             (13,15,-30,-26,-10.5),(12,15,-26.5,-25.5,-10.5),
             (-15,-12,-26.5,-25.5,.3),(-14.5,-13.5,-26,-23,.3),
             (-14,1,-23.6,-22.6,.3),(-.5,.5,-23,-14,.3),(-.5,.5,-10,.5,.3),
             (-3,0,-15,-14,.3),(-3,-2,-15,-9,.3),(-3,0,-10,-9,.3)]
    for x in (-12,12):
        lanes.append((x-.5,x+.5,-23,-1,.3))
    for j in range(2):
        for i in range(60):
            a = -12+.4*(59-i if j else i)
            lanes.append((a,a+.4,-30.5+4*j,-29.5+4*j,-21.3+.18*(60*j+i+1)))
    for x in (-6,0,6):
        lanes.append((x-1,x+1,-20,-4,-8.1))
    for v in (-18,-14,-10,-6):
        lanes.append((-6,6,v-.5,v+.5,-8.1))
    lo,hi = (np.asarray(boxes)-[0,DATUM,0]).transpose(1,0,2)
    for a,b,u,v,y,h in [(*lane,2) for lane in lanes]+[(-.9,.9,-12.9,-11.1,-8.1,10.1)]:
        lane = Bounds((a,y,z+u),(b,y+h,z+v))
        ids = np.flatnonzero(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if any(lane.intersects(p) for p in near) or not paved_below(lane,near):
            yield lane
