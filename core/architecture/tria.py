"""Tria: a covered head tank overlooking the western harbour landing."""
from collections import Counter
from copy import copy
from math import cos, sin, pi

import numpy as np

from .coursed import Lights
from .grammar import Bounds, paved_below
from .historic import hull

X = -38
GAUGES = ((-3,1), (0,1.5), (3,2))


def centre(c):
    return (c.z0-c.narthex-c.outer-c.z1-c.rb)/2-24


def castellum(church):
    c = copy(church)
    c.T = 1
    z = c.z0-c.narthex-c.outer-24

    def bed(x,v,w,d,a,b,role='pier'):
        c.ashlar(role,(X+x,(a+b)/2,z+v),(w,b-a,d),tank='bed')

    def ring(axis,x,v,r,y,t,d,key):
        along,cross = (X+x,z+v) if axis=='x' else (z+v,X+x)
        c.arch('window_arch',axis,along,cross,r,y,t,'tria.'+key,d)

    # Four open boathouses under the reservoir, with common spring piers.
    for i in range(4):
        x = i*5-7.5
        for s in (-1,1):
            bed(x+s*2.25,0,.5,20,0,9)
        for j in range(20):
            ring('x',x,j-9.5,2,9,.5,1,f'base.{i}.{j}')
    c.slab('floor',X-10,X+10,z-10,z+10,11.5,11.9,1,tank='basin')

    # Six spans, four bonded rings across each, carry the supply specus.
    for j in range(6):
        v = -13-6*j
        for s in (-1,1):
            bed(0,v+2.65*s,4,.7,0,8.5)
        for k in range(4):
            ring('z',k-1.5,v,2.3,8.5,.7,1,f'feed.{j}.{k}')
    bed(0,-28,4,36,11.5,12.1,'cornice')
    for s in (-1,1):
        bed(1.5*s,-28,1,36,12.1,13.6)
        bed(5.5*s,0,1,18,11.9,13.6)
        lights = Lights(11.9)
        for i in range(5):
            lights.arch((i-2)*3.6,.7,14,16,.35,f'tria.slit.{s}.{i}','window_arch')
        c.wall('choir_wall','z',z,X+s*9.5,18,11.9,19,lights)
        for j in range(10):
            bed(10.4*s,j*2-9,.8,1,0,19)
            bed(10.4*s,j*2-9,1,1,19,20,'cornice')

    rear = Lights(11.9)
    rear.arch(0,1,12.1,14,.5,'tria.in','window_arch')
    front = Lights(11.9)
    for s in (-1,1):
        front.arch(7.5*s,1,11.9,15,.4,f'tria.door.{s}','window_arch')
    for x,w in GAUGES:
        front.arch(x,w/2,12.3,14,.35,f'tria.out.{x}','window_arch')
        c.add('column_base',(X+x,12.1,z+10.25),(w,.4,.5),tank='lip')
    for v,openings in [(-9.5,rear),(9.5,front)]:
        c.wall('choir_wall','x',X,z+v,20,11.9,19,openings)

    # Stepped square-to-round transition; each meridian ends on the drum.
    def edge(k,j):
        a = k*pi/32
        u,v = cos(a),sin(a)
        scale = (1-j/10)/max(abs(u),abs(v))+j/10
        return [(X+r*u*scale,19+.45*j,z+r*v*scale) for r in (9,10)]
    for k in range(64):
        for j in range(10):
            c.mesh('pier',hull(edge(k,j)+edge(k+1,j)+edge(k,j+1)+edge(k+1,j+1)),tank='hood')
    windows = [(k*pi/12,24,.58,25.6,.28,f'tria.light.{k}') for k in range(24)]
    c.curved('choir_wall',(X,z),10,23.5,27,windows,thick=1)
    c.radial('cornice',(X,z),9,10.3,27,27.4)
    peak,r = c.dome('conch',(X,z),27.4,10,.75,tank='shell')
    c.mesh('column_base',hull([(X+r*cos(a),y,z+r*sin(a)) for a in np.arange(24)*pi/12
                        for y in (peak,peak+.25)]),tank='cap')

    # Free drop between the three lips and the high inspection bridge.
    for s in (-1,1):
        bed(7.5*s,11.5,5,3,0,11.5)
        bed(7.8*s,14.5,4.4,3,0,5.9)
        bed(7.5*s,14.5,5,3,11.5,11.9,"floor")
        bed(7.8*s,14.5,4.4,3,5.9,11.5)
        bed(7.5*s,11.5,5,3,11.5,11.9,'floor')
        bed(5.25*s,11.5,.5,3,11.9,13)
    for j in range(3):
        ring('x',0,13.5+j,5,5.9,.6,1,f'bridge.{j}')
        for s in (-1,1):
            bed(5.3*s,13.5+j,.6,1,0,5.9)
    bed(0,14.5,10,3,11.5,11.9,'floor')
    bed(0,13.25,10,.5,11.9,13)
    for j in range(5):
        x = 4*j-8
        for s in (-1,1):
            bed(x+1.75*s,15.5,.5,1,11.9,15)
        ring('x',x,15.5,1.5,15,.5,1,f'walk.{j}')
        bed(x,15.5,4,1,11.9,12.8)
        bed(x,15.5,4,1,17,17.4,'cornice')
        for dx in (-1,1):
            bed(x+dx,15.5,1,1,17.4,18.5)
    bed(28,14.5,4,3,0,3.9)
    for i in range(44):
        x,y = 26-(i+.5)*16/44,3.9+8*(i+1)/44
        bed(x,14.5,16/44,3,0,y-.18)
        for j in (-1,0,1):
            c.add('floor',(X+x,y-.09,z+14.5+j),(16/44,.18,1),tank='rise')
        for s in (-1,1):
            bed(x,14.5+s*1.35,16/44,.3,y,y+.9)


def intact(ps):
    counts = Counter(p.parameters.get('tank') for p in ps)
    shell = Counter(p.parameters['course'] for p in ps if p.parameters.get('tank')=='shell')
    keys = {p.parameters['opening_id'] for p in ps if p.parameters.get('keystone')
            and str(p.parameters.get('opening_id')).startswith('tria.')}
    return (counts['hood']==640 and counts['rise']==132 and counts['cap']==1 and counts['lip']==3
            and len(shell)>1 and len(set(shell.values()))==1 and len(keys)==152)


def faults(c,boxes):
    z = centre(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    lanes = [(26,30,14,15,3.9,2),(-8,10,14,15,11.9,2),(-.98,.98,-46,0,12.1,1),
             (-4.95,4.95,-9,9,11.9,1.2)]
    for a,w in GAUGES:
        lanes.append((a-w/2+.005,a+w/2-.005,9,10.5,12.3,1))
    for x in (-7.5,7.5):
        lanes.append((x-.6,x+.6,-8,14.5,11.9,2))
    for i in range(44):
        lanes.append((26-(i+1)*16/44,26-i*16/44,14,15,3.9+8*(i+1)/44,2))
    for a,b,u,v,y,h in lanes:
        lane = Bounds((X+a,y,z+u),(X+b,y+h,z+v))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if any(lane.intersects(p) for p in near) or (h==2 and not paved_below(lane,near)):
            yield lane


def calibrated(c,boxes):
    """Recover both jambs and the common crest from the outlet wall section."""
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    wall = (lo[:,2]<centre(c)+9.5)&(hi[:,2]>centre(c)+9.5)
    jamb = wall & (lo[:,1]<13)&(hi[:,1]>=13)
    for a,w in GAUGES:
        x = X+a
        sill = wall & (lo[:,0]<x+.01)&(hi[:,0]>x-.01)&(hi[:,1]<14)
        left = hi[jamb & (hi[:,0]<x),0].max(initial=-np.inf)
        right = lo[jamb & (lo[:,0]>x),0].min(initial=np.inf)
        if not np.allclose([left,right,hi[sill,1].max(initial=-np.inf)],
                           [x-w/2,x+w/2,12.3],atol=1e-5,rtol=0):
            return False
    return True
