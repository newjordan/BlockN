"""Tersane — sail cutting rotunda, rope walks and paired descending naval slips."""
from copy import copy
from math import pi

import numpy as np
from .grammar import Bounds, paved_below
from .kagit import SIDES, Z


def rotunda(m):
    center = (122,Z+19)
    lights = [(i*pi/2,.12,1.8,4,.5,f'sail.gate.{i}') for i in range(4)]
    lights += [(i*pi/10,7,.78,9,.32,f'sail.sun.{i}') for i in range(20)]
    m.curved('wall',center,9,.12,11,lights=lights)
    for y in (6.4,11):
        m.radial('faience',center,7.94,9.14,y,y+.4)
    top,r = m.dome('bath_cap',center,11.4,8.9,.64,canvas_cap=True)
    m.add('faience',(122,top+.2,Z+19),(2*r,.4,2*r),oculus=True)
    m.row('finial','x',122,Z+19,.25,.25,top+.4,top+2)
    # Two opposed lateen templates suspended from transverse spars.
    for s in SIDES:
        z = Z+19+4*s
        for x in (117,127):
            m.row('column_base','x',x,z,.42,.42,.12,8)
        m.row('cauldron','x',122,z,10.5,.35,8,8.35)
        for j in range(12):
            x = 122+s*(j-6)*.76
            profile = [(x,8),(x+s*.76,8),(x+s*.76,1+.54*(j+1)),(x,1+.54*j)]
            m.mesh('paving',m.plate(profile,.09,'x',0,z),canvas=(s,j))
            m.placements[-1].substance = "painted-linen"
            m.placements[-1].material = (195,67,42,255) if j%4==0 else (255,221,157,255)


def slip(m,s):
    z = Z+19+s*7
    # Launch rails follow the pitched bed exactly, including the last submerged toe.
    for i in range(36):
        y = .12-.1*i
        for j in range(-4,4):
            for h,depth,width,role in [(0,.5,1,'wall'),(.2,.2,.24,'faience')]:
                if h and j not in (-3,2):
                    continue
                profile = [(u,y+h-.1*u-v) for u,v in ((0,depth),(1,depth),(1,0),(0,0))]
                m.mesh(role,m.plate(profile,width,'x',136+i,z+j+.5),way=(s,i,j,h))
            bed = [(0,y-.8),(1,y-.8),(1,y-.6),(0,y-.5)]
            m.mesh('wall',m.plate(bed,1,'x',136+i,z+j+.5))
            m.row('wall','z',z+j+.5,136.5+i,1,1,-4.6,y-.8)
    for i in range(7):
        x = 136.5+5.8*i
        for d in SIDES:
            m.row('wall','z',z+d*5,x,1.4,1.2,-4.6,5)
            m.row('faience','z',z+d*5,x,1.6,1.4,5,5.4)
        m.arch('door_arch','z',z,x,4.3,5.4,.7,f'ship.{s}.{i}',thick=1.2)
        if i:
            for d in SIDES:
                m.row('wall','x',x-2.9,z+d*5,4.6,.9,4.6,5.4)


def walk(m,s):
    z = Z+19+s*15
    for i in range(36):
        x,y = 124+(i+.5)/3,.12+.18*(i+1)
        m.row('wall','z',z,x,2,1/3,.12,y-.16)
        m.row('paving','z',z,x,2,1/3,y-.16,y,rope_step=(s,i))
    for i in range(7):
        x = 136.5+i*6
        m.row('wall','z',z,x,4,1,-4.6,3.2)
        for d in SIDES:
            m.row('column_base','x',x,z+d*1.7,.4,.4,6.6,9.4)
        if not i:
            continue
        for j in range(4):
            v = z+j-1.5
            m.arch('door_arch','x',x-3,v,2.5,3.2,.5,f'rope.{s}.{i}.{j}',thick=1)
        for d in SIDES:
            v = z+d*1.7
            for k in range(4):
                y = 7+.55*k
                start = len(m.placements)
                m.row('cauldron','x',x-3,v,5.6,.1,y,y+.1,hawser=(s,i,d,k))
                for p in m.placements[start:]:
                    p.substance = "hemp-rope"
            m.row('faience','x',x-3,v,6,.52,9.4,9.72)
    for j in range(4):
        m.row('paving','x',154.5,z+j-1.5,37,1,6.2,6.6,rope_floor=(s,j))


def dockyard(mosque):
    m = copy(mosque)
    m.T,m.pitch = 1,.44
    for j in range(-3,39):
        m.row('paving','x',123,Z+j+.5,26,1,-.32,.12,apron=j)
        m.row('wall','x',123,Z+j+.5,26,1,-4.6,-.32)
    for i in range(6):
        x = 112.5+5*i
        if i:
            m.row('wall','z',Z,x-2.5,2,1,.12,3.62)
        for s in SIDES:
            m.arch('door_arch','x',x,Z+s*.5,2,3.62,.5,f'naval.{s}.{i}',thick=1)
            m.row('faience','x',x,Z+s*.5,5,1,6.12,6.52,naval_feed=(s,i))
            m.row('wall','x',x,Z+s*.85,5,.3,6.52,7.22)
    for x in (110.25,139.75):
        m.row('wall','z',Z,x,2,.5,.12,3.62)
    m.row('wall','z',Z,139.75,2,.5,-4.6,.12)
    rotunda(m)
    for s in SIDES:
        slip(m,s)
        walk(m,s)
    # Bed the inherited precinct on the same quay datum as the slip heads.
    for x,w,z,d in [(0,44,0,74),(26,8,Z,6),(48,36,Z,48),(88,44,Z,6)]:
        for j in range(d):
            m.row('wall','x',x,z-d/2+j+.5,w,1,-4.6,0)
    for p in m.placements:
        x,y,z = p.position
        p.position = (x,y+4.6,z)


def intact(ps):
    keys = {p.parameters.get('opening_id') for p in ps if p.parameters.get('keystone')}
    for s in SIDES:
        if not all(f'ship.{s}.{i}' in keys for i in range(7)):
            return False
        if not all(f'naval.{s}.{i}' in keys and all(f'rope.{s}.{i+1}.{j}' in keys for j in range(4))
                   for i in range(6)):
            return False
    if not all(f'sail.{tag}.{i}' in keys for tag,n in [('gate',4),('sun',20)] for i in range(n)):
        return False
    counts = dict(way=720,canvas=24,oculus=1,rope_step=144,hawser=384,rope_floor=208,naval_feed=48)
    courses = {}
    for p in ps:
        if p.parameters.get('canvas_cap'):
            k = p.parameters['course']
            courses[k] = courses.get(k,0)+1
    return len(courses)>10 and len(set(courses.values()))==1 and all(
        len({(p.parameters[tag],p.parameters.get("stone_index")) for p in ps if tag in p.parameters})==n for tag,n in counts.items())


def faults(boxes):
    b = np.asarray(boxes)-[0,4.6,Z]
    lo,hi = b[b[:,1,0]>108].transpose(1,0,2)
    def blocked(a,c,y,u,v,h=2.2,paved=True):
        lane = Bounds((a,y,u),(c,y+h,v))
        ids = np.where(((lo<lane.high)&(hi>np.array(lane.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        return any(lane.intersects(p) for p in near) or (paved and not paved_below(lane,near))
    if blocked(110,140,6.52,-.6,.6,.6):
        yield 'feed'
    if (blocked(109,122,.12,1.4,2.6) or blocked(111,112,.12,2,35)
            or blocked(111,135,.12,18.4,19.6) or blocked(121.4,122.6,.12,2,35)
            or blocked(133,134,.12,10,28)):
        yield 'loft'
    for s in SIDES:
        v = 19+s*15
        if blocked(111,124,.12,v-.6,v+.6) or blocked(136,173,6.6,v-.7,v+.7):
            yield 'walk',s
        for i in range(36):
            if blocked(124+i/3,124+(i+1)/3,.12+.18*(i+1),v-.7,v+.7):
                yield 'step',s,i
            z = 19+s*7
            if blocked(136+i,137+i,.32-.1*i,z-3.6,z+3.6,6,False):
                yield 'launch',s,i
