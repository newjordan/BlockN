"""Chainhaven: tidal forebasin beyond the Collar's two narrow locks."""
from collections import Counter
from math import atan, cos, sin

import trimesh

from .grammar import Bounds, paved_below
from .historic import Voids
from .scarp import chain


def tackle(c,s):
    # Tangent from the low point over a flanged sheave; return vertically
    # on the outboard side. The journal bears in both portal walls.
    a = atan(.65)
    y = 5.5-.72/cos(a)
    for r,z,length in [(.18,71,9),(.67,71,.43),(.82,70.75,.07),(.82,71.25,.07)]:
        wheel = trimesh.creation.cylinder(r,length,sections=36)
        c.mesh('bridge_pin',wheel.apply_translation((10*s,y,z)),sheave=(s,r,z))
    tip = (s*(10-.72*sin(a)),y+.72*cos(a),71)
    chain(c,(0,-1,71),tip,s,'haven')
    for i in range(12):
        t = a-(a+1.57079632679)*(i+1)/12
        end = (s*(10-.72*sin(t)),y+.72*cos(t),71)
        chain(c,tip,end,s,('wrap',i))
        tip = end
    chain(c,tip,(s*10.72,3,71),s,'return')
    c.add('bridge_socket',(10.72*s,2.3,71),(1.2,1.4,1.2),sinker=s)


def tower(c,s):
    x = 12*s
    for z in (66.5,75.5):
        v = Voids(0)
        v.arch(1.5*s,1.3,0,2.6,.45,f'port:{s}:{z}','gate_arch')
        for u in (-3,0,3):
            v.arch(u,.54,7,9,.28,f'loop:{s}:{z}:{u}','window_arch')
        c.run('gate_tower','x',x,z,10,0,15,1,v)
    for u in (7.5,16.5):
        v = Voids(0)
        if u < 10:
            v.arch(0,.8,2,5.6,.36,f'hawse:{s}','gate_arch')
        else:
            v.arch(0,1.3,0,2.6,.42,f'sally:{s}','door_arch')
        c.run('mural_tower','z',71,u*s,8,0,10,1,v)
        c.run('mural_tower','z',71,(7.15 if u<10 else 16.85)*s,8,10,15,.3)
    for j in range(16):
        c.arch_head('keep_wall','x',x,67.25+j*.5,.5,4,10,.7,
                    voussoir_role='chamber_wedge',haven_ring=(s,j))
    c.slab('tower_deck',x-4.7,x+4.7,67,75,14.7,15)
    c.slab('light_sill',x-5.3,x+5.3,65.7,76.3,15,15.4)
    for d in (-1,1):
        for axis,along,cross,length in [('x',x,71+d*4.6,10),('z',71,x+d*4.6,8.4)]:
            v = Voids(15.4)
            for j in (-1,0,1):
                v.arch(2.7*j,.93,15.4,18,.32,f'watch:{s}:{axis}:{d}:{j}','gate_arch')
            c.run('gate_tower',axis,along,cross,length,15.4,19.5,.8,v,lantern=True)
    c.slab('tower_deck',x-5.35,x+5.35,65.65,76.35,19.5,20)
    c.battlement(x-5.35,x+5.35,65.65,76.35,20,.92,1.15,.68)
    c.banner(x,71,20)
    tackle(c,s)


def haven(c):
    c.slab('bridge_bed',-20,20,54,86,-4.4,-4)
    for s in (-1,1):
        x = s*13.5
        c.run('plinth','z',70,x,32,-4,-.36,13)
        c.slab('wall_walk',x-6.5,x+6.5,54,86,-.36,0,quay=s)
        # Turn out beyond the watch room before descending to tide level.
        c.run('plinth','z',47.5,16*s,13,-4,0,4)
        c.run('gate_tower','z',42.5,16*s,3,0,5.7,4)
        c.slab('wall_walk',16*s-2,16*s+2,41,44,5.7,6)
        for i in range(29):
            z,y = 44+.4*i,6-.2*(i+1)
            if i<28:
                c.run('plinth','x',16*s,z+.2,4,0,y-.2,.4)
            for j in range(4):
                u = 16*s+j-2
                c.member('drum_step',u,u+1,y-.2,y,z,z+.4,quay_step=(s,i,j))
            for d in (-1,1):
                c.run('parapet','x',s*(16+1.75*d),z+.2,.5,y,y+.84,.4)
        # Pier-head cargo shelters, three arches on each long elevation.
        for z in (79.5,85.5):
            v = Voids(0)
            for j in (-1,0,1):
                v.arch(3.5*j,1.3,0,2.8,.35,f'dock:{s}:{z}:{j}','gate_arch')
            c.run('gate_tower','x',x,z,11,0,4.6,1,v)
        for j in range(22):
            c.arch_head('keep_wall','z',82.5,x-5.25+j*.5,.5,2.5,4.6,.5,
                        voussoir_role='chamber_wedge',haven_ring=(s,16+j))
        c.slab('tower_deck',x-5.5,x+5.5,80,85,7.6,8)
        for z in (79.5,85.5):
            c.run('gate_tower','x',x,z,11,4.6,8,1)
        c.battlement(x-5.5,x+5.5,79,86,8,.7,.9,.5)
        for z in (57,61):
            c.add('bridge_socket',(7.8*s,.55,z),(.72,1.1,.72))
            c.add('bridge_pin',(7.8*s,1.15,z),(1,.2,1))
        tower(c,s)


def intact(parts):
    found = Counter()
    for p in parts:
        d = p.parameters
        if d.get('keystone'):
            if 'haven_ring' in d:
                found[d['haven_ring']] += 1
            if 'lantern' in d:
                found[d['opening_id']] += 1
        if 'quay_step' in d:
            found[d['quay_step']] += 1
        if 'sinker' in d:
            found['weight',d['sinker']] += 1
        if 'sheave' in d:
            found[d['sheave']] += 1
        if 'tackle' in d:
            s,run = d['tackle']
            if run in ('haven','return') or isinstance(run,tuple):
                found[s,run,d['link']] += 1
    expected = Counter()
    for s in (-1,1):
        expected.update((s,i,j) for i in range(29) for j in range(4))
        expected.update((s,j) for j in range(38))
        expected.update(f'watch:{s}:{axis}:{d}:{j}' for axis in 'xz' for d in (-1,1) for j in (-1,0,1))
        expected['weight',s] += 1
        expected.update((s,r,z) for r,z in [(.18,71),(.67,71),(.82,70.75),(.82,71.25)])
        expected.update((s,('wrap',i),0) for i in range(12))
        for run,n in [('haven',85),('return',12)]:
            expected.update((s,run,j) for j in range(n))
    return found == expected


def lanes():
    for s in (-1,1):
        def path(x,w,a,b,y,h=2):
            return Bounds((s*x-w,y,a),(s*x+w,y+h,b))
        yield path(12.5,.6,39.5,41.9,6)
        yield path(14,2.7,41,41.9,6)
        yield path(16,.6,41,44,6)
        for i in range(30):
            yield path(16,.6,44+.4*i,44.4+.4*i,6-.2*(i+1))
        yield path(16,1,56,65,0)
        yield path(13.5,.7,64,84,0)
        yield path(13.5,6,63,65,0)
        yield path(13.5,6,77,79,0)
        yield path(19.45,.4,54,85,0)
        yield path(13.5,5,82,83,0)
        yield path(15.9,3,70.4,71.6,0)
        yield path(10.72,.6,70.4,71.6,0,1.58)
        yield path(3,2,54,68,-4,6)
        yield path(3,2,74,86,-4,6)


def faults(boxes):
    local = [b for b in boxes if b.high[2]>39]
    for lane in lanes():
        near = [b for b in local if min(b.overlap(lane,i) for i in (0,2))>1e-5]
        if not paved_below(lane,near) or any(lane.intersects(b) for b in near):
            yield lane
