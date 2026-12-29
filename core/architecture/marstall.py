"""Marstall: a two-turn riding road from the grain gate to the royal boxes."""
from collections import Counter
from math import cos, sin, pi, tau

import numpy as np

from .historic import Voids, sector_mesh
from .grammar import Bounds, paved_below

N = 96


def riding_tower(c):
    vents = [(j*pi/8,.09,16,19) for j in range(16)]
    c.ring('mural_tower',167,0,6,1.2,-10,21,gaps=vents)
    c.ring('light_sill',167,0,6.35,1,20,20.6)
    c.cone_roof('tower_roof',167,0,21,32,6.8,16)
    c.banner(167,0,32)
    for i in range(2*N):
        a = i*tau/N-pi/2
        h = 6*i/N
        # The same angular shear on all beds keeps the joints flush on both radii.
        def stone(role,r,R,y,Y,**tags):
            m = sector_mesh(167,0,r,R,a,a+tau/N,h+y,h+Y,segments=1)
            m.vertices[[2,3,6,7],1] += 6/N
            c.mesh(role,m,**tags)
        for j in range(5):
            stone('stair',6+j,7+j,-.65,0,ride=(i,j))
        if i < 2*N-13:
            stone('parapet',10.55,11,0,1.3)
        if i%6==0:
            stone('chamber_wedge',5.9,11,-1.08,-.65,ride_corbel=i)
            if i<N and 12<=i<=78:
                c.ring('buttress',167,0,11.5,1.4,-10,h-1.04,arc=(a,a+tau/N))


def boxes(c):
    for s in (-1,1):
        outer, inner = Voids(-10), Voids(12)
        for j in range(10):
            x = 186+4*j
            outer.arch(x-204,1.45,0,6,.42,f'base:{s}:{j}','gate_arch')
            outer.arch(x-204,.85,13.6,16,.32,f'vent:{s}:{j}','window_arch')
            inner.arch(x-204,1.42,12,15.3,.44,f'box:{s}:{j}','door_arch')
            z = -8.5+6.7*s
            c.shell('light_sill',x-1.3,x+1.3,z-.55,z+.55,12,12.85,.15)
            if j:
                c.run('pilaster','z',-8.5+5.5*s,x-2,4,12,13.7,.35)
            c.run('buttress','z',-8.5+8.6*s,x-2,1.2,-10,17,1)
        c.run('keep_wall','x',204,-8.5+8*s,40,-10,19,1,outer,royal=True)
        c.run('inner_wall','x',204,-8.5+3*s,40,12,19,1,inner,royal=True)
    for x in (183.5,224.5):
        g = Voids(-10)
        g.arch(0,2.25,0,4,.55,f'under:{x}','gate_arch')
        g.arch(0,2.25,12,15.6,.55,f'royal:{x}','gate_arch')
        c.run('gate_tower','z',-8.5,x,17,-10,19,1,g,royal=True)
    for j in range(40):
        for k,r,h in [(0,7.5,3.5),(0,2.5,16),(-5,2,16.5),(5,2,16.5)]:
            c.arch_head('inner_wall','z',-8.5+k,184.5+j,1,r,h,.5,
                        voussoir_role='chamber_wedge',horse_arch=(j,k,h))
    c.slab('wall_walk',184,224,-16,-1,-.5,0,ride_floor='under')
    c.slab('wall_walk',184,224,-16,-1,11.5,12,ride_floor='boxes')
    c.slab('tower_deck',183,225,-17,0,19,19.5)
    c.battlement(183,225,-17,0,19.5,1,1,.7)


def marstall(c):
    start = len(c.placements)
    for x in (120,130,140,150):
        c.run('plinth','x',x,0,2,-14,-.6,8)
        if x in (130,140):
            for z in (-6,6):
                c.ring('gate_tower',x,z,2.8,1,-14,8,gaps=[(-pi/2 if z>0 else pi/2,.38,0,3)])
                c.slab('tower_deck',x-2,x+2,z-2,z+2,-.4,0)
                c.cone_roof('tower_roof',x,z,8,14,3.3,12)
    for x in (125,135,145):
        for j in range(8):
            c.arch_head('keep_wall','x',x,j-3.5,1,4,-5.4,.8,
                        voussoir_role='chamber_wedge',horse_arch=(x,j))
        for z in (-3.6,3.6):
            c.run('parapet','x',x,z,7,0,1,.8)
            c.crenellate('merlon','x',x-3.5,x+3.5,z,1,.7)
    c.slab('bridge_bed',119,151,-4,4,-.6,0,ride_floor='span')
    c.run('plinth','x',154, -4,6,-10,-.6,16)
    c.slab('wall_walk',151,157,-12,4,-.6,0,ride_floor='turn')
    c.run('plinth','x',162,-8.5,10,-10,-.6,5)
    c.slab('wall_walk',157,167,-11,-6,-.6,0,ride_floor='entry')
    riding_tower(c)
    c.run('plinth','x',180.5,-8.5,5,-10,11.35,5)
    c.slab('bridge_bed',167,183,-11,-6,11.35,12,ride_floor='exit')
    for z in (-10.75,-6.25):
        c.run('parapet','x',175,z,16,12,13.3,.5)
    boxes(c)
    c.shift(start,0,-205)


def keys(parts):
    for p in parts:
        d = p.parameters
        for k in ('ride','ride_corbel'):
            if k in d:
                yield (k,d[k])
        if d.get('keystone'):
            if d.get('royal'):
                yield d['opening_id']
            if 'horse_arch' in d:
                yield d['horse_arch']


def expected():
    want = Counter(('ride',(i,j)) for i in range(2*N) for j in range(5))
    want.update(('ride_corbel',i) for i in range(0,2*N,6))
    want.update((x,j) for x in (125,135,145) for j in range(8))
    want.update((j,k,h) for j in range(40) for k,h in [(0,3.5),(0,16),(-5,16.5),(5,16.5)])
    want.update(f'{t}:{s}:{j}' for t in ('base','vent','box') for s in (-1,1) for j in range(10))
    want.update(['under:183.5','under:224.5'])
    want.update(['royal:183.5','royal:224.5'])
    return want


def lanes():
    def lane(a,b,y,z,w):
        return Bounds((a,y,z-w-205),(b,y+3.2,z+w-205))
    yield lane(119,155,0,0,1.4)
    yield lane(151.5,155,0,-4,6)
    yield lane(153,167,0,-8.5,1.3)
    yield lane(183,225,0,-8.5,1.3)
    yield lane(167,225,12,-8.5,1.3)
    for s in (-1,1):
        for j in range(10):
            yield lane(185+4*j,187+4*j,12,-8.5+3*s,2.8)


def faults(bounds):
    yard = [b for b in bounds if b.high[0]>119 and b.low[2]<-180]
    for l in lanes():
        near = [b for b in yard if b.overlap(l,0)>1e-5 and b.overlap(l,2)>1e-5]
        if any(l.intersects(b) for b in near) or not paved_below(l,near):
            yield l


def road_faults(tri):
    """Vertical ray test on three concentric tracks; AABBs alias adjacent pitches."""
    t = tri[(abs(tri[:,:,0]-167).min(1)<12)&(abs(tri[:,:,2]+205).min(1)<12)]
    low, high = t.min(1), t.max(1)
    for i in range(2*N):
        a = (i+.5)*tau/N-pi/2
        y = (i+.5)*6/N
        for r in (7.5,8.5,9.5):
            x,z = 167+r*cos(a), -205+r*sin(a)
            q = t[(low[:,0]<=x)&(high[:,0]>=x)&(low[:,2]<=z)&(high[:,2]>=z)]
            A,B,C = q.transpose(1,0,2)
            u,v = B-A,C-A
            det = u[:,0]*v[:,2]-v[:,0]*u[:,2]
            with np.errstate(divide='ignore', invalid='ignore'):
                b = ((x-A[:,0])*v[:,2]-(z-A[:,2])*v[:,0])/det
                c = ((z-A[:,2])*u[:,0]-(x-A[:,0])*u[:,2])/det
                hit = (b>=0)&(c>=0)&(b+c<=1)
                h = (A[:,1]+b*u[:,1]+c*v[:,1])[hit]-y
            if not (abs(h)<.01).any() or ((h>.01)&(h<3.2)).any():
                yield i,r,h
