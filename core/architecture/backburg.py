"""Backburg: flour comes off the high bridge, bread returns below it."""
from collections import Counter
from math import cos, sin, pi, tau

import numpy as np

from .grammar import Bounds, paved_below
from .historic import Voids, sector_mesh

Z = -213.5
N = 40
HEARTHS = [(244+5*j, 6*(j%2), s) for j in range(8) for s in (-1,1)]


def hive(c,x,y,s):
    z = 5.5*s
    c.slab('plinth',x-2.2,x+2.2,z-2.2,z+2.2,y,y+.8,sole=(x,s))
    c.ring('inner_wall',x,z,2.1,.5,y+.8,y+2.1,gaps=[(-s*pi/2,.36,y+.8,y+1.8)])
    c.arch_head('inner_wall','x',x,z-1.85*s,.6,.6,y+1.2,.25,
                voussoir_role='chamber_wedge',bread_key=(x,s))
    # Corbelled transition to a continuous open smoke bore, never a solid cone.
    radii = [2.1,2.04,1.88,1.62,1.26,.84]
    for k,(a,b) in enumerate(zip(radii,radii[1:])):
        for i in range(16):
            u = (i+.5*(k%2))*tau/16
            m = sector_mesh(x,z,a-.46,a,u,u+tau/16,y+2.1+.4*k,y+2.5+.4*k,b-.46,b)
            c.mesh('chamber_wedge',m,hive=(x,s,k,i))
    top = 18+y/2
    c.ring('gate_tower',x,z,.84,.46,y+4.1,top,stack=(x,s))
    for h,r in [(top-1,1),(top,1.16)]:
        c.ring('light_sill',x,z,r,r-.38,h,h+.38)


def screw(c):
    c.ring('mural_tower',295,10.2,4,1,-10,19)
    c.cone_roof('tower_roof',295,10.2,19,28,4.6,12)
    c.banner(295,10.2,28)
    for j in range(2*N):
        a = j*tau/N-pi/2
        y = 12-j*6/N
        for i in range(4):
            c.mesh('stair',sector_mesh(295,10.2,4+i,5+i,a,a+tau/N,y-.55,y),flour_step=(j,i))
        if j%N not in (0,1,N-2,N-1):
            c.ring('parapet',295,10.2,8,.45,y,y+1.2,arc=(a,a+tau/N))
        if j%4==0:
            c.mesh('buttress',sector_mesh(295,10.2,3.9,8,a,a+tau/N,y-1,y-.55))
    for x in (286,291,297):
        c.run('plinth','z',0,x,4,-10,11.5,1.6,landing=True,
              voids=landing_gates(x))


def landing_gates(x):
    gates = Voids(-10)
    for h in (0,6):
        gates.arch(0,1.35,h,h+3,.38,f'landing:{x}:{h}','gate_arch')
    return gates


def backburg(c):
    start = len(c.placements)
    for x in (226,233,240):
        c.run('gate_tower','z',0,x,6,-10,11.5,2,landing_gates(x))
    for x in (229.5,236.5):
        for j in range(6):
            for h in (-3.6,8.4):
                c.arch_head('keep_wall','x',x,j-2.5,1,2.5,h,.6,
                            voussoir_role='chamber_wedge',bread_key=(x,j,h))
    for h in (0,12):
        c.slab('bridge_bed',225,241,-3,3,h-.5,h,loaf=('bridge',h))
        for z in (-2.7,2.7):
            c.run('parapet','x',233,z,16,h,h+1,.6)
            c.crenellate('merlon','x',225,241,z,h+1,.6)
    for s in (-1,1):
        wall = Voids(-10)
        for j in range(8):
            x = 244+5*j
            for h in (0,6):
                wall.arch(x-261.5,1.65,h,h+2.9,.46,f'issue:{s}:{j}:{h}','gate_arch')
                c.slab('light_sill',x-1.6,x+1.6,9*s-.5,9*s+.5,h,h+.94)
            c.run('buttress','z',10.5*s,x-2.5,4,-10,-.5,1)
            if j:
                for h in (0,6):
                    for z in (2.75,12.5):
                        c.run('pilaster','x',x-2.5,z*s,.6,h,h+5.5,.65)
                    c.arch_head('inner_wall','z',10.6*s,x-2.5,.6,1.6,h+3.5,.45,
                                voussoir_role='chamber_wedge',bread_key=('walk',s,j,h))
                    if s==1:
                        c.arch_head('inner_wall','z',0,x-2.5,.6,2.5,h+2.55,.45,
                                    voussoir_role='chamber_wedge',bread_key=('aisle',j,h))
        c.run('keep_wall','x',261.5,8.5*s,41,-10,12,1,wall,issue=True)
        for h in (0,6,12):
            c.run('parapet','x',261.5,12.65*s,41,h,h+1,.7)
            c.crenellate('merlon','x',241,282,12.65*s,h+1,.7)
        c.run('curtain_wall','x',261.5,12.65*s,41,-10,-.5,.7)
    for x in (241.5,281.5):
        gates = Voids(-10)
        for h in (0,6):
            for z in (-10.7,0,10.7):
                gates.arch(z,1.32,h,h+3,.35,f'end:{x}:{h}:{z}','gate_arch')
        c.run('gate_tower','z',0,x,26,-10,11.5,1,gates,issue=True)
    for h in (0,6,12):
        holes = [(x-.85,x+.85,s*5.5-.85,s*5.5+.85) for x,y,s in HEARTHS if y<h]
        c.slab('wall_walk',241,282,-13,13,h-.5,h,cutouts=holes,loaf=('hall',h))
        c.slab('wall_walk',282,298,-2,2.2,h-.5,h,loaf=('turn',h))
        # Return walks round the east end connect both distribution galleries.
        for s in (-1,1):
            a,b = (2.2,13) if s>0 else (-13,-2)
            c.slab('wall_walk',282,286,a,b,h-.5,h,loaf=(s,h))
            c.run('parapet','z',(a+b)/2,285.7,b-a,h,h+1,.6)
    for oven in HEARTHS:
        hive(c,*oven)
    screw(c)
    c.shift(start,0,Z)


def keys(parts):
    for p in parts:
        d = p.parameters
        for k in ('hive','flour_step'):
            if k in d:
                yield d[k]
        if d.get('keystone'):
            if 'bread_key' in d:
                yield d['bread_key']
            if d.get('issue'):
                yield d['opening_id']


def expected():
    want = Counter((j,i) for j in range(2*N) for i in range(4))
    for x,y,s in HEARTHS:
        want[x,s] += 1
        want.update((x,s,k,i) for k in range(5) for i in range(16))
    want.update((x,j,h) for x in (229.5,236.5) for j in range(6) for h in (-3.6,8.4))
    want.update(f'issue:{s}:{j}:{h}' for s in (-1,1) for j in range(8) for h in (0,6))
    want.update(f'end:{x}:{h}:{z}' for x in (241.5,281.5) for h in (0,6) for z in (-10.7,0,10.7))
    want.update(('walk',s,j,h) for s in (-1,1) for j in range(1,8) for h in (0,6))
    want.update(('aisle',j,h) for j in range(1,8) for h in (0,6))
    return want


def lanes():
    for h in (0,6,12):
        yield Bounds((241 if h==6 else 225,h,Z-1),(297,h+2.6,Z+1))
        yield Bounds((293,h,Z),(295,h+2.6,Z+2.2))
        yield Bounds((282.5,h,Z-11),(285,h+2.6,Z+11))
        for s in (-1,1):
            yield Bounds((242,h,Z+s*10.8-.72),(284,h+2.6,Z+s*10.8+.72))
    for x,y,s in HEARTHS:
        yield Bounds((x-.7,y,Z+s*1.6-1.4),(x+.7,y+2.4,Z+s*1.6+1.4))


def faults(bounds):
    yard = [b for b in bounds if b.high[0]>225]
    for l in lanes():
        near = [b for b in yard if b.overlap(l,0)>1e-5 and b.overlap(l,2)>1e-5]
        if any(l.intersects(b) for b in near) or not paved_below(l,near):
            yield l


def ray_faults(tri):
    """Test tread support, unbroken smoke draw and peel access on actual faces."""
    def tracks():
        for j in range(2*N):
            a = (j+.5)*tau/N-pi/2
            for r in (4.5,5.5,6.5,7.25):
                yield 1,295+r*cos(a),Z+10.2+r*sin(a),12-6*j/N,2.6
        for x,y,s in HEARTHS:
            for dx in (-.24,0,.24):
                yield 1,x+dx,Z+5.5*s,y+.8,24
                yield 2,x+dx,y+1.1,Z+4*s-2,4
    low,high = tri.min(1),tri.max(1)
    for axis,x,z,y,height in tracks():
        k = 3-axis
        q = tri[(low[:,0]<=x)&(high[:,0]>=x)&(low[:,k]<=z)&(high[:,k]>=z)]
        a,b,c = q.transpose(1,0,2)
        u,v = b-a,c-a
        det = u[:,0]*v[:,k]-v[:,0]*u[:,k]
        with np.errstate(divide='ignore',invalid='ignore'):
            i = ((x-a[:,0])*v[:,k]-(z-a[:,k])*v[:,0])/det
            j = ((z-a[:,k])*u[:,0]-(x-a[:,0])*u[:,k])/det
            hits = (a[:,axis]+i*u[:,axis]+j*v[:,axis])[(i>=0)&(j>=0)&(i+j<=1)]-y
        if (axis==1 and not (abs(hits)<.001).any()) or ((hits>.001)&(hits<height)).any():
            yield axis,x,z,y,hits
