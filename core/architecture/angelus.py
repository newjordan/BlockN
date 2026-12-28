"""Angelus: twin swinging bourdon bells over the western processional way."""
from math import pi, cos, sin
import numpy as np
import trimesh
from .galilee import WEST, barrel
from .stone_lace import needle
from .stone_routes import blocked

Z = -45.312


def bell(c, s):
    # Both the hollow skirt and the striker rotate about the trunnion line.
    tilt = trimesh.transformations.rotation_matrix(s*pi/8, [1,0,0])
    tilt[:3,3] = [10*s,c.b+17.5,Z]
    profile = [(-3.65,1.86),(-3.4,1.84),(-3,1.52),(-2.5,1.33),
               (-2,1.21),(-1.5,1.14),(-1,1.08),(-.65,.83),(-.48,.36)]
    for j, pair in enumerate(zip(profile,profile[1:])):
        for i in range(16):
            verts = [[r*cos(a),y,r*sin(a)] for y,outer in pair for r in (outer,outer-.18)
                     for a in (i*pi/8,(i+1)*pi/8)]
            wedge = trimesh.convex.convex_hull(np.array(verts))
            c.mesh('vault_boss' if j in (0,5) else 'pier_capital',wedge.apply_transform(tilt),
                   angelus=('bell',s,j,i))
    for y,r,h in [(-.39,.37,.78),(-1.91,.08,2.3),(-3.29,.25,.48),(-3.72,.1,.4)]:
        m = trimesh.creation.cylinder(r,h,sections=16)
        m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
        c.mesh('ridge',m.apply_translation([0,y,0]).apply_transform(tilt),angelus=('tongue',s))


def gate(c):
    def bed(part,x,v,y,w,d,h,role='transept'):
        c.ashlar(role,(x,c.b+y+h/2,Z+v),(w,h,d),angelus=part)

    def arch(x,v,y,w,h,turn=False):
        c.window('nave_arcade',x,c.b+y,Z+v,w,h,.54,pi/2 if turn else 0,glazed=False)

    bed('square',0,4,-c.b,39,24,c.b,'foundation')
    barrel(c,0,Z-5-WEST,10,c.b+5.6,5,6,True)
    bed('bridge',0,0,11.6,10,10,.4,'floor')
    for v in (-5,5):
        bed('rail',0,v,12,10,.5,.95,'sill')
        for i in range(-2,3):
            arch(2*i,v,12.95,2,3.8)
        bed('crest',0,v,16.75,10,.65,.35,'tower_cornice')
        c.arch('west_portal',0,c.b,Z+v,10,11.6,.72,.46,cusped=True)
    for s in (-1,1):
        x = 10*s
        bed('abutment',4.85*s,0,0,.7,10,5.6)
        bed(('deck',s),x,0,11.6,10,10,.4,'floor')
        for a in (-1,1):
            for b in (-1,1):
                u,v = x+4.75*a,4.75*b
                bed('buttress',u,v,0,1.35,1.35,23,'porch_spur')
                c.spire(u,c.b+23,Z+v,1.45,6,'pinnacle')
            for j in (-2.5,2.5):
                for y,h in [(0,5.6),(5.6,6),(12,8),(20,2.6)]:
                    arch(x+j,5*a,y,5,h)
                    arch(x+5*a,j,y,5,h,True)
                bed('guard',x+j,5*a,12,5,.38,1,'sill')
            bed('cornice',x,5*a,22.6,10,1,.4,'tower_cornice')
            bed('cornice',x+5*a,0,22.6,1,9,.4,'tower_cornice')
            # Raking braces transfer lateral thrust into the floor shoes.
            u = x+2.6*a
            bed(('standard',s,a),u,0,12,.52,.68,5.25,'pier_shaft')
            bed('bearing',u,0,17.25,.78,.93,.5,'vault_boss')
            for b in (-1,1):
                c.rib('ridge',[(u,c.b+12,Z+2*b),(u,c.b+16.8,Z)],.17)
        bed(('axle',s),x,0,17.28,5.2,.44,.44,'ridge')
        bell(c,s)
        bed('cap',x,0,23,10,10,.45,'tower_cornice')
        base = c.b+23.45
        needle(c,x,Z,elevation=(base,base+16,np.linspace(0,14,5)),radius=4.35)
        # Outer flights approach from the nave; the landing bridges a side door.
        bed(('landing',s),17*s,-3.5,11.6,4,3,.4,'floor')
        for v in (-4.75,-2.25):
            bed('leg',18.75*s,v,0,.5,.5,11.6,'pier_shaft')
        bed('rail',18.85*s,-3.5,12,.3,3,1,'sill')
        bed('rail',17*s,-4.85,12,4,.3,1,'sill')
        for j in range(60):
            v = 15.85-.3*j
            bed(('step',s,j),17*s,v,0,4,.3,(j+1)/5,'approach_step')
            bed('rail',18.85*s,v,(j+1)/5,.3,.3,1,'sill')
        bed('apron',17*s,17,-c.b,4,2,c.b,'foundation')
        bed('return',11.5*s,17,-c.b,7,2,c.b,'foundation')


def route():
    for v in np.arange(-7,16,.25):
        yield 0,v,0
    for s in (-1,1):
        for x in np.arange(0,17.1,.25):
            yield s*x,15.5 if x<=9 else 17,0
            yield s*x,-2.75,12
        for v in np.arange(15.5,17.1,.25):
            yield s*9,v,0
        for v in np.arange(16.1,17.1,.25):
            yield s*17,v,0
        for j in range(60):
            yield s*17,15.85-.3*j,(j+1)/5
        for v in np.arange(-2.75,-2,.25):
            yield s*17,v,12
        for v in np.arange(-2.75,3.1,.25):
            yield s*6.4,v,12
        for x in np.arange(6.4,13.6,.25):
            yield s*x,3,12


def faults(tri):
    yield from blocked(tri[tri[:,:,2].min(1)<Z+18]-[0,.45,Z],route())
