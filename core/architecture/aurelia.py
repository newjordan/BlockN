"""Aurelia — twelve-sided reliquary over an axial confession crypt."""
from math import pi, sin, cos, tan
import numpy as np
from .galilee import barrel, WEST
from .historic import sector_mesh
from .stone_routes import blocked

Z = -55.312
A = pi/12


def rotunda(c):
    def bed(part,x,v,y,w,d,h,role='transept'):
        c.ashlar(role,(x,c.b+y+h/2,Z+v),(w,h,d),aurelia=part)

    # Open trench becomes a keyed tunnel at the processional pavement.
    barrel(c,0,Z-7-WEST,20,c.b-2,2,1.6,True)
    bed('crypt',0,3,-4.4,4,20,.4,'floor')
    bed('lid',0,3,-.4,4,20,.4,'floor')
    bed('end',0,-7.25,-4.4,4,.5,4.4)
    bed('return',0,-12,-.4,4,9,.4,'foundation')
    bed('entry',0,23.5,-.4,4,5,.4,'foundation')
    for i in range(20):
        bed(('down',i),0,20.8-.4*i,-4.4,4,.4,4.2-.2*i,'approach_step')
    for s in (-1,1):
        bed('footing',2.25*s,7,-4.4,.5,28,4)
        bed('court',10*s,0,-.4,16,33,.4,'foundation')
        bed('path',4*s,21.25,-.4,4,9.5,.4,'foundation')
        bed('curb',2.2*s,17,0,.4,8,1,'sill')
        bed('tomb',s*1.48,-3,-4,.86,3,1,'pier_capital')
        for j in range(20):
            bed(('up',s,j),16*s,8.8-.4*j,0,3,.4,.2*(j+1),'approach_step')
        bed('landing',16*s,-.75,0,3,3.5,4)
        bed(('bridge',s),9.25*s,0,3.6,10.5,2,.4,'floor')
        for t in (-1,1):
            for j in range(3):
                c.window('nave_arcade',s*(5.75+j*3.5),c.b,Z+t*.86,3.5,3.6,.32,glazed=False)
            bed('parapet',9.25*s,t*.92,4,10.5,.16,.85,'sill')
    bed('altar',0,0,3.6,8,8,.4,'floor')
    for t in (-1,1):
        for u in (-2,2):
            c.window('nave_arcade',u,c.b,Z+t*3.75,4,3.6,.5,glazed=False)
            c.window('nave_arcade',t*3.75,c.b,Z+u,4,3.6,.5,pi/2,glazed=False)
    for y,w,h,role in [(4,2.8,.35,'sill'),(4.35,2.2,1,'rose_tracery'),(5.35,2.6,.25,'vault_boss')]:
        bed('relic',0,0,y,w,w,h,role)
    c.spire(0,c.b+5.6,Z,2,5,'pinnacle')

    # Each facet has three concentric screens and three independently pitched roofs.
    for k in range(12):
        a = 2*A*k
        for r,h in [(6,18),(10,11),(14,8)]:
            x,z = r*sin(a),Z+r*cos(a)
            w = 2*r*tan(A)
            c.window('nave_arcade',x,c.b,z,w,3.6,.45,a,glazed=False)
            c.window('aisle_window',x,c.b+3.6,z,w, h-3.6,.45,a,
                     glazed=r==14 and k not in (3,9))
            b = a+A
            u,v = r*sin(b)/cos(A),r*cos(b)/cos(A)
            bed('pier',u,v,0,.78,.78,h,'buttress_pier')
            c.spire(u,c.b+h,Z+v,1,4,'pinnacle')
            if r==6:
                c.rib('vault_rib',[(u*cos(t),c.b+17.8+8*sin(t),Z+v*cos(t))
                                    for t in np.linspace(0,pi/2,16)],.16)
            # Divide a polygonal pitch along lines of constant apothem.
            length, slope = (5.9,1.55) if r==6 else (4,.55)
            n = 12 if r==6 else 8
            for j in range(n):
                outer = r-j*length/n
                inner = outer-length/n
                m = sector_mesh(0,Z,inner/cos(A),outer/cos(A),pi/2-a-A,pi/2-a+A,
                                c.b+h,c.b+h+.3,segments=1)
                p = m.vertices
                p[:,1] += slope*(r-p[:,0]*sin(a)-(p[:,2]-Z)*cos(a))
                for lane in range(3):
                    panel = m.copy()
                    for side in range(2):
                        t = (lane+side)/3
                        indices = np.array([0,1,4,5])
                        panel.vertices[indices+2*side] = (1-t)*p[indices]+t*p[indices+2]
                    c.mesh('nave_roof' if j else 'tower_cornice',panel,
                           aurelia=('pitch',k,r,lane,j))
    c.spire(0,c.b+27,Z,1.2,4,'pinnacle')


def route():
    for v in np.arange(21,26,.25):
        yield 0,v,0
    for j in range(20):
        yield 0,20.8-.4*j,-.2*(j+1)
    for v in np.arange(-6,13,.25):
        yield 0,v,-4
    for s in (-1,1):
        for x in np.arange(0,4,.25):
            yield s*x,22,0
        for v in np.arange(15,22.1,.25):
            yield s*4,v,0
        for x in np.arange(4,16.1,.25):
            yield s*x,15,0
        for v in np.arange(9.1,15.1,.25):
            yield s*16,v,0
        for j in range(20):
            yield s*16,8.8-.4*j,.2*(j+1)
        for v in np.arange(0,1,.25):
            yield s*16,v,4
        for x in np.arange(2,16.1,.25):
            yield s*x,0,4
    for r in np.arange(8,17.4,.25):
        yield r*sin(2*A),r*cos(2*A),0
    for r in (8,12):
        for k in range(12):
            for d in np.linspace(-A,A,24):
                yield r*sin(2*k*A+d)/cos(d),r*cos(2*k*A+d)/cos(d),0


def faults(tri):
    yield from blocked(tri[tri[:,:,2].min(1)<Z+26]-[0,-3.55,Z],((x,v,y+4) for x,v,y in route()))
