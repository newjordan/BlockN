"""Le Havre des Imagiers — a lifting bridge and stepped cathedral stone port."""
from math import pi, sin, cos
import numpy as np
from trimesh.creation import box
from .galilee import barrel, WEST
from .stone_routes import blocked


def extend(c, threshold, throat):
    def bed(tag,x,z,y,w,d,h,role='transept'):
        c.ashlar(role,(x,y+h/2,z),(w,h,d),havre=tag)

    bed('link',0,33.5,0,4,1,.45,'floor')
    bed('cap',0,(34+threshold)/2,6.45,2*throat,34-threshold,.4,'aisle_roof')
    for s in (-1,1):
        bed('return',s*(throat-.2),(34+threshold)/2,.45,.4,34-threshold,6)
    # An axial water gate under the covered bridge.
    barrel(c,0,34-WEST,24,-6,5,6,flat=True)
    barrel(c,0,34-WEST,24,11,6,7)
    bed('bridge',0,46,0,13,24,.45,'floor')
    for s in (-1,1):
        bed('abutment',5.65*s,46,-11,1.7,24,11)
        for z in range(34,59,6):
            bed('spur',s*6.6,z,-11,1.5,1.5,23)
            c.spire(s*6.6,12,z,1.7,7,'pinnacle')
        for z in range(37,58,6):
            c.window('nave_arcade',6*s,.45,z,6,10.55,.8,pi/2,glazed=False)
        bed('rail',s*6,46,.45,.65,24,.94,'pier_capital')
    c.window('nave_arcade',0,.45,58,12,10.55,.72,glazed=False)
    c.rose_wall(0,11,58,12,7)
    # A common spindle between two walking drums, driving a two-point sling.
    def rod(tag,a,b,r,role='ridge'):
        c.rib(role,[a,b],r,havre=tag)

    rod('axle',(-5.9,6,54),(5.9,6,54),.24)
    for s in (-1,1):
        bed(('journal',s),5.32*s,54,.45,.69,1,5.75)
        def rim(x,i):
            a = pi*i/16
            return s*x,6+3*cos(a),54+3*sin(a)
        for i in range(32):
            for x in (3.25,4.85):
                profile = [(-r*sin(k*pi/16),r*cos(k*pi/16))
                           for k,r in ((i,2.86),(i+1,2.86),(i+1,3.14),(i,3.14))]
                c.plate('ridge',profile,.28,s*x,6,54,pi/2,havre=('rim',s,x,i))
                if not i%4:
                    rod('spoke',(s*x,6,54),rim(x,i),.115,'vault_boss')
            rod(('rung',s,i),rim(3.25,i),rim(4.85,i),.105,'pier_capital')
        rod(('rope',s),(s*1.45,6,54),(s*1.45,2.95,54),.07,'vault_boss')
    bed('cradle',0,54,2.7,3.4,1,.3,'ridge')
    c.window('rose_tracery',0,3,54,2.78,2.8,.36,glazed=False)
    # Three retaining terraces; every second billet course is cross-laid.
    for j in range(3):
        z,y = 58+12*j,.45-2*j
        for i in range(10):
            bed(('step',j,i),0,z+.2+.4*i,-11,4,.4,11+y-.2*(i+1),'floor')
        bed(('yard',j),0,z+8,-11,36,8,9+y,'floor')
        for s in (-1,1):
            bed('wing',10*s,z+2,-11,16,4,11+y)
            for k in range(4):
                x = s*(4+3.55*k)
                for row in range(4-j):
                    for n in (-1,0,1):
                        a,b = (n*.86,0) if row%2 else (0,n*.86)
                        bed(('rough',s,j,k,row,n),x+a,z+2+b,y+row*.65,
                            .82 if row%2 else 2.56,2.56 if row%2 else .82,.65,
                            'pier_capital' if k==j else 'sill')
            c.window('nave_arcade',17*s,y-2,z+8,8,7,.85,pi/2,glazed=False)
            bed('cornice',17*s,z+8,y+5,1.3,8,.43,'pier_capital')
            for u in (4.55,11.45):
                bed('post',17*s,z+u,y-2,1.3,1,7.43)
                c.spire(17*s,y+5.43,z+u,1.42,5,'pinnacle')
    # Slip beds cut through the water plane into the submerged cradle.
    for x in (-12,0,12):
        for i in range(40):
            for lane in range(-3,4):
                m = box(extents=(1,.52,.5)).apply_translation([x+lane,-5.81,94.25+.5*i])
                m.vertices[:,1] -= (m.vertices[:,2]-94)*.2
                c.mesh('floor',m,havre=('slip',x,i,lane))
            for s in (-1,1):
                bed('bedrock',x+3*s,94.25+.5*i,-11,1,.5,4.93-i*.1)
    bed('tide',0,106,-8.1,46,24,.16,'glazing')


def route():
    for z in np.arange(33,58,.25):
        yield 0,z,.45
    for j in range(3):
        z,y = 58+12*j,.45-2*j
        for i in range(10):
            yield 0,z+.2+.4*i,y-.2*(i+1)
        for u in np.arange(4,12,.25):
            yield 0,z+u,y-2
        for x in np.arange(-15,15.1,.25):
            yield x,z+10,y-2
    for x in (-12,0,12):
        for z in np.arange(92,94,.25):
            yield x,z,-5.55
        for i in range(24):
            yield x,94.25+.5*i,-5.6-.1*i


def faults(tri):
    local = tri[tri[:,:,2].max(1)>32] + [0,11,0]
    for x,z,y,h in blocked(local,((x,z,y+11) for x,z,y in route())):
        yield x,z,y-11,h
