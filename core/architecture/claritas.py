"""Claritas — five ascending east chapels over a cross-hill pilgrim passage."""
from math import pi, sin, cos, tan
import numpy as np
from trimesh.creation import box
from trimesh.transformations import rotation_matrix
from core.architectural_geometry import extrude_profile
from .cathedral import pointed_arc
from .historic import sector_mesh
from .stone_routes import blocked

Z = 60
A = pi/8


def extend(c, threshold, throat):
    def bed(tag,x,z,w,d,y,h,role='transept'):
        c.ashlar(role,(x,c.b+y+h/2,Z+z),(w,h,d),claritas=tag)

    start = threshold-Z
    bed('porch',0,(start-26)/2,2*throat,-26-start,6,.4,'aisle_roof')
    bed('link',0,-26.5,4,1,-.45,.45,'floor')
    bed('terrace',0,-18,20,16,-.45,.45,'foundation')
    for s in (-1,1):
        bed('cheek',s*(throat-.2),(start-26)/2,.4,-26-start,0,6)
        for j in range(4):
            c.window('nave_arcade',s*3,c.b,Z-24+4*j,4,6,.55,pi/2,glazed=False)
        bed('walk',s*6.5,-18,7,16,-5.4,4.95)
        bed('walk',s*1.5,-18,3,16,-5.4,4.95)
    bed('canopy',0,-18,6,16,6,.4,'aisle_roof')
    # Paired sloping causeways in the cut, meeting the short axis of the tunnel.
    for s in (-1,1):
        x = s*11.5
        bed('entry',x,-25,3,2,-.45,.45,'floor')
        for j in range(44):
            m = box(extents=(3,.4,.5))
            m.apply_translation([x,c.b-.2,Z-23.75+j*.5])
            m.vertices[:,1] -= (m.vertices[:,2]-Z+24)*5/22
            c.mesh('floor',m,claritas=('ramp',s,j))
        bed('landing',x,0,3,4,-5.4,.4,'floor')
        bed('retaining',s*13.25,-12,.5,28,-5.4,5)
        bed('retaining',s*9.75,-6,.5,8,-5.4,5.4)
        bed('return',x,2.25,4,.5,-5.4,5.4)
    bed('crypt',0,0,20,4,-5.4,.4,'floor')
    # Turn the keyed barrel about the hill centre by rotating the local profiles.
    def shell(a,r,y,width,rise,count,tag):
        outer = pointed_arc(width,rise,12)
        turn = rotation_matrix(a,[0,1,0])
        for j in range(count):
            t = .47 if j%8 in (0,7) else .31
            inner = pointed_arc(width-t,rise-t,12)
            for i in range(23):
                lo,hi = i+int(i>11),i+1+int(i>=11)
                m = extrude_profile(np.vstack([outer[lo:hi+1],inner[lo:hi+1][::-1]]),.5)
                m.apply_translation([0,c.b+y,r+.25+.5*j]).apply_transform(turn).apply_translation([0,0,Z])
                c.mesh('vault_rib' if t>.4 else 'vault_web',m,claritas=('key',tag,j,i))
    shell(pi/2,-10,-2.4,2,2,40,'crypt')
    for s in (-1,1):
        bed('bank',0,s*6,19,8,-5.4,5)
    bed('choir',0,0,20,20,-.4,.4,'floor')
    # Octagonal high drum: paired lancets under a tapering lattice of stone.
    for k in range(-3,5):
        a = 2*A*k
        def bay(r,u,y,w,h,glass=False):
            c.window('aisle_window' if glass else 'nave_arcade',r*sin(a)+u*cos(a),c.b+y,
                     Z+r*cos(a)-u*sin(a),w,h,.46,a,glazed=glass)
        for r in (6,10):
            w = r*tan(A)
            bay(r,0,0,2*w,8)
            for s in (-1,1):
                bay(r,s*w/2,8,w,7,True)
            b = a+A
            x,v = r*sin(b)/cos(A),r*cos(b)/cos(A)
            h = 27 if r==6 else 15
            bed('shaft',x,v,.85,.85,0,h,'buttress_pier')
            c.spire(x,c.b+h,Z+v,1,5,'pinnacle')
            if r==6:
                for y in (15,21):
                    bay(r,0,y,2*w,6)
                for side in (-1,0,1):
                    c.rib('rose_tracery',[(x*(1-t)+side*2*sin(pi*t)*cos(b),c.b+27+15*t,
                                           Z+v*(1-t)-side*2*sin(pi*t)*sin(b))
                                          for t in np.linspace(0,1,25)],.16)
        def courses(m,role,tag):
            idx = np.array([0,1,4,5])
            left,right = m.vertices[idx],m.vertices[idx+2]
            for lane in range(4):
                unit = m.copy()
                for side in (0,1):
                    unit.vertices[idx+2*side] = left+(right-left)*(lane+side)/4
                c.mesh(role,unit,claritas=(*tag,lane))
        for j in range(8):
            r = 10-j*.5
            m = sector_mesh(0,Z,(r-.5)/cos(A),r/cos(A),pi/2-a-A,pi/2-a+A,
                            c.b+15,c.b+15.3,segments=1)
            p = m.vertices
            p[:,1] += .65*(10-p[:,0]*sin(a)-(p[:,2]-Z)*cos(a))
            courses(m,'aisle_roof',('pitch',k))
        if abs(k)>2:
            continue
        level = 4-2*abs(k)
        turn = rotation_matrix(a,[0,1,0])
        def stone(tag,u,r,w,d,y,h,role='transept'):
            m = box(extents=(w,h,d)).apply_translation([u,c.b+y+h/2,r])
            c.mesh(role,m.apply_transform(turn).apply_translation([0,0,Z]),claritas=tag)
        for j in range(16):
            r = 10.25+j*.5
            height = min(level,(j+1)/3)
            for i in range(4):
                n = 1+int(height)
                lift = (height+.4)/n
                for l in range(n):
                    stone(('pave',k,j),1.75*(i-1.5),r,1.75,.5,-.4+l*lift,lift,'floor')
            for s in (-1,1):
                for i in range(10+int(level/.6)+1):
                    stone('wall',s*3.35,r,.4,.5,i*.6,.6)
        # Recess the steps into the raised sanctuary, keeping the shared walk level.
        shell(a,10,level+6,3.55,4.4,16,k)
        bay(18,0,level,7,10.4,True)
        for s in (-1,1):
            for j in range(4):
                if abs(k)==2 and j<2:
                    continue
                for i in range(10):
                    stone('spur',s*3.2,11+2*j,.7,2,-5.4+.5*i,.5,'buttress_pier')
        stone('altar',0,17,2.5,1,level,1,'pier_capital')
    c.spire(0,c.b+42,Z,1.5,5,'pinnacle')


def route():
    for v in np.arange(-26,0,.3):
        yield 0,v,0
    for s in (-1,1):
        for x in np.arange(0,11.5,.25):
            yield s*x,-25,0
            yield s*x,0,-5
        for v in np.arange(-25,.1,.25):
            yield s*11.5,v,-min(5,max(0,v+24)*5/22)
    for k in range(-3,5):
        a = 2*A*k
        for t in np.linspace(-A,A,24):
            yield 8*sin(a+t)/cos(t),8*cos(a+t)/cos(t),0
        if abs(k)<=2:
            for r in np.arange(8,10,.25):
                yield r*sin(a),r*cos(a),0
            for j in range(13):
                r = 10.25+j*.5
                yield r*sin(a),r*cos(a),min(4-2*abs(k),(j+1)/3)


def faults(tri):
    yield from blocked(tri[tri[:,:,2].max(1)>Z-27]-[0,-4.55,Z],((x,v,y+5) for x,v,y in route()))
