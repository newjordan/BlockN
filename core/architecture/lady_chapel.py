"""Star of the Sea — concentric processional arcades above a transverse confessio."""
from math import cos, sin, pi
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from .cathedral import pointed_arc


def extend(c, threshold, throat):
    z = c.back + c.outer + .105*c.w + 1
    b = c.b

    def stone(x,u,w,d,low,high,role='transept',**tags):
        c.ashlar(role,(x,b+(low+high)/2,z+u),(w,high-low,d),**tags)

    # Passage through the old axial diaphragm, out beyond the chevet plinth.
    length = z-threshold
    for s in (-1,1):
        stone(s*(throat-.16),-length/2,.32,length,0,7)
        stone(s*(7.5+throat)/2,.2,7.5-throat,.4,0,7)
    stone(0,-length/2,2*throat,length,7,7.35,'aisle_roof')
    stone(0,-.5,2*throat,1,-.45,0,'foundation')
    stone(0,8,15,16,-.45,0,'foundation')

    def barrel(crypt):
        # The low shell turns ninety degrees so the two descents meet its ends.
        radius,rise,y,count = (3,2.1,-2.55,30) if crypt else (7.5,5,7,32)
        n = 12 if crypt else 22
        outer = pointed_arc(radius,rise,n)
        for j in range(count):
            rib = j%8 in (0,7)
            t = .38 if rib else .28
            inner = pointed_arc(radius-t,rise-t,n)
            for i in range(2*n-1):
                a,h = i+int(i>=n), i+1+int(i>=n-1)
                mesh = extrude_profile(np.vstack([outer[a:h+1],inner[a:h+1][::-1]]),.5)
                if crypt:
                    mesh.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
                    mesh.apply_translation([j*.5-7.25,b+y,z+13])
                else:
                    mesh.apply_translation([0,b+y,z+j*.5+.25])
                c.mesh('vault_rib' if rib else 'vault_web',mesh,marian=(crypt,j,i))
            if crypt:
                for p,q in zip(outer,outer[1:]):
                    c.plate('wall_spandrel',[p,q,(q[0],rise),(p[0],rise)],.5,
                            j*.5-7.25,b+y,z+13,pi/2)
        if not crypt:
            for p,q in zip(outer,outer[1:]):
                c.plate('facade_gable',[(p[0],0),(q[0],0),q,p],.35,0,b+y,z+.175)
        return outer[n:]

    barrel(True)
    curve = barrel(False)
    stone(0,13,15,6,-5.4,-5,'floor')
    for u in (9.75,16.25):
        stone(0,u,15,.5,-5.4,-.45)
    for w,d,low,high,role in [(2.8,1.6,-5,-4.7,'sill'),(2.4,1.2,-4.7,-4,'rose_tracery'),
                              (2.6,1.4,-4,-3.8,'pier_capital')]:
        stone(0,13,w,d,low,high,role)
    for s in (-1,1):
        x = s*8.5
        stone(x,1.5,2,3,-.45,0,'floor')
        stone(x,13.25,2,5.5,-5.4,-5,'floor')
        for i in range(25):
            stone(x,3+.3*(i+.5),2,.3,-5.4,-.2*(i+1),'approach_step',confessio=(s,i))
        stone(x,8,2,16,3.3,3.65,'aisle_roof')
        stone(s*9.75,8,.5,16,-5.4,3.3)
        for u in (.2,15.8):
            stone(x,u,2,.4,-5.4,3.3)
        stone(s*7.25,6.5,.5,7,-5.4,0)
        stone(s*7.25,1.5,.5,3,3,7)
        for j in range(4):
            u = 3+(j+.5)*3.25
            stone(s*7.25,u,.5,3.25,0,3.8)
            c.window('aisle_window',s*7.25,b+3.8,z+u,3.25,3.2,.5,pi/2)
        for j in range(5):
            u = j*4
            for r,h in ((2.2,11.45),(4.8,10)):
                stone(s*r,u,.55,.55,0,h,'nave_pier')
                stone(s*r,u,.85,.85,5.5,5.85,'pier_capital')
                if j:
                    c.window('nave_arcade',s*r,b,z+u-2,3.45,5.6,.38,pi/2,glazed=False)
            stone(s*7.8,u,.6,.65,3.65,7.3,'buttress_pier')
            c.profiled_prism('pinnacle',s*7.8,b+7.3,z+u,.6,.65,2.6)

    # Three concentric polygons: open inner screens, then seven glazed facets.
    def point(r,y,a):
        return [r*cos(a),b+y,z+16+r*sin(a)]
    for r,n,h in ((2.2,3,11.45),(4.8,7,10),(7.25,7,7)):
        for j in range(n):
            a = pi*(j+.5)/n
            x,_,v = point(r*cos(pi/(2*n)),0,a)
            width = 2*r*sin(pi/(2*n))
            if r<7:
                c.window('nave_arcade',x,b,v,width,5.6,.38,pi/2-a,glazed=False)
            else:
                for l,rim in zip(np.linspace(-width/2,width/2,6),np.linspace(-width/2,width/2,6)[1:]):
                    c.plate('sill',[(l,0),(rim,0),(rim,2.3),(l,2.3)],.5,x,b,v,pi/2-a)
                c.window('clerestory_frame',x,b+2.3,v,width,4.7,.5,pi/2-a,lights=3,corona=j)
            if j:
                px,_,pz = point(r,0,j*pi/n)
                stone(px,pz-z,.5,.5,0,h,'apse_pier')
    for j in range(21):
        angles = [pi*(j+k)/21 for k in (0,1)]
        def wedge(p,q,t,role):
            vertices = [point(r,y-d,a) for r,y in (p,q) for d in (0,t) for a in angles]
            c.mesh(role,trimesh.convex.convex_hull(vertices),fan=j)
        for k in range(6):
            wedge((1.25*k,0),(1.25*(k+1),0),.45,'floor')
        for p,q in zip(curve,curve[1:]):
            wedge(p+ [0,7],q+ [0,7],.45 if j%3==0 else .3,'vault_web')
    stone(0,16,2,1,0,1,'sill')
    stone(0,16,2.5,1.3,1,1.24,'pier_capital')


def faults(boxes, z=33.992, b=.45):
    """Default precinct datum; sweep both processions and the lower circuit."""
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    def walk(x,u,y=0):
        mask = (hi[:,0]>x-.26)&(lo[:,0]<x+.26)&(hi[:,2]>z+u-.14)&(lo[:,2]<z+u+.14)
        if np.any(mask&(hi[:,1]>b+y+.001)&(lo[:,1]<b+y+2)) or not np.any(mask&(abs(hi[:,1]-b-y)<.001)):
            yield x,u,y
    for u in np.arange(-7,14,.25):
        yield from walk(0,u)
    for r in (3.45,5.85):
        for a in np.linspace(0,pi,81):
            yield from walk(r*cos(a),16+r*sin(a))
        for s in (-1,1):
            for u in np.arange(2,16,.25):
                yield from walk(s*r,u)
    for s in (-1,1):
        for x in np.linspace(0,8.5,35):
            yield from walk(s*x,2)
            yield from walk(s*x,11.6,-5)
        for i in range(25):
            yield from walk(s*8.5,3+.3*(i+.5),-.2*(i+1))
        for u in np.linspace(10.7,11.6,6):
            yield from walk(s*8.5,u,-5)
