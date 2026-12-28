"""Lucerne guild crossing study. Double-hook stringers and painted folded tympana, Y up."""
import numpy as np
from core.architectural_geometry import extrude_profile
from .garan import place
from .kigumi import block
from .woolhall import brace, cut_stock


def splice():
    # Two rising shoulders resist withdrawal; butterfly drift traps vertical opening.
    xs = [-8,-1.5,-1,-.55,-.16,.16,.55,1,1.5,8]
    ys = [-.55,-.21,-.14,0,.14,.21,.55]
    levels = [6,1,5,3,3,3,1,5,0]
    for side in (True,False):
        m = cut_stock(xs,ys,[-.38,.38],lambda i,j,k:
                      (j<levels[i])==side and not (i==4 and j in (2,3)))
        x,y,z = m.vertices.T
        flares = np.isclose(abs(x),.16)&np.isclose(abs(y),.14)
        x[flares] *= 1.6
        yield 'hook' if side else 'counter',m
    key = cut_stock([-.16,.16],[-.14,0,.14],[-.58,.58],lambda *args: True)
    key.vertices[np.abs(key.vertices[:,1])>.1,0] *= 1.6
    yield 'drift',key


def gable(index):
    yield 'tie',block(-.18,.18,6,6.4,-5,5)
    for s in (-1,1):
        yield 'post',block(-.18,.18,1.6,6,s*4-.18,s*4+.18)
        for role,a,b,h,k in [('rafter',0,5.4,10.8,11.1),('gold',0,4.4,10.54,10.8)]:
            m = block(-.16,.16,h,k,*sorted([s*a,s*b]))
            m.vertices[:,1] -= abs(m.vertices[:,2])
            yield role,m
        # Each painted wing folds forward at its outer corner.
        for i in range(16):
            a,b = i*.255,(i+1)*.255
            m = block(-.045,.045,6.4,10.54,*sorted([s*a,s*b]))
            x,y,z = m.vertices.T
            y[y>10] -= abs(z[y>10])
            x += .038*abs(z)
            yield 'azure' if index%2 else 'red',m
        for i in range(7):
            z = s*(.86+i*.42)
            m = extrude_profile([(z-.18,6.95),(z,7.32),(z+.18,6.95),(z,6.58)],.04)
            m.apply_transform(trimesh_rotation())
            m.vertices[:,0] += .065+.038*abs(m.vertices[:,2])
            yield 'gold',m
    for j in range(16):
        t = j*np.pi/8
        m = extrude_profile([(-.08,.48),(0,1.36 if j%2 else 1.07),(.08,.48)],.05)
        a,b = m.vertices[:,[0,1]].T.copy()
        m.vertices[:,0] = a*np.cos(t)-b*np.sin(t)
        m.vertices[:,1] = 8.22+a*np.sin(t)+b*np.cos(t)
        m.apply_transform(trimesh_rotation())
        m.vertices[:,0] += .058+.038*abs(m.vertices[:,2])
        yield 'gold',m


def trimesh_rotation():
    return np.array([[0,0,1,0],[0,1,0,0],[-1,0,0,0],[0,0,0,1]])


def tower():
    yield 'raft',block(-7,7,-.5,1.6,-7,7)
    for j in range(8):
        t = j*np.pi/4
        rot = np.array([[np.cos(t),0,np.sin(t),0],[0,1,0,0],[-np.sin(t),0,np.cos(t),0],[0,0,0,1]])
        def facet(a,b,h,k,r,d,slope=0):
            m = block(a,b,h,k,0,d)
            x,y,z = m.vertices.T
            z += r-slope*(y-h)
            x *= z*np.tan(np.pi/8)
            return m.apply_transform(rot)
        yield 'pile',facet(-.89,-.7,-10,-.5,5,.52)
        for level in range(4):
            h = 1.6+5*level
            yield 'post',facet(-1,-.83,h,h+4.6,5,.38)
            yield 'tie',facet(-1,1,h+4.6,h+5,5,.7)
            for i in range(20):
                if 5<=i<15 and level==0 and j==4:
                    continue
                if not 5<=i<15 or level<2:
                    yield 'board',facet(i/10-1,(i+1)/10-1,h,h+4.6,4.8,.2)
                else:
                    yield 'renji',facet(i/10-1,i/10-.96,h,h+4.6,4.8,.2)
        for i in range(40):
            for k in range(20):
                yield 'kawara',facet(k/10-1,(k+1)/10-1,21.6+i*.45,22.05+i*.45,7-.17*i,.18,.17/.45)
    yield 'gold',block(-.23,.23,39.6,42,-.23,.23)


def railing(x,z):
    for h in (1.6,2.92):
        yield 'rail',block(x+.18,x+3.82,h,h+.18,z-.12,z+.12)
    for j in range(13):
        a = x+.28+j*.28
        yield 'pale',block(a,a+.08,1.78,2.92,z-.08,z+.08)


def members():
    for s in (-1,1):
        yield 'landing',block(32*s-2,32*s+2,1.15,1.6,*sorted([s*5,s*7]))
        yield from place(tower(),32*s,12*s,0 if s>0 else 2)
    for i in range(10):
        x = 16*i-72
        yield 'capbeam',block(x-1,x+1,-1,0,-5,5)
        for z in range(-4,5,2):
            a = x+(-1)**(z//2)*.46
            yield 'pile',block(a-.4,a+.4,-10,-1,z-.4,z+.4)
            for s in (-1,1):
                if abs(x+6*s)<72:
                    yield 'strut',brace(a,-6,z,x+6*s-a,6)
    for x in range(-64,65,16):
        for z in range(-4,5,2):
            for role,m in splice():
                yield role,m.apply_translation([x,.55,z])
        for i in range(32):
            a = x-8+i*.5
            yield 'joist',block(a+.12,a+.38,1.1,1.44,-5,5)
        for i in range(40):
            yield 'board',block(x-8,x+8,1.44,1.6,i*.25-5,i*.25-4.751)
    for i in range(37):
        x = 4*i-72
        yield from place(gable(i),x,0)
        if i==36:
            break
        for s in (-1,1):
            z = 4*s
            if x not in (32*s-4,32*s):
                yield from railing(x,z)
            for j in range(18):
                for k in range(12):
                    a = x+k/3
                    m = block(a,a+.332,11.1,11.23,*sorted([s*j*.3,s*(j+1)*.3]))
                    m.vertices[:,1] -= abs(m.vertices[:,2])
                    yield 'kawara',m
