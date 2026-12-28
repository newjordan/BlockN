"""Iza valley mill cascade study, Maramureș. Metres, Y up, shafts along Z."""
from math import pi, tan, sin, cos
import trimesh
from .kigumi import block
from .woolhall import cut_stock

K = tan(pi/24)


def saddle():
    """One felloe and bucket cheek; axial cotter bears against inner polygon."""
    rim = cut_stock([-.6,-.16,.16,.6],[4,4.5],[-.2,-.12,.12,.2],
                    lambda i,j,k: i!=1 or k!=1)
    x,y,z = rim.vertices.T
    ends = abs(x)>.5
    x[ends] = x[ends]*K*y[ends]/.6
    yield 'felloe',rim
    cheek = cut_stock([-.52,-.16,-.08,.08,.16,.52],[3.6,3.82,4,4.5,5.3],
                       [-.2,-.12,.12,.2],lambda i,j,k: j==3 or
                       (0<i<4 and k==1 and not(i==2 and j==1)))
    for role,m in [('saddle',cheek),('cotter',block(-.08,.08,3.82,4,-.4,.4))]:
        x,y,z = m.vertices.T
        face = y==3.82
        y[face] += .13*z[face]
        yield role,m


def wheel():
    yield 'shaft',trimesh.creation.cylinder(.38,height=13).apply_translation([0,0,-4])
    for side in (-1,1):
        hub = trimesh.creation.annulus(.38,.9,height=.56)
        yield 'hub',hub.apply_translation([0,0,1.4*side])
    for i in range(24):
        rot = trimesh.transformations.rotation_matrix(i*pi/12,[0,0,1])
        for side in (-1,1):
            for role,m in saddle():
                yield role,m.apply_translation([0,0,1.4*side]).apply_transform(rot)
            if i%3==0:
                spoke = block(-.14,.14,.88,4.1,1.4*side-.14,1.4*side+.14)
                x,y,z = spoke.vertices.T
                y[y>4] = (4-abs(x[y>4])*sin(pi/24))/cos(pi/24)
                yield 'spoke',spoke.apply_transform(trimesh.transformations.rotation_matrix(
                    (i+.5)*pi/12,[0,0,1]))
        blade = block(-.4,-.28,4.5,5.3,-1.2,1.2)
        blade.vertices[:,0] += .85*(blade.vertices[:,1]-4.5)
        yield 'scoop',blade.apply_transform(rot)
        yield 'sole',block(-4.5*K,4.5*K,4.4,4.5,-1.2,1.2).apply_transform(rot)


def mill():
    for role,m in wheel():
        yield role,m.apply_translation([0,6,0])
    yield 'bearing',block(-.65,.65,0,5.62,1.85,2.4)
    yield 'bank',block(-12,12,-1,0,-18,4)
    for j in range(100):
        x = -20+j*.2
        yield 'flume',block(x,x+.2,11.52,11.68,-1,1)
    for s in (-1,1):
        yield 'lip',block(-20,0,11.68,12.24,s-.09,s+.09)
        for x in (-11,-7):
            yield 'trestle',block(x-.22,x+.22,0,11.52,s-.2,s+.2)
    for x in range(-8,9,4):
        for z in (-15,-9,-3):
            if x or z!=-3:
                yield 'post',block(x-.24,x+.24,0,10,z-.24,z+.24)
        yield 'tie',block(x-.24,x+.24,10,10.4,-16,-2)
    for j in range(60):
        z = -15+j*.2
        yield 'board',block(-8,8,3.16,3.4,z,z+.197)
    for z in (-15,-12,-9,-6,-3):
        yield 'girder',block(-8,8,2.76,3.16,z-.2,z+.2)
    for x in (-5,5):
        for j in range(4):
            stone = trimesh.creation.cylinder(1.62,height=.39).apply_transform(
                trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
            yield 'runner',stone.apply_translation([x,3.6+.4*j,-9])
        yield 'spindle',block(x-.17,x+.17,5,9,-9.17,-8.83)
    for s in (-1,1):
        for j in range(25):
            y = .4*j
            if not 14<=j<=16:
                yield 'log',block(8*s-.16,8*s+.16,y,y+.39,-15.5,-2.5)
            for a in (-8,-4,0,4):
                if s==1 and a in (-4,0) and j<18 or 13<=j<=17 and a in (-8,4):
                    continue
                yield 'log',block(a,a+4,y,y+.39,-9+6*s-.16,-9+6*s+.16)
        for j in range(26):
            w = 8-.3*j
            yield 'gable',block(-w,w,10.4+.4*j,10.79+.4*j,-9+6*s-.15,-9+6*s+.15)
        for j in range(17):
            z = -17+j
            m = block(min(0,9*s),max(0,9*s),21,21.42,z-.1,z+.1)
            m.vertices[:,1] -= 1.28*abs(m.vertices[:,0])
            yield 'rafter',m
        for j in range(45):
            a,b = sorted((.2*j*s,.2*(j+1)*s))
            for k in range(64):
                z = -17+k*.25
                m = block(a,b,21.42,21.54,z,z+.247)
                m.vertices[:,1] -= 1.28*abs(m.vertices[:,0])
                yield ('shake' if (7*k+j)%5 else 'aspen'),m
    yield 'ridge',block(-.18,.18,21.54,21.92,-17.4,-.6)


def members():
    for i in (-1,0,1):
        for role,m in mill():
            yield role,m.apply_translation([24*i,-11*i,0])
