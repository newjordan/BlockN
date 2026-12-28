"""Shōsōin study. Two locked log vaults flank the boarded central treasury."""
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from .kigumi import block, sori, solid
from .yumedono import drum


def log(upper):
    """Cut two half laps, then crease the exposed cheek along the lap plane."""
    edge = [(-6.15,0)]
    for x in (-5.6,5.6):
        edge.extend([(x-.2,0),(x-.2,.16),(x+.2,.16),(x+.2,0)])
    blank = extrude_profile(edge+[(6.15,0),(6.15,.32),(-6.15,.32)],.4)
    faces = []
    for tri in blank.triangles:
        if np.all(tri[:,1]==.16):
            faces.append(tri)
            continue
        for sign in (-1,1):
            poly = []
            for a,b in zip(tri,tri[[1,2,0]]):
                if sign*(a[1]-.16)>=0:
                    poly.append(a)
                if (a[1]-.16)*(b[1]-.16)<0:
                    poly.append((a+b)/2)
            for i in range(2,len(poly)):
                faces.append([poly[0],poly[i-1],poly[i]])
    m = trimesh.Trimesh(np.reshape(faces,(-1,3)),np.arange(3*len(faces)).reshape(-1,3))
    _,y,z = m.vertices.T
    z[z<0] += 1.75*abs(y[z<0]-.16)
    if not upper:
        y[:] = .32-y
        m.invert()
    return m


def vault(center):
    for i in range(4):
        angle = i*np.pi/2
        stock = log(i%2==1).apply_translation([0,0,-5.6])
        stock.apply_transform(trimesh.transformations.rotation_matrix(angle,[0,1,0]))
        for j in range(24):
            yield ('return' if i%2 else 'aze'),stock.copy().apply_translation([center,5+.32*j,0])


def platform(open_hatch):
    for x in range(-18,19,4):
        for z in np.linspace(-6,6,6):
            yield 'ishi',block(x-.74,x+.74,0,.4,z-.74,z+.74)
            yield 'stilt',drum(.46,.4,3.6).apply_translation([x,0,z])
            yield 'capstone',block(x-.56,x+.56,3.6,3.88,z-.56,z+.56)
        yield 'girder',block(x-.31,x+.31,3.88,4.4,-6.65,6.65)
    for i in range(-12,13):
        z = i*.52
        for a,b in ([(-18.6,-1.1),(1.1,18.6)] if abs(i)<2 else [(-18.6,18.6)]):
            yield 'joist',block(a,b,4.4,4.82,z-.1,z+.1)
    for x in (-1,1):
        yield 'header',block(x-.1,x+.1,4.4,4.82,-.94,.94)
    for i in range(-93,93):
        x = i*.2
        if -5<=i<5:
            for a,b in ((-6.5,-1),(1,6.5)):
                yield 'board',block(x,x+.2,4.82,5,a,b)
            if not open_hatch:
                yield 'hatch',block(x,x+.2,4.82,5,-1,1)
        else:
            yield 'board',block(x,x+.2,4.82,5,-6.5,6.5)


def members(open_hatch=True):
    yield from platform(open_hatch)
    for c in (-12,12):
        yield from vault(c)
    for s in (-1,1):
        z = s*5.6
        for i in range(-22,22):
            x = i*.25
            door = -6<=i<6 and s<0
            yield 'door' if door else 'panel',block(x,x+.25,5,9 if door else 12.68,z-.1,z+.1)
            if door:
                yield 'panel',block(x,x+.25,9,12.68,z-.1,z+.1)
        for x in (-5.68,-1.68,1.68,5.68):
            yield 'jamb',block(x-.18,x+.18,5,12.68,z-.42,z-.1)
        for y in (5.4,8.5,9.1,12):
            yield 'belt',block(-5.5,5.5,y,y+.22,z-.58,z-.42)
        yield 'plate',block(-18.2,18.2,12.68,13.08,z-.27,z+.27)
    # Six ranks of shelves in each vault, with iron-bound document chests.
    for c in (-12,12):
        for x in (c-4,c-2,c+2,c+4):
            for z in (-4.5,-1.5,1.5,4.5):
                for dx in (-.56,.56):
                    yield 'upright',block(x+dx-.06,x+dx+.06,5,11.6,z-.06,z+.06)
            for level in range(6):
                y = 5.3+level
                yield 'shelf',block(x-.5,x+.5,y,y+.12,-4.75,4.75)
                for j in range(-5,5):
                    z = j*.92+.46
                    yield 'chest',block(x-.42,x+.42,y+.12,y+.78,z-.4,z+.4)
                    for d in (-.26,.26):
                        yield 'strap',block(x-.43,x+.43,y+.78,y+.82,z+d-.04,z+d+.04)
                        for side in (-1,1):
                            a = x+.425*side
                            yield 'strap',block(a-.005,a+.005,y+.12,y+.78,z+d-.04,z+d+.04)
    for x in range(-18,19):
        yield 'tie',block(x-.15,x+.15,13.08,13.44,-7,7)
    for z in (-5.65,5.65):
        yield 'purlin',block(-18.25,18.25,13.44,13.84,z-.35,z+.35)
    # Rectangular hip with individual scribed supports below the outer rafters.
    for role,m in sori(21,8.6,8.3,5.8,13.65,29):
        if role=='taruki':
            v = m.vertices.copy()
            if np.max(abs(v[:,2]))<=7 and np.max(abs(v[:,0]))<18.2 and 5.5<abs(v[:,2].mean())<5.8:
                v[[2,3,6,7]]=v[[0,1,4,5]]
                v[[0,1,4,5],1]=13.84
                yield 'saddle',solid(v)
        yield role,m
    yield 'ridge',block(-13,13,19.45,20.1,-.44,.44)
