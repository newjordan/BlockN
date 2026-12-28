"""Mountain Amida hall. Sloping double walks and a pendant, pierced lotus vault."""
from math import pi, tan, cos
from numpy import sin
import trimesh
from core.architectural_geometry import extrude_profile
from . import daibutsuden, phoenix
from .daigokuden import tower
from .garan import place
from .kigumi import block, _U, _W


N = 24
BEARING = 23+10*(.48/13+.52/169)-.18


def crossing():
    """Continuous spoke drops over the narrow saddle of a mitred hoop segment."""
    profile = [(2,14),(7,14),(7,14.5),(8,14.5),(8,14),(9,14),(9,15),(2,15)]
    yield 'spoke', extrude_profile(profile,.4)
    for s in (-1,1):
        m = block(7,8,14,15,-1,1)
        m.vertices[:,2] *= m.vertices[:,0]*tan(pi/N)
        m.vertices[_W==(s<0),2] = s*.2
        yield 'haunch',m
    yield 'saddle',block(7,8,14,14.5,-.2,.2)


def sector():
    yield from crossing()
    # Two petals bow away from a central vein, closing at both springings.
    for s in (-1,1):
        for i in range(16):
            t = (i+_U)/16
            m = block(2,8,15,15.22,-.065,.065)
            m.vertices[:,0] = 2+6.25*t
            m.vertices[:,1] += 5*(1-t)**2
            m.vertices[:,2] += s*(.07+.48*sin(pi*t))
            yield 'petal',m
    for j in range(7):
        z = (j-3)*.29
        y = 12.4+.11*abs(j-3)
        yield 'silk',block(7.42,7.5,y,14,z-.04,z+.04)
        yield 'drop',block(7.35,7.57,y-.34,y,z-.11,z+.11)


def canopy():
    boss = trimesh.creation.cylinder(2/cos(pi/N),6.22,sections=N)
    boss.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
    boss.apply_transform(trimesh.transformations.rotation_matrix(pi/N,[0,1,0]))
    yield 'boss',boss.apply_translation([0,17.11,0])
    for i in range(N):
        rot = trimesh.transformations.rotation_matrix(2*pi*i/N,[0,1,0])
        for role,m in sector():
            yield role,m.apply_transform(rot)
        if i%6==0:
            yield 'hanger',block(8.4,8.8,15,BEARING,-.18,.18).apply_transform(rot)
    for x in (-8.6,0,8.6):
        yield 'binder',block(x-.3,x+.3,BEARING,BEARING+1,-10.3,10.3)


def wing():
    for role,m in phoenix.passage(40):
        m.vertices[:,1] -= .9+m.vertices[:,0]*.15
        yield role,m
    for j in range(40):
        m = block(j,j+1,-10,-.9,-2,2)
        top = m.vertices[:,1]>-1
        m.vertices[top,1] -= .15*m.vertices[top,0]
        yield 'plinth',m


def members():
    for role,m in daibutsuden.members():
        if role=='dais':
            break  # replace the original full-height icon below
        if role=="beam" and abs(m.centroid[0])<.1:
            continue
        if role=="ishi" and m.extents[0]<1.1 and abs(m.centroid[0])>24:
            continue
        if role=='panel' and abs(m.centroid[0])>23 and 0<m.centroid[2]<6:
            continue
        yield role,m
    yield from place(daibutsuden.buddha(),0,0,scale=.63)
    yield from canopy()
    for j in range(24):
        yield 'terrace',block(-24+j*2,-22+j*2,-10,-.38,-18,18)
    for s in (-1,1):
        yield from place(wing(),24*s,3,0 if s>0 else 2)
        for role,m in place(tower(),72*s,0):
            yield role,m.apply_translation([0,-6,0])
