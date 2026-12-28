"""Ria de Aveiro regatta: imagined paired wave stands, Y up, metres."""
from math import sin, cos
import numpy as np
import trimesh
from .kigumi import block, solid, _U, _V, _W
from .akita import rod


def cradle():
    """Draw the tongue down: bore 8 mm high, show bent oak pin in place."""
    for z,d,h in [(-.35,.26,0),(.35,.26,0),(0,.36,.008)]:
        m = trimesh.creation.annulus(.1,.5,height=d,sections=64)
        v = m.vertices
        outside = np.linalg.norm(v[:,:2],axis=1)>.3
        v[outside,:2] *= .5/np.abs(v[outside,:2]).max(axis=1)[:,None]
        v[~outside,1] += h
        if h:
            top = np.isclose(v[:,1],.5)
            v[top,1] = .94-np.sqrt(np.maximum(0,.35**2-v[top,0]**2))
            v[~top & outside & (v[:,1]>0),1] *= 1.88
        yield 'tongue' if h else 'fork',m.apply_translation((0,0,z))
    profile = [(0,-.65)]+[(.1,z) for z in (-.65,-.22,-.18,.18,.22,.65)]+[(0,.65)]
    pin = trimesh.creation.revolve(profile,sections=64)
    pin.vertices[abs(pin.vertices[:,2])<.2,1] += .008
    yield 'drawpin',pin


def crown(a,r):
    return 14+6*np.cos(5*a)**4+(.055*(r-51)**2)


def bay(i):
    a = .05*i
    def strip(r,s,y,t,j=0,n=1,roof=False):
        angle = a+.05*(j/n+_U/n)
        radius = r+(s-r)*_W
        height = y+t*_V
        if roof:
            height += crown(angle,radius)
        return solid(np.column_stack((radius*np.sin(angle),height,radius*np.cos(angle))))
    for j in range(20):
        yield 'board',strip(36+j*.3,36.3+j*.3,1.6,.4)
    for j in range(18):
        r,y = 42+j,2+j*.44
        yield 'tread',strip(r,r+1,y-.4,.4)
        yield 'riser',strip(r+.86,r+1,y,.44)
        if i%6:
            yield 'seat',strip(r+.5,r+.86,y+.32,.12)
            for k in (1,6):
                yield 'foot',strip(r+.52,r+.84,y,.32,k,8)
        else:
            yield 'board',strip(r+.47,r+.86,y,.22)
    for j in range(48):
        r = 39+j*.5
        yield 'rib',strip(r,r+.5,-.46,.46,0,10,True)
        for k in range(8):
            yield ('trim' if j in (0,47) else 'tile' if (i//6)%2 else 'blue'),strip(r,r+.5,0,.16,k,8,True)
    def point(r,y):
        return (r*sin(a),y,r*cos(a))
    for r in (37,41,47,53,59):
        h = 1.6+max(0,r-42)*.44
        yield 'pile',rod(point(r,-1),point(r,h-.28),.23)
        if r in (41,59):
            yield 'mast',rod(point(r,h+.4),point(r,crown(a,r)-.46),.21)
            for d in (-1,1):
                q = r+d*(2 if r==41 else 3)
                yield 'brace',rod(point(r,crown(a,r)-4),point(q,crown(a,q)-.4),.14)
            yield 'rail',strip(r-.18,r+.18,11,.26)
    yield 'sill',strip(36,42,1.32,.28,0,9)
    bearer = strip(42,60,1.32,.28,0,9)
    bearer.vertices[:,1] += _W*18*.44
    yield 'stringer',bearer
    if not i%2:
        turn = trimesh.transformations.rotation_matrix(a,[0,1,0])
        for role,m in cradle():
            yield role,m.apply_translation((0,3.5,38)).apply_transform(turn)
        yield 'plinth',block(-.5,.5,2,3,37.52,38.48).apply_transform(turn)
        yield 'oar',rod(point(33,4.24),point(40,4.24),.15)
        yield 'blade',block(-.32,.32,4.16,4.32,31,33).apply_transform(turn)


def members():
    yield 'lagoon',block(-73,73,-1.5,-1,-70,70)
    for side in (1,-1):
        for i in range(-24,24):
            for role,m in bay(i):
                if side<0:
                    m.apply_transform(np.diag([-1,1,-1,1]))
                yield role,m
    for lane in range(-2,3):
        z = lane*6
        for j in range(48):
            u = (j+_U)/24-1
            w = 1.35*(1-.96*u**4)
            y = -.85+2*u**6
            x = 15*u+lane*5
            yield 'keel',solid(np.column_stack((x,y+.2*_V,z+w*(2*_W-1))))
            for s in (-1,1):
                for k in range(5):
                    yield ('trim','blue','seat','tile','trim')[k],solid(np.column_stack((x,y+.2+.21*(k+_V),z+s*w+.12*(_W-.5))))
            if j%4==1:
                yield 'thwart',solid(np.column_stack((x,y+.76+.12*_V,z+w*(2*_W-1))))
