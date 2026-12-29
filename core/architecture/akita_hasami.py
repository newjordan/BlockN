"""Akita Hasami — imagined snow festival of rising paper moons. Y up, metres."""
import numpy as np
import trimesh
from . import renritsu
from .kigumi import block
from .chichibu_hana import turned

SITES = [(20+12*i,1.2,-36+14*k) for k in range(2) for i in range(k-4,5-k)]


def bar(r=.16):
    # Three annular fans share edges at the quarter stations. Extrude only
    # after welding the planar stock, so there are no hidden partition caps.
    a = np.arange(32)*np.pi/16
    rays = np.column_stack((np.cos(a),np.sin(a)))
    edge = rays/abs(rays).max(1)[:,None]
    pts,faces = [],[]
    for x in (-5,0,5):
        rim = edge*.32
        rim[:,0] *= np.where(edge[:,0]*x>0,1,2.5/.32)
        n = len(pts)
        pts.extend(np.vstack((rays*(r+.006),rim))+[x,0])
        for i in range(n,n+32):
            j = n+(i-n+1)%32
            faces.extend([(i,i+32,j),(j,i+32,j+32)])
    v,idx = np.unique(np.round(pts,10),axis=0,return_inverse=True)
    return trimesh.creation.extrude_triangulation(v,idx.ravel()[faces],.35)


def arms(s,r=.16):
    for d in (-1,1):
        yield 'beni' if s==1 else 'hinoki',bar(r).apply_translation((0,0,1.5*d+.18*s-.175))


def axle(end,r=.16):
    yield 'peg',trimesh.creation.cylinder(r,4.56,sections=48)
    for d in (-1,1):
        h = .52 if end else .29
        yield 'wheel' if end else 'boss',trimesh.creation.annulus(r,h,height=.38,sections=48).apply_translation((0,0,d*2.05))


def rails(y):
    for d in (-1,1):
        z = 2.05*d
        yield 'ink',block(-5.55,5.55,y,y+.34,z-.32,z+.32)


def moon():
    yield from rails(.52)
    for i in range(36):
        yield 'board',block(-5.4+.3*i,-5.1+.3*i,.86,1.04,-2.7,2.7)
    yield 'ink',turned([(0,1.04),(1.65,1.04),(1.65,1.44),(0,1.44)])
    # Pleated paper gores, a pair of lozenge bands and vermilion ribs.
    for i in range(48):
        for j in range(16):
            m = block(i,i+1,j,j+1,-.08,0)
            u,v,w = m.vertices.T.copy()
            a = u*np.pi/24
            radius = 1.5+1.85*np.sin(v*np.pi/16)+w+.09*(u%2)
            m.vertices[:] = np.column_stack((radius*np.sin(a),1.44+.39*v,radius*np.cos(a)))
            motif = abs(i%8-3.5)+abs(j%8-3.5)
            yield ('beni' if motif==3 or j in (0,15) else 'amber' if motif<3 else 'light'),m
    yield 'ink',turned([(0,7.68),(1.65,7.68),(1.65,8),(0,8)])
    yield 'snow',turned([(0,8),(1.62,8),(1.27,8.3),(0,8.48)])


def groups():
    for s in (-1,1):
        yield s,0,list(arms(s))
    yield 0,0,list(axle(False))
    for d in (-1,1):
        for k in (-1,1):
            yield d,k,list(axle(True))
    yield 0,1,list(moon())


def motion(j,t,s,k):
    a = .86+.34*np.sin(np.pi*t/4+j*1.3)
    x = s*5*np.cos(a) if k else np.zeros_like(a)
    y = (1+k)*5*np.sin(a)
    return np.column_stack((x,y,np.zeros_like(a)))+SITES[j], s*a if not k else None


def moving():
    for j in range(len(SITES)):
        for s,k,parts in groups():
            p,a = motion(j,np.array([0]),s,k)
            for role,m in parts:
                if a is not None:
                    m.apply_transform(trimesh.transformations.rotation_matrix(a[0],[0,0,1]))
                yield role,m.apply_translation(p[0])


def shelter():
    for j in range(14):
        for i in range(32):
            if j<6 and i in (30,31,0,1):
                continue
            m = block(i,i+1,j,j+1,0,.48)
            u,v,w = m.vertices.T.copy()
            a = u*np.pi/16
            r = .12+3.4*np.cos(v*np.pi/28)+w
            m.vertices[:] = np.column_stack((-r*np.sin(a),.4*v,-r*np.cos(a)))
            yield 'ice' if (i+j)%5==0 else 'snow',m
    yield 'snow',turned([(0,5.6),(.6,5.6),(0,5.84)])
    yield 'amber',turned([(0,0),(.66,0),(.66,1.5),(0,2)])


def members():
    yield from renritsu.members()
    yield 'ice',block(-36,76,-.4,0,-54,-9)
    for x,y,z in SITES:
        yield 'ishi',block(x-5.6,x+5.6,0,.34,z-2.7,z+2.7)
        for role,m in rails(.34):
            yield role,m.apply_translation((x,0,z))
    for x in range(-28,69,12):
        for role,m in shelter():
            yield role,m.apply_translation((x,0,-47))
    yield from moving()
