"""Chichibu Taki — speculative night festival, metres Y up.
External four-slot Geneva. Dwell is prescribed (no locking disc); pendant
trains stay plumb by construction rather than a pendulum simulation.
"""
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from . import renritsu, yamahoko
from .inuyama_tsuru import rail
from .nagoya_enso import rod
from .kigumi import block

SITES = [(18+11*i,13.5,-25-.29*i*i) for i in range(-6,7)]
D = 1.6
R = D/np.sqrt(2)
Q = np.pi/2


def turn(a):
    return rotation_matrix(a,[0,0,1])


def star(w=.07):
    """Cut the slot floors and straight cheeks into a single bored blank.
    Triangulate each half quadrant from its reentrant corner.
    """
    a = np.linspace(0,Q/2,7)
    b = np.linspace(np.arcsin(w/R),Q/2,9)
    pts = [[.38,w],[.38,0],*(.1*np.array([np.cos(a),np.sin(a)])).T,
           *(R*np.array([np.cos(b),np.sin(b)])).T]
    faces = [[0,i,i+1] for i in range(1,8)]+[[0,8,17]]+[[0,i,i-1] for i in range(17,9,-1)]
    pieces = []
    for j in range(4):
        for s in (-1,1):
            xy = np.asarray(pts)*[1,s]
            # End grain plus only external edges; radial seams stay open.
            tris = list(faces)+[[i+18 for i in f[::-1]] for f in faces]
            for i,k in [(0,1),*((i,i+1) for i in range(2,8)),*((i,i-1) for i in range(17,9,-1)),(9,0)]:
                tris.extend([[i,i+18,k],[k,i+18,k+18]])
            m = trimesh.Trimesh([[x,y,z] for z in (-.1,.1) for x,y in xy],tris,process=False)
            if s<0:
                m.invert()
            pieces.append(m.apply_transform(turn(j*Q)))
    mesh = trimesh.util.concatenate(pieces)
    mesh.merge_vertices()
    return mesh


def drive(r=.065):
    yield 'crank',rail(R,.25,r)
    yield 'peg',rod(R,-.14,.33,r)
    yield 'shaft',rod(0,.17,1.27,r)
    yield 'button',rod(0,1.27,1.36,.14)


def rotor():
    yield 'star',star()
    yield 'shaft',rod(0,-.98,1.27,.1)
    yield 'button',rod(0,1.27,1.36,.17)
    yield 'button',rod(0,-1.07,-.98,.17)
    for j in range(4):
        z = -.9+.16*j
        yield 'spar',rail(3,z,.1).apply_transform(turn(j*Q))
        yield 'pivot',rod(3,z-.08,z+.08,.1).apply_transform(turn(j*Q))


def cascade(j):
    yield 'hook',rod(0,-3.06,-.98+.16*j,.08)
    yield 'cord',block(-.023,.023,-2.6,0,-3.07,-3.03)
    for k in range(5):
        y = -.34-.49*k
        m = trimesh.creation.icosphere(subdivisions=1,radius=.18)
        yield 'lantern',m.apply_scale([1,1.21,1]).apply_translation([0,y,-3.05])
        for s in (-1,1):
            h = y+s*.204
            yield 'ink',block(-.09,.09,h-.019,h+.019,-3.14,-2.96)
    yield 'beni',block(-.05,.05,-2.88,-2.6,-3.10,-3.00)


def groups(t):
    for j,site in enumerate(SITES):
        p = np.broadcast_to(site,(len(t),3))
        cycles = .8*t+(j-6)/13
        n = np.floor(cycles+.5)
        a = np.clip(4*Q*(cycles-n),-Q/2,Q/2)
        angle = -n*Q-np.arctan2(R*np.sin(a),D-R*np.cos(a))
        yield p+[D,0,0],0,np.pi+4*Q*cycles,drive()
        yield p,0,angle,rotor()
        for k in range(4):
            b = angle+k*Q
            yield p+np.column_stack([3*np.cos(b),3*np.sin(b),0*t]),0,None,cascade(k)


def rack():
    yield 'platform',block(-1.6,2,-3.77,-3.57,-1.7,1.7)
    for x,r in [(0,.1),(D,.065)]:
        for z in (.56,1.16):
            yield 'bearing',rail(.6,z,r).apply_transform(turn(-Q)).apply_translation([x,0,0])
            yield 'peg',rod(x,z-.08,z+.08,r).apply_translation([0,-.6,0])
            yield 'stile',block(x-.16,x+.16,-3.57,-.76,z-.08,z+.08)
    yield 'lintel',block(-.16,D+.16,-1.6,-1.36,.64,1.08)


def fixed():
    yield from renritsu.members()
    yield 'street',block(-56,92,-.32,0,-41,-12)
    for j,site in enumerate(SITES):
        for role,m in yamahoko.float_frame(('jade','beni','indigo')[j%3]):
            if role=='crown':
                break
            yield role,m.apply_translation([site[0],0,site[2]])
        for role,m in rack():
            yield role,m.apply_translation(site)


def members():
    yield from fixed()
    for p,_,a,stock in groups(np.zeros(1)):
        frame = turn(0 if a is None else a[0])
        frame[:3,3] = p[0]
        for role,m in stock:
            yield role,m.apply_transform(frame)
