"""Hida Bangasa — imagined yatai parade. Sliding runner drives twelve pairs
of equal-length hinoki stays. Fabric extension represents unfolding, not strain.
Metres, Y up. Local +X outboard; +Z along the hinge pin.
"""
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from . import renritsu, yamahoko
from .nagoya_enso import beam, rod
from .kigumi import block
from .takayama_shishi import oval

SITES = [(20+13*i,16,-23-2*abs(i)) for i in range(-4,5)]
PITCH = np.pi/6
W = np.tan(PITCH/2)


def blade(z,r=.052,tail=False):
    m = beam(1,0,r)
    x = m.vertices[:,0]
    if tail:
        x[np.isclose(x,1.36)] = 3.6
    x[x>.601] += 1.2
    x[np.isclose(x,.6)] = 1.2
    return m.apply_scale([1,1,.5]).apply_translation([0,0,z])


def pin(x,r):
    yield 'peg',rod(x,-.15,.15,r)
    for z in (-.18,.15):
        yield 'button',rod(x,z,z+.03,.083)


def hub(top,r=.052):
    m = trimesh.creation.annulus(.29,.6/np.cos(PITCH/2),height=.38,sections=12)
    m.apply_transform(rotation_matrix(PITCH/2,[0,0,1]))
    yield 'cap' if top else 'runner',m.apply_transform(rotation_matrix(np.pi/2,[1,0,0]))
    for i in range(12):
        turn = rotation_matrix(i*PITCH,[0,1,0])
        for z in ((-.1,.1) if top else (0,)):
            m = beam(0,0,r).apply_scale([1,1,.5])
            x = m.vertices[:,0]
            x[np.isclose(x,-.16)] = -.4
            yield 'ear',m.apply_translation([1,0,z]).apply_transform(turn)
        for role,m in pin(1,r):
            yield role,m.apply_transform(turn)


def rib(color,r=.052):
    yield 'spar',blade(0,r,True)
    yield from pin(2.4,r)
    for j in range(15):
        x = .25+.3*j
        yield 'gold' if j%5==4 else color,block(x,x+.3,.16,.192,-W,W)


def wing(color):
    for j in range(15):
        x = .25+.3*j
        m = block(x,x+.3,.16,.192,0,1)
        m.vertices[:,2] *= W*m.vertices[:,0]
        yield ('gold' if j in (4,14) else 'silk' if j in (6,7,12) else color),m


def groups(t):
    """World translation, yaw, hinge angle, transverse scale, local stock."""
    for j,site in enumerate(SITES):
        a = .76-.44*np.cos(np.pi*t/5+(j-4)*1.16)
        drop = np.column_stack([0*t,4.8*np.sin(a),0*t])
        base = np.broadcast_to(site,drop.shape)
        yield base-drop,0,None,None,hub(False)
        for i in range(12):
            yaw = i*PITCH
            axis = rotation_matrix(yaw,[0,1,0])[:3,:3]
            start = base+axis[:,0]
            color = ('beni','indigo','jade')[(j+i%2)%3]
            yield start,yaw,-a,None,rib(color)
            yield start-drop,yaw,a,None,[('stay',blade(z)) for z in (-.1,.1)]
            for s in (-1,1):
                parts = list(wing(color))
                if s<0:
                    for _,m in parts:
                        m.apply_scale([1,1,-1])
                yield start+s*W*axis[:,2],yaw,-a,np.cos(a),parts


def fixed():
    yield from renritsu.members()
    yield 'street',block(-42,82,-.32,0,-40,-12)
    for j,(x,y,z) in enumerate(SITES):
        for role,m in yamahoko.float_frame('beni' if j%2 else 'indigo'):
            if role=='crown':
                break
            yield role,m.apply_translation([x,0,z])
        yield 'platform',block(x-1.42,x+1.42,9.73,9.98,z-1.7,z+1.7)
        yield 'mast',trimesh.creation.cylinder(.275,sections=48,segment=[[x,9.98,z],[x,16.4,z]])
        yield oval('gold',[x,16.64,z],[.39,.43,.39])
        for role,m in hub(True):
            yield role,m.apply_translation([x,y,z])


def members():
    yield from fixed()
    for p,yaw,a,k,stock in groups(np.zeros(1)):
        frame = rotation_matrix(yaw,[0,1,0])
        if a is not None:
            frame = frame@rotation_matrix(a[0],[0,0,1])
        if k is not None:
            frame[:3,2] *= k[0]
        frame[:3,3] = p[0]
        for role,m in stock:
            yield role,m.apply_transform(frame)
