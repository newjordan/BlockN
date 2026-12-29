"""Kanazawa Kasaage — conjectural snow garden of lifting lantern tents.
Metres Y up. Point pivots and plumb drops; no inertia or rope simulation.
"""
import numpy as np
import trimesh
from . import renritsu
from .kanazawa_tsuri import pine, pole
from .kigumi import block

SITES = [(20+19*i,19-4*k,-22-18*k) for k in range(2) for i in range(-3,4)]
RAYS = np.arange(12)*np.pi/6


def sector(w=.145):
    """Slide a flared outrigger down the open top of each mitred stave."""
    t = np.tan(np.pi/12)
    # Plan, counterclockwise. The two shoulders share the lug's sloping faces.
    v = [[.48,-.48*t],[1.05,-1.05*t],[1.05,-.09],[.76,-w],
         [.76,w],[1.05,.09],[1.05,1.05*t],[.48,.48*t]]
    f = [[0,1,3],[1,2,3],[0,3,4],[0,4,7],[7,4,6],[4,5,6]]
    for role,pts,faces in [('stave',v,f),('tail',[v[3],v[2],[1.35,-.09],[1.35,.09],v[5],v[4]],
                           [[0,1,4],[0,4,5],[1,2,3],[1,3,4]])]:
        m = trimesh.creation.extrude_triangulation(np.array(pts),np.array(faces),.54)
        m.apply_translation([0,0,-.27])
        yield role,m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))


def collar():
    for a in RAYS:
        for role,m in sector():
            yield role,m.apply_transform(trimesh.transformations.rotation_matrix(a,[0,1,0]))


def motion(j,t):
    pitch = -.56+.29*np.cos(t*np.pi/5+j*.83)
    reach = 3.5*np.cos(pitch)
    rise = np.sqrt(16-reach**2)
    return pitch,np.arctan2(rise,reach),rise-3.5*np.sin(pitch)


def drops():
    for k in range(-2,3):
        h = 2.8-.45*abs(k)
        z = k*.32
        yield 'straw',pole((0,0,0),(0,-h,z),.027)
        yield 'paper' if k%2 else 'scarlet',pole((0,-h,z),(0,-h-.52,z),.146)
        for y in (-h,-h-.26,-h-.52):
            yield 'gold',pole((0,y,z),(0,y-.06,z),.154)
        yield 'silk',pole((0,-h-.58,z),(0,-h-.95,z),.052)


def groups(t):
    """Rigid groups described by world origin tracks and tangent-axis pitch."""
    up = np.array([0,1,0])
    for j,p in enumerate(SITES):
        pitch,brace,h = motion(j,t)
        runner = p-h[:,None]*up
        yield runner,None,None,collar
        for a in RAYS:
            d = np.array([np.cos(a),0,-np.sin(a)])
            axis = np.cross(d,up)
            top = np.broadcast_to(p+1.28*d,runner.shape)
            yield top,axis,pitch,lambda: [('spar',pole((0,0,0),(7,0,0),.09)),
                                          ('pin',pole((3.5,0,-.2),(3.5,0,.2),.12))]
            yield runner+1.28*d,axis,brace,lambda: [('strut',pole((0,0,0),(4,0,0),.069))]
            tip = top+7*(np.cos(pitch[:,None])*d+np.sin(pitch[:,None])*up)
            yield tip,axis,None,drops


def moving():
    for pos,axis,a,stock in groups(np.array([0])):
        mat = np.eye(4)
        if axis is not None:
            mat[:3,:3] = np.column_stack((np.cross([0,1,0],axis),[0,1,0],axis))
        if a is not None:
            mat = trimesh.transformations.rotation_matrix(a[0],axis)@mat
        mat[:3,3] = pos[0]
        for role,m in stock():
            yield role,m.apply_transform(mat)


def members():
    yield from renritsu.members()
    yield 'pond',block(-48,88,-.55,0,-51,-12)
    for x,y,z in SITES:
        yield 'snow',pole((x,-.1,z),(x,.18,z),7)
        for role,m in pine():
            if role not in ('mast','gold'):
                yield role,m.apply_translation([x,0,z])
        mast = trimesh.creation.cylinder(.47/np.cos(np.pi/12),sections=12,segment=[[0,0,0],[0,y+.27,0]])
        mast.apply_transform(trimesh.transformations.rotation_matrix(np.pi/12,[0,1,0]))
        yield 'mast',mast.apply_translation([x,0,z])
        yield 'gold',pole((x,y+.27,z),(x,y+1,z),.56)
        for role,m in collar():
            yield role,m.apply_translation([x,y,z])
    yield from moving()
