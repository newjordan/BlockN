"""Inuyama Azusa — conjectural segmented stage bows, metres, Y up.
Each limb follows a constant-turn polygon; solve the two fixed-length
silk runs first, then the doll's elbow. Trigger gestures without firing.
"""
import numpy as np
from trimesh.transformations import rotation_matrix
from . import koromo_yumi as doll, renritsu, yamahoko
from .inuyama_tsuru import rail, pin
from .nagoya_enso import rod
from .kigumi import block

SITES = [(18+11*i,14,-25-.18*i*i) for i in range(-7,8)]
PITCH, SILK = .65, 4.17


def leaf(k,r=.065):
    if k%2:
        yield 'heart',rail(PITCH,0,r)
    else:
        for z in (-.21,.21):
            yield 'bamboo',rail(PITCH,z,r)
    if k==5:
        yield 'tip',rod(PITCH,-.51,.12,r)
        for z in (-.56,.12):
            yield 'button',rod(PITCH,z,z+.05,.108)
    else:
        yield from pin(PITCH,r)


def trigger(r=.065):
    yield 'hinoki',rail(.88,0,r)
    yield 'toggle',rod(.88,-.24,.24,r)
    for z in (-.29,.24):
        yield 'button',rod(.88,z,z+.05,.11)


def groups(t):
    for j,site in enumerate(SITES):
        p = np.broadcast_to(site,(len(t),3))
        bend = .0725+.0425*np.cos(np.pi*t/5+.68*(j-7))
        angles = np.pi/2+np.arange(.5,6)[:,None]*bend
        for s in (-1,1):
            q = p+[doll.GRIP,s*.26,0]
            for k,a in enumerate(angles):
                yield q,0,s*a,leaf(k)
                q = q+PITCH*np.column_stack([np.cos(a),s*np.sin(a),0*t])
            height = q[:,1]-p[:,1]
            run = np.sqrt(SILK**2-height**2)
            wrist = q-np.column_stack([run,height,0*t])
            yield wrist,0,np.arctan2(height,run),[('cord',block(0,SILK,-.025,.025,-.475,-.425))]
        elbow = np.arccos((wrist[:,0]-p[:,0])/(2*doll.ARM))
        yield p,0,-elbow,doll.elbow()
        yield p+doll.ARM*np.column_stack([np.cos(elbow),-np.sin(elbow),0*t]),0,elbow,doll.sleeve()
        yield wrist,0,None,doll.nock()
        yield wrist,0,-1.48+5*bend,trigger()


def fixed():
    yield from renritsu.members()
    yield 'street',block(-68,107,-.32,0,-43,-12)
    for j,site in enumerate(SITES):
        robe = ('jade','indigo','beni')[j%3]
        for role,m in yamahoko.float_frame(robe):
            if role=='crown':
                break
            yield role,m.apply_translation([site[0],0,site[2]])
        for role,m in doll.doll(robe):
            if role in ('ear','peg') and m.centroid[0]>3:
                continue
            if role=='grip':
                m.apply_translation([0,0,-.21])
            yield role,m.apply_translation(site)
        for s in (-1,1):
            for role,m in pin(0):
                yield role,m.apply_translation(np.array(site)+[doll.GRIP,s*.26,0])


def members():
    yield from fixed()
    for p,_,a,stock in groups(np.zeros(1)):
        frame = rotation_matrix(0 if a is None else a[0],[0,0,1])
        frame[:3,3] = p[0]
        for role,m in stock:
            yield role,m.apply_transform(frame)
