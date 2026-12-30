"""Kishiwada Kake — imaginary castle festival of the master carpenters.
Two opposed eccentric lifts per shaft. Gravity return is prescribed;
contact uses the circular envelope, not the individual polygon flats.
"""
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from . import renritsu, yamahoko
from .inuyama_tsuru import rail
from .nagoya_enso import rod
from .kigumi import block
from .takayama_shishi import oval

SITES = [(17+10*i,12,-26-.26*i*i) for i in range(-7,8)]
DROP, THROW, LENGTH = .66,.30,2.46
LOW = np.arcsin((DROP-THROW)/np.hypot(1,DROP))-np.arctan(DROP)


def disc(z,r=.08):
    # Re-centre the outside of a drilled blank. Re-triangulate the end
    # grain from the bore by intersecting its rays with the offset rim.
    m = trimesh.creation.annulus(r_min=r,r_max=.5,height=.16,sections=96)
    v = m.vertices[:,:2]
    rim = np.linalg.norm(v,axis=1)>.4
    u = v[rim]*2
    d = THROW*u[:,0]
    v[rim] = u*(d+np.sqrt(.25-THROW**2+d*d))[:,None]
    return m.apply_translation([0,0,z])


def shaft(r=.08):
    yield 'shaft',trimesh.creation.cylinder(radius=r,height=3.3,sections=96)
    for s in (-1,1):
        yield 'cam',disc(s,r).apply_transform(rotation_matrix(0 if s==1 else np.pi,[0,0,1]))
        for dz in (-.11,.11):
            z = s+dz
            yield 'collar',trimesh.creation.annulus(r_min=r,r_max=.16,height=.06,sections=96).apply_translation([0,0,z])
        yield 'button',rod(0,s*1.7-.05,s*1.7+.05,.15)


def hammer():
    yield 'lever',rail(LENGTH,0,.08)
    yield 'peg',rod(LENGTH,-.31,.31,.08)
    for s in (-1,1):
        yield 'cheek',rail(.68,s*.16,.08).apply_transform(rotation_matrix(-np.pi/2,[0,0,1])).apply_translation([LENGTH,0,0])
        yield 'button',rod(LENGTH,s*.35-.04,s*.35+.04,.129)
    yield 'peg',rod(LENGTH,-.24,.24,.08).apply_translation([0,-.68,0])
    yield 'striker',block(LENGTH-.32,LENGTH+.32,-1.06,-.84,-.32,.32)
    yield 'gold',block(LENGTH-.33,LENGTH+.33,-.96,-.91,-.33,.33)
    yield oval('ivory',[.43,.045,0],[.17,.21,.18])
    yield oval('indigo',[.12,.04,0],[.28,.26,.24])


def groups(t):
    for j,site in enumerate(SITES):
        p = np.broadcast_to(site,(len(t),3))
        a = np.pi*(.8*t+.23*(j-7)+.5)
        yield p+[1,-DROP,0],0,a,shaft()
        for s in (-1,1):
            x = 1+s*THROW*np.cos(a)
            y = -DROP+s*THROW*np.sin(a)
            # Signed normal distance from eccentric to lever centreline.
            theta = np.arctan2(y,x)+np.arcsin(DROP/np.hypot(x,y))
            yield p+[0,0,s],0,theta,hammer()


def workshop(color):
    yield 'platform',block(-1.85,3.15,-2.27,-2.07,-1.72,1.72)
    yield 'peg',rod(0,-1.57,1.57,.08)
    for s in (-1,1):
        z = s*1.45
        for x,y in [(0,0),(1,-DROP)]:
            yield 'bearing',rail(.52,z,.08).apply_transform(rotation_matrix(-np.pi/2,[0,0,1])).apply_translation([x,y,0])
            yield 'stile',block(x-.16,x+.16,-2.07,y-.68,z-.08,z+.08)
            yield 'peg',rod(x,z-.11,z+.11,.08).apply_translation([0,y-.52,0])
        seat = block(2,2.92,-1.35,-1.06,s-.38,s+.38).apply_transform(rotation_matrix(LOW,[0,0,1]))
        yield 'anvil',seat
        leg = block(1.86,2.24,-2.07,-1.35,s-.26,s+.26)
        v = leg.vertices
        top = v[:,1]>-2
        v[top,1] = (v[top,0]*np.sin(LOW)-1.35)/np.cos(LOW)
        yield 'stile',leg
        yield oval(color,[-.48,-1.38,s*.46],[.82,.69,.46])
        yield oval('ink',[.22,.83,s*.265],[.074,.048,.107])
        yield oval('beni',[.18,.68,s*.32],[.08,.05,.13])
    yield oval(color,[-.57,-.4,0],[.72,1,.91])
    yield oval('ivory',[-.44,.8,0],[.73,.78,.72])
    yield oval('ink',[-.61,1.31,0],[.8,.55,.78])
    yield oval('silk',[-.51,1.21,0],[.84,.13,.81])
    yield oval('ink',[-.93,1.9,0],[.35,.32,.36])
    yield oval('beni',[.23,.54,0],[.06,.042,.14])


def fixed():
    yield from renritsu.members()
    yield 'street',block(-63,97,-.32,0,-45,-12)
    for j,site in enumerate(SITES):
        color = ('indigo','jade','beni')[j%3]
        for role,m in yamahoko.float_frame(color):
            if role=='crown':
                break
            yield role,m.apply_translation([site[0],0,site[2]])
        for role,m in workshop(color):
            yield role,m.apply_translation(site)


def members():
    yield from fixed()
    for p,_,a,stock in groups(np.zeros(1)):
        frame = rotation_matrix(a[0],[0,0,1])
        frame[:3,3] = p[0]
        for role,m in stock:
            yield role,m.apply_transform(frame)
