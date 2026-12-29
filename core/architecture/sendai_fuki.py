"""Sendai Fuki — an imagined Tanabata skywalk. Metres, Y up.
The wind score is prescribed: rigid weathercocks carry flexible paper skirts.
"""
import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix
from .akita import rod
from .kigumi import block, wedged_bent
from .mino import sleeve
from .renritsu import placed, turret, watari

LANES = (-14,0,14)
SITES = [(x,19+3*np.cos(x*np.pi/44)**2+(z==0)*3,z)
         for z in LANES for x in range(-20,21,4)]
DYES = ('jade','rose','saffron','indigo','snow','scarlet')


def ring(y,h,a,b,square=False):
    m = sleeve(h,a,b,False,square)
    m.vertices[:] = m.vertices[:,[2,0,1]]+[0,y,0]
    return m


def joint(r=.12):
    yield 'bearing',ring(0,.52,r+.002,.36,True)
    yield 'axle',rod((0,-.64,0),(0,.64,0),r)
    for s in (-1,1):
        yield 'stop',ring(s*.35,.18,r,.255)


def ribbon():
    # Twelve closed loft courses; shared indexing for the two GLB shape keys.
    verts,faces = [],[(0,1,2),(0,2,3)]
    for i in range(13):
        for dx,dz in [(-1,-1),(1,-1),(1,1),(-1,1)]:
            verts.append([1.09+.015*dx,-.74-i*.31,.21*dz])
        if i:
            for j in range(4):
                a,b = 4*i+j,4*i+(j+1)%4
                faces.extend([(a-4,a,b),(b,b-4,a-4)])
    faces.extend([(48,50,49),(48,51,50)])
    return trimesh.Trimesh(verts,np.array(faces)[:,::-1],process=False)


def vane(i):
    yield from list(joint())[1:]
    yield 'spar',block(-1.35,1.55,.64,.79,-.07,.07)
    yield 'tail',block(.53,1.55,.79,1.49,-.04,.04)
    yield 'gilt',block(-1.35,-.98,.79,1.08,-.14,.14)
    yield 'spoke',block(-1,1,-.74,-.64,-.08,.08)
    yield 'hoop',ring(-.64,.20,1,1.18)
    for j in range(12):
        yield DYES[(j+i)%6],ribbon().apply_transform(rotation_matrix(j*np.pi/6,[0,1,0]))


def yaw(i,t):
    return .85*np.sin(t*np.pi/4-i*.52)


def moving():
    for i,p in enumerate(SITES):
        for role,m in vane(i):
            yield role,m.apply_transform(rotation_matrix(yaw(i,0),[0,1,0])).apply_translation(p)


def gallery(side):
    for role,m in watari(48):
        x,y,z = m.bounds.mean(0)
        if (role in ('renji','plaster') and side*z>0 and 11<y<14.2
                and min(abs(x-24-k) for k in LANES)<1.2):
            continue
        yield role,m


def members():
    yield 'canal',block(-42,42,-.5,0,-42,42)
    for side in (-1,1):
        yield from placed(gallery(side),27*side,-24,True)
        for end in (-1,1):
            yield from placed(turret(side,end>0,3 if end>0 else 2),27*side,30.2*end)
    for z in LANES:
        for side in (-1,1):
            u = z+side*2
            yield 'stringer',block(-24.75,24.75,10.4,10.84,u-.22,u+.22)
            for h in (11.5,12):
                for x in range(-24,24,4):
                    yield 'rail',block(x+.2,x+3.8,h,h+.12,u-.11,u+.11)
        for x in np.arange(-24.75,24.75,.25):
            yield 'deck',block(x,x+.25,10.84,11,z-2.25,z+2.25)
        for x in range(-24,25,4):
            yield from placed(wedged_bent(2,0,0,10.4),x,z,True)
            if abs(x)==24:
                for u in (z-2,z+2):
                    yield 'newel',block(x-.2,x+.2,11,12.3,u-.2,u+.2)
    for x,y,z in SITES:
        for s in (-1,1):
            u = z+s*2
            yield "mast",block(x-.2,x+.2,11,y-.26,u-.2,u+.2)
            if x<20:
                yield "brace",rod((x+.2,14,u),(x+3.8,17,u),.14)
            a,b = sorted([s*.36,s*2.35])
            yield 'cheek',block(x-.36,x+.36,y-.26,y+.26,z+a,z+b)
        yield 'bearing',next(joint())[1].apply_translation([x,y,z])
    yield from moving()
