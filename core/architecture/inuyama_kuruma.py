"""Inuyama Kuruma — imagined orbital karakuri theatres. Y up, metres."""
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from . import renritsu
from .garan import place
from .gion_hashigo import eye
from .hikone_kaidan import journal
from .inuyama_tobi import color, oval
from .kigumi import block
from .yamahoko import float_frame

SITES = [(20+13*i,13.68,-37+abs(i)*2) for i in range(-4,5)]
ANGLES = np.arange(6)*np.pi/3
OFFSETS = 4.5*np.column_stack([-np.sin(ANGLES),np.cos(ANGLES),0*ANGLES])


def pin(a,b,r):
    return trimesh.creation.cylinder(r,b-a,sections=48).apply_translation([0,0,(a+b)/2])


def waist(w=.055):
    # One longitudinal spline bridges matching rebates in arbor and split obi.
    yield 'arbor',extrude_profile([(-.16,-.16),(.16,-.16),(.16,.16),(w,.16),
                                  (w,.09),(-w,.09),(-w,.16),(-.16,.16)],1.34)
    yield 'key',block(-w,w,.09,.24,-.51,.51)
    yield 'upper',extrude_profile([(-.44,0),(-.16,0),(-.16,.16),(-w,.16),(-w,.24),
                                   (w,.24),(w,.16),(.16,.16),(.16,0),(.44,0),(.44,.31),(-.44,.31)],.8)
    yield 'lower',extrude_profile([(-.44,0),(-.44,-.31),(.44,-.31),(.44,0),
                                   (.16,0),(.16,-.16),(-.16,-.16),(-.16,0)],.8)
    for s in (-1,1):
        yield 'pivot',pin(*sorted([s*.67,s*1.16]),.127)
        yield 'button',pin(*sorted([s*1.16,s*1.24]),.19)


def doll(i):
    yield from waist()
    yield color(i),block(-.35,.35,.31,.88,-.29,.29)
    yield oval('face',[0,1.24,0],[.43,.46,.38])
    yield oval('ink',[0,1.53,.04],[.46,.27,.41])
    yield 'hachimaki',block(-.45,.45,1.39,1.5,-.38,.18)
    for s in (-1,1):
        yield oval('ink',[s*.16,1.22,-.35],[.043,.059,.028])
        yield oval('blush',[s*.23,1.09,-.29],[.08,.04,.038])
        yield color(i),block(*sorted([s*.35,s*1.03]),.44,.88,-.24,.24)
        yield oval('face',[1.12*s,.68,0],[.18,.14,.14])
        m = block(-.17,.17,-1.39,-.31,-.22,.22)
        m.vertices[:,0] += s*(.11-.31*m.vertices[:,1])
        yield 'indigo',m
        yield 'tabi',block(s*.54-.22,s*.54+.22,-1.58,-1.39,-.34,.21)


def carrier():
    hub = journal(-1.06,1.06,.254,.52)
    hub.vertices[:] = hub.vertices[:,[1,2,0]]
    # Hexagonal outer seat, apothem .52.
    v = hub.vertices[:,:2]
    mask = abs(v).max(1)>.5
    v[mask] *= .52/(v[mask]@OFFSETS[:,:2].T/4.5).max(1)[:,None]
    yield 'hub',hub
    for angle,p in zip(ANGLES,OFFSETS):
        turn = trimesh.transformations.rotation_matrix(angle,[0,0,1])
        for z in (-.9,.9):
            m = eye(z,.16,.131,.28,3.7)
            m.vertices[:] = m.vertices[:,[1,2,0]]*[-1,-1,1]
            yield 'spoke',m.apply_transform(turn).apply_translation(p)
            for j in range(12):
                y = .72+j*.283
                yield 'gilt',block(-.29,.29,y,y+.045,z-.18,z-.16).apply_transform(turn)


def moving():
    for j,site in enumerate(SITES):
        for role,m in carrier():
            yield role,m.apply_translation(site)
        for k,p in enumerate(OFFSETS):
            for role,m in doll(j+k):
                yield role,m.apply_translation(site+p)


def members():
    yield from renritsu.members()
    yield 'street',block(-40,80,-.32,0,-42,-12)
    for j,(x,h,z) in enumerate(SITES):
        yield from place(float_frame(color(j)),x,z+8,scale=2)
        yield 'kingpin',pin(-1.2,4,.25).apply_translation([x,h,z])
        yield 'gilt',pin(-1.32,-1.2,.38).apply_translation([x,h,z])
    yield from moving()
