"""Nara lantern vigil. Interpretive open-air scripture circuit; metres, Y up."""
import numpy as np
import trimesh
from .garan import kairo, place, tower
from .sanmon import members as gate
from .kyozo import turn, cabinet_face
from .yumedono import drum, sector
from .kigumi import block
from .takayama_shishi import oval

SITES = [(28*np.sin(i*np.pi/6),-28*np.cos(i*np.pi/6)) for i in range(-5,6)]


def lathe(profile):
    m = trimesh.creation.revolve(profile,sections=64)
    return m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))


def bearing(r=.29):
    """Replaceable flanged liner, recessed foot and free-running hinoki journal."""
    if not .25 <= r <= .33:
        raise ValueError('journal radius')
    yield 'shoe',lathe([(0,0),(1.6,0),(1.6,.2),(1.3,.4),(1.3,1),(.91,1),
                        (.91,.81),(.52,.81),(.52,.27),(0,.27)])
    yield 'liner',lathe([(.52,.27),(.52,.81),(.91,.81),(.91,1.06),
                         (r+.005,1.06),(r+.005,.27),(.52,.27)])
    yield 'journal',lathe([(0,.31),(r,.31),(r,1.06),(.83,1.06),(.83,1.36),(0,1.36)])
    yield 'axle',drum(.36,1.36,7.4)


def canopy():
    for j in range(8):
        a = .36+j*.68
        for role,u,v,h in [('jade',-1,1,0),('gold',-.028,.028,.09)]:
            m = sector(a,a+.68,0,.09,u,v)
            m.vertices[:,1] += 6.41+h+.032*(5.8+m.vertices[:,2])**2
            yield role,m
    for side in (-1,1):
        x = side*1.26
        yield 'cord',block(x-.025,x+.025,5.99,6.43,-5.34,-5.29)
        yield oval('light',[x,5.65,-5.31],[.26,.36,.26])


def rotor():
    yield from list(bearing())[2:]
    yield oval('gold',[0,7.8,0],[.35,.41,.35])
    for i in range(8):
        yield from turn(cabinet_face(),i*np.pi/4)
        yield from turn(canopy(),i*np.pi/4)


def moving():
    for x,z in SITES:
        yield from place(rotor(),x,z)


def members():
    yield 'night',block(-44,44,-.5,-.22,-44,53)
    yield 'court',block(-38,38,-.22,0,-38,38)
    yield from place(kairo(),0,0,2)
    yield from place(gate(),0,40,2)
    yield from place(tower(),0,0,scale=1.48)
    for x,z in SITES:
        yield from place(list(bearing())[:2],x,z)
    yield from moving()
