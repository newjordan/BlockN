"""Inuyama Tobi — imagined spring festival somersaults. Y up, metres."""
import numpy as np
import trimesh
from . import renritsu
from .garan import place
from .gion_hashigo import eye
from .hikone_kaidan import journal
from .kigumi import block
from .takayama_shishi import oval
from .yamahoko import float_frame

SITES = [(20+12*i,14.18,-39+abs(i)*2) for i in range(-4,5)]
HIP = np.array([0,-2.95,0])


def bearings(r=.14):
    for s in (-1,1):
        yield 'outrigger',eye(s*1.52,.2,r+.005,.32,6.2)


def rotor(r=.14):
    # Turn both journals out of one blank, then fit retaining buttons outboard.
    profile = [(0,-1.9),(r,-1.9),(r,-1.31),(.21,-1.31),(.21,1.31),
               (r,1.31),(r,1.9),(0,1.9)]
    shaft = trimesh.creation.revolve(profile,sections=48)
    shaft.vertices[:] = shaft.vertices[:,[2,0,1]]
    yield 'bar',shaft
    for s in (-1,1):
        yield 'button',journal(1.815*s-.085,1.815*s+.085,r,.25)
        yield 'grip',down(s*.86,.16,.21,.27,1.63)


def down(x,w,r,size,length):
    m = eye(x,w,r,size,length-size)
    m.vertices[:] = m.vertices[:,[0,2,1]]*[1,-1,1]
    return m


def flyer(color):
    yield from rotor()
    yield oval('face',[0,-1.18,0],[.59,.62,.54])
    yield oval('ink',[0,-.86,.06],[.65,.42,.59])
    yield 'hachimaki',block(-.61,.61,-1.08,-.93,-.51,.1)
    for s in (-1,1):
        yield oval('ink',[.23*s,-1.26,-.49],[.072,.093,.047])
        yield oval('blush',[.32*s,-1.41,-.42],[.123,.063,.06])
        yield color,block(.86*s-.27,.86*s+.27,-2.24,-1.63,-.29,.29)
        yield 'gilt',block(.86*s-.22,.86*s+.22,-1.63,-1.49,-.28,-.27)
        yield 'fork',down(.47*s,.12,.12,.18,.32).apply_scale([1,-1,-1]).apply_translation(HIP)
    yield color,block(-.59,.59,-2.46,-1.74,-.34,.34)
    yield 'obi',block(-.6,.6,-2.63,-2.46,-.37,.37)
    yield 'hippin',journal(-.63,.63,.12).apply_translation(HIP)
    for i in range(7):
        yield 'silk',block(-.55+i*.17,-.46+i*.17,-2.43,-2.29,-.36,-.34)


def legs():
    for s in (-1,1):
        x = s*.18
        yield 'thigh',down(x,.16,.124,.193,1.36)
        yield 'tabi',block(x-.16,x+.16,-1.56,-1.36,-.41,.18)
        yield 'sole',block(x-.16,x+.16,-1.65,-1.56,-.41,.18)


def color(i):
    return ('indigo','scarlet','jade')[i%3]


def moving():
    for i,p in enumerate(SITES):
        for role,m in flyer(color(i)):
            yield role,m.apply_translation(p)
        for role,m in legs():
            yield role,m.apply_translation(p+HIP)


def members():
    yield from renritsu.members()
    yield 'street',block(-38,78,-.36,0,-46,-13)
    for i,(x,h,z) in enumerate(SITES):
        yield from place(float_frame(color(i)),x,z+10,scale=2)
        for role,m in bearings():
            yield role,m.apply_translation([x,h,z])
    yield from moving()
